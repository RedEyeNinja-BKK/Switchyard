#!/usr/bin/env python3
"""Refusal tests for rb1-runtime.sh. Unprivileged, sandboxed, no host contact.

Each case runs the REAL installer against a fake world: a fake systemctl, a fake
curl, a fake interpreter for the two probes, a tiny but genuine two-slot stage
with real sha256 pins, and a state root outside /var/lib/turnstone so that
RB1_TEST_MODE is honoured. Nothing here touches a real unit, drop-in or overlay.

The point of these tests is the REFUSAL behaviour the governance review required:
tampering, a stale/unknown base, a non-empty setting, active work, and a restore
failure during rollback must each stop the change and say why.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

SRC = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(SRC, "rb1-runtime.sh")
UNITS = ["turnstone-server", "turnstone-node@2", "turnstone-node@3",
         "turnstone-node@4", "turnstone-node@5"]
PORTS = {"turnstone-server": 8080, "turnstone-node@2": 8082, "turnstone-node@3": 8083,
         "turnstone-node@4": 8084, "turnstone-node@5": 8085}

SYSTEMCTL = r"""#!/usr/bin/env bash
set -u
T="$TM"
cmd=${1:-}; shift || true
case "$cmd" in
  show)
    u=$1
    slot=$(cat "$T/units/$u" 2>/dev/null || echo "")
    printf '/usr/bin/env PYTHONPATH=%s/%s /opt/turnstone-venv-v194/bin/turnstone-server --host 127.0.0.1 --port 1\n' "$OVL" "$slot"
    ;;
  restart)
    u=$1
    if [ -f "$T/fail_restart" ] && [ "$(cat "$T/fail_restart")" = "$u" ]; then exit 1; fi
    d="$DROP/$u.service.d/99z-rb1-retry-scope.conf"
    if [ -f "$d" ]; then
      s=$(grep -o 'PYTHONPATH=[^ ]*' "$d" | head -1); s=${s#PYTHONPATH=}; s=${s##*/}
    else
      s=$(cat "$T/base/$u")
    fi
    echo "$s" > "$T/units/$u"
    ;;
  daemon-reload|start|stop) : ;;
  *) : ;;
esac
exit 0
"""

CURL = r"""#!/usr/bin/env bash
set -u
for a in "$@"; do
  case "$a" in
    *"/metrics") cat "$TM/metrics" 2>/dev/null || cat "$TM/metrics_default"; exit 0 ;;
    *"/health") exit 0 ;;
  esac
done
exit 0
"""

PYTHON = r"""#!/usr/bin/env bash
set -u
for a in "$@"; do
  case "$a" in
    *probe_setting.py) cat "$TM/setting.json"; exit "${SETTING_RC:-0}" ;;
    *probe_pacing.py) exit 0 ;;
  esac
done
exit 0
"""

IDLE = ('# HELP turnstone_workstreams_by_state workstreams\n'
        'turnstone_workstreams_by_state{state="attention"} 0\n'
        'turnstone_workstreams_by_state{state="error"} 1\n'
        'turnstone_workstreams_by_state{state="evaluation"} 0\n'
        'turnstone_workstreams_by_state{state="idle"} 1\n'
        'turnstone_workstreams_by_state{state="running"} 0\n'
        'turnstone_workstreams_by_state{state="thinking"} 0\n')
BUSY = IDLE.replace('state="running"} 0', 'state="running"} 1')


def run(cmd, env, timeout=60):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


class World:
    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="rb1t.")
        self.tm = self.root
        self.bin = os.path.join(self.root, "bin")
        self.stage = os.path.join(self.root, "stage")
        self.ovl = os.path.join(self.root, "ovl")
        self.drop = os.path.join(self.root, "dropins")
        self.state = os.path.join(self.root, "state")
        for d in (self.bin, self.ovl, self.drop, self.state):
            os.makedirs(d, exist_ok=True)
        self._stubs()
        self.pins = self._stage()

    def _stubs(self):
        for name, body in (("systemctl", SYSTEMCTL), ("curl", CURL), ("python", PYTHON),
                           ("journalctl", "#!/usr/bin/env bash\nexit 0\n")):
            p = os.path.join(self.bin, name)
            with open(p, "w") as fh:
                fh.write(body)
            os.chmod(p, 0o755)

    def _stage(self):
        pins = {}
        for slot in ("turnstone-v1.9.4-rb1-5776e0453a8cab67",
                     "turnstone-v1.9.4-rb1-bd249efb662dca89"):
            d = os.path.join(self.stage, slot)
            os.makedirs(os.path.join(d, "turnstone", "core", "providers"), exist_ok=True)
            files = ["turnstone/core/providers/__init__.py",
                     "turnstone/core/providers/_retry_scope.py",
                     "turnstone/core/settings_registry.py",
                     "turnstone/server.py"]
            for rel in files:
                with open(os.path.join(d, rel), "w") as fh:
                    fh.write("# %s\n" % rel)
            lines = []
            for rel in files:
                import hashlib
                h = hashlib.sha256(open(os.path.join(d, rel), "rb").read()).hexdigest()
                lines.append("%s  %s" % (h, rel))
                pins[rel] = h
            with open(os.path.join(d, "MANIFEST.sha256"), "w") as fh:
                fh.write("\n".join(lines) + "\n")
            import hashlib
            pins["manifest:" + slot] = hashlib.sha256(
                open(os.path.join(d, "MANIFEST.sha256"), "rb").read()).hexdigest()
            pins["count:" + slot] = str(len(lines))
        return pins

    def base_dirs(self, bases):
        for b in set(bases):
            os.makedirs(os.path.join(self.ovl, b), exist_ok=True)

    def unit_state(self, mapping):
        os.makedirs(os.path.join(self.tm, "units"), exist_ok=True)
        os.makedirs(os.path.join(self.tm, "base"), exist_ok=True)
        for u, slot in mapping.items():
            with open(os.path.join(self.tm, "units", u), "w") as fh:
                fh.write(slot)
            with open(os.path.join(self.tm, "base", u), "w") as fh:
                fh.write(slot)

    def files(self):
        with open(os.path.join(self.tm, "metrics_default"), "w") as fh:
            fh.write(IDLE)
        with open(os.path.join(self.tm, "setting.json"), "w") as fh:
            fh.write("[]")

    def env(self):
        e = dict(os.environ)
        e.update({
            "RB1_TEST_MODE": "1",
            "RB1_STATE_ROOT": self.state,
            "RB1_OVL": self.ovl,
            "RB1_DROPIN_ROOT": self.drop,
            "RB1_STAGE": self.stage,
            "RB1_SYSTEMCTL": os.path.join(self.bin, "systemctl"),
            "RB1_CURL": os.path.join(self.bin, "curl"),
            "RB1_JOURNALCTL": os.path.join(self.bin, "journalctl"),
            "RB1_PYTHON": os.path.join(self.bin, "python"),
            "RB1_PACING_PROBE": os.path.join(self.bin, "probe_pacing.py"),
            "RB1_SETTING_PROBE": os.path.join(self.bin, "probe_setting.py"),
            "RB1_WAIT": "2",
            "RB1_OWNER": "",
            "TM": self.tm,
            "OVL": self.ovl,
            "DROP": self.drop,
            "TEST_PIN_PROVIDERS": self.pins["turnstone/core/providers/__init__.py"],
            "TEST_PIN_RETRY": self.pins["turnstone/core/providers/_retry_scope.py"],
            "TEST_PIN_SETTINGS": self.pins["turnstone/core/settings_registry.py"],
            "TEST_PIN_SERVER": self.pins["turnstone/server.py"],
            "TEST_PIN_MANIFEST_A": self.pins["manifest:turnstone-v1.9.4-rb1-5776e0453a8cab67"],
            "TEST_PIN_MANIFEST_B": self.pins["manifest:turnstone-v1.9.4-rb1-bd249efb662dca89"],
            "TEST_PIN_INVENTORY": self.pins["count:turnstone-v1.9.4-rb1-5776e0453a8cab67"],
        })
        return e

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


BASE_A = "turnstone-v1.9.4-5776e0453a8cab67"
BASE_B = "turnstone-v1.9.4-bd249efb662dca89"
NEW_A = BASE_A.replace("v1.9.4-", "v1.9.4-rb1-")
NEW_B = BASE_B.replace("v1.9.4-", "v1.9.4-rb1-")


def baseline(w):
    w.files()
    w.base_dirs([BASE_A, BASE_B])
    w.unit_state({u: (BASE_A if u in ("turnstone-server", "turnstone-node@2", "turnstone-node@4")
                      else BASE_B) for u in UNITS})


RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", detail))


def main():
    # 1. --check is inert
    w = World(); baseline(w)
    rc, out = run(["bash", SCRIPT, "--check"], w.env())
    check("t_check_is_inert", rc == 0 and not os.path.exists(os.path.join(w.state, "rb1-current")), out.strip().splitlines()[-1] if out else "")
    w.close()

    # 2. tampering: one staged byte changed
    w = World(); baseline(w)
    p = os.path.join(w.stage, NEW_A, "turnstone/server.py")
    open(p, "a").write("# tamper\n")
    rc, out = run(["bash", SCRIPT, "--check"], w.env())
    check("t_tamper_refused", rc != 0 and ("pinned" in out or "MANIFEST" in out), out.strip().splitlines()[-1] if out else "")
    w.close()

    # 3. tampering: a group/other-writable staged file
    w = World(); baseline(w)
    p = os.path.join(w.stage, NEW_A, "turnstone/server.py")
    os.chmod(p, 0o666)
    rc, out = run(["bash", SCRIPT, "--check"], w.env())
    check("t_writable_stage_refused", rc != 0 and "writable" in out, out.strip().splitlines()[-1] if out else "")
    w.close()

    # 4. stale/unknown base
    w = World(); baseline(w)
    w.unit_state({"turnstone-server": "turnstone-v1.9.4-doesnotexist"})
    rc, out = run(["bash", SCRIPT, "--apply"], w.env())
    check("t_stale_base_refused", rc != 0 and ("does not exist" in out or "refusing to guess" in out), out.strip().splitlines()[-1] if out else "")
    w.close()

    # 5. non-empty setting
    w = World(); baseline(w)
    open(os.path.join(w.tm, "setting.json"), "w").write(json.dumps([{"node_id": "", "value": "https://x"}]))
    rc, out = run(["bash", SCRIPT, "--apply"], w.env())
    check("t_nonempty_setting_refused", rc != 0 and "already set" in out, out.strip().splitlines()[-1] if out else "")
    w.close()

    # 6. active work
    w = World(); baseline(w)
    open(os.path.join(w.tm, "metrics"), "w").write(BUSY)
    rc, out = run(["bash", SCRIPT, "--apply"], w.env())
    check("t_active_work_refused", rc != 0 and "drain" in out, out.strip().splitlines()[-1] if out else "")
    w.close()

    # 7. apply then rollback restores the RECORDED base (not an assumed one)
    w = World(); baseline(w)
    custom = "turnstone-v1.9.4-custombase"
    w.base_dirs([custom])
    w.unit_state({u: custom for u in UNITS})
    rc, out = run(["bash", SCRIPT, "--apply"], w.env())
    applied = rc == 0
    # rollback: units must end on the recorded custom base
    if applied:
        with open(os.path.join(w.state, "rb1-current")) as fh:
            txn = fh.read().strip()
        os.makedirs(os.path.join(w.tm, "units"), exist_ok=True)
        rc2, out2 = run(["bash", SCRIPT, "--rollback", "--state", txn], w.env())
        ends = {u: open(os.path.join(w.tm, "units", u)).read().strip() for u in UNITS}
        check("t_rollback_uses_recorded_base", rc2 == 0 and set(ends.values()) == {custom}, "%s" % sorted(set(ends.values())))
    else:
        check("t_rollback_uses_recorded_base", False, "apply failed: " + out.strip().splitlines()[-1])
    w.close()

    # 8. restore failure: a missing backup must make rollback incomplete
    w = World(); baseline(w)
    rc, out = run(["bash", SCRIPT, "--apply"], w.env())
    if rc == 0:
        with open(os.path.join(w.state, "rb1-current")) as fh:
            txn = fh.read().strip()
        # invent a backup record whose file is absent
        d = os.path.join(txn, "units", "turnstone-node@3")
        open(os.path.join(d, "files.lst"), "a").write("ghost.conf\n")
        rc2, out2 = run(["bash", SCRIPT, "--rollback", "--state", txn], w.env())
        phase = open(os.path.join(txn, "TXN")).read()
        check("t_restore_failure_is_counted", rc2 != 0 and "rollback-incomplete" in phase, out2.strip().splitlines()[-1])
    else:
        check("t_restore_failure_is_counted", False, "apply failed")
    w.close()

    # 9. in-use slot protection: a unit still pointing at the new slot keeps it
    w = World(); baseline(w)
    rc, out = run(["bash", SCRIPT, "--apply"], w.env())
    if rc == 0:
        with open(os.path.join(w.state, "rb1-current")) as fh:
            txn = fh.read().strip()
        open(os.path.join(w.tm, "fail_restart"), "w").write("turnstone-server")
        rc2, out2 = run(["bash", SCRIPT, "--rollback", "--state", txn], w.env())
        kept = os.path.isdir(os.path.join(w.ovl, NEW_A))
        check("t_inuse_slot_kept", rc2 != 0 and kept, out2.strip().splitlines()[-1])
    else:
        check("t_inuse_slot_kept", False, "apply failed")
    w.close()

    passed = sum(1 for _, ok in RESULTS if ok)
    print("\n%d/%d refusal tests passed" % (passed, len(RESULTS)))
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
