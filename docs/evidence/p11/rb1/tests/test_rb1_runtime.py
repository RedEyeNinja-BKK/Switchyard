#!/usr/bin/env python3
"""Failure-injection tests for rb1-runtime.sh.

Every test runs the real installer against a sandboxed filesystem and a stub
systemd, inside a user namespace so the script's own root gate is satisfied
honestly rather than skipped. Nothing here touches the host's /opt, /etc or
systemd, and no network call is made.

The three defects this suite exists to pin:

  D1  standalone --rollback could not find the transaction, because the state
      directory was derived from the clock at invocation time.
  D2  an explicit die() bypassed rollback, because only ERR was trapped.
  D3  all five services restarted at once, because systemctl was given five units.

Each has a test that fails on the pre-fix script and passes on the fixed one; the
mutants at the end re-introduce each defect into the fixed script and assert the
suite catches it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "rb1-runtime.sh"
STUBS = HERE
STAGE = Path(os.environ.get("RB1_TEST_STAGE", "/var/tmp/p4-20261129/rb1/out"))

SLOT_A = "turnstone-v1.9.4-rb1-5776e0453a8cab67"
SLOT_B = "turnstone-v1.9.4-rb1-bd249efb662dca89"
BASE_A = "turnstone-v1.9.4-5776e0453a8cab67"
BASE_B = "turnstone-v1.9.4-bd249efb662dca89"

# unit -> (port, base slot, must-survive drop-in)
UNITS = {
    "turnstone-server": (8080, BASE_A, None),
    "turnstone-node@2": (8082, BASE_A, None),
    "turnstone-node@4": (8084, BASE_A, None),
    "turnstone-node@3": (8083, BASE_B, "99a-history-boundary.conf"),
    "turnstone-node@5": (8085, BASE_B, "99a-history-boundary.conf"),
}
APPLY_ORDER = ["turnstone-server", "turnstone-node@2", "turnstone-node@4", "turnstone-node@3", "turnstone-node@5"]

failures: list[str] = []
ran = 0


def must(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)


class Sandbox:
    def __init__(self, script: Path | None = None):
        self.root = Path(tempfile.mkdtemp(prefix="rb1-fi-"))
        self.script = script or SCRIPT
        self.ovl = self.root / "opt" / "turnstone-overlays"
        self.etc = self.root / "etc" / "systemd" / "system"
        self.state = self.root / "var" / "lib" / "turnstone"
        self.sysd = self.root / "sysd"
        self.bin = self.root / "bin"
        for d in (self.ovl, self.etc, self.state, self.sysd / "units", self.bin):
            d.mkdir(parents=True, exist_ok=True)
        for stub in ("stub-systemctl", "stub-curl", "stub-journalctl", "stub-chown"):
            shutil.copy2(STUBS / stub, self.bin / stub)
        (self.bin / "systemctl").write_bytes((STUBS / "stub-systemctl").read_bytes())
        (self.bin / "curl").write_bytes((STUBS / "stub-curl").read_bytes())
        (self.bin / "journalctl").write_bytes((STUBS / "stub-journalctl").read_bytes())
        (self.bin / "chown").write_bytes((STUBS / "stub-chown").read_bytes())
        for f in self.bin.iterdir():
            f.chmod(0o755)
        (self.sysd / "calls.log").write_text("")
        for unit, (port, base, extra) in UNITS.items():
            (self.sysd / "units" / f"{unit}.base").write_text(base)
            (self.sysd / "units" / f"{unit}.port").write_text(str(port))
            self._set_exec(unit, base, port)
            if extra:
                d = self.etc / f"{unit}.service.d"
                d.mkdir(parents=True, exist_ok=True)
                (d / extra).write_text("# pre-existing, must survive this change\n")
                (d / "99-v194.conf").write_text("# pre-existing template-derived\n")

    def _set_exec(self, unit: str, slot: str, port: int) -> None:
        (self.sysd / "units" / f"{unit}.execstart").write_text(
            f"/usr/bin/env PYTHONPATH={self.ovl}/{slot} "
            f"/opt/turnstone-venv-v194/bin/turnstone-server --host 127.0.0.1 --port {port}"
        )

    def env(self, **extra) -> dict[str, str]:
        env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "SB": str(self.root),
            "RB1_OVL": str(self.ovl),
            "RB1_DROPIN_ROOT": str(self.etc),
            "RB1_STATE_ROOT": str(self.state),
            "RB1_STAGE": str(STAGE),
            "RB1_WAIT": "4",
            "RB1_OWNER": "turnstone:turnstone",
            # The probe ships beside the script; a mutant copy is made in a fresh
            # temp dir, so it is pointed at the real probe rather than a sibling.
            "RB1_PACING_PROBE": str(HERE.parent / "probe_pacing.py"),
            "HOME": str(self.root),
        }
        env.update(extra)
        return env

    def run(self, *args: str, **env_extra) -> subprocess.CompletedProcess:
        # A user namespace gives the script uid 0 so its root gate is met by a real
        # unprivileged container, not by an override flag.
        argv = ["unshare", "-r", "--", "bash", str(self.script), *args]
        return subprocess.run(
            argv, env=self.env(**env_extra), capture_output=True, text=True, timeout=180
        )

    def calls(self) -> list[str]:
        return [ln for ln in (self.sysd / "calls.log").read_text().splitlines() if ln]

    def clear_calls(self) -> None:
        (self.sysd / "calls.log").write_text("")

    def restarts(self) -> list[list[str]]:
        return [ln.split()[1:] for ln in self.calls() if ln.startswith("RESTART ")]

    def slot_dirs(self) -> set[str]:
        return {p.name for p in self.ovl.iterdir() if p.is_dir()}

    def exec_slot(self, unit: str) -> str:
        text = (self.sysd / "units" / f"{unit}.execstart").read_text()
        m = re.search(r"PYTHONPATH=(\S+)", text)
        if m is None:
            return "<no PYTHONPATH>"
        return Path(m.group(1)).name

    def dropin(self, unit: str) -> Path:
        return self.etc / f"{unit}.service.d" / "99z-rb1-retry-scope.conf"

    def pointer(self) -> Path:
        return self.state / "rb1-current"

    def txn_dir(self) -> Path | None:
        p = self.pointer()
        if not p.is_file():
            return None
        return Path(p.read_text().strip())

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def cross_second_boundary() -> None:
    """Step past a one-second boundary before a standalone rollback.

    A transaction directory is stamped to the second. An implementation that
    derives the path from the clock -- the defect this suite pins -- therefore
    coincides with the real directory whenever it is asked within the same second,
    and would pass by luck. Crossing the boundary is what makes the difference
    between "finds the record" and "reads the clock" observable at all.
    """
    start = int(time.time())
    while int(time.time()) == start:
        time.sleep(0.02)


def assert_all_on(sb: Sandbox, slot_a: str, slot_b: str, label: str) -> None:
    for unit, (_, _, _) in UNITS.items():
        want = slot_a if UNITS[unit][1] == BASE_A else slot_b
        got = sb.exec_slot(unit)
        must(got == want, f"{label}: {unit} runs {got}, wanted {want}")


def assert_sequential(sb: Sandbox, label: str) -> None:
    """One unit per restart, and each unit's health probe lands before the next restart."""
    restarts = sb.restarts()
    for r in restarts:
        must(len(r) == 1, f"{label}: a single systemctl restart named {len(r)} units: {r}")
    order = [r[0] for r in restarts if len(r) == 1]
    must(len(order) == len(set(order)), f"{label}: a unit was restarted twice in one sequence: {order}")


def assert_health_interleaved(sb: Sandbox, label: str) -> None:
    """restart(u) < health(u) < restart(next). Proves the gate is BETWEEN units."""
    events = sb.calls()
    for i, unit in enumerate(APPLY_ORDER):
        port = str(UNITS[unit][0])
        try:
            r = events.index(f"RESTART {unit}")
        except ValueError:
            must(False, f"{label}: no restart recorded for {unit}")
            return
        try:
            h = next(j for j in range(r + 1, len(events)) if events[j] == f"HEALTH {port}")
        except StopIteration:
            must(False, f"{label}: no health probe after restarting {unit}")
            return
        if i + 1 < len(APPLY_ORDER):
            nxt = APPLY_ORDER[i + 1]
            try:
                rn = events.index(f"RESTART {nxt}")
            except ValueError:
                must(False, f"{label}: no restart recorded for {nxt}")
                return
            must(h < rn, f"{label}: {nxt} was restarted before {unit} was probed")


# --------------------------------------------------------------------------
def t_check_is_inert() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        r = sb.run("--check")
        must(r.returncode == 0, f"check: exit {r.returncode}\n{r.stderr}")
        must("stage ok" in r.stdout, f"check: no stage verdict\n{r.stdout}")
        must(sb.restarts() == [], "check: restarted something")
        must(sb.slot_dirs() == set(), f"check: created slots {sb.slot_dirs()}")
        must(not sb.pointer().exists(), "check: wrote a transaction pointer")
        must("current: on the original slots" in r.stdout, f"check: wrong current verdict\n{r.stdout}")
    finally:
        sb.cleanup()


def t_apply_then_standalone_rollback() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        r = sb.run("--apply")
        must(r.returncode == 0, f"apply: exit {r.returncode}\n{r.stderr}")
        must(sb.slot_dirs() == {SLOT_A, SLOT_B}, f"apply: slots {sb.slot_dirs()}")
        assert_all_on(sb, SLOT_A, SLOT_B, "apply")
        for unit in UNITS:
            must(sb.dropin(unit).is_file(), f"apply: no drop-in for {unit}")
        assert_sequential(sb, "apply")
        assert_health_interleaved(sb, "apply")
        tx = sb.txn_dir()
        must(tx is not None and tx.is_dir(), "apply: no transaction pointer")
        must(tx and "phase=applied" in (tx / "TXN").read_text(), "apply: phase is not applied")
        must(any(c.startswith("CHOWN -R turnstone:turnstone") for c in sb.calls()),
             "apply: did not hand the slots to the service account")

        # D1: a SEPARATE invocation, with no arguments, must find the transaction.
        cross_second_boundary()
        sb.clear_calls()
        r2 = sb.run("--rollback")
        must(r2.returncode == 0, f"rollback: exit {r2.returncode}\n{r2.stderr}")
        must(sb.slot_dirs() == set(), f"rollback: slots survived {sb.slot_dirs()}")
        assert_all_on(sb, BASE_A, BASE_B, "rollback")
        for unit in UNITS:
            must(not sb.dropin(unit).exists(), f"rollback: drop-in left on {unit}")
        for unit, (_, _, extra) in UNITS.items():
            if extra:
                must((sb.etc / f"{unit}.service.d" / extra).is_file(),
                     f"rollback: removed the pre-existing {extra} on {unit}")
        assert_sequential(sb, "rollback")
        must("phase=rolled-back" in (tx / "TXN").read_text(), "rollback: phase is not rolled-back")
        must(f"rolling back transaction {tx}" in r2.stdout,
             f"rollback: it did not act on the recorded transaction\n{r2.stdout}")
    finally:
        sb.cleanup()


def t_restart_failure_rolls_back() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        (sb.sysd / "fail_restart").write_text("turnstone-node@3")
        r = sb.run("--apply")
        must(r.returncode != 0, "restart-fail: the installer claimed success")
        must("REFUSED" in r.stderr, f"restart-fail: no refusal\n{r.stderr}")
        must(sb.slot_dirs() == set(), f"restart-fail: slots left behind {sb.slot_dirs()}")
        assert_all_on(sb, BASE_A, BASE_B, "restart-fail")
        for unit in UNITS:
            must(not sb.dropin(unit).exists(), f"restart-fail: drop-in left on {unit}")
        tx = sb.txn_dir()
        must(tx is not None, "restart-fail: pointer was not kept for inspection")
    finally:
        sb.cleanup()


def t_die_path_rolls_back() -> None:
    """D2: a failure raised by an explicit check, not by a command's exit status."""
    global ran
    ran += 1
    sb = Sandbox()
    try:
        # The stub will leave the BASE slot in ExecStart after restarting node@4,
        # so verify_execstart's explicit refusal fires mid-transaction.
        (sb.sysd / "wrong_exec").write_text("turnstone-node@4")
        r = sb.run("--apply")
        must(r.returncode != 0, "die-path: the installer claimed success")
        must("is running" in r.stderr and "wanted" in r.stderr,
             f"die-path: the ExecStart check did not raise\n{r.stderr}")
        must(sb.slot_dirs() == set(), f"die-path: slots left behind {sb.slot_dirs()}")
        assert_all_on(sb, BASE_A, BASE_B, "die-path")
        for unit in UNITS:
            must(not sb.dropin(unit).exists(), f"die-path: drop-in left on {unit}")
    finally:
        sb.cleanup()


def t_health_failure_rolls_back() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        (sb.sysd / "fail_health").write_text("8084")
        r = sb.run("--apply")
        must(r.returncode != 0, "health-fail: the installer claimed success")
        must("not answer /health" in r.stderr or "NOT healthy" in r.stderr,
             f"health-fail: no health refusal\n{r.stderr}")
        must(sb.slot_dirs() == set(), f"health-fail: slots left behind {sb.slot_dirs()}")
        assert_all_on(sb, BASE_A, BASE_B, "health-fail")
    finally:
        sb.cleanup()


def t_refuses_installed_setting() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        r = sb.run("--apply", SB_CHATTER="3")
        must(r.returncode != 0, "setting-present: the installer claimed success")
        must("already in force" in r.stderr, f"setting-present: wrong refusal\n{r.stderr}")
        must(sb.slot_dirs() == set(), f"setting-present: slots left behind {sb.slot_dirs()}")
    finally:
        sb.cleanup()


def t_pacing_gate_fails_closed() -> None:
    """The installer refuses a stage it cannot prove still has the pacing ladder.

    The probe is replaced with a failing one rather than the slot being corrupted,
    so this isolates the wiring: a slot can satisfy every file pin and the whole
    manifest and still have lost the Retry-After ladder, and the installer must
    stop for that before it copies anything.
    """
    global ran
    ran += 1
    sb = Sandbox()
    try:
        r = sb.run("--check", RB1_PACING_PROBE="/bin/false")
        must(r.returncode != 0, "pacing-gate: --check passed with a failing probe")
        must("Retry-After pacing" in r.stderr, f"pacing-gate: --check refused for the wrong reason\n{r.stderr}")
        r2 = sb.run("--apply", RB1_PACING_PROBE="/bin/false")
        must(r2.returncode != 0, "pacing-gate: --apply ran with a failing probe")
        must(sb.slot_dirs() == set(), f"pacing-gate: --apply installed anyway {sb.slot_dirs()}")
        must(sb.restarts() == [], "pacing-gate: --apply restarted something")
        must(not sb.pointer().exists(), "pacing-gate: --apply began a transaction")
    finally:
        sb.cleanup()


def t_rollback_without_transaction_refuses() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        r = sb.run("--rollback")
        must(r.returncode != 0, "no-txn: rollback succeeded with nothing on record")
        must("nothing to roll back" in r.stderr, f"no-txn: wrong refusal\n{r.stderr}")
        must(sb.restarts() == [], "no-txn: restarted something anyway")
        assert_all_on(sb, BASE_A, BASE_B, "no-txn")
    finally:
        sb.cleanup()


def t_crash_mid_apply_then_rollback() -> None:
    """D1's real scenario: the apply process dies; a later, separate run recovers."""
    global ran
    ran += 1
    sb = Sandbox()
    try:
        (sb.sysd / "crash_restart").write_text("turnstone-node@4")
        r = sb.run("--apply")
        must(r.returncode != 0, "crash: apply returned success")
        tx = sb.txn_dir()
        must(tx is not None and tx.is_dir(), "crash: no transaction was recorded")
        if tx:
            must("phase=applying" in (tx / "TXN").read_text(),
                 f"crash: phase is not applying ({(tx / 'TXN').read_text().strip()})")
        must(SLOT_A in sb.slot_dirs(), "crash: the crash did not happen mid-transaction")
        # The fleet is left half-moved: that is expected. The recovery is what is tested.
        cross_second_boundary()
        sb.clear_calls()
        (sb.sysd / "crash_restart").unlink()
        r2 = sb.run("--rollback")
        must(r2.returncode == 0, f"crash-recovery: rollback exit {r2.returncode}\n{r2.stderr}")
        must(sb.slot_dirs() == set(), f"crash-recovery: slots survived {sb.slot_dirs()}")
        assert_all_on(sb, BASE_A, BASE_B, "crash-recovery")
        for unit in UNITS:
            must(not sb.dropin(unit).exists(), f"crash-recovery: drop-in left on {unit}")
        assert_sequential(sb, "crash-recovery")
    finally:
        sb.cleanup()


def t_double_rollback_is_idempotent() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        must(sb.run("--apply").returncode == 0, "idempotent: apply failed")
        must(sb.run("--rollback").returncode == 0, "idempotent: first rollback failed")
        sb.clear_calls()
        r = sb.run("--rollback")
        must(r.returncode == 0, f"idempotent: second rollback exit {r.returncode}\n{r.stderr}")
        must("already rolled back" in r.stdout, f"idempotent: no idempotency notice\n{r.stdout}")
        must(sb.restarts() == [], f"idempotent: restarted again {sb.restarts()}")
    finally:
        sb.cleanup()


def t_explicit_state_argument() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        must(sb.run("--apply").returncode == 0, "explicit-state: apply failed")
        tx = sb.txn_dir()
        must(tx is not None, "explicit-state: no transaction")
        sb.pointer().unlink()  # simulate a lost pointer, keep the directory
        r = sb.run("--rollback", "--state", str(tx))
        must(r.returncode == 0, f"explicit-state: exit {r.returncode}\n{r.stderr}")
        assert_all_on(sb, BASE_A, BASE_B, "explicit-state")
        must(sb.slot_dirs() == set(), f"explicit-state: slots survived {sb.slot_dirs()}")
    finally:
        sb.cleanup()


def t_apply_refuses_over_open_transaction() -> None:
    global ran
    ran += 1
    sb = Sandbox()
    try:
        (sb.sysd / "crash_restart").write_text("turnstone-node@4")
        sb.run("--apply")
        tx = sb.txn_dir()
        must(tx is not None, "open-txn: no transaction recorded")
        sb.clear_calls()
        r = sb.run("--apply")
        must(r.returncode != 0, "open-txn: a second apply ran over an open transaction")
        must("unfinished transaction" in r.stderr, f"open-txn: wrong refusal\n{r.stderr}")
        must(sb.restarts() == [], f"open-txn: it restarted something {sb.restarts()}")
        must(sb.txn_dir() == tx, "open-txn: it replaced the recorded transaction")
    finally:
        sb.cleanup()


# --------------------------------------------------------------------------
def mutants() -> int:
    """Re-introduce each defect into the fixed script; the suite must catch it."""
    global SCRIPT
    src = SCRIPT.read_text()
    cases = [
        (
            # The defect as it actually was: --rollback derived the directory from
            # the clock instead of reading the pointer --apply recorded.
            "D1 clock-derived rollback state",
            '  dir=$(head -1 "$POINTER")',
            '  dir=$RB1_STATE_ROOT/rb1-$(date -u +%Y%m%dT%H%M%SZ)',
            t_apply_then_standalone_rollback,
        ),
        (
            "D2 unchecked failures bypass rollback",
            '  if [ "$TXN_ARMED" = 1 ] && [ "$RB1_IN_ROLLBACK" != 1 ]; then',
            '  if false; then',
            t_restart_failure_rolls_back,
        ),
        (
            "D2 die without rollback",
            '  if [ "$RB1_IN_ROLLBACK" = 1 ] || [ "$TXN_ARMED" != 1 ] || [ -z "$TXN_DIR" ]; then',
            '  if true; then',
            t_die_path_rolls_back,
        ),
        (
            "D3 parallel restart",
            '"$RB1_SYSTEMCTL" restart "$unit"',
            '"$RB1_SYSTEMCTL" restart turnstone-server turnstone-node@2 turnstone-node@4 turnstone-node@3 turnstone-node@5',
            t_apply_then_standalone_rollback,
        ),
    ]
    bad = 0
    for name, old, new, test in cases:
        if old not in src:
            print(f"MUTANT {name}: anchor not found -- harness defect", file=sys.stderr)
            bad += 1
            continue
        mutated = src.replace(old, new, 1)
        path = Path(tempfile.mkdtemp(prefix="rb1-mut-")); s = path / "rb1-runtime.sh"
        s.write_text(mutated); s.chmod(0o755)
        before = len(failures)
        keep = SCRIPT
        SCRIPT = s
        try:
            test()
        finally:
            SCRIPT = keep
            shutil.rmtree(path, ignore_errors=True)
        caught = len(failures) > before
        # Roll the mutant's failure records back out of the running tally: a killed
        # mutant is not a failure of the suite, and a survivor is.
        del failures[before:]
        print(f"  mutant {name}: {'KILLED' if caught else 'SURVIVED'}")
        if not caught:
            failures.append(f"mutant survived: {name}")
            bad += 1
    return bad


def main() -> int:
    if not STAGE.is_dir():
        print(f"stage not found: {STAGE}", file=sys.stderr)
        return 2
    tests = [
        t_check_is_inert,
        t_apply_then_standalone_rollback,
        t_restart_failure_rolls_back,
        t_die_path_rolls_back,
        t_health_failure_rolls_back,
        t_refuses_installed_setting,
        t_pacing_gate_fails_closed,
        t_rollback_without_transaction_refuses,
        t_crash_mid_apply_then_rollback,
        t_double_rollback_is_idempotent,
        t_explicit_state_argument,
        t_apply_refuses_over_open_transaction,
    ]
    for t in tests:
        before = len(failures)
        try:
            t()
        except Exception as exc:  # a crashed test is a failed test, never a skip
            failures.append(f"{t.__name__}: raised {type(exc).__name__}: {exc}")
        status = "PASS" if len(failures) == before else "FAIL"
        print(f"{status} {t.__name__}")

    print("mutants:")
    bad = mutants()
    print(f"\n{ran} tests, {len(failures)} problem(s), {bad} surviving mutant(s)")
    for f in failures:
        print(f"  - {f}", file=sys.stderr)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
