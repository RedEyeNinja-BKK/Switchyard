#!/usr/bin/env python3
"""Mutation controls for probe_pacing.py.

A probe that passes on an intact slot proves nothing about whether it would notice
a slot that had lost the machinery. Each mutant below removes or corrupts exactly
one property the probe claims to check; the probe must fail on every one.

The mutant is applied to a throwaway copy of the slot, never to the staged
artifact, and every __pycache__ is removed first: a same-size edit inside the same
second would otherwise keep a valid (mtime,size) cache key and run the old bytes.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent / "probe_pacing.py"
PYTHON = "/opt/turnstone-venv-v194/bin/python"
SLOTS = [
    Path("/var/tmp/p4-20261129/rb1/out/turnstone-v1.9.4-rb1-5776e0453a8cab67"),
    Path("/var/tmp/p4-20261129/rb1/out/turnstone-v1.9.4-rb1-bd249efb662dca89"),
]

# (name, relative file, old text, new text)
MUTANTS = [
    (
        "M1 retry-after ceiling drifted",
        "turnstone/core/completion_recovery.py",
        "RETRY_AFTER_MAX_SECONDS = 60.0",
        "RETRY_AFTER_MAX_SECONDS = 900.0",
    ),
    (
        "M2 ceiling compared with >=",
        "turnstone/core/session.py",
        "if advertised is not None and advertised > RETRY_AFTER_MAX_SECONDS:",
        "if advertised is not None and advertised >= RETRY_AFTER_MAX_SECONDS:",
    ),
    (
        "M3 advertised interval ignored",
        "turnstone/core/session.py",
        """                delay = (
                    advertised
                    if advertised is not None
                    else self._RETRY_BASE_DELAY * (2**attempt)
                )""",
        """                delay = self._RETRY_BASE_DELAY * (2**attempt)""",
    ),
    (
        "M4 retry notice may publish onto a cancelled generation",
        "turnstone/core/session.py",
        "                    allow_cancelled=False,",
        "                    allow_cancelled=True,",
    ),
    (
        "M5 backoff is a Stop-blind sleep",
        "turnstone/core/session.py",
        """        if self._cancel_event.wait(delay):
            raise GenerationCancelled() from None
        self._check_cancelled(my_generation)""",
        """        import time as _t
        _t.sleep(delay)""",
    ),
    (
        "M6 interval shortened at the read",
        "turnstone/core/completion_recovery.py",
        """        value = _retry_after_header(current)
        if value is not None:
            return value""",
        """        value = _retry_after_header(current)
        if value is not None:
            return min(value, 60.0)""",
    ),
    (
        "M7 non-finite interval admitted",
        "turnstone/core/completion_recovery.py",
        """    if seconds != seconds or seconds in (float("inf"), float("-inf")):
        return None""",
        """    pass""",
    ),
    (
        "M8 generation arm of the backoff removed",
        "turnstone/core/session.py",
        """        if self._cancel_event.wait(delay):
            raise GenerationCancelled() from None
        self._check_cancelled(my_generation)""",
        """        if self._cancel_event.wait(delay):
            raise GenerationCancelled() from None""",
    ),
]


def purge_pycache(root: Path) -> None:
    for d in root.rglob("__pycache__"):
        shutil.rmtree(d, ignore_errors=True)


def run_probe(slot: Path) -> tuple[int, str]:
    r = subprocess.run(
        [PYTHON, str(PROBE), str(slot)],
        env={"PYTHONPATH": str(slot), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    return r.returncode, (r.stdout + r.stderr).strip()


def main() -> int:
    bad = 0
    for slot in SLOTS:
        rc, out = run_probe(slot)
        if rc != 0:
            print(f"BASELINE-FAIL {slot.name}: {out}", file=sys.stderr)
            return 2
        print(f"baseline green: {slot.name}")

    for name, rel, old, new in MUTANTS:
        slot = SLOTS[0]
        tmp = Path(tempfile.mkdtemp(prefix="rb1-pm-"))
        try:
            dst = tmp / slot.name
            shutil.copytree(slot, dst, symlinks=True)
            purge_pycache(dst)
            target = dst / rel
            src = target.read_text()
            if old not in src:
                print(f"  {name}: ANCHOR NOT FOUND ({rel}) -- harness defect", file=sys.stderr)
                bad += 1
                continue
            target.write_text(src.replace(old, new, 1))
            purge_pycache(dst)
            rc, out = run_probe(dst)
            killed = rc != 0
            print(f"  {name}: {'KILLED' if killed else 'SURVIVED'}")
            if not killed:
                print(f"    probe still passed: {out[:300]}", file=sys.stderr)
                bad += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{len(MUTANTS)} mutants, {bad} survivor(s)/defect(s)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
