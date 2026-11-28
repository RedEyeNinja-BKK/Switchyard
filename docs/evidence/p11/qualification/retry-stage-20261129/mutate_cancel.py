#!/usr/bin/python3
"""Prove the Stop-during-wait test bites: a Stop-blind sleep must fail it."""
import pathlib, subprocess, sys

SRC = pathlib.Path("/var/tmp/audit-v194/privdev/workspace/turnstone/turnstone/core/session.py")
ORIG = """        if self._cancel_event.wait(delay):
            raise GenerationCancelled() from None
        self._check_cancelled(my_generation)"""
MUT = """        import time as _time
        _time.sleep(delay)
        self._check_cancelled(my_generation)"""

PY = "/var/tmp/audit-v194/testenv-v194/bin/python"
CWD = "/var/tmp/audit-v194/privdev/workspace/turnstone"
TEST = "tests/test_retry_after_cancellation.py::test_stop_during_the_advertised_wait_spends_no_retry"

env = {"TMPDIR": "/var/tmp", "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/var/lib/turnstone"}

source = SRC.read_text()
assert ORIG in source, "anchor not found"
SRC.write_text(source.replace(ORIG, MUT, 1))
try:
    proc = subprocess.run([PY, "-m", "pytest", TEST, "-q", "--no-header"],
                          cwd=CWD, env=env, capture_output=True, text=True)
    print("mutant rc=%d" % proc.returncode)
    print((proc.stdout or "").strip().splitlines()[-1] if proc.stdout else "")
    killed = proc.returncode != 0
finally:
    SRC.write_text(source)
proc = subprocess.run([PY, "-m", "pytest", TEST, "-q", "--no-header"], cwd=CWD, env=env,
                      capture_output=True, text=True)
print("restored rc=%d" % proc.returncode)
print("VERDICT:", "KILLED" if killed and proc.returncode == 0 else "NOT PROVEN")
sys.exit(0 if killed and proc.returncode == 0 else 1)
