#!/usr/bin/env python3
"""Negative control for the parse gate.

Appends a deliberately un-parseable mutant to a COPY of the harness and confirms the run
reports it INVALID and exits non-zero. Without this, "13/13 killed" could be a run where a
syntax error was silently counted as a kill.

ASCII-only: the harness file contains an em dash and heredocs mangle those.
"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

LANE = Path(
    "/var/tmp/s6work/docs/evidence/switchyard-gate-b-20261206/"
    "integrated-candidate-20261208/native-migration-20261209/slice8-speech-surface"
)
HARNESS = LANE / "mutate_speech_contract.py"

work = Path(tempfile.mkdtemp(prefix="parsegate-", dir="/var/tmp"))
try:
    broken = work / HARNESS.name
    shutil.copy2(HARNESS, broken)
    src = broken.read_text(encoding="utf-8")

    # Inject one extra mutant whose replacement is not valid Rust, right before the
    # closing bracket of the table.
    anchor = "\n]\n\n\ndef main()"
    if anchor not in src:
        sys.exit("anchor for the table close was not found")
    mutant = (
        '\n    (\n'
        '        "NEGATIVE CONTROL - unparseable replacement",\n'
        '        SPEECH,\n'
        '        "fn decode_base64(encoded: &str)",\n'
        '        "fn decode_base64(encoded: &str) { let x = ; }\\nfn decode_base64(encoded: &str)",\n'
        '        "no bare release call in the surface",\n'
        '    ),'
    )
    src = src.replace(anchor, mutant + anchor, 1)
    # HERE must point back at the real lane so the checker and sources are found.
    src = src.replace("HERE = Path(__file__).resolve().parent",
                      f"HERE = Path({str(LANE)!r})", 1)
    broken.write_text(src, encoding="utf-8")

    proc = subprocess.run([sys.executable, str(broken)],
                          capture_output=True, text=True, cwd="/var/tmp/s6work")
    out = proc.stdout
    print(out[-1200:])
    ok = "INVALID" in out and "NEGATIVE CONTROL" in out and proc.returncode != 0
    print()
    print("parse gate", "BITES (reports INVALID, exits non-zero)" if ok else "IS DEAD")
    sys.exit(0 if ok else 1)
finally:
    shutil.rmtree(work, ignore_errors=True)
