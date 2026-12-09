#!/usr/bin/env python3
"""Mutation harness for check_speech_contract.py.

Each mutant is a real defect the surface must refuse. A mutant that does not change
the file is a harness failure, not a pass: it is reported as NOT APPLIED and the run
fails, because an anchor that matches nothing silently grades nothing.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_source_root(start: Path) -> Path | None:
    """The nearest ancestor that is a Rust workspace root.

    Same rule as the audit, and for the same reason. Climbing to `/` on a miss made an
    evidence clone produce a FileNotFoundError traceback instead of a refusal: this
    harness edits the Rust sources, which live in a different repository from the one
    the evidence lane is committed to.
    """
    for candidate in (start, *start.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "crates").is_dir():
            return candidate
    return None


ROOT = _find_source_root(HERE) or Path("")
if not ROOT.name:
    print("SKIP: no `crates/` directory above this script")
    print("      This harness edits the Rust source tree, which is not the evidence")
    print("      repository. Run it from the Switchyard source checkout that holds the")
    print("      slice working tree (e.g. /var/tmp/s6work), not from an agent-stack clone.")
    sys.exit(3)

SPEECH = ROOT / "crates/switchyard-server/src/capability_speech.rs"
AUDIO = ROOT / "crates/switchyard-server/src/audio_contract.rs"
ADMISSION = ROOT / "crates/switchyard-server/src/capability_admission.rs"
LIB = ROOT / "crates/switchyard-server/src/lib.rs"
CHECK = HERE / "check_speech_contract.py"

# A mutant that fails to *parse* would also make the checker exit non-zero, so a kill
# alone does not prove the audit saw the defect. Every mutant is parse-checked with
# rustfmt and must still be a well-formed module: only a mutant that parses and is still
# caught is a real kill. This is the difference between grading a defect and grading a
# syntax error.
#
# `skip_children` is required, and its absence was a measured false negative. rustfmt
# follows `mod` declarations, so on a lib.rs whose sibling modules are not all present it
# fails with "failed to resolve mod ..." - a module-resolution error, not a syntax error.
# Three mutants were wrongly reported INVALID for that reason. skip_children keeps the
# syntax check and drops the resolution walk. Verified both ways: with it a syntax error
# is still rejected, and without it a partial tree fails for the wrong reason.
RUSTFMT = shutil.which("rustfmt")


def parses(path: Path) -> tuple[bool, str]:
    if RUSTFMT is None:
        return (False, "rustfmt not on PATH, cannot prove the mutant parses")
    proc = subprocess.run(
        [
            RUSTFMT, "--edition", "2024",
            "--config", "skip_children=true",
            "--emit", "stdout", str(path),
        ],
        capture_output=True, text=True,
    )
    first = proc.stderr.strip().splitlines()
    return (proc.returncode == 0, first[0] if first else "")


# (name, file, anchor, replacement, what the checker must say)
MUTANTS = [
    (
        "reserve before validating",
        SPEECH,
        "    if request.input.trim().is_empty() {",
        "    let _early = reserve_physical_call_for(&capability, primary, 0, 1);\n"
        "    if request.input.trim().is_empty() {",
        "empty input is refused before the reservation",
    ),
    (
        "release on the success path",
        SPEECH,
        "    (StatusCode::OK, headers, bytes).into_response()",
        "    release_physical_call(&capability, &ticket);\n"
        "    (StatusCode::OK, headers, bytes).into_response()",
        "no bare release call in the surface",
    ),
    # The defect this slice was corrected for: refunding a reservation on any transport
    # error, including a read timeout that follows a request the provider received and
    # billed. The ledger would then understate spend on every slow call.
    (
        "refund on every transport error, not just proven non-dispatch",
        SPEECH,
        "            let refunded = release_if_not_dispatched(primary, &ticket, &error);",
        "            release_physical_call(primary, &ticket);\n"
        "            let refunded = true;",
        "no bare release call in the surface",
    ),
    # The policy itself widening: a timeout means bytes may have moved, so treating it as
    # proof is the exact error the helper exists to prevent.
    (
        "timeout counted as proof of non-dispatch",
        ADMISSION,
        "    error.is_connect() || error.is_builder()",
        "    error.is_connect() || error.is_builder() || error.is_timeout()",
        "is_timeout() is not treated as proof of non-dispatch",
    ),
    (
        "connect failure no longer proof of non-dispatch",
        ADMISSION,
        "    error.is_connect() || error.is_builder()",
        "    error.is_builder()",
        "the policy counts a connect failure as non-dispatch",
    ),
    # The audio contract's reason for existing: an even byte count is satisfied by any
    # buffer, so restoring that check re-opens the wrong-content-as-audio path.
    (
        "even-byte-count check restored in place of the contract",
        SPEECH,
        "    if !pcm.len().is_multiple_of(contract.frame_bytes()) {",
        "    if !pcm.len().is_multiple_of(2) {",
        "the sample-frame check is derived from the contract",
    ),
    (
        "engine-reported rate trusted over the declared one",
        AUDIO,
        "    if let (Some(reported), Some(declared)) = (reported, declared_rate)\n"
        "        && reported != declared\n"
        "    {",
        "    if false\n"
        "        && reported.is_some()\n"
        "    {",
        "a reported rate is compared with the declaration",
    ),
    (
        "multichannel accepted into a mono container",
        AUDIO,
        "            Ok(other) => {",
        "            Ok(other) if other > 64 => {",
        "mono is the only accepted channel count",
    ),
    (
        "non-PCM MIME relabelled as PCM",
        AUDIO,
        '    let recognized = matches!(kind.as_str(), "audio/l16" | "audio/pcm" | "audio/x-pcm");',
        "    let recognized = !kind.is_empty();",
        "only L16 and PCM kinds are recognized",
    ),
    (
        "surface re-grows its own WAV writer",
        SPEECH,
        "fn decode_base64(encoded: &str) -> Result<Vec<u8>, ()> {",
        "fn wav_from_pcm(pcm: &[u8], rate: u32) -> Vec<u8> { let _ = (pcm, rate); Vec::new() }\n\n"
        "fn decode_base64(encoded: &str) -> Result<Vec<u8>, ()> {",
        "the surface no longer carries its own WAV writer",
    ),
    (
        "route removed",
        LIB,
        '        .route("/v1/audio/speech", post(capability_speech::speech))\n',
        "",
        "exactly one /v1/audio/speech route",
    ),
    (
        "module not declared",
        LIB,
        "mod capability_speech;\n",
        "",
        "lib.rs declares `mod capability_speech;`",
    ),
    (
        "wrong handler bound to the route",
        LIB,
        "post(capability_speech::speech)",
        "post(capability_surfaces::rerank)",
        "route targets capability_speech::speech",
    ),
]


def main() -> int:
    results = []
    for name, path, anchor, repl, expect in MUTANTS:
        original = path.read_text(encoding="utf-8")
        if anchor not in original:
            print(f"NOT APPLIED  {name}")
            print(f"             anchor not found in {path.name}")
            results.append((name, "NOT_APPLIED", expect))
            continue
        mutated = original.replace(anchor, repl, 1)
        if mutated == original:
            print(f"NOT APPLIED  {name} (replacement was a no-op)")
            results.append((name, "NOT_APPLIED", expect))
            continue
        path.write_text(mutated, encoding="utf-8")
        try:
            ok, why = parses(path)
            if not ok:
                # Not a kill. The checker would have failed on a syntax error, which
                # proves nothing about the guard the mutant was meant to break.
                results.append((name, "INVALID", expect))
                print(f"INVALID   {name}")
                print(f"               mutant does not parse: {why}")
                continue
            proc = subprocess.run(
                [sys.executable, str(CHECK)],
                capture_output=True, text=True, cwd=str(ROOT),
            )
        finally:
            path.write_text(original, encoding="utf-8")
        # restore verified
        if path.read_text(encoding="utf-8") != original:
            print(f"RESTORE FAILED for {name} — aborting")
            return 2
        killed = proc.returncode != 0 and expect in proc.stdout
        results.append((name, "KILLED" if killed else "SURVIVED", expect))
        print(f"{'KILLED  ' if killed else 'SURVIVED'}  {name}")
        if not killed:
            for line in proc.stdout.splitlines():
                if "FAIL" in line or "RESULT" in line:
                    print("             ", line.strip())

    bad = [r for r in results if r[1] != "KILLED"]
    print()
    print(f"{len(results) - len(bad)}/{len(results)} mutants killed")
    if bad:
        print("FAILURES:")
        for name, state, expect in bad:
            print(f"   {state:12s} {name}  (expected to catch: {expect})")
        return 1
    print("RESULT: PASS — every mutant was applied and killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
