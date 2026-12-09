#!/usr/bin/env python3
"""Negative controls for check_transcription_contract.py (one pass, not a campaign).

Each control breaks one thing the audit claims to guard, in a COPY of the tree, and
confirms the audit notices. Three controls is enough to show the audit reads the code
rather than a shape: one ordering, one fixture, one contract property.

Both the lane and the source root are resolved from this file's own location, the
same way the audit does it, so the lane runs from any checkout instead of only the
machine that produced it. Run it from a Switchyard source tree that holds this lane.
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

LANE = Path(__file__).resolve().parent
CHECK = LANE / "check_transcription_contract.py"
RIG = Path("docs/evidence/slice9-transcription")


def _find_source_root(start: Path) -> Path | None:
    """The nearest ancestor that is a Rust workspace root.

    Same rule as the audit: `Cargo.toml` AND a `crates/` directory. Climbing to the
    filesystem root on a miss would copy garbage and report a charged finding.
    """
    for candidate in (start, *start.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "crates").is_dir():
            return candidate
    return None


ROOT = _find_source_root(LANE)
if ROOT is None:
    sys.exit(
        "SKIP: no `crates/` workspace root above this script\n"
        "      Run this from the Switchyard source checkout that holds the slice\n"
        "      working tree; an evidence clone has no Rust workspace and cannot\n"
        "      host these controls."
    )

SRC = ROOT / "crates/switchyard-server/src"

CONTROLS = [
    ("reserve before validating", "capability_transcribe.rs",
     '    if request.audio.mime_type != "audio/wav" {',
     "    let _e = reserve_physical_call_for(capability, primary, 0, 1);\n"
     '    if request.audio.mime_type != "audio/wav" {',
     "wrong MIME type is refused before the reservation"),
    ("extensible accepted without reading its subformat", "audio_contract.rs",
     "            if guid != KSDATAFORMAT_SUBTYPE_PCM {",
     "            if false {",
     "the subformat GUID is compared against PCM"),
    ("even-length fixture restored", "audio_contract.rs",
     "        let wav = wav_with_declared_data(481, &[0u8; 481]);",
     "        let wav = wav_with_declared_data(484, &[0u8; 481]);",
     "it declares an ODD in-bounds length"),

    # Controls for the 2026-12-09 endianness correction. These are the regressions that
    # matter: the previous audit was green while the code byte-swapped correct audio, so a
    # control suite that cannot re-break the order arm is not guarding it.
    ("L16 default reverted to big-endian", "audio_contract.rs",
     '        (None, "audio/l16") => SampleOrder::LittleEndian,',
     '        (None, "audio/l16") => SampleOrder::BigEndian,',
     "unqualified audio/l16 resolves to LittleEndian"),
    ("unorderable PCM guesses instead of refusing", "audio_contract.rs",
     "        (None, _) => {\n            return Err(",
     "        (None, _) => {\n            return Ok(ParsedPcm { contract: PcmContract { sample_rate: 24_000, channels: 1, order: SampleOrder::LittleEndian }, is_container: false });\n            #[allow(unreachable_code)]\n            return Err(",
     "some arm of the order match refuses"),
    ("stated codec order ignored", "audio_contract.rs",
     "        (Some(order), _) => order,",
     "        (Some(_order), _) => SampleOrder::LittleEndian,",
     "a stated codec order still outranks the default"),
    ("caller's buffer forwarded unmodified", "capability_transcribe.rs",
     '        "inlineData": {"mimeType": "audio/wav", "data": dispatched_data}',
     '        "inlineData": {"mimeType": "audio/wav", "data": request.audio.data}',
     "inlineData.data is the rebuilt buffer"),
    ("text part dropped from the reservation", "capability_transcribe.rs",
     "    let estimated_tokens = audio_tokens.saturating_add(text_tokens);",
     "    let estimated_tokens = audio_tokens;",
     "the reserved total is the saturating sum"),
    ("frame-size multiply left unchecked", "audio_contract.rs",
     "        .checked_mul(u32::from(bits))",
     "        .wrapping_mul(u32::from(bits))",
     "header-derived products use checked multiplication"),
    ("reported usage never reconciled", "capability_transcribe.rs",
     "        reconcile_physical_call(primary, &ticket, reported);",
     "        let _ = reported;",
     "the provider's reported usage is reconciled"),
]


def _scratch_root() -> str:
    """Prefer a disk-backed temp dir; /tmp is a small tmpfs on the build host."""
    for candidate in (os.environ.get("TMPDIR"), "/var/tmp"):
        if candidate and os.path.isdir(candidate) and os.access(candidate, os.W_OK):
            return candidate
    return tempfile.gettempdir()


def build_tree(root: Path) -> Path:
    (root / "crates/switchyard-server/src").mkdir(parents=True)
    (root / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    for f in SRC.glob("*.rs"):
        shutil.copy2(f, root / "crates/switchyard-server/src" / f.name)
    rig = root / RIG
    rig.mkdir(parents=True)
    shutil.copy2(CHECK, rig / CHECK.name)
    return rig / CHECK.name


def run_audit(tree: Path) -> subprocess.CompletedProcess:
    audit = tree / RIG / CHECK.name
    return subprocess.run([sys.executable, str(audit)],
                          capture_output=True, text=True, cwd=str(tree))


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="negctl-", dir=_scratch_root()))
    results = []
    try:
        # control 0: the unmodified tree must PASS, or every later verdict is meaningless
        base = work / "baseline"
        build_tree(base)
        proc = run_audit(base)
        clean = proc.returncode == 0
        print(f"{'BASELINE PASSES' if clean else 'BASELINE FAILS'}  (unmodified tree)")
        if not clean:
            print(proc.stdout[-2000:])
            return 1

        for i, (name, filename, anchor, repl, expect) in enumerate(CONTROLS, 1):
            tree = work / f"c{i}"
            build_tree(tree)
            target = tree / "crates/switchyard-server/src" / filename
            original = target.read_text(encoding="utf-8")
            if anchor not in original:
                print(f"NOT APPLIED  {name}  (anchor missing - control is vacuous)")
                results.append(False)
                continue
            target.write_text(original.replace(anchor, repl, 1), encoding="utf-8")
            proc = run_audit(tree)
            out = proc.stdout + proc.stderr
            detected = proc.returncode != 0 and expect in out
            print(f"{'DETECTED' if detected else 'MISSED  '}  {name}")
            if not detected:
                print(f"    expected the audit to say: {expect}")
                print(f"    rc={proc.returncode}")
                for line in out.splitlines():
                    if "FAIL" in line or "RESULT" in line:
                        print("      ", line.strip())
            results.append(detected)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    ok = sum(results)
    print()
    print(f"{ok}/{len(results)} controls detected")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
