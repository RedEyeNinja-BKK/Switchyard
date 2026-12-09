#!/usr/bin/env python3
"""Contract audit for the transcription surface and the shared audio contract.

There is no local compiler on this host and #69 owns builds, so this checks the things a
compiler would otherwise be the only guard for. It is deliberately one pass, not a mutation
campaign: the operator direction after slice 8 is that actual compilation and focused
behavioural execution are worth more than more static proof.

What it checks:

 1. the module is declared and the route is registered exactly once, to the right handler;
 2. every symbol imported from the crate is defined and visible;
 3. the surface validates before it reserves, in executable code order;
 4. duration is measured by the shared parser, not by a second reader written here;
 5. the refund goes through the policy helper and never through a bare release;
 6. the audio contract carries sample order and refuses the contradictions it must;
 7. the three fixtures the reviewer identified are actually correct, not merely present.

Exit 0 = all checks pass, 1 = failures listed, 3 = not a source tree.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

def _find_source_root(start: Path) -> Path | None:
    """The nearest ancestor that is a Rust workspace root.

    Requires `Cargo.toml` AND a `crates/` directory: an evidence clone has neither, and
    climbing to the filesystem root on a miss turns "wrong tree" into a wall of failures.
    """
    for candidate in (start, *start.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "crates").is_dir():
            return candidate
    return None


ROOT = _find_source_root(Path(__file__).resolve().parent)
if ROOT is None:
    print("SKIP: no `crates/` directory above this script")
    print("      This audit reads the Rust source tree, which is not the evidence")
    print("      repository. Run it from the Switchyard source checkout that holds")
    print("      the slice working tree.")
    raise SystemExit(3)

SRC = ROOT / "crates" / "switchyard-server" / "src"
TRANSCRIBE = SRC / "capability_transcribe.rs"
AUDIO = SRC / "audio_contract.rs"
SPEECH = SRC / "capability_speech.rs"
ADMISSION = SRC / "capability_admission.rs"
LIB = SRC / "lib.rs"

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILS.append(msg)


def code_only(src: str) -> str:
    """Drop comments and `use` lines so offsets measure executable code.

    An import naming `reserve_physical_call_for` sits near the top of the file and would
    otherwise make every later guard look as though it came after the reservation.
    """
    out = []
    for line in src.splitlines():
        s = line.strip()
        out.append("" if (s.startswith("//") or s.startswith("use ") or s.startswith("pub use ")) else line)
    return "\n".join(out)


def main() -> int:
    for p in (TRANSCRIBE, AUDIO, SPEECH, ADMISSION, LIB):
        if not p.is_file():
            print(f"FAIL  missing file {p}")
            return 1

    transcribe = TRANSCRIBE.read_text(encoding="utf-8")
    audio = AUDIO.read_text(encoding="utf-8")
    lib = LIB.read_text(encoding="utf-8")
    code = code_only(transcribe)

    print("== module and route ==")
    check("mod capability_transcribe;" in lib, "lib.rs declares `mod capability_transcribe;`")
    routes = re.findall(r'\.route\(\s*"(/v1/audio/transcriptions)"\s*,\s*post\(([^)]+)\)', lib)
    check(len(routes) == 1, f"exactly one transcriptions route (found {len(routes)})")
    if routes:
        check(routes[0][1] == "capability_transcribe::transcriptions",
              f"route targets the handler (got {routes[0][1]!r})")

    print("== imports resolve ==")
    defined = {}
    for f in SRC.glob("*.rs"):
        txt = f.read_text(encoding="utf-8")
        names = set(re.findall(r'^\s*(?:pub(?:\(crate\))?\s+)?(?:async\s+)?fn\s+(\w+)', txt, re.M))
        names |= set(re.findall(r'^\s*pub(?:\(crate\))?\s+(?:const|static)\s+(\w+)', txt, re.M))
        names |= set(re.findall(r'^\s*pub(?:\(crate\))?\s+(?:struct|enum|type|trait)\s+(\w+)', txt, re.M))
        for block in re.findall(r'^\s*pub(?:\(crate\))?\s+use\s+[^;]*?\{([^}]*)\}\s*;', txt, re.M | re.S):
            names |= {n.split(' as ')[-1].strip() for n in block.split(',') if n.strip()}
        for m in re.findall(r'^\s*pub(?:\(crate\))?\s+use\s+[\w:]*?::(\w+)(?:\s+as\s+(\w+))?\s*;', txt, re.M):
            names |= {m[0], m[1]} if m[1] else {m[0]}
        defined[f.stem] = names

    missing = []
    for m in re.finditer(r'use crate::(\w+)::\{([^}]*)\};', transcribe, re.S):
        mod, body = m.group(1), m.group(2)
        for name in [n.strip().split(' as ')[0].strip() for n in body.replace("\n", " ").split(',') if n.strip()]:
            if mod in defined and name not in defined[mod]:
                missing.append(f"{mod}::{name}")
    for m in re.finditer(r'use crate::(\w+)::(\w+);', transcribe):
        mod, name = m.groups()
        if mod in defined and name not in defined[mod]:
            missing.append(f"{mod}::{name}")
    check(not missing, f"every crate:: import in the surface resolves{': ' + ', '.join(missing) if missing else ''}")

    print("== validates before it reserves ==")
    reserve_at = code.find("reserve_physical_call_for(")
    check(reserve_at != -1, "the handler reserves a physical call")
    for label, needle in {
        "unknown capability": "unknown_capability(",
        "wrong surface": "does not transcribe audio",
        "wrong MIME type": "is not accepted: capability",
        "invalid base64": "is not valid base64",
        "empty payload": "audio.data is empty",
        "byte ceiling": "accepts at most {limit}",
        "container parse": "pcm_from_wav(",
        "zero duration": "zero or unmeasurable duration",
        "duration ceiling": "accepts at most {limit}s",
        "empty prompt": "when present, must not be empty",
        "missing instruction": "declares no task_prefix",
        "no engine": "no_dispatchable_engine(",
    }.items():
        at = code.find(needle)
        check(at != -1 and at < reserve_at, f"{label} is refused before the reservation")

    print("== duration comes from the shared parser ==")
    check("pcm_from_wav(&audio)" in transcribe,
          "the surface measures with the shared parser")
    check("fn parse_wav" not in transcribe and "struct WavInfo" not in transcribe,
          "no second WAV reader is defined in this module")
    check("contract.seconds(" in transcribe,
          "duration is derived from the parsed contract")
    check(".max(1)" in transcribe,
          "a reservation is never zero on a metered lane")

    print("== reservation and refund policy ==")
    check("reserve_physical_call_for(" in transcribe,
          "uses the capability reservation entry point")
    check("release_if_not_dispatched(" in transcribe,
          "asks the policy helper whether to refund")
    check(code.count("release_if_not_dispatched(") == 1,
          "exactly one refund decision site")
    check("release_physical_call(" not in code,
          "no bare release call in the surface")
    adm = ADMISSION.read_text(encoding="utf-8")
    pol = adm.find("pub(crate) fn did_not_dispatch")
    body = adm[pol:pol + 400] if pol != -1 else ""
    check("is_connect()" in body and "is_builder()" in body,
          "the policy counts connect and builder failures as non-dispatch")
    check("is_timeout()" not in body,
          "a timeout is not treated as proof of non-dispatch")

    print("== the audio contract carries sample order ==")
    check("enum SampleOrder" in audio, "the contract models sample byte order")
    check("BigEndian" in audio and "LittleEndian" in audio,
          "both orders are represented")
    check("swap(0, 1)" in audio,
          "conversion reverses each sample, not the buffer")
    check("into_container_order" in audio,
          "the writer converts into container order")
    # The reason the conversion exists: a container is little endian, L16 is not.
    check("SampleOrder::CONTAINER" in audio or "Self::CONTAINER" in audio,
          "the container's required order is named once")

    print("== the declared order is the provider's, not the type name's ==")
    # This section exists because the previous revision passed the check above while
    # byte-swapping correct audio: it read RFC 2586's transport order off the name
    # `audio/L16`. These checks assert the arm that decides the order, so removing or
    # inverting it fails here rather than shipping noise that has the right duration.
    parsed = re.search(
        r"fn parse_pcm_mime\((?P<sig>[^)]*)\)\s*->\s*(?P<ret>[^{]+)\{", audio)
    check(parsed is not None, "parse_pcm_mime is defined once and returns a value")
    if parsed:
        check("ParsedPcm" in parsed.group("ret"),
              "parse_pcm_mime reports container-ness alongside the contract, because the "
              "caller must not re-derive it from the MIME string")
        check("ParsedPcm" in parsed.group("sig") or "declared_rate" in parsed.group("sig"),
              "the signature carries the declared rate the mismatch check needs")

    # The arm itself: (None, "audio/l16") => LittleEndian. Anchored on the arm, not a
    # message, so an inverted default fails.
    l16_arm = re.search(
        r'\(None,\s*"audio/l16"\)\s*=>\s*SampleOrder::(\w+)', audio)
    check(l16_arm is not None,
          "the unqualified audio/l16 default is an explicit match arm, not an unwritten "
          "assumption")
    if l16_arm:
        check(l16_arm.group(1) == "LittleEndian",
              f"unqualified audio/l16 resolves to LittleEndian for these lanes "
              f"(got {l16_arm.group(1)})")
    check("(Some(order), _) => order" in audio.replace("// ", ""),
          "a stated codec order still outranks the default, so a genuinely big-endian "
          "source stays describable")

    # An unregistered PCM type with no stated order must refuse rather than guess.
    order_match = re.search(
        r"let order = match \(codec_order, kind\.as_str\(\)\) \{(?P<body>.*?)\n    \};",
        audio, re.S)
    check(order_match is not None, "the order is resolved by one exhaustive match")
    if order_match:
        body = code_only(order_match.group("body"))
        check("return Err" in body,
              "some arm of the order match refuses, so an unorderable payload cannot fall "
              "through to a guess")
        # The wildcard arm must be a refusal and nothing else. A plain substring test passed
        # a mutant that prepended an `Ok(...)` return and left the refusal unreachable: the
        # text was present, the behaviour was gone. Split the arms instead of grepping.
        arms = re.split(r"\n        \((?=[A-Z(])", body)
        wildcard = [a for a in arms if a.lstrip().startswith("None, _)")]
        check(len(wildcard) == 1,
              f"the unorderable case is one arm (found {len(wildcard)})")
        if len(wildcard) == 1:
            w = wildcard[0]
            check("return Ok" not in w and "Ok(" not in w,
                  "the unorderable arm cannot return a value, so a guess cannot be "
                  "reintroduced ahead of the refusal")
            check("return Err" in w,
                  "the unorderable arm refuses, so an unstated byte order is never assumed")
        check(body.rstrip().rstrip(",").rstrip().endswith("}"),
              "the refusing arm is last, so every resolvable order is decided before it")

    check("is_container: true" in audio and "is_container: false" in audio,
          "both outcomes set container-ness explicitly, so the field cannot default")
    check(audio.count("is_container") >= 4,
          "container-ness is carried on the value, not recomputed by each caller")

    print("== the payload is rebuilt, not relabelled ==")
    # The measured duration and the dispatched bytes must come from one parse. Forwarding
    # the caller's container while measuring from our own parse is how a payload gets
    # charged for one duration and served at another.
    check("let normalized = wav_from_pcm(&samples, contract);" in transcribe,
          "the dispatched container is rebuilt from the parsed samples")
    check('encode(&normalized)' in transcribe.replace("&request.audio.data", ""),
          "the encoded body is the normalised buffer, not the caller's original")
    check("dispatched_data" in transcribe,
          "the normalised buffer is bound once and used by the request body")
    forwarded = re.search(
        r'"inlineData"\s*:\s*\{[^}]*"data"\s*:\s*(\w+)', transcribe)
    check(forwarded is not None and forwarded.group(1) == "dispatched_data",
          "inlineData.data is the rebuilt buffer, so measured equals dispatched")

    print("== untrusted header arithmetic cannot overflow ==")
    # read_fmt reads channels, bits and rate out of a caller-supplied header. Plain
    # multiplication on those values panics in debug and wraps in release, and wrapping
    # turns an oversized declaration into a byte-rate that looks legitimate.
    fmt = re.search(r"fn read_fmt\((?P<sig>.*?)\n", audio, re.S)
    check(fmt is not None, "read_fmt is defined")
    if fmt:
        seg = audio[fmt.start():]
        end = seg.find("\nfn ")
        seg = seg[:end] if end > 0 else seg
        check("checked_mul" in seg,
              "header-derived products use checked multiplication")
        check(seg.count("checked_mul") >= 2,
              "both the frame size and the byte rate are checked, since either can be "
              "declared to overflow")
        check("ok_or_else" in seg,
              "a checked failure becomes a refusal rather than an unwrap")

    print("== the reservation covers the text part too ==")
    # Audio is not the whole prompt: the instruction text and the system preamble ride in
    # the same call, and a reservation that counts only audio under-reserves every request.
    check("estimate_input_tokens(&payload)" in transcribe,
          "text tokens are estimated from the dispatched payload")
    check("saturating_add" in transcribe,
          "audio and text are combined without a wrap")
    token_line = re.search(r"let estimated_tokens = ([^;]+);", transcribe)
    check(token_line is not None and "saturating_add" in token_line.group(1),
          "the reserved total is the saturating sum, not audio alone")
    check("reported_input_tokens" in transcribe and "reconcile_physical_call" in transcribe,
          "the provider's reported usage is reconciled against the reservation")
    # Measured in executable code, and on the call form: `code_only` strips `use` lines but
    # not their continuation lines, so the bare name still appears near the top of the file.
    recon = code.find("reconcile_physical_call(primary")
    rep = code.find("reported_input_tokens(&value)")
    check(rep != -1 and recon > rep,
          "reconciliation reads the reported count before reconciling, so it cannot grade "
          "the reservation against itself")

    print("== no retired endianness claim survives ==")
    # The correction has to reach the prose too: a doc comment that still calls L16
    # big-endian is how the next reader re-introduces the byte swap.
    check("network byte order (big endian)" not in audio,
          "the module no longer asserts L16 is big-endian for these lanes")
    check("RFC 2586" not in code_only(audio),
          "the refuted RFC justification is not load-bearing in executable code")
    check("little-endian" in audio.lower(),
          "the provider's documented little-endian order is stated in the module")

    print("== the three fixtures the review identified ==")
    # 1. extensible must be validated, not accepted on its tag
    check("KSDATAFORMAT_SUBTYPE_PCM" in audio,
          "the extensible PCM subformat GUID is present")
    # The guard, not its message. Asserting the refusal text alone let a control that
    # removed the comparison pass, because the message string survived.
    audio_code = code_only(audio)
    guard_at = audio_code.find("if guid != KSDATAFORMAT_SUBTYPE_PCM {")
    check(guard_at != -1,
          "the subformat GUID is compared against PCM")
    if guard_at != -1:
        refuse_at = audio_code.find("subformat is not linear PCM", guard_at)
        check(refuse_at != -1 and refuse_at - guard_at < 400,
              "the refusal sits in that comparison's arm")
    check("cb_size" in audio or "extension size" in audio,
          "the extensible extension length is read before the GUID")
    # 2. byte order must be bound, and raw output must not be relabelled
    check("pcm_s16le" in audio and "pcm_s16be" in audio,
          "an unregistered PCM type must state its byte order")
    check("network byte order" in audio,
          "an L16 declaration contradicting its own order is refused")
    check("audio/pcm;codec=pcm_s16le" in SPEECH.read_text(encoding="utf-8"),
          "the raw response labels little-endian bytes as little-endian, not as L16")
    # 3. the partial-frame fixture must be in-bounds and odd
    m = re.search(r"fn a_partial_sample_frame_is_refused_on_its_own_terms.*?\n    \}", audio, re.S)
    check(m is not None, "the partial-frame test exists under a name that states its terms")
    if m:
        body_txt = m.group(0)
        check("wav_with_declared_data(481" in body_txt,
              "it declares an ODD in-bounds length (481), not an even overrun")
        check("sample frames" in body_txt,
              "it asserts the sample-frame refusal, not a truncation refusal")
        # The old value may legitimately survive in a comment explaining what was wrong;
        # what must not survive is a *call* that declares it.
        code_lines = [ln for ln in body_txt.splitlines()
                      if not ln.strip().startswith("//")]
        offenders = [ln.strip() for ln in code_lines if "484" in ln]
        check(not offenders,
              f"no code line still declares the even-484 fixture{': ' + offenders[0] if offenders else ''}")

    print("== no invented APIs ==")
    check("capability.timeout_seconds" not in transcribe,
          "the client is built from the resolved target's deadline")
    check("capability_http_for(primary.timeout_seconds)" in transcribe,
          "uses capability_http_for with the target's own timeout")
    check("state.capability_http(" not in transcribe,
          "no bare capability_http() call")

    print()
    if FAILS:
        print(f"RESULT: FAIL ({len(FAILS)} check(s))")
        for f in FAILS:
            print("   -", f)
        return 1
    print("RESULT: PASS - all checks green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
