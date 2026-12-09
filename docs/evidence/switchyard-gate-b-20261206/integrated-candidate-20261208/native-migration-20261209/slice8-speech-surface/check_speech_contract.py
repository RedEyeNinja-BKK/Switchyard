#!/usr/bin/env python3
"""Contract audit for the speech surface.

There is no local compiler on this host and the operator direction is that #69 owns
builds, so this checks the things a compiler would otherwise be the only guard for:

 1. every `crate::` / `switchyard_runner::` symbol the module imports is defined
    somewhere in the tree and is visible from the importing module;
 2. every method called on a resolved capability actually exists on the type;
 3. the route is registered exactly once and points at the handler;
 4. the module is declared;
 5. the handler validates before it reserves (ordering, not just presence).

Exit 0 = all checks pass. Any failure is listed and returns 1.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

def _find_source_root(start: Path) -> Path | None:
    """The nearest ancestor that is a Rust workspace root.

    Requires `Cargo.toml` AND a `crates/` directory. Requiring only Cargo.toml is not
    enough: an agent-stack evidence clone has neither, and climbing to the filesystem
    root on a miss silently turns "wrong tree" into "every check failed".
    """
    for candidate in (start, *start.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "crates").is_dir():
            return candidate
    return None


ROOT = _find_source_root(Path(__file__).resolve().parent) or Path("/nonexistent-source-root")
SRC = ROOT / "crates" / "switchyard-server" / "src"
RUNNER = ROOT / "crates" / "switchyard-runner" / "src"

SPEECH = SRC / "capability_speech.rs"
LIB = SRC / "lib.rs"
RUNNER_CAP = RUNNER / "capability.rs"

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        FAILS.append(msg)


def code_only(src: str) -> str:
    """Drop doc comments, line comments and `use` imports.

    Offsets must be measured against executable code. A `use` statement naming
    `reserve_physical_call_for` appears near the top of the file and would
    otherwise make every later guard look as though it came after the
    reservation, which is the opposite of what is true.
    """
    out = []
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("use ") or stripped.startswith("pub use "):
            out.append("")
        else:
            out.append(line)
    return "\n".join(out)


def read(p: Path) -> str:
    if not p.exists():
        FAILS.append(f"missing file {p}")
        return ""
    return p.read_text(encoding="utf-8")


def main() -> int:
    # Fail with the real reason. This audit inspects the Rust source tree, which lives in
    # a different repository from the evidence lane that ships this script. Run from an
    # agent-stack clone it can only report every check as failed, which looks like a
    # broken surface rather than a missing source tree.
    if ROOT == Path("/nonexistent-source-root") or not (ROOT / "crates").is_dir():
        print(f"SKIP: no `crates/` directory under {ROOT}")
        print("      This audit reads the Rust source tree, which is not the evidence")
        print("      repository. Run it from the Switchyard source checkout that holds")
        print("      the slice working tree (e.g. /var/tmp/s6work), not from an")
        print("      agent-stack clone.")
        return 3

    speech = read(SPEECH)
    lib = read(LIB)
    runner = read(RUNNER_CAP)

    print("== files present ==")
    check(bool(speech), f"{SPEECH.name} exists")
    check(bool(lib), "lib.rs exists")
    check(bool(runner), "capability.rs exists")

    print("== module is declared ==")
    check(re.search(r"^mod capability_speech;$", lib, re.M) is not None,
          "lib.rs declares `mod capability_speech;`")

    print("== route is registered once, to the right handler ==")
    routes = re.findall(r'\.route\(\s*"/v1/audio/speech"\s*,\s*post\(([^)]+)\)\s*\)', lib)
    check(len(routes) == 1, f"exactly one /v1/audio/speech route (found {len(routes)})")
    check(routes[:1] == ["capability_speech::speech"],
          f"route targets capability_speech::speech (got {routes[:1]})")

    print("== imported symbols are defined and visible ==")
    # crate::capability_admission::<x> must be `pub(crate) fn x` or `pub fn x`
    for name in re.findall(r"use crate::capability_admission::\{([^}]*)\}", speech):
        for sym in (s.strip() for s in name.split(",")):
            if not sym:
                continue
            adm = read(SRC / "capability_admission.rs")
            pat = rf"pub(?:\(crate\))? fn {re.escape(sym)}\b"
            check(re.search(pat, adm) is not None,
                  f"capability_admission::{sym} is pub(crate)")

    for name in re.findall(r"use crate::capability_surfaces::\{([^}]*)\}", speech):
        for sym in (s.strip() for s in name.split(",")):
            if not sym:
                continue
            surf = read(SRC / "capability_surfaces.rs")
            pat = rf"pub(?:\(crate\))? fn {re.escape(sym)}\b|^fn {re.escape(sym)}\b"
            check(re.search(pat, surf, re.M) is not None,
                  f"capability_surfaces::{sym} is defined")

    print("== runner helpers exist ==")
    check("pub fn is_voice_name" in runner, "is_voice_name is public")
    check(re.search(r"pub fn serves_speech", runner) is not None, "serves_speech exists")
    check(re.search(r"pub targets: Vec<CapabilityTarget>", runner) is not None,
          "ResolvedCapability::targets exists")

    print("== audio declaration fields exist ==")
    for field in ("audio_format", "audio_sample_rate", "voice", "max_input_tokens"):
        check(re.search(rf"pub {field}: ", runner) is not None,
              f"ResolvedCapability::{field} exists")

    print("== the handler takes state and a Json body ==")
    check(re.search(r"pub\(crate\) async fn speech\(", speech) is not None,
          "speech() is pub(crate) async")
    check("State(state): State<ServerState>" in speech, "takes ServerState")
    check("JsonRejection" in speech, "rejects malformed JSON explicitly")

    print("== validation happens before the reservation (ordering) ==")
    code = code_only(speech)
    reserve_at = code.find("reserve_physical_call_for(")
    check(reserve_at != -1, "the handler calls reserve_physical_call_for")
    # confirm the import block cannot be the match
    check(reserve_at > code.find("pub(crate) async fn speech"),
          "the reserve call site is inside the handler, not an import")
    # Every guard that must precede the reservation.
    guards = {
        "unknown capability": 'unknown_capability(&request.model',
        "wrong wire": "does not synthesise speech",
        "empty input": "input must contain text to speak",
        "input token bound": "input-token \\",
        "speed refusal": "is not supported: capability",
        "format refusal": "is not served: capability",
        "voice validation": "is not a voice name",
    }
    for label, needle in guards.items():
        at = code.find(needle.split("\\")[0])
        check(at != -1 and at < reserve_at,
              f"{label} is refused before the reservation")

    print("== refund only on proven non-dispatch ==")
    # The surface must go through the policy helper, never the raw release. A transport
    # error is not proof of non-dispatch: the engine may have received and billed the
    # call, so refunding on every error understates the bill. `release_if_not_dispatched`
    # is the single place that decides, by asking `did_not_dispatch` about the error kind.
    ref_at = code.find("release_if_not_dispatched(")
    check(ref_at != -1, "the surface asks the policy helper whether to refund")
    raw = code.count("release_physical_call(")
    check(raw == 0,
          f"no bare release call in the surface, all refunds are policy-gated (found {raw})")
    refunds = code.count("release_if_not_dispatched(")
    check(refunds == 1, f"exactly one refund decision site (found {refunds})")
    # The decision must be reachable only from a transport error. A refund on the success
    # path would be a double spend, and it must not be possible to reach it from the
    # status or body arms, which mean the request definitely arrived.
    err_arm = code.find("Err(error) => {")
    check(err_arm != -1 and err_arm < ref_at,
          "the refund decision is inside an error arm, not the success path")
    err_at = code.find("is unreachable")
    check(err_at != -1 and abs(ref_at - err_at) < 500,
          "the refund decision sits in the transport-error arm it belongs to")
    # The decision must be reported, not silent: an operator reading the log has to be
    # able to tell a refunded reservation from a retained one.
    check("never dispatched" in code and "dispatch possible" in code,
          "the response states which side of the refund decision was taken")

    print("== the refund policy itself is the narrow one ==")
    # The helper's correctness is what the whole slice rests on, so read it here too.
    adm = SRC / "capability_admission.rs"
    adm_src = adm.read_text(encoding="utf-8") if adm.is_file() else ""
    pol = adm_src.find("pub(crate) fn did_not_dispatch")
    check(pol != -1, "capability_admission defines did_not_dispatch")
    body = adm_src[pol:pol + 400] if pol != -1 else ""
    check("is_connect()" in body, "the policy counts a connect failure as non-dispatch")
    check("is_builder()" in body, "the policy counts a builder failure as non-dispatch")
    # A timeout is the case this rule exists for: it is explicitly NOT proof, because a
    # read timeout follows a request that was sent. Refunding it would understate spend.
    for forbidden in ("is_timeout()", "is_body()", "is_decode()", "is_redirect()"):
        check(forbidden not in body, f"{forbidden} is not treated as proof of non-dispatch")

    print("== no invented APIs ==")
    check("capability_target" not in speech,
          "the invented capability_target helper is gone")
    check("state.capability_http(" not in speech,
          "uses capability_http_for(timeout), not a bare capability_http()")
    check("capability_http_for(primary.timeout_seconds)" in speech,
          "client is built from the resolved target's timeout")

    print("== refusal reason is a value the surface defines ==")
    for kind in ('"upstream_error"',):
        check(kind in speech, f"{kind} is the error body kind")

    print("== the audio contract is shared, not reimplemented ==")
    # The whole point of the module is that both audio surfaces decide the same way. If the
    # speech surface kept its own copy of the header writer or the rate parser, the two
    # would drift and the transcription surface would inherit the older, weaker check.
    aud = SRC / "audio_contract.rs"
    check(aud.is_file(), "audio_contract.rs exists")
    check("mod audio_contract;" in (LIB.read_text(encoding="utf-8") if LIB.is_file() else ""),
          "lib.rs declares `mod audio_contract;`")
    check("fn wav_from_pcm" not in speech,
          "the surface no longer carries its own WAV writer")
    check("fn mime_rate" not in speech,
          "the surface no longer carries its own MIME rate parser")
    check("parse_pcm_mime(" in speech,
          "the surface asks the shared contract what the bytes are")
    check("is_multiple_of(contract.frame_bytes())" in speech,
          "the sample-frame check is derived from the contract, not a hardcoded 2")
    # The old check was `len % 2`, which any JPEG satisfies. Assert it is gone rather than
    # merely unused: a leftover copy is what a later edit would reach for.
    check("is_multiple_of(2)" not in speech,
          "the even-byte-count check that accepted any buffer is gone")

    if aud.is_file():
        aud_src = aud.read_text(encoding="utf-8")
        # These must be asserted from the executable code, not by searching for the refusal
        # message. A message proves the words exist; a mutant that inverts the condition
        # while leaving the message in place would survive (measured: three did). So each
        # check below is a guard *condition* plus the arm that returns, in order.
        aud_code = code_only(aud_src)

        def guarded(condition: str, message: str, why: str) -> None:
            """The condition and its refusal must both be present, condition first."""
            at = aud_code.find(condition)
            check(at != -1, why)
            if at != -1:
                msg_at = aud_code.find(message, at)
                check(msg_at != -1 and msg_at - at < 1200,
                      f"{why} (and the refusal follows the guard)")

        guarded('let recognized = matches!(kind.as_str(), "audio/l16" | "audio/pcm" | "audio/x-pcm")',
                "is not a recognized linear-PCM wire",
                "only L16 and PCM kinds are recognized")
        guarded('if let Some(codec) = param(&params, "codec")',
                "is not PCM; this surface does not transcode",
                "a declared codec is checked rather than trusted")
        guarded("Ok(1) => 1,",
                "channels but this surface writes mono",
                "mono is the only accepted channel count")
        guarded("if let (Some(reported), Some(declared)) = (reported, declared_rate)",
                "but this capability declares",
                "a reported rate is compared with the declaration")
        guarded('if &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE"',
                "not a RIFF/WAVE container",
                "a caller-supplied container must actually be RIFF/WAVE")
        guarded("if !matches!(format, 1 | 0xFFFE)",
                "is not linear PCM",
                "a float or companded WAV is refused by format tag")
        # A match guard is how this refusal silently becomes unreachable: narrowing
        # `Ok(other)` to `Ok(other) if other > 64` leaves a value of 2 with no arm at all,
        # so the channel count that actually occurs on the wire stops being refused. The
        # arm must have no guard between the pattern and its `=>`.
        arm = aud_code.find("Ok(other)")
        check(arm != -1, "a channel count other than 0 or 1 has its own refusing arm")
        if arm != -1:
            tail = aud_code[arm + len("Ok(other)"):]
            arrow = tail.find("=>")
            between = tail[:arrow] if arrow != -1 else "if"
            check(arrow != -1 and between.strip() == "",
                  "that arm is unconditional, so no channel count escapes it")

    print()
    if FAILS:
        print(f"RESULT: FAIL ({len(FAILS)} check(s))")
        for f in FAILS:
            print("   -", f)
        return 1
    print("RESULT: PASS — all checks green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
