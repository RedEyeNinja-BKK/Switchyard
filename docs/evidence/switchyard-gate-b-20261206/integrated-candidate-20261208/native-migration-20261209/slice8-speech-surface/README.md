# Slice 8 — speech synthesis surface

**Source only. UNBUILT and UNTESTED.** Live activation held; #69 owns builds.

Adds `POST /v1/audio/speech` as a capability surface, ported from the fork's
`capability_surfaces::speech` onto this tree's admission API.

## What this slice adds

| File | Change |
|---|---|
| `crates/switchyard-server/src/capability_speech.rs` | **new** — the handler and its response checks |
| `crates/switchyard-server/src/audio_contract.rs` | **new** — the shared PCM wire contract: MIME parse, frame arithmetic, WAV header, RIFF parser |
| `crates/switchyard-server/src/capability_admission.rs` | the refund policy: `did_not_dispatch` and `release_if_not_dispatched` |
| `crates/switchyard-server/src/lib.rs` | `mod capability_speech;`, `mod audio_contract;` and one route |

Committed alongside them, unchanged by this slice but read by its audit:
`capability_surfaces.rs.source` (the symbol source) and `capability_http.rs.source`
(the client pool the handler uses).

Nothing else changes. The two prior slices' module declarations and routes are
already in the working tree and appear in the same `lib.rs` patch; see
*Patch scope* below.

## What the surface refuses, and in what order

Every rejection happens **before** the reservation, so a malformed or
unsupported request is never charged against a daily allowance or a minute
window:

1. malformed JSON → 400
2. unknown capability → 400 naming what does exist
3. capability that does not synthesise speech → 400
4. empty input → 400
5. input over the declared input-token bound → 400
6. `speed` anything but 1.0 → 400 (this surface does not resample, so honouring
   it would mean returning a rate the caller did not ask for)
7. `response_format` outside `wav`/`pcm` → 400 (any other container needs an
   encoder this surface does not ship)
8. voice name that is not letters/digits/hyphen/underscore → 400

Then it reserves one physical call — speech has no fan-out — and releases only
when the failure **positively establishes that the request never left**:
`reqwest::Error::is_connect()` or `is_builder()`. Every other transport error,
timeouts included, retains the reservation, because the engine may have received
and billed the call.

This was corrected. The first version released on *any* transport error and the
prose called that "the request never reached the engine". That is false for the
common case: a read timeout happens after the request was sent. Refunding it
would have understated spend on exactly the slow calls most likely to be billed.
The tree already had the right reasoning — `crates/libsy-llm-client/src/client.rs`
checks connect before timeout for the same reason — and this slice now follows it.

## Response handling

The engine answers with base64 PCM inside a JSON envelope. The surface checks,
in order: the body is JSON, an audio part exists, it decodes as base64, it is
non-empty, the MIME type describes linear PCM this surface can actually emit,
and the payload is a whole number of frames under *that* contract.

The MIME check is the substance of this correction. The first version accepted
any buffer whose decoded length was even and wrapped a WAV header around it. An
even byte count is satisfied by a JPEG, by a stereo stream, and by a 48 kHz
stream declared at 24 kHz — each would have been labelled and returned as audio,
playing as noise or at the wrong speed. `audio_contract.rs` now establishes the
layout before a header is written:

| Refused | Why |
|---|---|
| a MIME type that is not `audio/L16`, `audio/pcm`, `audio/x-pcm` | an unrecognised encoding would be relabelled PCM |
| `codec=` that is not PCM | the bytes cannot satisfy both claims |
| `channels=` anything but 1 | the header writer is mono; multichannel would play at the wrong rate for half its length |
| `rate=` disagreeing with the declared rate | the duration, and therefore the charge, is wrong |
| `rate=0`, `channels=0`, or a non-numeric value | the layout is unknown |

`audio_contract.rs` also carries a strict RIFF/WAVE reader (`pcm_from_wav`),
which is the inverse for the transcription surface that lands next: same
contract, opposite direction. It refuses a float or companded WAV, a non-16-bit
sample width, a non-mono stream, a truncated chunk and a partial sample frame.
It is `#[cfg(test)]` today because transcription is its only production caller
and shipping it live before then would be dead code, which this workspace
rejects. Both audio surfaces must decide through this one module: a second copy
is how the two drift.

Success returns the audio with three headers stating what was actually produced:
`x-switchyard-audio-format`, `x-switchyard-audio-rate` and
`x-switchyard-audio-voice`. Without them the caller cannot tell which voice or
rate the defaults chose.

A body that fails mid-read is a 502, not a 200 with no audio.

## Verification performed here

There is no local compiler on this host, and operator direction is that #69 owns
builds with no local bypass. So the guard is a contract audit rather than a
build:

```sh
python3 check_speech_contract.py     # 70 assertions, exit 0 = green, 3 = skip
python3 mutate_speech_contract.py    # 13 applied mutants, must all be killed
```

`check_speech_contract.py` verifies:

- the module is declared and the route is registered exactly once, to the right
  handler;
- every `crate::` symbol imported is defined and visible at the visibility the
  import requires;
- every runner helper and every declaration field the handler reads exists on
  the real type;
- all eight refusals precede the reservation **in executable code** — offsets
  are measured after stripping comments and `use` statements, because an import
  naming `reserve_physical_call_for` sits near the top of the file and would
  otherwise invert the ordering result;
- the surface asks the refund policy and never releases directly, and the
  response states which side of the decision was taken;
- `did_not_dispatch` counts `is_connect()` and `is_builder()` and **not**
  `is_timeout()`, `is_body()`, `is_decode()` or `is_redirect()`;
- the audio contract is shared, not reimplemented: the surface has no WAV writer
  and no MIME parser of its own, and the even-byte-count check is gone;
- each audio refusal is asserted as a **guard condition plus its returning arm**,
  not as a message string;
- no invented API is called.

**Three rounds of checks were strengthened because a mutant survived, and each
one is recorded because the earlier version was green on a real defect.**

1. *Ordering.* The first version compared offsets, which let an inserted release
   immediately above the success arm pass. It now counts release sites.
2. *Message vs condition.* The audio refusals were first asserted by searching
   for their message text. Three mutants that inverted a condition while leaving
   the message in place **survived** — a message proves the words exist, not that
   anything guards them. Each is now asserted as a guard condition plus the arm
   that returns, in order, measured against comment-stripped code.
3. *Vacuous kill.* A mutant that merely fails to parse also makes the audit exit
   non-zero, so a kill alone did not prove the audit saw the defect. Every mutant
   is now parse-checked with `rustfmt` and must still be a well-formed module;
   an unparseable mutant reports `INVALID` and fails the run. That gate has its
   own negative control (`verify_parse_gate.py`), which injects an unparseable
   mutant and confirms the run reports `INVALID` and exits non-zero.

Run from an agent-stack evidence clone the audit **skips with exit 3 and says why**,
rather than reporting every check as failed: it inspects the Rust source tree, which is a
different repository. Requiring `Cargo.toml` alone was not enough to detect that - a clone
has neither, so the old resolver climbed to `/` and turned "wrong tree" into a wall of
failures that reads like a broken surface.

`mutate_speech_contract.py` kills 13/13: reserve-before-validate; release on the
success path; refund on every transport error rather than proven non-dispatch;
timeout counted as proof of non-dispatch; connect failure no longer proof of
non-dispatch; even-byte-count check restored in place of the contract; the
engine's reported rate trusted over the declaration; a multichannel payload
accepted into a mono container; a non-PCM MIME relabelled as PCM; the surface
re-growing its own WAV writer; route removed; module not declared; wrong handler
bound to the route.

A mutant whose anchor does not match is reported `NOT APPLIED` and fails the run:
an anchor that matches nothing silently grades nothing.

## Status and what is not proven

- **Never compiled.** Parse-checked only (`rustfmt --emit stdout` on every file
  this slice touches, all OK). A parse check proves syntax, not type
  correctness; the contract audit covers the specific API surface this handler
  uses, but it is not a substitute for `cargo check`.
- **Never run.** The unit tests in both modules have not executed. That is now
  the largest gap: the contract's refusals are proven only by a text audit, and
  text cannot show that a rate comparison actually fires on a 48 kHz payload.
  Compiling is blocked: a host-level admission gate refuses to write rustc output
  onto the production root filesystem, which reached 100% on 2026-12-08 and broke
  PostgreSQL writes. The gate's recommended controller path requires a full CI job
  dispatch, so the first real execution of these tests is #69's build.
- **No live call.** No request has been made to a real speech engine; the
  upstream envelope shape is the fork's, not one observed on this deployment.
- The fork's handler was adapted, not copied: this tree's admission API takes a
  resolved target and an explicit token estimate, so the reservation call and
  the client construction differ from the donor.

## Patch scope

`0008-lib-rs-wiring.diff` is the `lib.rs` change **against upstream base
`656eb54`**, so it necessarily contains the module declarations and routes
belonging to earlier slices. The slice-8 contribution is exactly two lines:
`mod capability_speech;` and the `/v1/audio/speech` route. The rest of the file
was already in the working tree.

Every module the lane's audit reads is committed here as a `.source` byte copy:
`audio_contract`, `capability_admission`, `capability_http`, `capability_speech` and
`capability_surfaces`, plus the `lib.rs` diff. That list is not arbitrary: the audit
resolves imported symbols through these files, so a snapshot set that omitted
`capability_surfaces.rs` made the audit fail on a tree reconstructed only from this
lane. It was measured, not assumed - the first version of this set was incomplete and
the check against a reconstructed tree caught it.

Self-contained here means the audit can run and the claims can be re-derived without
the working tree. It does **not** mean the directory is buildable: `lib.rs` also
declares `mod capabilities`, `mod config`, `mod metrics` and others belonging to the
upstream crate, which are not copied.

## Next

Remaining serving surfaces, in the order the state document sets: transcription,
then Live/Music WebSocket, robotics spatial POST, typed Decisions. Transcription
is the natural pair with this one and shares the credential and envelope
handling.
