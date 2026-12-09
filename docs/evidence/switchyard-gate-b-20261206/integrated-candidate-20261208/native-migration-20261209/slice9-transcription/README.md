# Slice 9 — transcription, and the audio contract made production-real

**Source only. UNBUILT and UNTESTED.** Live activation held; #69 owns builds.

Adds `POST /v1/audio/transcriptions`, the first production consumer of the shared audio
contract, and corrects three defects in that contract that only became visible once a
caller existed.

## What this slice adds

| File | Change |
|---|---|
| `crates/switchyard-server/src/capability_transcribe.rs` | **new** — the handler |
| `crates/switchyard-server/src/audio_contract.rs` | sample order modelled; extensible validated; fixtures corrected |
| `crates/switchyard-server/src/capability_speech.rs` | raw output no longer relabelled; stale doc corrected; converts into container order |
| `crates/switchyard-server/src/capability_google_embed.rs` | import corrected (see *Compile-blocking defect*) |
| `crates/switchyard-server/src/lib.rs` | `mod capability_transcribe;` and one route |

## Compile-blocking defect found by reading, not by the compiler

`capability_google_embed.rs` imported `release_physical_call` but never called it, and
called `release_if_not_dispatched` **without importing it**. Under this workspace's
`-D warnings` CI that is a failure, and in a plain build it is an unresolved name. The
slice-8 lane could not have caught it: its snapshots did not include that module. It is
included here, and the audit resolves imports across the whole `src/` directory rather
than only the files a slice happens to mention.

This is also why the reviewer's point about the Google embed call sites matters: claiming
"four call sites" from a snapshot set that omitted the fourth module was a claim the
evidence could not support.

## The three audio corrections

### 1. `WAVE_FORMAT_EXTENSIBLE` was accepted on its tag alone

The parser mapped tag `0xFFFE` to PCM and read no further. A `0xFFFE` tag exists precisely
because the tag alone is uninformative — the real format is the subformat GUID at byte 24
of the `fmt ` chunk. So the old code accepted *any* codec wrapping itself in an extensible
header, then labelled the bytes PCM.

Now: the extension length must be at least 22 bytes, the valid-bit count must be non-zero
and no greater than the sample width, and the subformat GUID must equal
`KSDATAFORMAT_SUBTYPE_PCM`. A float or companded subformat is refused by name.

### 2. Sample byte order was not modelled at all — and the first fix had it backwards

This is the defect that mattered most, and it was invisible to every check that existed.

Byte order cannot be read off the MIME type name. That is the whole finding, and the first
attempt at this fix got it wrong in exactly that way, so both the mistake and its correction
are recorded here rather than only the final state.

`wav_from_pcm` originally copied the payload through unchanged, so a WAV file built from
this deployment's L16 output was **byte-swapped audio**: it plays as loud noise, at exactly
the right duration. Duration is byte-order independent. The live qualification measured
`(188730-44)/2/24000 = 3.9309 s` and that number is correct for byte-swapped audio too, so
a length check cannot see a byte-order defect. The tests now assert sample bytes rather
than only durations.

The first correction then introduced a second defect. It read RFC 2586 — *"16-bit signed
representation in twos-complement notation and network byte order"* — and concluded that
`audio/L16` must be **big endian**, so it byte-swapped these lanes' audio on the way into
the container. That is wrong for these endpoints. RFC 2586 describes an RTP-era transport
encoding; Google documents the `audio/l16` its speech lanes return as *"headerless raw
16-bit signed **little-endian** PCM (audio/l16) at 24 kHz, mono"*, and returns `audio/wav`
with a RIFF header for unary calls. **Byte order is a property of the endpoint contract,
never of the type name.** The second fix applies the provider's documented order.

`ParsedPcm` now carries the [`PcmContract`] *and* an `is_container` flag, because the caller
must not re-derive container-ness from the MIME string:

```rust
pub(crate) struct ParsedPcm { pub contract: PcmContract, pub is_container: bool }
```

The order is resolved by one exhaustive match, and the unqualified default is the provider's:

| Declared | Resolves to | Why |
|---|---|---|
| `codec=pcm_s16le` / `pcm_s16be` | as stated | a stated order says something the name cannot |
| `audio/l16` with no codec | **little endian** | the documented order of these lanes; copied through unswapped |
| `audio/pcm`, `audio/x-pcm` with no codec | **refused** | unregistered, no documented order; guessing is relabelling |

`wav_from_pcm` still converts into container order by reversing **each 2-byte sample** (not
the buffer, which would reorder the samples). That code remains correct and remains
exercised — it is what a genuinely big-endian `codec=pcm_s16be` source needs. What changed
is which order an unqualified L16 payload is taken to be in.

The dispatched payload is **rebuilt from the parsed samples**, never forwarded. Measuring
duration from one parse while forwarding the caller's original container is how a request
gets charged for one duration and served at another, so `wav_from_pcm` output is bound once
as `dispatched_data` and that binding is what the request body carries.

A repeated MIME parameter is refused rather than first-value-wins: taking the first value
makes the reading depend on parameter order, and the two readings describe different audio.

**Not proven:** which byte order Google's live wire actually uses. The container it emits
parses cleanly and its duration matches, but no captured payload has been inspected
sample-by-sample. The code now states the order it assumes and the order it emits, so a
wrong assumption is visible in one header instead of silent in the samples. That is the
honest state: the contract is explicit, not verified against a live capture.

### 3. The partial-frame fixture was testing the wrong refusal

It declared `484` bytes with `481` present. `484` is even, so the "partial frame" claim was
never exercised — the parser refused it as a **truncated chunk**, which is a different
check, and the test would have passed even if frame alignment were broken entirely.

Now the fixture declares `481` bytes with `481` present plus the RIFF pad byte: an odd,
fully in-bounds data chunk whose only defect is not ending on a sample boundary. The
truncation test is kept, separately, so both refusals are independently pinned. Structural
padding is also enforced now — an odd chunk whose pad byte is missing is refused, because
otherwise the reader starts the next chunk one byte early.

## The transcription surface

Same admission mechanisms as speech, deliberately: one reservation per request, charged
from measured duration, refunded only through `release_if_not_dispatched`.

Refusals, all before the reservation:

1. malformed JSON → 400
2. unknown capability → 400
3. capability that does not transcribe → 400
4. `mime_type` other than `audio/wav` → 400 (duration is measured from the container, and
   a container this surface cannot measure would be forwarded unbounded)
5. invalid base64 → 400, empty payload → 400
6. over `max_audio_bytes` → 400
7. container the shared parser refuses → 400
8. zero or unmeasurable duration → 400
9. over `max_audio_seconds` → 400
10. empty `prompt` when present → 400
11. capability with no `task_prefix` → 502 (configuration refuses this too; the runtime
    check exists so a missing instruction is a refusal, never a silent default)

The reservation is `ceil(seconds × 32)` tokens for the audio, floored at 1, **plus**
`estimate_input_tokens(&payload)` for the text that rides in the same call: the prompt and
the `task_prefix` are billed input too, and a reservation that counted only audio would
under-reserve every request. The two are combined with `saturating_add` so no arithmetic
path can wrap a large estimate into a small one. `AUDIO_TOKENS_PER_SECOND = 32` is the
provider's documented conversion, used only to size the reservation; `max_audio_seconds` is
the enforced bound. A zero reservation would be a free call on a metered lane.

After the response, `reported_input_tokens(&value)` feeds `reconcile_physical_call` against
the same ticket, so the provider's own count settles the reservation rather than our
estimate being treated as final. This is the pattern already used by
`capability_google_embed.rs`.

`read_fmt` reads `channels`, `bits` and `rate` out of a caller-supplied header and
multiplies them. Those products now use `checked_mul` and refuse on overflow: plain
multiplication panics in debug and **wraps in release**, and a wrapped byte rate is an
oversized declaration that looks legitimate to every later check.

`pcm_from_wav` and `PcmContract::seconds` lost their `#[cfg(test)]` gates in this slice:
transcription is now their production caller, which is what made them non-dead code.

`pcm_from_wav` and `PcmContract::seconds` lost their `#[cfg(test)]` gates in this slice:
transcription is now their production caller, which is what made them non-dead code.

## Verification performed here

One focused audit, not a campaign — the operator direction after slice 8 is that
compilation and behavioural execution are worth more than further static proof.

```sh
python3 check_transcription_contract.py   # 76 assertions, exit 0 = green, 3 = skip
python3 negative_controls.py              # 10 controls, baseline must pass, all must detect
```

The negative controls exist because an audit that has never rejected anything is unproven.
The subformat control **initially survived**: the audit was asserting the refusal *message*,
so deleting the guard left the message in place. It now asserts the
`if guid != KSDATAFORMAT_SUBTYPE_PCM` condition and that the refusal sits in its arm.

The endianness correction produced a worse case of the same lesson, and it is worth stating
plainly. The audit was **green while the code was wrong**, because section 6 asserted
`"RFC 2586" in audio` — it required the very justification that caused the byte swap. A
check can enshrine a defect, not merely miss one. That assertion is gone; the replacement
asserts the arm (`(None, "audio/l16") => LittleEndian`), the refusing wildcard, the
`is_container` flag on both paths, the rebuilt `dispatched_data`, both `checked_mul` calls,
and the text-token add.

Two of those checks were themselves wrong on their first run and are worth recording:

- the reconciliation-ordering check used `str.find` on raw source, so the `use` line made
  the call site look as though it preceded its own argument — fixed by measuring in
  import-stripped code;
- the wildcard-arm check was a `"return Err" in body` substring test, which a mutant that
  prepended an `Ok(...)` return **survived** (`9/10 controls detected`), because the
  refusal text was still there and unreachable. It now splits the arms and forbids any
  `Ok(` in the wildcard arm. A green audit is not evidence; only breaking it is.

## Status and what is not proven

- **Never compiled.** Rust sources are parse-checked only (`rustfmt --emit stdout` on all
  22 files in `src/`, all OK). A parse check proves syntax, not types.
- **Never executed.** No unit test in this slice has run. A host admission gate refuses to
  write rustc output onto the production root filesystem, which reached 100% on 2026-12-08;
  the sanctioned controller path needs a full CI dispatch (#69).
- **Byte order is taken from the provider's documentation, not from a fresh capture.**
  Google's TTS overview and speech-generation docs both state little-endian 24 kHz mono for
  the streaming `audio/l16` these lanes use, and a RIFF header for unary `audio/wav`. That
  is documentation, not a measurement taken here, and it is the second attempt at this
  answer — the first, from RFC 2586, was wrong. A live capture compared against a known
  utterance is still the only thing that would settle it empirically.
- **No live transcription call.** The upstream envelope shape is the donor's plus the
  live qualification of 2026-11-22, not a new measurement.

## Next

Live audio WebSocket, robotics spatial POST, named typed Decisions, then canonical reranker
migration, full manifest integration, and the service/consumer/telemetry continuity work —
toward one authoritative integrated source bundle for #69.
