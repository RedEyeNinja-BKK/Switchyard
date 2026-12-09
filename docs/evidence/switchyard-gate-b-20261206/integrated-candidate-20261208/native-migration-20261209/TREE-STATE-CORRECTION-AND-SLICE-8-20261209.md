# Tree state correction, and slice 8

Appended 2026-12-09. Does not rewrite the slice-7 record.

## Correction: two trees, one of them not the slice tree

While resuming I found `/var/tmp/s7final` and `/var/tmp/s6verify` on disk and briefly
concluded the slice-7 record's `/var/tmp/s6work` reference was wrong. **That was my
error, and I checked before acting on it.**

- `/var/tmp/s6work` **is** the slice working tree. It carries the slice-7 module files
  (`capability_admission.rs`, `capability_google_embed.rs`), the findings 1+2 fix shape in
  `capability.rs` (`daily` / `windows` / `budgets` maps, `DailyLedgerEntry`), and both
  named cross-feature regression tests.
- `/var/tmp/s6verify` is an **agent-stack docs clone** at the published branch tip. It has
  no `crates/` directory at all — `git ls-files crates` returns 0. It is where the
  evidence lane lives, not where the source lives.
- `/var/tmp/s7final` shares `s6work`'s git dir and carries the same working tree.

The distinction that matters operationally: **the Rust source is a separate repository
whose origin is upstream, and the agent-stack repo carries only patches and evidence.**
So a `crates/` path does not exist in any agent-stack worktree, and looking for one there
proves nothing about the slice tree.

## Verified state of the tree

Base `656eb54` (upstream). Slices 2–7 are present as uncommitted working-tree changes plus
published patches; they were never committed in this working tree.

Parse-checked again this session, all OK:
`capability.rs`, `capability_admission.rs`, `capability_google_embed.rs`,
`capability_surfaces.rs`, `switchyard-server/src/lib.rs`, `switchyard-runner/src/lib.rs`,
`runner.rs`, `config.rs`.

Helper de-duplication (slice-7 item 1) confirmed done by the chosen option (b):
`capability_google_embed.rs` imports `verified_headers` from `capability_surfaces` and
defines only `check_declared_normalization` and `checked_values` itself. No duplicate
definition of any shared helper exists across the three modules.

Slice-7 items 1–6 are therefore **complete**:
1. duplicated helpers resolved (option b);
2. `mod capability_google_embed;` declared;
3. parse checks pass;
4. forward-path admission present, with release on transport error only;
5. skip-before-spend present — all rerank validation precedes `forward()`;
6. server tests exist and assert **refusal reasons**, not just status:
   `daily_allowance_exhausted` named, `retry-after` present and ≥ 1, daily refusal returns
   the minute ticket it took, all-or-error on partial fan-out failure.

Item 6 initially looked thin because a grep for `minute_allowance_throttled` in
`tests/` returned 0. That grep was wrong: the throttle test asserts the status and the
`retry-after` header, not the type string. Counting type-string occurrences is not a
coverage measure.

## Slice 8 — speech surface, delivered

`POST /v1/audio/speech`, ported from the fork onto this tree's admission API.

- New: `crates/switchyard-server/src/capability_speech.rs`.
- `lib.rs`: `mod capability_speech;` and one route. The slice-8 contribution to that file
  is exactly two lines; the rest is earlier slices already in the working tree.
- Eight refusals all precede the reservation. One reservation per request (speech has no
  fan-out). Release only on transport error.
- Upstream envelope verified structurally: JSON, audio part present, base64 decodes,
  non-empty, whole 16-bit samples, MIME-declared rate matches the declared rate.
- Success carries `x-switchyard-audio-format` / `-rate` / `-voice` so the caller can tell
  what the defaults chose.

Guard is a contract audit, not a build (`check_speech_contract.py`, 40 assertions) plus
5 applied mutants (`mutate_speech_contract.py`, 5/5 killed). **Two checks in the audit
were strengthened because mutants survived them** — offsets were being measured against
import statements, and a release inserted above the success arm still sorted before it.
Both are recorded in the slice README because the first version was green on a real
defect.

## Still open

Remaining serving surfaces: transcription, Live/Music WebSocket, robotics spatial POST,
typed Decisions. Transcription is the natural next pair with speech — same credential and
envelope handling.

**Nothing has been compiled or executed.** No local compiler, 28 GiB free, and operator
direction is that #69 owns builds with no local bypass. Every slice-8 claim is a source
claim plus a parse check plus an API-surface audit. Live activation remains held.

---

## Slice 9 — transcription, and the audio contract made production-real

**Commit `1c9eac74`** on `gate-c-integrated-candidate-20261208`, lane
`slice9-transcription/` (12 files: 11 in `SHA256SUMS`, one of which is the manifest
itself). Still source only. Unbuilt, untested against a compiler, activation held.

### What it adds

`POST /v1/audio/transcriptions` — a new `capability_transcribe.rs` — plus the
corrections to the shared audio contract that only became visible once a caller
existed. Speech and transcription are the same credential and envelope family, so
this is the natural pair to slice 8.

### The defect this slice found

`audio/L16` is **big-endian**: RFC 2586 defines L16 as "16-bit signed representation
in twos-complement notation and network byte order", and RFC 3551 keeps network byte
order for RTP audio. RIFF/WAVE PCM is **little-endian**. The previous
`wav_from_pcm` copied L16 bytes into the data chunk unchanged, so every WAV it
produced was byte-swapped noise.

The reason this survived until a second caller existed is worth recording: **a byte
swap is length-preserving.** The verification used at the time,
`(188730 - 44) / 2 / 24000 = 3.9309 s`, still reported the correct duration because it
counted bytes. No length-derived check can ever prove sample byte order. The contract
now carries `SampleOrder`, `CONTAINER` is `LittleEndian`, and
`into_container_order()` reverses **per sample** — reversing the whole buffer would
also reverse the sample sequence and destroy the time axis.

Also corrected: `audio/L16`'s `channels` parameter is optional and defaults to 1
(RFC 4856); the raw speech path now labels little-endian output
`audio/pcm;codec=pcm_s16le` instead of claiming L16; and `capability_google_embed.rs`
imported `release_physical_call` without calling it while calling two functions it
never imported — a `-D warnings` failure at `ci.yml:127`.

### Verification

Text-level only: no local compiler on this host, and the build-admission gate that
refuses rustc output onto the production root was **not** bypassed.

- 47 assertions, 0 failures, exit 0 (`check_transcription_contract.py`)
- 3/3 negative controls detected (`negative_controls.py`)
- 22 Rust files parse under `rustfmt --edition 2024 --config skip_children=true --emit stdout`

### Two defects in the verification itself, both caught

1. **The control tested the message, not the guard.** The extensible-subformat
   control survived its first run: the audit asserted the refusal *string*, which
   remains in place when the `if guid != KSDATAFORMAT_SUBTYPE_PCM` branch is deleted.
   It now asserts the guard condition and that the refusal appears within 400
   characters of it, in comment-stripped text. This is the second occurrence of a
   trap already written down once — message-level assertions are now treated as a
   defect in new audit code.

2. **The controls only ran on the machine that wrote them.** `negative_controls.py`
   resolved both the lane and the source root from hardcoded `/var/tmp/s6work`
   paths, so it would have reported 3/3 on any other checkout while reading someone
   else's bytes — or, on a checkout where that path was absent, skipped. Both paths
   now resolve from `__file__` and refuse closed (exit 3) when there is no workspace
   root. Proven as a pair: breaking the rig's `audio_contract.rs` makes the baseline
   FAIL in the rig while the same script on `s6work` still PASSES, which is only
   possible if each run reads its own tree.

Neither defect was visible from a green result. Both were found by deliberately
breaking something and checking which claim actually moved.

### Standing limitation

A text audit cannot see a type error. Injecting a deliberate syntax-valid type
mismatch (`mime_type.len() == 99999 && mime_type`) left the audit green, because the
audit models contract properties, not the type checker. That is precisely the gap
#69's build closes, and it is why no slice claims compilation.

### Next

Live/Music WebSocket, robotics spatial POST, typed Decisions, canonical reranker
migration, then the integrated manifest. The Google embedding callsite change is
recorded in slice 7; making it visible in the integrated artifact is still open.

---

# Slice 10: the three remaining serving paths, and the speech seam

Appended 2026-12-09. Does not rewrite the slice-8 or slice-9 records.

Review comment 7546936766 accepted the audio correction as source progress only and
directed that the speech seam be fixed inline with the remaining serving work rather
than in a further standalone audio handback. This slice does that: the seam is fixed
and the three missing serving paths are added, in one commit (`c79fd51`).

## The speech seam

The `speech` match covered `(container, raw)` in four arms and only two of them parsed
anything. `(true, true)` passed WAV bytes through **unparsed**, and `(false, true)`
warned on a sample-rate mismatch while the headers went out at the **outer declared**
rate. So two of four output formats could be served with the payload never inspected.

Fixed by giving the module a single verified exit, `verified_audio_output` in
`audio_contract.rs`, which every output format must pass through:

```rust
pub(crate) fn verified_audio_output(
    samples: &[u8],
    parsed: ParsedPcm,
    want_container: bool,
    declared_rate: Option<u32>,
) -> Result<(Vec<u8>, PcmContract, &'static str), String>
```

- The container is **always** parsed, including when a container is requested, so
  requesting a format is no longer a way to skip validation.
- The declared rate is used only as a fallback for a container that carries no rate.
  Returned headers are built from the rate actually observed in the payload.
- Malformed, empty and mismatched payloads are refused before any bytes are returned.
- The raw PCM consumer contract and the provider-specific output order are unchanged.

`capability_speech.rs` now has no four-arm match and no warn-and-continue path; the
`grep` for the old warn text returns 0.

## The three serving paths

| Path | Module | Note |
|---|---|---|
| `GET /v1/live/{capability}` | `capability_live.rs` (new, 402 lines) | `BidiGenerateContent` WebSocket relay |
| `POST /v1/spatial` | `capability_spatial.rs` (new) | robotics ER, image bounded by `max_image_bytes`, prose refused |
| `POST /v1/decisions/{name}` | `named_decision.rs` (new) | typed request/response, named lanes |

`grep -ci 'spatial\|websocket\|music\|lyria\|robotics'` over server `src/` returned 0
across every file before this slice, which is the evidence that both serving paths were
genuinely absent rather than merely unwired.

Two perimeter choices worth recording:

- **`LiveQuery` has no `model` field.** The path carries the capability id, so there is
  no second place a model could be named and no way for a query string to open a
  session against a model the path did not select.
- **Named decision lanes are a runner-level addition.** `ResolvedDecisionTarget` is
  private and route-scoped, so the lanes live on `Runner` (`decision_lanes`,
  `with_decision_lanes`, `decision_lane`, `decision_lane_names`) and `config.rs` builds
  them from `decision_targets` + `decision_clients`.

`unanswered(asked, answered)` in `named_decision.rs` replaced a stub that always
returned empty — a stub that would have made every response look complete. It is
covered by `an_answer_nobody_asked_for_is_not_a_completion`.

## Dependency change

`axum/ws` is enabled to reach the WebSocket; dependencies resolved offline from cache.

Package-level lockfile truth, computed by parsing both lockfiles rather than by counting
diff lines: **350 packages before, 359 after, 0 removed, 9 added** — `tokio-tungstenite
0.29.0`, `tungstenite 0.29.0`, `sha1 0.10.7`, `digest 0.10.7`, `crypto-common 0.1.7`,
`block-buffer 0.10.4`, `generic-array 0.14.7`, `cpufeatures 0.2.17`, `typenum 1.20.1`.

One `-` line appears in the lockfile diff and misleads if you count lines: `"cpufeatures"`
became `"cpufeatures 0.3.0"` because a second cpufeatures now exists. No dependency was
dropped. (This note exists because the first draft of the commit message said "nothing
removed" while the line count showed one removal; the package-level check is the correct
one and it is what is claimed.)

## Verification, and what it is not

`rustfmt --edition 2024 --config skip_children=true --emit stdout`: server `src`
25 ok / 0 failed, runner `src` 10 ok / 0 failed. `cargo metadata --offline` exit 0,
which resolves the dependency additions.

**No compiler ran.** `cargo check` is refused by the build admission gate with exit 64,
because `/var/tmp` resolves onto the production root filesystem which reached 100% on
2026-12-08. The three facts of that blocker are recorded separately as a project memory.
The sanctioned controller `direct_build_controller.py` is absent from this host and the
build SSD is physically removed, so the build cannot be moved rather than bypassed here.
This commit is source progress and makes no compilation claim.

## Next

Canonical rerank pair (two deployed aliases wired through the implemented rerank), the
integrated deployment manifest authored from the approved topology with positive and
negative route assertions, then service/consumer/telemetry integration. Dashboards are
designer-owned. The build handoff remains the gate on any claim stronger than source.
