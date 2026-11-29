# A.6 — Behavioural capability tests (2026-11-29)

Scope: exercise the Stephen-keyed Google capability twins that went live in
release `20261128T182648Z-…-02587e3e` through OpenClaw's own plugin code, and
record what worked, what refused, and one contract defect that is outside the
plugin.

Everything here is read-only against Switchyard and OpenClaw. No model routing,
provider, credential, privacy or account boundary was changed. No paid lane was
called.

Hosts
- `openclaw-vm.tailc8ef7b.ts.net` — gateway PID 455293, OpenClaw
  `/home/stephen/.npm-global/lib/node_modules/openclaw/openclaw.mjs`, plugin
  `/home/stephen/.openclaw/plugins/st-google`.
- `switchyard-vm.tailc8ef7b.ts.net` — `switchyard-server 0.3.0`, release
  `20261128T200050Z-0222872abcaecff1-02587e3e`, listener `127.0.0.1:4000`.

## Method, and why not an agent turn

The obvious driver — "ask the agent to use the capability" — is currently
impossible on Stephen's free lanes, and that is itself a measurement:

| Model tried | OpenClaw result |
|---|---|
| `switchyard-vm/direct-google-stephen-gemini-3.5-flash-lite` | `cli_error`: *"this request reserves about 817087 tokens for gemini-3.5-flash-lite at a 34593/1000 admission margin, which is more than its 250000-token per-minute input budget allows … `minute_allowance_input_exceeds_window`"* |
| `switchyard-vm/direct-google-stephen-gemma-4-26b-a4b-it` | `unsupported_capability` |

The 1,048,576-token advertised window makes the router reserve far more than the
250,000-token/minute input budget, so the request is refused locally before any
provider call. Gemma's route does not declare `tool_calling`, so an agent turn
cannot be formed against it either.

Therefore each tool was invoked through **the plugin's own objects** with the
context shape OpenClaw supplies — `tool.execute(input, { workspaceDir })` for
robotics, `provider.generate(request, context)` for music, and the real
`infer audio transcribe` CLI verb for transcription. This runs the production
code path (argument validation, `readAuthorizedImage`, the real HTTP POST, the
response parser) without inventing a driver.

## A.6.1 Transcription — PASS (proved twice)

Round trip built entirely on Stephen's free lanes, zero paid calls.

1. Speech out: `POST /v1/audio/speech`
   `{"model":"stephen-gemini-tts-2.5-flash","input":"The copper kettle sat on the third shelf beside the blue lantern."}`
   → HTTP 200, `audio/wav`, **232,890 bytes**, RIFF PCM 16-bit mono 24,000 Hz
   (≈4.85 s), sha256 `28b87abfdc352a3a371e141cffdab27e15691ef6c0abacce6d7bb733efe193fd`.
2. Speech back to text, router path:
   `POST /v1/audio/transcriptions`
   `{"model":"stephen-gemini-transcribe","audio":{"data":"<base64>","mime_type":"audio/wav"}}`
   → HTTP 200 in **1,522 ms**, text
   `"The copper kettle sat on the third shelf beside the blue lantern."` — identical
   to the input sentence.
3. Same audio, OpenClaw path:
   `openclaw infer audio transcribe --file /tmp/a6-tts.wav --model switchyard-stephen/stephen-gemini-transcribe --json`
   → `"ok": true`, provider `switchyard-stephen`, model
   `stephen-gemini-transcribe`, same text.

Transcription is a typed-JSON surface (`audio.data` + `mime_type`), not
multipart. The lane is bounded at `max_audio_seconds 300` and
`max_audio_bytes 15728640`, with **RPM 3 / RPD 25**, so transcripts should be
batched rather than issued per utterance.

Provider inventory at the time of test: `switchyard-stephen` present and
available, `openai` configured but not selected, everything else unconfigured;
`tools.media` is `{}` — **no** transcription provider is selected by default.
An unselected run would have fallen back to the only configured provider
(`openai`, paid), so the lane was named explicitly. No unselected run was
performed.

## A.6.2 Spatial — `point` and `trajectory` PASS, `boxes` FAILS

Input image `/home/stephen/.openclaw/workspace/media/oc-mug.png` (973,073 bytes).
Lane `stephen-gemini-robotics-er-2-spatial` (RPM 5 / RPD 20, 8 MiB image ceiling).

| Task | Result | Latency | Content |
|---|---|---|---|
| `point` | 200 | 7,251 ms | 3 items — `mug` [589,520], `steam` [162,515], `wooden table` [770,831] |
| `trajectory` | 200 | 14,628 ms | 3 ordered steps — move to / grasp / lift the mug handle |
| `boxes` | **502** | — | see below |

`boxes` is refused by the **router**, not the plugin:

```json
{"type":"spatial_contract_error",
 "message":"capability stephen-gemini-robotics-er-2-spatial answered outside its spatial contract (spatial_unknown_field): item 0 carries field \"box_2d\", which the task does not define"}
```

The ER-2 model returns its native `box_2d` field and the declared contract for
the `boxes` task does not define it. Recorded as a routing-boundary defect to be
fixed there; not patched from this workstream.

## A.6.3 Workspace containment — PASS (three distinct refusals, no network)

All three resolved locally in 0–1 ms with no outbound call:

| Input | Code | Message |
|---|---|---|
| `/etc/hostname` | `outside-workspace` | resolves to `/etc/hostname`, which is outside every permitted root (`/home/stephen/.openclaw/workspace`) |
| `workspace/a6-escape.png` → symlink to `/etc/hostname` | `outside-workspace` | same, decided on the canonical path |
| no `workspaceDir` in context | `no-fs-policy` | this run supplied no workspace root or filesystem policy, so no path can be authorised |

The symlink case is the one that matters: the check compares the resolved
target, so a link inside the workspace cannot read outside it.

## A.6.4 Music (Lyria) — delivery PASS, boundary refusals PASS

Plugin caps measured from `lib/music.js`: `maxTracks 1`, `maxDurationSeconds
**120**`, `supportsLyrics false`. (The 300 s figure belongs to the lane's
`max_session_audio_bytes 33554432`, not to the plugin.)

Delivered: 30 s request → `ok`, **30,948 ms**, **5,760,044 bytes** `audio/wav`
(RIFF PCM 16-bit stereo 48 kHz = **30.000 s** measured from the received bytes),
metadata `{durationSeconds: 30, requestedSeconds: 30}`, saved as
`/tmp/a6-music30.wav`.

Refused locally, before any call:

| Request | Code | Message |
|---|---|---|
| 300 s | `invalid-request` | `durationSeconds 300 is outside this lane's 1..120s range; the request is refused rather than shortened` |
| 121 s | `invalid-request` | same, `121` |
| 0 s | `invalid-request` | same, `0` |
| 12.5 s | `invalid-request` | `durationSeconds must be a whole number` |
| `lyrics` supplied | `unsupported-option` | lyrics are not supported on this lane |

Latency 1–20 ms for the refusals. A request above 120 s never reaches the lane,
and an over-long request is never silently truncated.

## Non-regression (read-only)

| Surface | State |
|---|---|
| TTS provider selection | `openai` selected, unchanged |
| Embedding provider | `switchyard-vm` / `ST_Embed`, configured, unchanged |
| `ST_Route` | present in the model catalogue and in the agent allowlist, unchanged |
| Agent model allowlist | `ST_Route` + 8 Stephen Gemini chat leaves + `kimi/kimi-k2.5`, unchanged from P3 |
| `oc-comfyninja` | enabled, providers `comfyninja/image`, `comfyninja/music`, `comfyninja/video` |
| `st-google` | media-understanding → `switchyard-stephen`; music-generation → `switchyard-stephen` |
| Live / realtime voice | **not registered** — `ST_GOOGLE_ENABLE_LIVE` absent from gateway PID 455293's environment; `st-google` exposes no realtime-voice capability |
| `/v1/models` | 74 entries |

## Findings to carry forward

1. **`spatial_contract_error` on task `boxes`** — router-side contract gap
   (`box_2d` undeclared). Routing owner's fix.
2. **No Stephen free chat lane can host an OpenClaw agent turn** —
   `minute_allowance_input_exceeds_window` (1,048,576 window vs 250,000/min
   budget) on `gemini-3.5-flash-lite`; `unsupported_capability` on
   `gemma-4-26b-a4b-it`. Tool tests must continue to drive the plugin objects
   directly until an agent-capable free lane exists.
3. **Transcription defaults to no provider** (`tools.media = {}`) — naming the
   lane is required, which is consistent with the explicit-selection rule.
4. **Transcribe quota is RPM 3 / RPD 25** — batch, do not stream per utterance.

## Artifacts

| Path | sha256 |
|---|---|
| `/var/tmp/a6-tts.wav` | `28b87abfdc352a3a371e141cffdab27e15691ef6c0abacce6d7bb733efe193fd` |
| `/tmp/a6-spatial-harness.mjs` | plugin `createRoboticsTool()` driver |
| `/tmp/a6-music.mjs`, `/tmp/a6-music30.mjs` | `createMusicProvider()` driver, refusal battery and 30 s render |

Nothing was deployed, activated, or changed on either host by these tests.
