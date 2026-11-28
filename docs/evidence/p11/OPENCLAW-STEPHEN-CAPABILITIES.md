# OpenClaw ↔ Switchyard: Stephen's Google capabilities, interface by interface

**Read-only apart from the calls listed under "Measured".** Host `openclaw-vm`, OpenClaw
**2026.10.7 (157d8c2)**, config `/home/stephen/.openclaw/openclaw.json` (19,772 B, semantically
identical to its `pre-p3-20261129` backup at the end of this work — see "Config changes").
Switchyard live release `20261128T200050Z-0222872abecff1-02587e3e`, binary `0222872a…`.

The question is narrow: for each of the fifteen capabilities keyed to Stephen's own Google
AI Studio project, **which OpenClaw interface can reach it, and which cannot** — stated from
that interface's schema, not from intent.

## 1. The ids have dots; the TOML sections have dashes

Live `routes.toml` sections are `[capabilities.stephen-gemini-tts-2-5-flash]` but the
`id = ` inside is `stephen-gemini-tts-2.5-flash`. Callers address the **`id`**, so the wire
form carries the dot. Two probes failed with `No capability registered for model
stephen-gemini-tts-2-5-flash` before this was noticed; the same probes with `2.5`/`3.1`
succeeded. Anything that derives a capability id from a section header will be wrong for
every version-bearing id.

## 2. Mapping

`Reached` means a real call over the deployed path produced a valid artefact. `No seam`
means the interface's own schema has no field that can point at Switchyard.

| # | Capability id | Switchyard surface | OpenClaw interface | Status |
|---|---|---|---|---|
| 1 | `stephen-gemini-tts-2.5-flash` | `POST /v1/audio/speech` | `infer tts convert` | **Reached** |
| 2 | `stephen-gemini-tts-3.1-flash` | `POST /v1/audio/speech` | `infer tts convert` | **Reached** |
| 3 | `stephen-gemini-tts-3.8-flash-lite` | `POST /v1/audio/speech` | `infer tts convert` | **Reached** |
| 4 | `stephen-gemini-tts-3.8-flash` | `POST /v1/audio/speech` | `infer tts convert` | **Reached** (also the configured default) |
| 5 | `stephen-gemini-embedding` | `POST /v1/embeddings` | `infer embedding create` | **Reached** |
| 6 | `stephen-gemini-embedding-2` | `POST /v1/embeddings` | `infer embedding create` | **Reached** |
| 7 | `stephen-gemini-transcribe` | `POST /v1/audio/transcriptions` | `tools.media.models` (audio) | **Blocked**: provider credential store |
| 8 | `stephen-gemini-live-2-5-flash-native-audio` | `GET /v1/live/{cap}` (WS) | `talk.realtime` | **No seam** |
| 9 | `stephen-gemini-live-3-5-transcribe` | `GET /v1/live/{cap}` (WS) | `talk.realtime` | **No seam** |
| 10 | `stephen-gemini-live-3-5-translate` | `GET /v1/live/{cap}` (WS) | `talk.realtime` | **No seam** |
| 11 | `stephen-gemini-live-3-8-flash` | `GET /v1/live/{cap}` (WS) | `talk.realtime` | **No seam** |
| 12 | `stephen-gemini-live-3-8-flash-extended-thinking` | `GET /v1/live/{cap}` (WS) | `talk.realtime` | **No seam** |
| 13 | `stephen-gemini-live-3-flash` | `GET /v1/live/{cap}` (WS) | `talk.realtime` | **No seam** |
| 14 | `stephen-gemini-music-lyria-realtime` | `POST /v1/music/{cap}` | `agents.defaults.mediaModels.music` | **No seam** |
| 15 | `stephen-gemini-robotics-er-2-spatial` | `POST /v1/robotics/spatial` | — | **No surface** |

## 3. Measured

Every "Reached" row is one real call over the deployed path (Stephen's key, Google free
tier), not a configuration claim. Invocation shape, reusable as-is:

```bash
openclaw infer tts convert --provider openai \
  --model openai/stephen-gemini-tts-2.5-flash --voice Kore \
  --text 'Capability probe.' --output /tmp/p.wav --json
openclaw infer embedding create --provider switchyard-vm \
  --model switchyard-vm/stephen-gemini-embedding --text 'capability probe' --json
```

| capability | result | artefact |
|---|---|---|
| tts 2.5-flash | `ok: true`, 4,593 ms | 83,130 B WAV |
| tts 3.1-flash | `ok: true`, 5,428 ms | 90,284 B WAV |
| tts 3.8-flash-lite | `ok: true`, 4,065 ms | WAV |
| tts 3.8-flash (default model) | `ok: true`, 5,551 ms | 120,552 B, PCM 16-bit mono 24 kHz |
| embedding | `ok: true`, 3072-dim vector | — |
| embedding-2 | `ok: true`, 3072-dim vector | — |

**The model override is the selector, proven by negative control.** Asking for a
non-existent capability returns Switchyard's own refusal rather than a silent fallback to
the default model:

```
OpenAI TTS API error (404): No capability registered for model stephen-gemini-tts-9-flash.
Available capabilities: ST_Embed, ST_Rerank, gemini-embedding, gemini-embedding-2, …
```

So `tts convert --model` and `embedding create --model` reach the named capability, and a
typo fails loudly.

## 4. The three blocked classes, with the exact seam that is missing

### 4a. Transcription — blocked on a provider credential, not on the wire

`tools.media.models` accepts an entry with `provider`, `model`, `capabilities`, `baseUrl`,
`request.auth` and `request.headers`, which is enough to name Switchyard. Two entries were
tried and both failed **inside OpenClaw's provider resolution, before the request**:

```
# provider "openai", baseUrl switchyard, request.auth = provider-default
ProviderAuthError: No API key found for provider "openai".
  Auth store: …/agents/main/agent/openclaw-agent.sqlite

# provider "openai", baseUrl switchyard, request.auth = authorization-bearer "switchyard-local"
ProviderAuthError: No API key found for provider "openai".   (identical)

# provider "switchyard-vm" (a model provider with a key in config)
Audio transcription provider "switchyard-vm" not available.
```

`audio.providers` is a fixed registry — `deepgram, elevenlabs, google, openai, openrouter,
senseaudio, xai` — and `switchyard-vm` is not in it. The only reachable member is `openai`,
whose audio path requires a key in the agent auth store **regardless of the per-entry
`request.auth`**. Filling that store with a placeholder would be a fabricated credential
sitting under a real provider name; it is deliberately not done.

The single missing step, for an owner who wants it:
`openclaw models auth paste-api-key --provider openai` (interactive; the value is a
non-secret sentinel because Switchyard does not authenticate its own routes), then re-add the
`tools.media.models` entry with `provider: "openai"`, `model: "stephen-gemini-transcribe"`,
`capabilities: ["audio"]`, `baseUrl: "https://switchyard-vm.tailc8ef7b.ts.net/v1"`.

### 4b. Live (six capabilities) — `talk.realtime` has no endpoint field

```
talk.realtime.properties            = provider, providers, model, speakerVoice, speakerVoiceId,
                                     instructions, mode, transport, vadThreshold,
                                     silenceDurationMs, prefixPaddingMs, reasoningEffort,
                                     brain, consultRouting
talk.realtime.providers.<id>.keys  = ["apiKey"]
```

A realtime provider entry exposes only `apiKey`. There is no `baseUrl`, `endpoint` or `url`,
so the transport is fixed to the built-in providers' own endpoints. Switchyard's Live
surface is a WebSocket at `…/v1/live/{capability}` on our host; nothing in this schema can
address it. Six capabilities, one missing field.

### 4c. Music and robotics — no surface at all

- `agents.defaults.mediaModels` does have a `music` slot (`primary` + `fallbacks`), but the
  media-provider registry it resolves against has no member whose wire is Switchyard's
  `POST /v1/music/{capability}`; the existing binding is `comfyninja/music`, which is a
  different provider contract.
- `openclaw capability list` publishes **31** ids; none is music or robotics, and there is no
  spatial/robotics command anywhere in `openclaw --help`. Robotics has nothing to bind to.

## 5. What an adapter would have to be

Both blocked classes need the same thing — an OpenClaw-side seam that does not exist in
2026.10.7 — and the two shapes differ:

- **Live**: a process that terminates OpenClaw's realtime transport and speaks Google Live to
  Switchyard (`/v1/live/{capability}`), i.e. a protocol relay reachable only if a provider
  entry could name it. With `providers.<id>` limited to `apiKey`, a relay cannot even be
  registered, so a plugin-provided tool would be the only route — and that is plugin
  activation, which this task explicitly excludes.
- **Music / robotics**: a tool that calls the HTTP endpoint and returns the artefact. Same
  conclusion: plugin-provided tool, so staged-only.

No adapter is committed here. Committing an unroutable adapter would be an orphan: nothing
in the build could call it, and the next session would have to re-derive that from the
schema. The mapping above is the durable artefact; the seam description is the work item.

## 6. Config changes

Two patches were applied and then fully removed:

1. `tools.media.models` entry (provider `openai`, baseUrl Switchyard, `provider-default`) —
   applied, validated, and proven unreachable at the first transcribe attempt.
2. The same entry with `authorization-bearer` — applied, validated, same refusal.

Reverted with `{tools: {media: null}}` after the second failure. Final state is
**semantically identical** to `openclaw.json.pre-p3-20261129` (JSON-normalised diff is
empty; the leftover empty `"media": {}` object was removed in a second patch). Nothing else in
the file was touched: TTS, ComfyNinja media bindings, `ST_Route`, the memory binding to
`switchyard-vm/ST_Embed`, `modelPolicy.allow`, MCP servers, plugins and `skills` are as they
were.

Nothing was restarted: both patches reported "Change will apply without restarting the
gateway".

## 7. Free-tier cost of this work

Successful calls: four TTS (one per capability, 2.5/3.1/3.8-lite/3.8) and two embeddings.
The four Stephen speech targets declare `daily_request_limit = 10`, so this consumed one
request of ten on each. No paid capacity was used and no other model was called.

## 8. Adapter proof, 2026-11-29

The media-model config path in §6 is a dead end: OpenClaw's `tools.media.models` resolves a
chat-style provider, and a transcription capability is not one. The supported seam is a
plugin that registers a *media-understanding provider*, which is what
`st-google` now does alongside Lyria, spatial reasoning and (staged) Live.

Plugin source: `integrations/openclaw-st-google/` in
`agent-stack-private-development` (commit `1aa7ced`). Harness:
`integrations/st-google-verify.mjs`.

Run as `stephen` on the OpenClaw host against the live router, executing the plugin modules:

| adapter | capability id | result | measurement |
|---|---|---|---|
| transcription | `stephen-gemini-transcribe` | OK | 249,672 B WAV → `"Open Claw Gateway TTS delivery test through Stephen Google Freelan."`, 3,755 ms |
| music | `stephen-gemini-music-lyria-realtime` | OK | 8 s prompt → RIFF 48 kHz 2 ch 16-bit, 768,044 B data, 8,901 ms |
| robotics | `stephen-gemini-robotics-er-2-spatial` | OK | `point` on a 2,805,773 B photo → 1 item, `{"point":[529,503],"label":"apple"}`, 16,077 ms |
| Live | `stephen-gemini-live-3-8-flash` | dial only | WS open, `setup` accepted, `ready`, `connected`; no audio sent |

Staged at `/home/stephen/.openclaw/plugins/st-google/`, not registered: no `openclaw.json`
entry, no gateway restart. Registration is `register(api)` in the plugin's `index.js`; Live
is gated behind `ST_GOOGLE_ENABLE_LIVE=1` because the host-side bridge obligations
(barge-in ownership, playback marks, tool-result continuation, transcript snapshot mode)
are unproven.

**Not proven:** agent-level invocation. That requires the registration above, which is an
activation and needs explicit authorization.

## 9. Remaining Google lanes with no OpenClaw surface

Six Live capabilities exist on the router (`2-5-flash-native-audio`, `3-5-transcribe`,
`3-5-translate`, `3-8-flash`, `3-8-flash-extended-thinking`, `3-flash`) but OpenClaw's
realtime-voice contract takes one provider per bridge family; one bridge covers all six by
model id. The two embeddings twins have no OpenClaw consumer beyond the existing memory
binding, which already uses `switchyard-vm/ST_Embed` - changing it would re-index every
agent and is out of scope.
