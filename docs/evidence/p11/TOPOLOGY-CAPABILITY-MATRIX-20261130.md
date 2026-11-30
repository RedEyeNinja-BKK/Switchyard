# Exact deployed topology and capability matrix — 2026-11-30

Authoritative source: deployed manifest `routes-20261130-4bfdbfb5.toml`, sha256
`4bfdbfb52ee81bc1a1aef4c51d82faccbdd99021ec1547bdbcdaac2b8668cc64`
(146,136 B), release `20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5`.
Live service readback: `switchyard-neutral-green.service`, MainPID 950309,
NRestarts=0, `127.0.0.1:4000/health` `{"status":"ok"}`; `/v1/models` 75 entries.
Turnstone registry read-only census: 105 model definitions, including both owner
and Stephen Particle aliases.

Counts from the parsed manifest: schema_version 1; 15 LLM clients; 61 targets;
75 routes; 1 chat composite; 4 typed decision lanes; 1 decision composition;
36 capability clients; 38 typed capability lanes; 1 quota configuration.
`ST_Route` is callable but not advertised in `/v1/models`.

## Owner route ladder (automatic selection: `smart-nt` -> `smart-route` -> `smart`)

Never autonomously select `ST_Free`, `ST_Route`, `ST_Gemini_Free`, or any Stephen
alias. An explicitly owner-selected route overrides that order for one invocation
only. If all three owner routes fail, report the failure rather than borrowing
Stephen capacity.

| Order | Route | Exact leaves in dispatch order | Manifest facts |
|---:|---|---|---|
| 1 | `smart-nt` | `direct-google-gemini-3.5-flash-lite`, `direct-google-gemini-3.1-flash-lite`, `direct-google-gemma-4-31b-it`, `direct-google-gemma-4-26b-a4b-it`, `openai-gpt-6-luna-nt`; terminal `htpc-qwen3_5-9b-mtp-nt`, then `deepseek-deepseek-flash-nt` | grouped; `smart-gemini-bounded`, `smart-openai-nt`; ctx 65,536; vision false; tools/reasoning true |
| 2 | `smart-route` | `direct-google-gemini-4-hydrogen`, `direct-google-gemini-3.8-flash`, `direct-google-gemini-3.6-flash`, `direct-google-gemini-3.5-flash-lite`, `direct-google-gemini-3.1-flash-lite`, `openrouter-ernie-5_5-flash-preview-free`, `openrouter-particle-1-free`, `deepseek-deepseek-flash`, `openrouter-tencent-hy4-flash`, `openrouter-glm-5_3-flash` | passthrough; grouped/ordered; ctx 262,144; inline vision true; video false; tools/reasoning true |
| 3 | `smart` | `deepseek-deepseek-flash`; terminal `openrouter-tencent-hy4-flash` | passthrough; ctx 1,000,000; vision/tools/reasoning true; availability terminal policy |

### `smart-route` exact groups and account boundaries

| Group | Exact members | Account / allowance |
|---|---|---|
| `smart-gemini-chat` (order 1) | `direct-google-gemini-4-hydrogen`, `direct-google-gemini-3.8-flash`, `direct-google-gemini-3.6-flash`, `direct-google-gemini-3.5-flash-lite`, `direct-google-gemini-3.1-flash-lite` | owner Google; both Lite members restored here; bounded membership in `smart-nt` unchanged |
| `smart-openrouter-free` (order 2) | `openrouter-ernie-5_5-flash-preview-free`, `openrouter-particle-1-free` | owner `openrouter_free`, shared owner free allowance `quota_group=openrouter-free-owner`; 1000/day is the pool budget, not per leaf |
| `smart-deepseek-flash` (order 3) | `deepseek-deepseek-flash` | DeepSeek |
| `smart-openrouter-paid` (order 4) | `openrouter-tencent-hy4-flash`, `openrouter-glm-5_3-flash` | owner OpenRouter metered escalation; no new paid leg in this pass |

Owner Particle is `openrouter-particle-1-free` -> `particle-ai/particle-1:free`,
`llm_client=openrouter_free`, `groups=["smart-openrouter-free"]`,
`free_tier=true`, `daily_request_limit=1000`; declared text/tools/reasoning,
vision/video false. Turnstone registry row
`direct-openrouter-particle-1-free` exists (`definition_id 6bf12544…`), is enabled
and propagated 5/5. Bounded free smoke passed transport only; no blanket
qualification is claimed. Owner Super VL
`openrouter-nemotron-3_5-super-vl-free` has `groups=[]`, is absent from
`smart-route` candidates and remains a direct visual alias. Ultra stays
direct-only. Because the removed owner Super VL carried inline video and the
remaining `smart-route` leaves declare `video=false`, owner automatic
`smart-route` has no video-capable free leg; direct specialist dispatch or a
truthful refusal is required. Do not silently fall back to Stephen.

## Stephen reusable route (`ST_Route`, explicit owner selection only)

| Route | Exact leaves | Manifest facts |
|---|---|---|
| `ST_Route` | children `ST_Free`, `ST_Paid`; `cross_on=credential_block`; ctx 262,144; tools/reasoning/vision/video true; callable but not advertised | Stephen credential boundary |
| `ST_Free` | `stephen-ernie-5_5-flash-preview-free`, `stephen-nemotron-3-5-super-vl-free`, `stephen-flint-v1-0-free`, `stephen-dots-3-note-preview-free`, `stephen-particle-1-free`, `stephen-google-gemini-4-hydrogen`, `stephen-google-gemini-3.8-flash`, `stephen-google-gemini-3.6-flash`, `stephen-google-gemini-3.5-flash-lite`, `stephen-google-gemini-3.1-flash-lite`, `stephen-google-gemini-3-flash-preview`, `stephen-google-gemma-4-26b-a4b-it`, `stephen-google-gemma-4-31b-it` | grouped/adaptive; `ST_OR_Free` + `ST_Gemini_Free`; ctx 262,144; inline image/video; escalation target `stephen-nemotron-3-5-super-vl-free` above 200,000 tokens |
| `ST_Gemini_Free` | all eight native Stephen Google chat aliases above | peer selection, ctx 262,144, inline image, video false |
| `ST_Paid` | `stephen-paid-deepseek-v4-1-flash-1017`, `stephen-paid-glm-5-3-flash`, `stephen-tencent-hy4-flash` | Stephen metered chat escalation; ctx 1,048,576; image/video both carriers |

Stephen Super VL remains in `ST_OR_Free` and is the `ST_Free` long-context
escalation target; the current owner directive applies the observed
premature-completion mitigation to the owner automatic pools. The evidence does
not demonstrate a provider defect, and no speculative Nemotron root-cause hunt
was repeated.

## Typed operations (not chat candidates)

| Family | Exact lanes / targets |
|---|---|
| Decision lanes | `smartfree-decision` -> `direct-openrouter-span-01-lite`; `smartlocal-decision` -> `direct-htpc-jev-style`, `direct-htpc-laya`; `ST_Decisions` -> `direct-openrouter-stephen-span-01-lite`; `smart-gemini-decision` -> `direct-google-gemini-decision-1` |
| Decision composition | `smart-decision` children `smart-gemini-decision`, `smartlocal-decision`, `smartfree-decision`; `selection=capability_first` |
| Embeddings | owner `gemini-embedding`, `gemini-embedding-2`, `smart-gemini-embedding`, `smartfree-embedding`, `smartlocal-embedding`; Stephen `stephen-gemini-embedding`, `stephen-gemini-embedding-2`, `ST_Embed` |
| Rerank | `smart-rerank`, `smartfree-rerank`, `smartlocal-rerank`, `ST_Rerank` |
| Speech / transcription | owner `gemini-tts-2-5-flash`, `gemini-tts-3-1-flash`, `gemini-tts-3-8-flash`, `gemini-tts-3-8-flash-lite`, `gemini-transcribe`; Stephen `stephen-gemini-tts-2-5-flash`, `stephen-gemini-tts-3-1-flash`, `stephen-gemini-tts-3-8-flash`, `stephen-gemini-tts-3-8-flash-lite`, `stephen-gemini-transcribe` |
| Live (six lanes per account) | owner `gemini-live-2-5-flash-native-audio`, `gemini-live-3-5-transcribe`, `gemini-live-3-5-translate`, `gemini-live-3-8-flash`, `gemini-live-3-8-flash-extended-thinking`, `gemini-live-3-flash`; Stephen `stephen-gemini-live-2-5-flash-native-audio`, `stephen-gemini-live-3-5-transcribe`, `stephen-gemini-live-3-5-translate`, `stephen-gemini-live-3-8-flash`, `stephen-gemini-live-3-8-flash-extended-thinking`, `stephen-gemini-live-3-flash` |
| Music / spatial | `gemini-music-lyria-realtime`, `gemini-robotics-er-2-spatial`; Stephen `stephen-gemini-music-lyria-realtime`, `stephen-gemini-robotics-er-2-spatial` |

These 38 typed lanes are separate protocols. A declared capability is an
admission gate, not proof of provider support, a completed bridge operation, or
autonomous agent ability. Transport evidence must not be transferred as
entitlement or autonomy across owner/Stephen accounts.

## Turnstone and client bindings

The Turnstone read-only registry census has 105 definitions. It includes
`smart-route`, `smart-nt`, `smart`, `smart-gemini-chat`,
`smart-openrouter-free`, `smart-deepseek-flash`, `smart-openrouter-paid`,
`smart-gemini-bounded`, `smart-openai-nt`, `ST_Route`, `ST_Free`,
`ST_Gemini_Free`, `ST_Paid`, `ST_Decisions`, `ST_Rerank`, owner
`direct-openrouter-particle-1-free`, owner Gemini direct aliases, the eight
Stephen Google direct aliases and the Stephen OR aliases. `ST_Embed` is a
Stephen OpenRouter lane; no `embed`-named chat rows were found because the
typed lanes use distinct capability identifiers. Owner/Stephen credentials
remain separate; no account crossover was written.

Durable loaded instruction (self-admin API PUT receipt
`c0a8d67aa1d640858603c4a98b6ba4c1`): live ConfigStore readback in slot
`5776e0453a8cab67` is 3,189 bytes, sha256
`1b218ab9b4b0122a063dc048ebda7d1b62020c16d3585c09873b139763fc3bc1`, with
`TASK-COMPLETION-VERIFICATION-2026-11-30`, `smart-nt -> smart-route -> smart`,
rendered DOM/screenshot verification and centralized-CI markers present. A
transient placeholder write was immediately restored to the exact prior bytes
(readback sha256 `29c1a460…`) before the intended additive write; no placeholder
remains.

## Dashboard readback

* V7.105 / Grafana revision 110: write URL
  `/d/turnstone-switchyard-v7/switchyard-dashboard-v7-105`, backup
  `/var/log/turnstone-grafana/backups/turnstone-switchyard-v7-v109-20261130T130458Z.json`;
  panel 12008 DOM-verified as a real 7-column table with 106 logical rows;
  screenshot sha256 `6b5c71fa6765df27e8d6508a9b692ea6b99cd2d115c2bd422af0a14b384c97aa`.
* V9.21 / Grafana revision 31: write URL
  `/d/turnstone-switchyard-economics-v9/switchyard-economics-and-token-accounting-v9-21`,
  backup `/var/log/turnstone-grafana/backups/turnstone-switchyard-economics-v9-v30-20261130T132927Z.json`.
  Three text panels changed; all 77 panel IDs, target expressions and layout
  fields preserved. Offline structure, native metric contract and provenance
  checks passed; no new paid probe or metric query was added.
