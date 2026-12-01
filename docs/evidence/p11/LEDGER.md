# P11 engineering ledger — history & media record

This ledger holds the P11 history and media record so the live dashboard's panel 12007 can stay a **short present-tense snapshot** of the current release without pretending an old release is CURRENT.

## Release lineage (routing-relevant)

| Release | Manifest | Note |
|---|---|---|
| `20261126T061331Z-65757ec7aaa51166-737a6887` | `737a6887…` | LAST-KNOWN-GOOD (unchanged, never promoted) |
| `20261127T045138Z-fb12d2881387e338-2a20067b` | `e887392c…` | 53→54 rows (Tencent Hy4 added) |
| `20261127T091816Z-aaf1bec88835acac-c635222b` | `c635222b…` | **Ultra admitted** — `direct-openrouter-nemotron-3-ultra-free` added; `smart-openrouter-free` became 4 leaves (12 = 5/4/1/2) |
| `20261128T002506Z-6a8209f97101563b-18b377cd` | `18b377cd…` (133,736 B) | **P11 functional cleanup** — removed `vc-paid-core`, `VC_Paid`, `tier1-decision`, `smart-nt-bounded-trial`; `google-decision` reconciled into `smart-gemini-decision`; composites 3→1, decision lanes 5→4 |
| `20261128T020526Z-6a8209f97101563b-79286007` | `79286007…` (133,673 B) | **CURRENT — P11 ultra-out**: Ultra removed from automatic dispatch; 11 = 5/3/1/2 |
| `20261201T080100Z-57d8c8fa4747d3ef-abaee718` | `abaee718…` (146,136 B) | **CURRENT - cloud-only smart-decision**: `smart-decision` capability_first composition narrowed to `smart-gemini-decision` + `smartfree-decision`; `smartlocal-decision` and both HTPC targets retained for explicit local use. Config-only; binary `57d8c8fa…` unchanged; rollback target `20261130T103509Z-…-4bfdbfb5`. |

## What the Ultra removal changed (2026-11-28)

Exactly two manifest edits vs `18b377cd`: `openrouter-nemotron-3-ultra-free` `groups` `["smart-openrouter-free"] → []`, and removal from `[routes.smart-route] candidates`. The direct alias `direct-openrouter-nemotron-3-ultra-free` is untouched and still advertised. No rebuild; binary `6a8209f9…` unchanged; capabilities capsule `987dd039…` reused (byte-identical binary).

## Correction record

- An earlier release id (`20261128T041533Z-…-00870c53`) was asserted without a deployment; it never existed and is retracted.
- The "4/2/0/1" topology was an inspection error (pool `candidates` counted without the pool `target`); the true pre-change topology was 5/4/1/2 = 12.

## Media record

The PNGs under `docs/evidence/p11/` are **synthetic telemetry illustrations** produced with PIL, not captures. Grafana ingress (`https://grafana.bkk.redeyeninja.com`) requires authentication, so no browser screenshots could be produced from this host; that limitation is explicit and standing.

## Dashboard generations

- V7 `turnstone-switchyard-v7`: generation **101** (V7.99) — current.
- V9 `turnstone-switchyard-economics-v9`: version **24** (V9.17) — description updated; dated P11 correction appended to the historical PICTURE-3 record (panel 11007), history preserved.
## Gemini Lite withdrawal (2026-11-28)

Owner directive: remove `direct-google-gemini-3.5-flash-lite` and `direct-google-gemini-3.1-flash-lite` from automatic `smart-route` dispatch.

| Release | Manifest | Note |
|---|---|---|
| `20261128T034335Z-6a8209f97101563b-a7ef9174` | `a7ef9174…` (133,545 B) | **CURRENT - gemini-lite-out**: both Lite leaves out of the ladder; `smart-route` now 9 = 3/3/1/2; both direct aliases and `smart-gemini-bounded` membership preserved |

Exactly four semantic lines differ from `79286007`: the `groups` line of each Lite target (`["smart-gemini-bounded", "smart-gemini-chat"]` → `["smart-gemini-bounded"]`) and the two candidate entries removed from `[routes.smart-route]`. The delta was proved by a full parsed-document diff whose differing paths were asserted to be exactly those three keys; any additional path refuses the build.

`smart-gemini-bounded` still has all four members (`direct-google-gemini-3.5-flash-lite`, `direct-google-gemini-3.1-flash-lite`, `direct-google-gemma-4-31b-it`, `direct-google-gemma-4-26b-a4b-it`); the `smart-gemini-chat` pool is `direct-google-gemini-4-hydrogen`, `direct-google-gemini-3.8-flash`, `direct-google-gemini-3.6-flash`. The bounded lane therefore keeps serving the two Lite models; only the automatic chat ladder changed.

Deployment: binary `6a8209f9…` unchanged (no rebuild), capabilities capsule `987dd039…` reused, predecessor `79286007` protected in the store, `LAST-KNOWN-GOOD` `20261126T061331Z-…-737a6887` untouched. P9 gate: `direct=55 qualified=55 failures=0`. `/v1/models` 74 of 74 advertised after restart (PID 879484).

## Incident record - in-place store mutation and repair (2026-11-28)

An earlier attempt copied a candidate manifest directly over `CURRENT/routes.toml` at 03:20:26Z without creating a release. That candidate also carried a defect: both Lite targets were set to `groups = []`, which would have removed them from `smart-gemini-bounded` as well - collateral to the owner's instruction.

What was and was not affected:

- `/etc/switchyard/routes.toml`, the live manifest, was never touched and remained `79286007…` throughout (mtime 02:05:25Z).
- The running process never read the mutated copy: the unit declares no `ExecReload=`, and PID 876990 had started at 02:05:25Z. No reload occurred.
- The store copy was restored byte-exactly from the live manifest at 03:41Z; `activate-release.sh verify` then reported `manifest 79286007… ok`, `service healthy`.
- No release was created by that attempt, and no release id beyond the ones listed above exists.

The defect was corrected before deployment: the shipped candidate keeps `groups = ["smart-gemini-bounded"]`. `activate-release.sh` would in fact have refused the mutated baseline anyway, because its rollback-target integrity check compares the stored manifest against `release.json`.

## Dashboard generations

- V7 `turnstone-switchyard-v7`: generation **102** (title V7.100, revision 105). Panels 12001 (both Lite rows retained), 12002 (topology 9 = 3/3/1/2 and the Lite withdrawal note), 12004 (release reference) and 12007 (present-tense release snapshot, rollback target `020526Z`) updated; all earlier P11 corrections preserved.
- V9 `turnstone-switchyard-economics-v9`: version **25** (title V9.18). A dated `CORRECTION 2026-11-28` block was appended to the historical PICTURE-3 record (panel 11007); the prior text is unedited.

## Generator synchronisation (2026-11-28)

`scripts/economics/v7/correct_dashboard.py` now emits the published V7.100 configuration: title `SWITCHYARD DASHBOARD V7.100`, revision 105, the published description, and the published 12002/12004/12007 texts. The normalisation chain gained the `a7ef9174` token mappings so 12001 lands on the current release, size and read time.

Reproduction check: 64 of 65 panels are byte-identical to `v7-rev105-server-export.json`. The one intentional divergence is panel 12001's Ultra paragraph, which still reads `11 = 5/3/1/2` and `11-candidate` in the published document; the generator renders `9 = 3/3/1/2` and `9-candidate`. The live panel was not corrected because no live dashboard change was authorised in this pass.

The export file is named for the server revision (`v7-rev105-server-export.json`), not for a generation counter, because the revision is the number Grafana assigns and the number the write path checks.
## Ling retirement (2026-11-28, release `ling-out`)

Owner directive: remove `inclusionai/ling-3.2-flash:free` from active Switchyard configuration and dashboards after the live catalogue stopped listing the `:free` slug.

| Release | Manifest | Note |
|---|---|---|
| `20261128T040916Z-6a8209f97101563b-fc05b640` | `fc05b640…` (131,100 B) | **CURRENT — ling-out**: two targets, two direct aliases and memberships in `smart-route`, `smart-openrouter-free`, `smartfree`, `ST_Free` removed; `smart-route` now 8 = 3/2/1/2 |

Dated evidence: OpenRouter `/api/v1/models` fetched 2026-11-28 lists `inclusionai/ling-3.2-flash` (paid) and no `:free` slug — retirement, not allowance exhaustion. The candidate was produced by a line-aware mutator that asserts the parsed-document diff equals exactly the removal set; snapshot committed as `docs/evidence/p11/routes-ling-out.toml`.

Deployment: binary `6a8209f9…` unchanged (no rebuild), capabilities `987dd039…` reused, predecessor `a7ef9174` protected, `LAST-KNOWN-GOOD` `20261126T061331Z-…-737a6887` untouched, P9 `direct=53 qualified=53 failures=0`, `/v1/models` 72 with no `ling`, PID 880721, NRestarts=0.

Dashboards: V7 published as **V7.101** revision **106** (export `v7-rev106-server-export.json`); V9 published as **V9.19** version **26**. Generator `scripts/economics/v7/correct_dashboard.py` reproduces the published V7.101 document (12001 carries no Ling rows and reads "53 of 53"; 12002 reads 8 = 3/2/1/2).

Registry: three retired Ling definitions deleted via the documented admin API — `direct-openrouter-ling-3_2-flash-free` (`e1998a35…`), `direct-openrouter-stephen-ling-3_2-flash-free` (`3abd88dc…`) and the external `openrouter-ling-3.2-flash-free` (`09fb1ef2…`, upstream slug delisted). `POST /v1/api/admin/model-definitions/reload` returned `status: ok` for all five nodes with zero `ling` aliases; 92 → 89 definitions, all unrelated rows preserved. Pre-state (non-secret fields) captured at `/var/tmp/ling-registry-prestate.json`.

## Qualification attempt (2026-11-28) — INCONCLUSIVE

Six deterministic fixtures plus an independent on-disk verifier live in `/var/tmp/qual-ling-out` (t1 repair-and-retest, t2 boundary patch, t3 manifest reconciliation, t4 staged-release refusals, t5 long-context needle, t6 multi-step continuation).

- Control `direct-google-gemini-3.8-flash` / `3.6-flash`: HTTP 429, daily allowance spent (20 per provider day).
- `direct-google-gemini-3.1-flash-lite`: direct calls succeed at 4.4k and 13.3k input tokens, 429 at ~26k; `task_agent` first turn recorded at 69.4k–69.9k prompt tokens, then `503 backend temporarily unavailable` on every tool-using task (5/5 attempts, both Lite models).
- `particle-ai/particle-1:free`: HTTP 429 rate-limited upstream; no binding created, no agentic run.

Attribution: provider throughput (harness turn context vs per-minute input budget), not model quality; control failure prevents matched comparison. No admission change made; re-run when a pinnable per-candidate harness or quota headroom exists.

**Correction, 2026-11-28 (supersedes the attribution above).** The throughput attribution was withdrawn. Tracing the pinned workstream's own request through Switchyard shows the first attempt did reach the provider and returned HTTP 503 after 1.63 s (`provider_unavailable`, `upstream_error (HTTP 503)`); the two retries 0.4 s and 1.4 s later never left the host — they were refused by the lane's 5 s failure cooldown (`local_unavailable`, "backend temporarily unavailable", 4.6 ms and 2.6 ms, `selected_model=""`). Turnstone surfaced only the last of those, which is why the message looked local. The 69–70k-token rows cited above belong to the parent workstream, not to a pinned candidate. Full trace, run record and both Lite T1 results: `docs/evidence/p11/qualification/EVIDENCE-20261128.md`. Fixtures and the independent verifier are now versioned in `docs/evidence/p11/qualification/`.

Both Lite candidates subsequently completed fixture t1 in a pinned workstream under the same harness; each needed one resume after Switchyard's per-minute input-token budget refused further calls, and both artifacts were verified independently on disk.

V9 export committed alongside: `docs/evidence/p11/v9-gen26-server-export.json` (raw server read, revision 26, title V9.19, sha256 `b6226ade…`).
## 2026-11-29 - vision activation, retry forwarding, V7.103

### Production (activated, verified)

| Item | Recorded evidence |
|---|---|
| CURRENT | `20261128T200050Z-0222872abcaecff1-02587e3e` (label `vision-inline-image-estimate-0222872a`) |
| Binary | `0222872abcaecff13c50ad3cc5346ea4896269d559cb1cea88f32f6b44013bf0` (31,276,304 B), source `3f72ab74`, branch `fix/vision-inline-image-estimate-on-deployed` |
| Manifest / capabilities | `02587e3e…` (145,413 B, unchanged) / `5c86a61c…` (25,483 B) |
| Rollback target | `20261128T182648Z-6a8209f97101563b-02587e3e` - immediate predecessor, named protected in `PROTECTED` |
| LAST-KNOWN-GOOD | `20261126T061331Z-65757ec7aaa51166-737a6887` (not promoted) |
| Service | PID 920163, NRestarts=0, `/health` ok, `/v1/models` 74 |

Gate record: candidate `release_validate` PASS, P9 `direct=55 qualified=55 failures=0`, capability shas match the candidate binary, quota-isolated preflight. Behavioural delta measured on a stub, not a provider: the same request body estimated **1,057** tokens on the predecessor `6a8209f9` and **5,122** on `0222872a`, against a 4,000-character caption beside a 128-character data URI. The live Discord attachment retest is requested and outstanding; it is the only end-to-end proof of the user-visible fix.

### Retry contract - upstream `Retry-After` forwarding (source only, nothing deployed)

The endpoint renders every LLM error a second time in the caller's wire format, and that render rebuilds the response from its `ApiError` extension. `upstream_error()` painted `Retry-After` onto the first render, so a passthrough 429 reached the caller without it while `max_retries = 1` still waited the advertised interval. Fixed by carrying the interval on the `ApiError` (`fd95db6`), with a render-level regression test for all three wire formats and a deployment-level negative control.

Staging (scripted local stub, real HTTP, no provider contact): **48/48** on the fixed build `f403ef48`; **45/48** on the preserved pre-fix build `e4784cc9` with exactly `A4`, `G2`, `K3` failing. Coverage now includes streaming, cancellation during the advertised wait, and tool-replay byte identity, both at the HTTP wire and through the stock SDK. Details: `docs/evidence/p11/qualification/RETRY-STAGING-20261129.md`.

Turnstone side: SDK retry suppression is complete across both protocol arms (`958af94`, OpenAI already, Anthropic added), asserted through `create_client` rather than by a client that sets the flag for itself; a new test proves a Stop inside a 20 s advertised wait returns in under 2 s and spends no retry. Regression sweep 204 passed.

### Dashboards

- **V7.103**, server version **108** (backup `turnstone-switchyard-v7-v107-20261128T202151Z.json`). Corrects panel 12007's rollback target from `20261128T040916Z-…-fc05b640` (two releases back) to `20261128T182648Z-…-02587e3e` (immediate predecessor, protected), and moves the release identity in panels 12001/12002/12004 to CURRENT; manifest bytes are unchanged. Published from a byte read, verified by an independent raw re-read: title, version, `CURRENT`/`Rollback target`/`LAST-KNOWN-GOOD` rows, four changed text panels and nothing else.
- Revision chain: `scripts/economics/v7/revisions/v7_103.py` derives the write envelope from the checked-in base export, re-derives byte-identically on every run, and `--verify` compares the derived document with the published export (`v7-rev108-server-export.json`) - 7/7 text panels match. Exports: `v7-rev107-server-export.json`, `v7-rev108-server-export.json`.
- Known cosmetic delta: the one-off script that emitted the V7.103 request created `"options": {}` on the eight collapsed-row panels. Row panels ignore `options`; the revision script does not create the key, so it will not recur. Recorded rather than republished because a further revision for an inert empty object would add churn without changing behaviour.
- V9 untouched: `turnstone-switchyard-economics-v9`, version 30 (V9.20).

### Blockers recorded, not bypassed

The Turnstone model registry could not be read or written from this host: nodes 8082-8085 answer 401, node 8081 answers `000`, and the self-admin launcher refuses (`sudo: a password is required`). No credential was sought or borrowed; registry reconciliation remains open and is stated as unknown, not as current.

### Retry contract, round 2c - the client ladder itself, and the scope it needs (source only)

Round 2b drove the SDK. Round 2c drives `ChatSession` itself and asks the two questions the
contract exists to answer:

| Run | Binary | Checks | Failing checks |
|---|---|---|---|
| Fixed | `f403ef48…` | **58/58** | - |
| Pre-fix control | `e4784cc9…` | **53/58** | `A4`, `G2`, `K3`, `M3`, `M6` |

Group **M** is one real `ChatSession.send()`, with the harness instrumented so it sleeps zero
times: the ladder waits `[2.0, 2.0]` and the gaps between stub hits are `[2.02, 2.02]`, i.e.
the wire's interval, not exponential backoff (`[1.0, 2.0]` on the control). Group **N** puts a
healthy sibling behind a leg that refuses with a 30 s interval: the answer is served in
0.01 s and the success carries no interval, so the refusal does not leak into the good path.

The harness has to declare the staged server's origin (`_retry_scope.configure(...)`). That is
not a workaround: it is the scope below behaving as designed, and a deployment that forgets
its declaration shows up there as extra outbound attempts.

Turnstone side, `f6923ac`: suppression is a declaration of router **origins**
(`model.sdk_retry_suppressed_origins`), read by one condition shared by the OpenAI and
Anthropic arms and applied at boot and after the registry reload. The earlier global
`max_retries = 0` was withdrawn because it also removed the vendor default from direct
`api.openai.com`, `api.anthropic.com`, local vLLM and OpenRouter lanes - it broke D4/D5 in the
staging harness (2 stub hits, 60.02 s) when applied to every client. An empty declaration is
the pre-change behaviour; an unparseable entry declares nothing rather than widening.
11/11 mutants killed; 1,365 related tests green.

### OpenClaw: what Stephen's Switchyard capabilities actually reach (2026-11-29)

Real calls, Stephen's key, free tier. **6 of 15** capabilities are reachable: four TTS models
(`openai/stephen-gemini-tts-{2.5,3.1,3.8}-flash`, `3.8-flash-lite`, wav 24 kHz) and two
embeddings (`switchyard-vm/stephen-gemini-embedding[-2]`, 3072-dim). The model override is
proven to be the selector by a 404 control that names the available set.

Nine are blocked at the interface, not by quota: transcription (the `openai` audio path
requires a key in the agent auth store regardless of per-entry `request.auth`, and the audio
provider registry has no `switchyard-vm`), Live x6 (`talk.realtime.providers.<id>` exposes
only `apiKey` - no base URL, so the WebSocket cannot be addressed), music and robotics (no
published capability id, and the `mediaModels` contract does not match).

Two `tools.media.models` patches were applied and validated, then fully reverted; the config is
semantically identical to its pre-work backup. No plugin was activated. A placeholder API key
was deliberately not written.

Artefact: `docs/evidence/p11/OPENCLAW-STEPHEN-CAPABILITIES.md`. Operational detail worth
keeping: capability **ids carry dots** while TOML **section headers carry dashes**, so deriving
an id from a header is wrong for every version-bearing id.

### Three activation proposals presented together (2026-11-29, round 2f)

Vision objective closed on the owner's retest. `ST_Route` untouched and re-verified Stephen-only:
15 targets across `ST_Free` (12) + `ST_Paid` (3), zero operator-keyed members; 23 `ST_Route` calls
since 2026-11-28 all resolved `child_route=ST_Free`, paid crossings 0. `ST_Paid` remains the
intended escalation on Stephen's own OpenRouter key.

Three proposals, none activated:

1. **`st-google` registration** — three keys in `openclaw.json` (`plugins.load.paths`,
   `plugins.entries`, `plugins.allow`); the allowlist is the real gate, so an `entries` entry alone
   loads nothing. Adapters measured live before proposing: transcription 249,672 B WAV →
   exact text in 3,755 ms; music 8 s → RIFF 48 kHz stereo 768,044 B in 8,901 ms; robotics
   2,805,773 B photo → `{"point":[529,503],"label":"apple"}` in 16,077 ms; Live dials and reports
   `connected=true` with no audio sent. Live stays unregistered behind `ST_GOOGLE_ENABLE_LIVE`
   because the bridge obligations (barge-in, playback marks, tool-result continuation, transcript
   snapshot) are unproven against a real call.
2. **Two-step retry contract** — binary-only Switchyard deploy of `3e97812` / `f817a97e…` on the
   unchanged manifest `02587e3e…`, then one Turnstone setting
   `model.sdk_retry_suppressed_origins = https://switchyard-vm.tailc8ef7b.ts.net`. The 2×2 harness
   fixes the ordering: candidate+declaration 40/40, candidate alone 34/40, deployed alone 34/40,
   **deployed+declaration 29/40** — so the declaration must never land on the deployed binary.
   The vision file `request_fit.rs` is byte-identical (`e4bf5b1c…3d0f2`) across both commits.
3. **Token rotation** — remediation complete (15 worktrees scanned, no embedded userinfo, no
   `pushurl`, metadata re-clean); rotation runbook written, revocation deliberately not performed.
   It sits behind a verified replacement because revocation is terminal.

**Rollback semantics re-read from the installed script and corrected:** `rollback [id]` *restores
a stored release and restarts*, defaulting to **LAST-KNOWN-GOOD** (`20261126T061331Z-65757ec7…`),
not to the predecessor. Reverting the retry deploy must therefore name
`20261128T200050Z-0222872abcaecff1-02587e3e` explicitly; a bare `rollback` would overshoot by two
releases and drop the vision fix. `promote` is what moves LAST-KNOWN-GOOD and must not be used.

Artefacts: `docs/evidence/p11/ACTIVATION-PROPOSALS-20261129.md`,
`docs/evidence/p11/TOKEN-ROTATION-PLAN-20261129.md`.

### Review round B: three packets corrected (2026-11-29)

Review corrections applied; nothing activated. `ACTIVATION-PACKETS-20261129B.md` supersedes the
earlier proposal file, which now carries a supersession banner rather than being rewritten.

**A (st-google).** Seven defects fixed at the adapter boundary: per-lane allowlist in
`lib/policy.js` (caller, config and env ids all checked; unauthorised id refuses rather than
falling back), `transcribeAudioWithContext` (the host skips `hasProviderAuthAvailable` for it,
so the keyed path would have been skipped), `context.fsPolicy` canonical containment for
robotics instead of `fs.readFile`, lane-aligned limits (audio 15 MiB/300 s, image 8 MiB, music
1..120 s), refused rather than clamped duration, 15 s connect deadline, measured rather than
requested duration, and one tool name. **22/22 tests, 5/5 mutants, contract check clean against
the installed SDK.** Host copy re-synced, 9 files hash-identical, still inert.

**B (retry).** Candidate published and read back: `feat/retry-contract-combined-20261129` head
`3e97812…`, compare vs `3f72ab74…` = 26 files, +2222/−65; vision file `request_fit.rs` sha
`e4bf5b1c…` identical at both commits. **The critical gap is confirmed: the Turnstone runtime
change is installed on zero of five servers** - `sdk_retry_suppressed_origins` appears in 0 of
21 overlay slots. The five servers are `turnstone-server` (:8080) plus `node@2..5`
(:8082-:8085), and they run **two different slots** (`5776e045` on head/2/4, `bd249efb` on
3/5, differing by one file), so a coordinated install needs two new slots. The four feature
paths cannot be copied wholesale (the deployed files carry `model.openai_oauth_store` and a
`workspace_id` parameter the source tree lacks), so the packet is an anchored insert-only patch
against the deployed bytes.

**Admin access established before B1**, and the recorded invocation was wrong: the sudoers
grant matches a **zero-argument** launcher call, not an empty argument. MCP `initialize` and
`tools/list` succeed, and `GET /v1/api/admin/model-definitions` on **console** returns 200
(head 404s - the admin routes live on the console spec).

**C (credential).** Consumers enumerated: `post_gh.py`, `post-issue-comment.py`,
`tmp/post_reports.py`, `build-disk/gh_runs.py`, `gh_run_jobs.py`, and the two askpass helpers.
The "two repositories" claim was wrong - consumers target at least Switchyard and
agent-stack-private-development, with metrics-stack / gpu-resource-switcher / turnstone in
earlier work. Measured scopes: classic = `delete:packages, project, repo, workflow,
write:packages` (cannot be narrowed to two repos); fine-grained = no scope header, metadata and
Actions read 200 on four probed repos. Replacement is a fine-grained token with per-repo
Contents/Pull requests/Issues write and Actions read; verification needs one **real** contained
write, not a dry run; revocation stays last and separately authorised.

### R-B1 runtime artifact built and verified (2026-11-29)

R-B1 moved from described to staged. Two derivative slots, built by anchored patch against the
deployed bytes (a wholesale copy would delete `model.openai_oauth_store` and
`endpoint_bound_bearer`, both live and both absent from the source tree):

| slot | units |
|---|---|
| `turnstone-v1.9.4-rb1-5776e0453a8cab67` | head :8080, node2 :8082, node4 :8084 |
| `turnstone-v1.9.4-rb1-bd249efb662dca89` | node3 :8083, node5 :8085 |

The four retry files are byte-identical across both slots (the bases differ only in
`core/session.py`, untouched here). Pins: `providers/__init__.py` 77e214cd…, `_retry_scope.py`
724f831c…, `settings_registry.py` bdb7efc7…, `server.py` c2546248…. Each slot carries a
516-file `MANIFEST.sha256` that `sha256sum -c` passes; the manifest rule was proved by
regenerating the base's own manifest byte-for-byte with it. `IDENTITY.json` was removed and
replaced with `PATCH-NOTE.json`, since the inherited file names the base artifact.

Controls, all run: forward probe rc 0 on both slots (13 assertions incl. default-port match,
no widening to a non-default port, list/str/None, raising store keeps the declaration);
backward probe 3/3 on both; anchor removed -> REFUSED; anchor duplicated -> REFUSED; slot edited
to lose a deployed-only feature -> named by the backward probe; module deleted -> forward probe
fails; one byte flipped in `_retry_scope.py` -> installer REFUSED on the pin; one byte flipped in
`console/static/app.js` -> REFUSED on the manifest; rebuild -> identical hashes; rebuild from the
committed copy -> identical hashes.

The installer writes a per-instance `99z-rb1-retry-scope.conf`, never a template drop-in: the
template names one slot for all instances and node3/node5 override it, so a template edit would
relocate instances outside the change. `--check` has been run (stage ok, plan printed, current
state correctly "not yet on the R-B1 slots"). `--apply` has not: it needs root and is R-B1.

Artifact: `docs/evidence/p11/rb1/` (`build_rb1.py`, `probe.py`, `rb1-runtime.sh`, payloads).

## R-A1 - executed on openclaw-vm, 2026-11-28T22:45:21Z

`st-google` registered by `config.patch` on three keys (`plugins.load.paths`, `plugins.entries`,
`plugins.allow`) with the gateway hash as precondition; backup
`/home/stephen/.openclaw/openclaw.json.pre-ra1-20261128T224521Z` (pre-change sha `d39ee797…`);
patch id `a76f15cb-c7bf-4cdb-b788-8f7228c1203c`; structural diff exactly three keys.

The first load failed one gate and exposed a second defect behind it:

1. `plugin must declare contracts.tools before registering agent tools` - the manifest declared
   the two provider contracts and not `tools`. OpenClaw reports this as a **log line only** and
   still lists the plugin as loaded, so the agent tool was absent while the plugin looked healthy.
2. `definePluginEntry()` drops a `contracts` key on the entry (it destructures a fixed key set),
   so the copy in `index.js` was never read. That inert copy is what the manifest was derived
   from, minus `tools`. The manifest is the only authority.

Fixed in the manifest (`contracts.tools: ["google_spatial_reason"]`) and by deleting the inert
block from `index.js` with a comment naming the manifest. `test/contract.mjs` now cross-checks
every registration against the manifest declarations; a mutant that removes `contracts.tools`
is caught by two independent assertions. Policy suite 22/22.

Post-fix, after restart: `plugins list --json` → `status: loaded`,
`toolNames: ["google_spatial_reason"]`; `capability audio providers` lists `switchyard-stephen`
as `available: true`; zero registration errors in the journal; gateway `active`, MainPID
`455293`, `22:57:16Z`.

A.6 items 2-6 are **executed** as of 2026-11-29 — see
`A6-BEHAVIOURAL-TESTS-20261129.md`. They were not driven by agent turns, because no Stephen free
chat lane admits one (`minute_allowance_input_exceeds_window` on `gemini-3.5-flash-lite`,
`unsupported_capability` on `gemma-4-26b-a4b-it`); each tool was invoked through the plugin's own
objects with the context OpenClaw supplies, which is the same production code path. Headlines:
transcription round trip exact twice (router and `infer audio transcribe`); spatial `point` and
`trajectory` served, `boxes` refused by the router with `spatial_contract_error` (`box_2d`
undeclared); three containment refusals including a symlink escape; Lyria 30 s delivered
(5,760,044 B = 30.000 s) and 300 s refused rather than shortened; `ST_Route`, TTS (`openai`),
`ST_Embed` and the allowlist unchanged; Live still not registered.

## 2026-11-29 (later) - allowance spend fix published; registry reconciled; R-B1 re-verified

Full detail in `RECEIPT-20261129-C.md`. Headlines:

- **Allowance**: `MAX_OBSERVED_RATIO` had been suppressing real provider spend. Corrected so the
  request's slot always rises to the reported count and only the *learned margin* is capped (and
  decays, at admission as well as at completion). The 812K-vision / 23K-estimate case is now charged
  in full and pinned by a test. Branch `fix/p11-allowance-cap-and-box2d`, remote tip `699febc`,
  remote-verified via `git ls-remote`. `cargo test --workspace`: 70 suites, 2089 tests, 0 failed.
- **Build repair**: the workspace had not compiled since `a2625a3` added `retry_after_secs` to
  `LlmClientError::UpstreamHttp`; seven construction sites were updated (`None` in every case).
  Two of those commits are build-fix only and change no expectation.
- **Registry reconciliation executed** through the restored console admin: 107 → 104 rows.
  Removed `google-decision`, `tier1-decision`, `VC_Paid`, `vc-paid-core` (all absent from the
  deployed manifest, zero usage, no credential, no setting referencing them); added
  `smart-gemini-decision` mirroring the live lane's `noul/choice/score` target declaration.
  All five servers reload `ok` with 104 aliases. Pre-state at `/var/tmp/p11/p11-registry-prestate.jsonl`.
- **R-B1 re-verified, not applied**: staged slots and installer digests re-hashed on the host, both
  `MANIFEST.sha256` verified, `--check` exit 0 under the unprivileged account. `--apply` remains
  owner-rooted.
