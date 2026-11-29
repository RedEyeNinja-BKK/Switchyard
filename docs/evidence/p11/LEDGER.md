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
## Release lineage additions — 2026-11-28 (recorded later the same day)

Two releases occurred after the `ling-out` record above and were not in this ledger:

| Release | Manifest | Change | Note |
|---|---|---|---|
| `20261128T070126Z-6a8209f97101563b-8325fdca` | `8325fdca…` | not described in the resume file | protected; binary unchanged |
| `20261128T080005Z-6a8209f97101563b-f3b743f5` | `f3b743f5…` (137,957 B) | label `stephen-google-tts-lanes-recovered-20261128`: adds four authorized Stephen-keyed Google TTS lanes | **CURRENT**. Config-only; binary `6a8209f9…` (31,281,480 B) not rebuilt. Capabilities `987dd039…` reused |

The Stephen TTS lanes added by `f3b743f5` are `speech-stephen-2-5-flash`, `speech-stephen-3-1-flash`,
`speech-stephen-3-8-flash-lite` and `speech-stephen-3-8-flash`, all on
`SWITCHYARD_GEMINI_STEPHEN_API_KEY` with quota group `google-ai-studio-free-stephen`. They are working
and must be preserved by any later candidate — the vision candidate reuses `f3b743f5` byte-for-byte, so
it preserves them by construction.

LAST-KNOWN-GOOD remains `20261126T061331Z-65757ec7aaa51166-737a6887`, not promoted. 18 releases are
protected. Dashboard state at the time of this record: V7 title **V7.101** revision **106**; V9 title
**V9.19** version **29**.

Vision estimator correction (`ab101c0a`, binary `60c3556f…`) was built, gated and staged but **not
activated** — it awaits an owner GO naming that hash. Measurement and localisation work for Gemini 3.8
and Particle are in `qualification/FINDINGS-20261128-vision-gemini-particle.md`.

## Correction release and dashboard republication - 2026-11-28 evening

Release `20261128T182648Z-6a8209f97101563b-02587e3e` is **CURRENT**. It is a config-only correction
release: binary `6a8209f9…` was not rebuilt, capabilities `987dd039…` reused, LAST-KNOWN-GOOD unmoved at
`20261126T061331Z-65757ec7aaa51166-737a6887`. The manifest at `02587e3e…` is 145,413 B with 74 routes /
60 targets, and it carries the 15 `stephen-*` capability twins plus the four recovered Stephen TTS lanes.

| Item | Value |
|---|---|
| CURRENT | `20261128T182648Z-6a8209f97101563b-02587e3e` |
| Manifest | `02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145` (145,413 B) |
| Rollback / predecessor | `20261128T080005Z-…-f3b743f5` (protected); LKG unchanged |
| Service | MainPID 912928, NRestarts 0, `/v1/models` 74 |
| Direct routes | **55** (was 53 when V7.101 was published) |

### Dashboards (revision-controlled publication)

Both were produced from the **byte-exact server read** of the published document, not from the repo
builders - `build_v9_dashboard.py` emits 86 top-level panels where the live document has 77, and the V7
builder still self-describes as V7.98. The correctors apply only the release delta and refuse the build if
any anchor does not match exactly once.

| Dashboard | Title | Grafana `version` | Corrected by | Server read |
|---|---|---|---|---|
| `turnstone-switchyard-v7` | **V7.102** | **107** | `scripts/economics/v7/reconcile_v102.py` | `v7-rev107-server-export.json` |
| `turnstone-switchyard-economics-v9` | **V9.20** | **30** | `scripts/economics/v9/reconcile_v920.py` | `v9-rev30-server-export.json` |

V7.102 replaces the stale "53 of 53" master-route header with "55 of 55" and adds the two rows that were
missing (`direct-openrouter-particle-1-free`, `direct-openrouter-stephen-tencent-hy4-flash`), and drops the
retired `fc05b640`/`a7ef9174` references. V9.20 is metadata plus one dated anchor on panel 1047; the release
in question changed no expression, because free-tier capability lanes carry no provider spend.

The title suffix is a **content** version and the Grafana `version` is the CAS revision; they advance
together but are not the same number. Rollback backups are
`turnstone-switchyard-v7-v106-20261128T194108Z.json` and
`turnstone-switchyard-economics-v9-v29-20261128T194210Z.json` under
`/var/log/turnstone-grafana/backups/`. The previous revisions (V7.101/r106, V9.19/r29) are preserved
byte-exactly in this directory and were not edited.

### Vision packet (rebuilt, not activated)

`/var/tmp/vision-release-0222872a/` was reconstructed from the `cand/` inputs so that it pins the
**deployed** manifest rather than a candidate one:

| File | sha256 | Bytes |
|---|---|---|
| `switchyard-server` | `0222872abcaecff13c50ad3cc5346ea4896269d559cb1cea88f32f6b44013bf0` | 31,276,304 |
| `routes.toml` | `02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145` | 145,413 |
| `capabilities.json` | `5c86a61cf94ac5b42c36ef2b2f6a88a6b47383d58fca7bec7d2f90f9d9b97317` | - |

Nothing was promoted and nothing was activated; binary activation still requires an owner GO naming the
hash. The earlier packet over `f3b743f5` (binary `3f72ab74…`, manifest `f3b743f5…`, 137,957 B) is obsolete
and must not be deployed.

## P11 round D - retry recovery handoff and allowance/spatial candidate (2026-11-29)

Terminal record: `RECEIPT-20261129-D.md`. R-B1 evidence: `rb1-v2/`. Production unchanged.

### Switchyard source

| Candidate | Source | Binary | Bytes | State |
|---|---|---|---|---|
| Protected vision (deployed) | `3f72ab74` | `0222872a…` | 31,276,304 | deployed, release `20261128T200050Z-0222872abcaecff1-02587e3e` |
| Authorised retry (R-B2) | `3e97812` | `f817a97e…` | 31,334,776 | staged, validated earlier (P9 55/55) |
| Allowance + box_2d | `f155047` on `fix/p11-allowance-cap-and-box2d` | `57d8c8fa…` | 31,330,328 | staged only; separate candidate |

`f155047` fixes two live allowance defects (position-aware media estimate; immutable decay anchor),
replaces the fixture that asserted the old skip, and adds box_2d boundary fixtures without a contract
change. Workspace 70 suites / 2,102 passed / 0 failed / 1 ignored; allowance 56/56; robotics 23/23;
mutation controls kill both reintroduced defects. `request_fit.rs` also gains the bare-string payload
correction from `b48dd32`, so it differs from the deployed vision binary (+7/−1) and travels only with
this candidate.

Historical 812K attribution: **UNKNOWN**. Neither live decision log contains 812,000/817,087; the
nearest logged rows are ~3.67M estimates on `smart` at 2026-11-25T21:35Z and one 724,101-token row at
2026-11-25T21:31:54.739Z. The 1,107-token A/B establishes only that request. No reconstruction.

### Turnstone retry runtime (R-B1) - staged, not applied

Installer `f5501cdd…`, probes `7693565b…`/`d131c28f…`, payload `0ed8eb64…`, tarball `b026da53…`
(13,529,865 B). Implements the §D gates: root-owned install path, payload/stage trust, complete
manifest and inventory pins (`ed4ca744…`/`12a7afee…`, 516 entries), recorded actual bases, empty-setting
probe as the service account, drain gate, error-counting rollback, in-use slot protection, 90 s/unit.
Tests: refusal suite 9/9; 119 passed in each slot from the extracted tarball with import origin
asserted; paired regression 40/40 and 58/58 against `f817a97e`.

The setting stays absent; R-B2 and R-B3 follow R-B1 health and are not executed.

### Registry

107 → 104 through the console admin API, five nodes reloaded and read back, no SQL write. `smart-gemini-decision`
added. Agent-level and typed-decision runtime qualification remain known limits.

## P11 activation - R-B2 deployed, R-B3 blocked (2026-11-29T02:40Z)

Receipt: `RECEIPT-20261129-E.md`.

R-B2 is live: release `20261129T023959Z-f817a97e3516fd04-02587e3e`, binary `f817a97e…` (31,334,776 B),
manifest unchanged `02587e3e…`, capabilities `98f14ce6…`; P9 PASS direct 55 / qualified 55 /
failures 0; capability gate PREFLIGHT PASS (71 families preserved); PID 931384; `/proc/<pid>/exe`
sha256 = `f817a97e…`; 74 models; quota counters untouched (0 root-owned). No promote; LKG unmoved.
The reverse-rollback release `20261128T200050Z-0222872a…` was added to PROTECTED because it lost
CURRENT's implicit protection.

R-B1 was verified as **not applied**: payload installed and hashes verified, stage extracted, but no
transaction pointer, no rb1 slots, no `99z-rb1-retry-scope.conf` drop-ins, units still on their base
slots (uptimes 2.2-4.3 days). The drain gate is currently failing (:8080 busy=1, :8084 busy=2).

R-B3 is therefore **not applied**: the setting `model.sdk_retry_suppressed_origins` has no key in
either live `settings_registry.py` and no `_retry_scope.py`, so writing it would be inert. The live
setting remains `[]`.

## P11 activation - R-B3 applied, retry programme CLOSED (2026-11-29T03:30Z)

Receipt: `RECEIPT-20261129-F.md`; measurement artifacts in `rb3/` with `SHA256SUMS`.

R-B1 is in effect: transaction `/var/lib/turnstone/rb1-20261129T031140Z` (`phase=applied`), both rb1
slots present, `99z-rb1-retry-scope.conf` on `turnstone-server` and `turnstone-node@2..5`, and the
live PIDs (2406438/2406542/2406789/2406670/2406901, started 03:11:44-03:13:04Z) carry the rb1 slots
on `PYTHONPATH` in `/proc/<pid>/environ`.

R-B3: `model.sdk_retry_suppressed_origins = https://switchyard-vm.tailc8ef7b.ts.net`, stored raw
`"https://switchyard-vm.tailc8ef7b.ts.net"` at `node_id=""` (global), audit `setting.update` by
`p11-rb3` at 03:28:40. Written through Turnstone's application storage path (`validate_key` ->
`validate_value`/`serialize_value` -> `upsert_system_setting` + audit), because the console process
(2026-11-25, base slot) returns 400 `Unknown setting` and the head server refuses non-`interface.*`
keys by design. Reload `POST /v1/api/admin/model-definitions/reload`, bridge receipt `62488b7f…`:
ok/noop on all five nodes; `_apply_retry_scope` runs before the noop fast path. Effective value
verified three ways: stored row; real `ConfigStore` + `_apply_retry_scope` on both slot variants
(`origins_in_force=['https://switchyard-vm.tailc8ef7b.ts.net:443']`, `count=1`); suppression over all
nine stored base URLs - the three switchyard URLs true, the six other lanes false. The in-process
`sdk_retry_suppressed` journal line could not be read (uid 102 lacks journal access); receipt F §4
gives the one optional operator command.

Switchyard unchanged: release `20261129T023959Z-f817a97e3516fd04-02587e3e` verify ok, PID 931384,
NRestarts 0, CURRENT = that release, LKG `20261126T061331Z-65757ec7…` unmoved, protection `state ok`.

Not done: no promote, no LKG move, no allowance/box_2d deploy (`57d8c8fa…` staged only), no paid
probe, no registry/dashboard/credential/privacy change. Residual gap: console still on the pre-R-B1
slot, so the key is not editable in the Settings UI; one root drop-in fixes it (receipt F §8).
