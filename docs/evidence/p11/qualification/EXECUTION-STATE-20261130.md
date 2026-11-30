# EXECUTION STATE — 2026-11-30 routing alignment (compaction-safe)

This is a work-state record, not a plan. Production routing config was actually activated.

## Completed and verified

### Managed config-only release — ACTIVE

Owner directive: Issue #35 comment 7275591126. Baseline was
`20261129T034225Z-57d8c8fa4747d3ef-02587e3e`, manifest `02587e3e…`, caps `cdef48e8…`.
Actual pre-release read confirmed that baseline (readlink + release.json).

Candidate generation scripts (on switchyard-vm, run with `sudo -n python3`):

* `/var/tmp/build_topology_st_1130.py` → `/var/tmp/routes.st-1130.toml`
* `/var/tmp/build_topology_1130.py` → `/var/tmp/routes.combined-1130.toml` (reads the ST candidate, adds owner smart-route changes)
* Final candidate copied to `/var/tmp/rel-1130/manifest.toml`; sha256
  `4bfdbfb52ee81bc1a1aef4c51d82faccbdd99021ec1547bdbcdaac2b8668cc64`.
* Binary unchanged: `/var/tmp/rel-1130/switchyard-server` sha256
  `57d8c8fa4747d3ef7bbe99f7d45b8602635cf21a3d22ec7f72f62cd116b5951d`.
* Capabilities unchanged: `/var/tmp/rel-1130/capabilities.json` sha256
  `cdef48e80ac139291fd9cce3713e109f42e51a23d621fb22dda7b7ced79d032b`.

Validation actually run:

```
sudo -n /opt/switchyard/bin/release_validate.py --binary /var/lib/switchyard/releases/CURRENT/switchyard-server \
  --manifest /var/tmp/routes.combined-1130.toml \
  --env-file /etc/switchyard/secrets/providers.env \
  --env-file /var/lib/switchyard/oauth/switchyard-openai.env \
  --env-file /etc/switchyard-gemini-secrets/gemini.env \
  --env-file /etc/switchyard-gemini-secrets/stephen.env
```

Result: `candidate validates`, `P9 PASS direct=56 qualified=56 failures=0`, quota state isolated.
Predecessor `20261129T034225Z-…` confirmed already protected.

Activation actually run:

```
sudo -n /opt/switchyard/bin/activate-release.sh deploy \
  /var/tmp/rel-1130/manifest.toml 4bfdbfb5… \
  /var/tmp/rel-1130/switchyard-server 57d8c8fa… \
  --capabilities /var/tmp/rel-1130/capabilities.json \
  --label routing-alignment-20261130
```

Output: `ACTIVATION COMPLETE` at `2026-11-30T10:35:15Z`.
Release: `20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5`.
Service `switchyard-neutral-green.service` MainPID `950309`, NRestarts=0.
`CURRENT` → new release; `LAST-KNOWN-GOOD` still `20261126T061331Z-…737a6887`
(not promoted). Rollback target remains the protected immediate predecessor
`20261129T034225Z-…-02587e3e`.
Live `/v1/models`: 75 entries. Direct alias census: 56.

Applied topology:

* `ST_Free`: 13 legs, `selection=grouped`, `group_ordering=adaptive`:
  ernie, nemotron-3.5-super-vl, flint, dots, stephen-particle,
  then 8 native Google (hydrogen, 3.8, 3.6, 3.5-lite, 3.1-lite, 3-flash, gemma-26b, gemma-31b).
* `ST_Gemini_Free`: 8 legs, peer selection; all 8 native Google targets carry `ST_Gemini_Free`.
* `ST_Paid`: 3 legs (deepseek-1017, glm-5.3, hy4).
* `smart-route`: 10 legs, ordered groups:
  hydrogen, 3.8, 3.6, **3.5-lite**, **3.1-lite**, ernie, **owner Particle**, deepseek-flash, hy4, glm.
  Both Lite models restored only to `smart-gemini-chat`; `smart-nt` membership unchanged except
  the two Lite targets already had `smart-gemini-bounded` before this change.
* Owner Particle: new target/alias `openrouter-particle-1-free` /
  `direct-openrouter-particle-1-free`, client `openrouter_free` (owner key), exact slug
  `particle-ai/particle-1:free`, capability facts copied from the proven Stephen target
  (text/tools/reasoning only, vision=false, video=false), P9 PASS.
* Nemotron 3.5 Super VL: removed from `smart-openrouter-free` group and from `smart-route`
  candidates; target `groups=[]`; direct visual alias retained. `smart-route` video claim set
  false because no video-capable target remains in that grouped route. This is the immediate
  mitigation for premature agent-loop termination; root cause investigation remains open.

## Stephen allowance — measured

`SWITCHYARD_STEPHEN_OPENROUTER_API_KEY` is in `/etc/switchyard/secrets/providers.env`
(NOT stephen.env). `GET https://openrouter.ai/api/v1/key` returned:
`usage 9.326440978`, `limit 100`, `limit_remaining 90.673559022`, `is_free_tier false`.
Credential available. No Particle runtime campaign has been run yet.

## Build provenance — measured

For binary `6a8209f9…` (older release) attested source commit is
`3d478f5b0e124b14db70b2d8f2dbcb4d69456579` with `attested: true`,
`attestation: declared-at-deploy`, `basis: build-session` in
`/var/lib/switchyard/releases/20261127T223854Z-6a8209f97101563b-ead40bb6/release.json`.
The release note explicitly says this does NOT claim reproducible build parity.

For the current binary `57d8c8fa…`, `release.json` shows `source_commit: ""`,
`attested: false`, `attestation: deploy-without-source-commit`. So exact build-source identity
for `57d8c8fa…` remains unproven; do not claim it.

## Existing retry staging evidence (already done, do not redo)

`docs/evidence/p11/qualification/retry-stage-20261129/` contains the self-contained harness.
`results-fixed.json`: 48/48 checks PASS on binary `f403ef48…`; pre-fix control
`results-prefix.json` 45/48 with exactly A4/G2/K3 (forwarding assertions) failing.
Covers upstream 429 forwarding, 5 s cooldown, minute window, SDK replay, cancellation,
tool replay. Do not repeat this campaign.

## Remaining authorized work, in order

1. **V7/V9 dashboard**: live V7.103 gen108 has 57 panels, no complete hierarchy table.
   Add the owner-specified four-column table
   `Client_Tier | Composite_Tier | Grouped_Tier | Direct_Tier` for every smart*/ST* route and leaf,
   using the actual CURRENT manifest `/var/lib/switchyard/releases/CURRENT/routes.toml` and
   `/v1/models` 75-entry census. Publish through CAS with backup and raw readback. V9 only topology deltas.
   Grafana launcher is on turnstone-vm:
   `/opt/turnstone-integrations/grafana-readonly/launch-grafana-readonly.sh` with JSON on stdin;
   `dashboard` needs `{"uid":"turnstone-switchyard-v7","raw":true}`;
   `dashboard-write` needs `folder_uid:null`, expected_version CAS, `options.content` and legacy `content`.
2. **Turnstone registry/client reconciliation**: expose the new owner Particle alias and the
   10-leg smart-route; ensure Lite role/context metadata matches; keep ordinary selection
   `smart-nt -> smart-route -> smart`.
3. **Agent-loop root cause**: correlate Nov29–30 logs for the exact selected target and stop
   boundary. Existing direct-only mitigation is already active; do not declare the defect fixed.
4. **Particle runtime qualification**: Stephen allowance is available; use the pinned fixtures in
   `docs/evidence/p11/qualification/fixtures` and `verify.py`; no admission.
5. **SDK retry scoping**: correct `e78ed9d` so `max_retries=0` applies only to Switchyard-facing
   OpenAI-family clients (inspect `create_client` provider/base_url identity paths), preserving
   unrelated OpenAI/OpenRouter behaviour. Then rerun the narrow regression tests.
6. **Consolidated evidence** and repository commit for the routing release.

## Constraints

No LKG promotion (not done). No retry-contract production activation (not done). No automatic
Particle admission (not done). No owner Lite readmission into smart-nt (not done). No privacy work,
no new infrastructure, no broad upstream upgrade.
