# Routing alignment and dashboard completion — 2026-11-30

Owner directive: issue #35 comment 7275591126. This is a continuation of the
routing objective, not a reopening of P11.

## Authoritative deployed state

The managed config-only release activated at 2026-11-30T10:35:15Z is
`20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5`, with:

* manifest sha256 `4bfdbfb52ee81bc1a1aef4c51d82faccbdd99021ec1547bdbcdaac2b8668cc64`
  (146,136 B),
* binary sha256 `57d8c8fa4747d3ef7bbe99f7d45b8602635cf21a3d22ec7f72f62cd116b5951d`
  (unchanged from the predecessor),
* capabilities sha256 `cdef48e80ac139291fd9cce3713e109f42e51a23d621fb22dda7b7ced79d032b`
  (unchanged),
* service `switchyard-neutral-green.service` MainPID 950309, NRestarts=0,
* immediate predecessor and rollback target
  `20261129T034225Z-57d8c8fa4747d3ef-02587e3e` (protected),
* `LAST-KNOWN-GOOD` unchanged at `20261126T061331Z-65757ec7aaa51166-737a6887`.

The release validator reported `candidate validates` and
`P9 PASS direct=56 qualified=56 failures=0`. The capability gate passed.
`/v1/models` reported 75 entries and 56 direct aliases after activation.

The exact build-source identity of binary `57d8c8fa…` is UNKNOWN: its
`release.json` records `attested: false` and
`attestation: deploy-without-source-commit`. An older binary `6a8209f9…` carries a
declared source commit `3d478f5b…`, but that does not prove this binary's build
parity.

## Effective topology from the deployed manifest

`smart-route` is an ordered grouped ladder at context 262,144:

1. `smart-gemini-chat`: 4-hydrogen → Gemini 3.8 → 3.6 → 3.5-lite → 3.1-lite.
2. `smart-openrouter-free`: ERNIE 5.5 Free → owner Particle 1 Free.
3. `smart-deepseek-flash`: DeepSeek Flash.
4. `smart-openrouter-paid`: Tencent HY4 Flash → GLM 5.3 Flash.

Both Gemini Lite models are restored to `smart-gemini-chat`; their
`smart-gemini-bounded` membership and `smart-nt` route are unchanged. Nemotron
3.5 Super VL has `groups=[]`, is absent from `smart-route` candidates, and keeps
its direct visual alias. Ultra stays direct-only, Ling retired, DeepSeek V4 Pro
excluded. The owner Particle target is `particle-ai/particle-1:free` on the owner
OpenRouter credential, with tools/reasoning declared and vision/video false in
the manifest. It is config-admitted, not runtime-qualified.

`ST_Route` remains a callable, non-advertised chat composite over `ST_Free`
(13 leaves, grouped `ST_OR_Free` + `ST_Gemini_Free`, adaptive ordering) and
`ST_Paid` (3 leaves). `ST_Gemini_Free` is an 8-leaf peer pool containing all
eight native Stephen Google chat aliases. Owner and Stephen credentials, quota
groups and capability lanes remain separate.

## Dashboard deliverable

The live Grafana dashboard was updated from V7.103/r108 to V7.104/r109 through
the existing bounded launcher with expected_version 108 CAS. The launcher wrote
backup `/var/log/turnstone-grafana/backups/turnstone-switchyard-v7-v108-20261130T110858Z.json`
and returned URL `/d/turnstone-switchyard-v7/switchyard-dashboard-v7-104`.

Panel 12008 is a new full-width visible table with the exact owner primary
columns `Client_Tier | Composite_Tier | Grouped_Tier | Direct_Tier` plus an
integrated native-target/context/account/order cell, capability/transport and
qualification columns. It contains 106 table rows generated from the parsed
deployed manifest, including every smart*/ST* chat path, typed decision lanes,
embedding/rerank/TTS/Live/music/robotics/transcription lanes, and both owner and
Stephen Google typed families. Panel 12001 remains the master direct-alias table;
12002–12007 carry superseded text as explicit history and current statements
above it.

Verifications:

* `scripts/economics/v7/revisions/v7_104.py --emit`: deterministic derived request
  sha256 `befeaa6b6a13c11656894fcb7b86920022a920ed2554d185b256507c05078e4e`.
* `scripts/economics/v7/verify_v7_104.py`: 106 rows, 7 aligned columns, required
  route/lane rows present; legacy `content` matches `options.content`.
* raw re-read version 109: document equals the write request except the
  server-stamped `version`; panel 12008 is 36,432 characters at y=448.
* `v7_104.py --verify`: title/version/table checks PASS on the stored document.
* The launcher's v108 backup's embedded `dashboard` equals the independently
  captured pre-write export byte-for-byte as parsed JSON.

Stored artifacts:

* `docs/evidence/p11/v7-rev109-server-export.json` (sha256 `ac8fddeb…`),
* `docs/evidence/p11/v7-104-write-request.json` (sha256 `befeaa6b…`),
* `docs/evidence/p11/routes-20261130-4bfdbfb5.toml`
  (sha256 `4bfdbfb5…`, identical to deployed manifest),
* `scripts/economics/v7/revisions/v7_104.py` and
  `scripts/economics/v7/verify_v7_104.py`.

V9 was not written in this pass. The owner directive names V9 corresponding
economic/account/topology deltas only; no verified V9 write payload was produced
yet, so no V9 claim is made.

## Genuinely unfinished items

1. **Nemotron premature completion root cause.** The immediate mitigation is
   deployed (Super VL removed from automatic agent pools, direct visual access
   retained), but the Nov29–30 task/session/routing evidence has not been
   correlated to a demonstrated request-shaping or client-finalization defect.
   Do not call the defect fixed.
2. **Particle-1 runtime qualification.** Config admission and key allowance are
   verified (`limit_remaining=90.673559022` on Stephen's OpenRouter key at
   measurement time; owner key entitlement was not probed in this pass). No
   free-only bounded runtime campaign was run. Runtime remains UNVERIFIED.
3. **Turnstone registry/client reconciliation.** The persistent registry is
   DB-backed in the Turnstone tree; no alias seed exists in the checkout.
   Direct alias/role metadata for owner Particle and the 10-leaf smart-route
   must be reconciled in the runtime DB or a separate explicit provisioning
   path; no false repository claim is made.
4. **Retry-contract status correction.** The retry programme is already deployed
   and closed (R-B1/B2/B3, R2 comment `7252031859`). Historical harness numbers
   are evidence only; do not restage, retest, redeploy or roll it back. The final
   receipt should state the closed status, not an activation hold.
5. **V9 topology/account delta.** Not written. Needs a separately verified
   payload and CAS write if still required.
6. **Visual rendering check of panel 12008.** Structural readback is proven;
   no browser screenshot was captured in this pass.
