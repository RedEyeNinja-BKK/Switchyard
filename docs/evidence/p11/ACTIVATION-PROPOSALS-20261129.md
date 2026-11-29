> **SUPERSEDED 2026-11-29 (review round B).** Use `ACTIVATION-PACKETS-20261129B.md`.
> Corrections: (A) the adapters forwarded `request.model` unvalidated, had no lane
> allowlist, read arbitrary paths, and clamped music duration; (B) deployment was not
> binary-only - the Turnstone runtime change is installed on **zero** of five servers,
> and a bare `rollback` targets LAST-KNOWN-GOOD, not the vision release; (C) the
> credential serves more than two repositories and the classic token's `repo` scope
> cannot be narrowed to them. Everything below is kept for the record and must not be
> executed as written.

# Activation proposals — 2026-11-29

Three proposals, one authorisation gate. **Nothing in this document has been
activated.** Each proposal states what would change, the exact command, and how
to reverse it. They are presented together because they share one host
(openclaw-vm), one router (switchyard-vm) and one operator decision point.

| # | Proposal | Changes | Reversible by | Authorisation |
|---|----------|---------|---------------|---------------|
| A | Register `st-google` plugin | 3 keys in `openclaw.json`, one gateway restart | removing the same 3 keys + restart | plugin registration — **not granted** |
| B | Two-step retry contract | Switchyard binary (manifest unchanged), then one Turnstone setting | Turnstone clear+reload, then explicit Switchyard rollback | retry-runtime activation — **not granted** |
| C | Rotate the previously embedded GitHub token | new PAT in the credential store, old PAT revoked | reissue (revocation is terminal) | token revocation — **not granted** |

Standing constraints honoured: no LKG promotion, no privacy work, no new
OpenRouter models, no unrelated routing change, no owner-credential crossover,
no further vision engineering.

---

## A. `st-google` — narrow registration

### A.1 What is deployed right now

The plugin source is committed (`agent-stack-private-development` `1aa7ced`) and
a copy sits on the OpenClaw host at
`/home/stephen/.openclaw/plugins/st-google/` — **inert**: it is not in
`plugins.load.paths`, not in `plugins.entries`, not in `plugins.allow`, and the
gateway has not been restarted since the copy was made. Nothing is advertised
and no capability is reachable.

Live state of the plugin directory was verified with `node -e` on the host
(Node v24.22.1): `index.js`, `package.json`, `openclaw.plugin.json`, `lib/{common,music,robotics,transcription,live}.js`.
No `node_modules`, no build step, no dependency outside `openclaw/plugin-sdk`.

### A.2 What was measured before proposing it

Executed through the plugin's own modules against the live router, as user
`stephen`, one call per capability:

| Capability | Lane | Result |
|---|---|---|
| transcription | `stephen-gemini-transcribe` | 249,672 B WAV in → `"Open Claw Gateway TTS delivery test through Stephen Google Freelan."` out, 3,755 ms |
| music | `stephen-gemini-music-lyria-realtime` | 8 s prompt → RIFF WAVE, 48 kHz, 2 ch, 16-bit, 768,044 B audio, 8,901 ms |
| robotics | `stephen-gemini-robotics-er-2-spatial` | 2,805,773 B photo → `count=1`, `{"point":[529,503],"label":"apple"}`, 16,077 ms |
| live | `stephen-gemini-live-3-8-flash` | dial → `ready`, `connected=true`; **no audio sent** |

All four are Stephen-keyed free-tier Google lanes already qualified in the
deployed manifest `02587e3e`. The plugin holds **no Google credential**: it
calls Switchyard, which binds `SWITCHYARD_GEMINI_STEPHEN_API_KEY` at the lane.
A refusal is surfaced with its class and the call ends — no vendor fallback.

### A.3 The exact change

The live `openclaw.json` organises plugins in three coordinated keys
(`plugins.load.paths`, `plugins.entries`, `plugins.allow`). Registration is
therefore three edits, and the allowlist is the real gate — `entries` alone does
not load anything:

```jsonc
// plugins.load.paths  (append one element)
"/home/stephen/.openclaw/plugins/st-google"

// plugins.entries     (add one object)
"st-google": { "enabled": true }

// plugins.allow       (append one element)
"st-google"
```

No `config` block is required: every default is a Switchyard capability id
(`stephen-gemini-transcribe`, `stephen-gemini-music-lyria-realtime`,
`stephen-gemini-robotics-er-2-spatial`), and the base URL defaults to
`https://switchyard-vm.tailc8ef7b.ts.net`. Optional overrides exist
(`transcriptionModel`, `musicModel`, `spatialModel`) but are unnecessary.

Live is **not** registered by this change: `api.registerRealtimeVoiceProvider`
is gated behind `ST_GOOGLE_ENABLE_LIVE=1`, deliberately absent. See A.6.

Mechanism, in order:

1. `config.get` — capture `payload.hash` and the three current values.
2. `config.patch` with `{raw, baseHash, replacePaths: ["plugins.load.paths","plugins.entries","plugins.allow"]}`
   — `replacePaths` is mandatory here: patch deep-merges and cannot append to
   an array without naming that array. Deep-merge also means the patch cannot
   *remove* a key, which is why rollback names the same three paths.
3. `config validate` against the installed schema.
4. Restart `openclaw-gateway.service` (config is read at start; no hot reload of
   the plugin load list).
5. Verify: `/v1/models` still returns 74 with default `ST_Free`; provider lists
   contain `switchyard-stephen` for media-understanding (audio) and
   music-generation; `oc-comfyninja`, `st-decisions`, `memory-core` and the TTS
   providers are unchanged.

### A.4 Blast radius

Additive only, but one class of change is worth naming precisely: adding a
media-understanding provider can alter *which* provider answers an audio
request if OpenClaw selects by declaration order rather than by explicit config.
The mitigation is to verify existing transcription behaviour with one call
before and after, and if a default shifts, pin the intended provider explicitly
rather than removing the new one.

Preserved by this change: TTS providers, ComfyNinja (`oc-comfyninja` for image,
video, music), `st-decisions`, `memory-core`, `active-memory`, the embedding
indexes, and every existing model binding. The plugin registers under its own
provider id `switchyard-stephen`, so it cannot shadow `comfyninja`.

### A.5 Rollback

Remove the same three values (`replacePaths` naming the same arrays), validate,
restart. If only the provider is unwanted, `plugins.entries["st-google"].enabled = false`
plus restart is enough — `allow` and `load.paths` may remain without loading it.

### A.6 Live integration plan (staged, not part of this registration)

Live is the only lane whose *host-side* contract is unproven. `lib/live.js`
implements the wire (setup frame, `realtimeInput.mediaChunks`, `audioStreamEnd`,
`serverContent.{inputTranscription,outputTranscription,audioChunks,turnComplete}`,
binary audio frames) and a dial was proven to connect. What has not been proven
against a real call is the bridge obligation set: barge-in ownership, playback
mark acknowledgement, tool-result continuation, and transcript snapshotting.

Proposed sequence, each step gated on the previous one passing:

1. Register transcription, music and robotics (this proposal).
2. Run Live in observe-only mode with `ST_GOOGLE_ENABLE_LIVE` still unset:
   drive `lib/live.js` directly against a recorded prompt, capture the full
   server frame stream, and assert transcript and audio arrive in order.
3. Prove barge-in and mark acknowledgement against a stub client that emits an
   interruption mid-utterance.
4. Only then register the voice provider, as one line, behind an explicit
   operator switch — never as a default.

---

## B. Two-step retry contract deployment

Full detail in `RETRY-CONTRACT-DEPLOY-PROPOSAL-20261129.md`; this section is the
authoritative version where the two disagree, because the rollback semantics
below were re-read from the installed script on 2026-11-29.

### B.1 Baseline being protected

| Item | Value |
|---|---|
| CURRENT | `20261128T200050Z-0222872abcaecff1-02587e3e` |
| binary | `0222872abcaecff13c50ad3cc5346ea4896269d559cb1cea88f32f6b44013bf0` (31,276,304 B) |
| manifest | `02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145` |
| source commit | `3f72ab74cc9a80f993b107f75a2ae5e7aec338fb` |
| LAST-KNOWN-GOOD | `20261126T061331Z-65757ec7aaa51166-737a6887` (**not this release**) |
| live PID / state | 920163 / active |

The vision correction is in this release and must survive: `crates/switchyard-runner/src/request_fit.rs`
is sha256 `e4bf5b1c…3d0f2`, **byte-identical** at `3f72ab74` (deployed) and
`3e97812` (candidate).

### B.2 Candidate identity

| Item | Value |
|---|---|
| source commit | `3e978123a0cc1e3e842a8b59d22de4b8f2184ec1` |
| binary | `f817a97e3516fd04c642435ad2005a4d8d2fba5357f6bef4f128ec5003c8c4de` (31,334,776 B) |
| routes.toml | `02587e3e…` — **byte-identical to live** |
| capabilities.json | `98f14ce622434e73121d52afa7735e56cd25ab739e3adde84c567354a388f861` |
| delta vs deployed | 26 files, +2222 / −65 |
| staged at | `/var/tmp/retry-combined-release/` (root 0600, `SHA256SUMS` all OK) |

Because the manifest is unchanged, this is a **binary-only** deploy: no route
table edit, no candidate list change, no capability widening, no quota or
credential change. `routes.toml` is passed to the deploy for identity, not
because it differs.

### B.3 Validation already performed (exit 0)

- `candidate validates: server OK: ST_Free, ST_Gemini_Free, ST_Paid, …`
- `P9 PASS direct=55 qualified=55 failures=0 manifest_sha256=02587e3e… checker_sha256=72838c34…`
- quota isolation: 72 counters opened read-write as `switchyard(999):switchyard(988)` over an isolated tmpfs — this is the safeguard that stops a validation run creating root-owned counters and bricking the next start.
- `release_validate.py` `19670d34…`, `capability_contract.py` `c489db7b…` — installed versions, unchanged.

### B.4 Why both halves, in this order

A 40-check harness ran the four combinations:

| Binary | Origin declared | Passed | Failure class |
|---|---|---|---|
| deployed | no | 34/40 | 6 Retry-After failures |
| candidate | no | 34/40 | suppression opt-in, harness dials an undeclared origin (by design) |
| candidate | yes | **40/40** | — |
| deployed | **yes** | **29/40** | suppression without a published wait turns a duplicate request into a bare failure |

The last row is the ordering constraint: **the declaration must never land on
the deployed binary.** Deployed is therefore not "safe with either", and the
Turnstone setting must be applied only after the candidate is CURRENT and
verified.

Evidence: `qualification/retry-stage-20261129/{results.json, results-fixed.json, harness.py, stub_scripted.py, mutate_cancel.py, mutate_render.py, test_retry_after_cancellation.py}`.

### B.5 Step 1 — Switchyard (binary only)

```bash
# on switchyard-vm, as root, from the staged directory
cd /var/tmp/retry-combined-release
/opt/switchyard/bin/activate-release.sh deploy \
  ./routes.toml  02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145 \
  ./switchyard-server f817a97e3516fd04c642435ad2005a4d8d2fba5357f6bef4f128ec5003c8c4de \
  --label retry-contract-3e97812 \
  --source-commit 3e978123a0cc1e3e842a8b59d22de4b8f2184ec1 \
  --source-branch HEAD \
  --capabilities ./capabilities.json
```

`--capability-approvals` is **not** passed: the manifest is unchanged, so no
capability id is added or widened (P9 55/55/0 confirms). If the gate reports a
new capability, the deploy refuses before changing anything (exit 1) and the
step is re-planned rather than forced.

Post-step verification: new PID, `CURRENT` names the candidate release,
`verify` re-checks the stored bytes, live `routes.toml` still `02587e3e…`,
P9 re-run green, and one ordinary request served.

**Do not pass `--promote`.** Promotion moves LAST-KNOWN-GOOD onto the candidate
and would leave the vision release with no rollback path from LKG.

### B.6 Step 2 — Turnstone (one setting, then reload)

Setting: `model.sdk_retry_suppressed_origins` in section `model`, default `""`.

Value: `https://switchyard-vm.tailc8ef7b.ts.net`

That exact origin — not bare `switchyard-vm` and not `:4000` — because the
registry's own evidence has **86** model-definition rows at
`https://switchyard-vm.tailc8ef7b.ts.net` and **0** at `:4000`. A bare host
matches only `https://host:443` / `http://host:80`; the router is dialled on 443.

Mechanism: write the setting, then `POST /v1/api/admin/model-definitions/reload`
(the write does not fan out to nodes by itself). Boot also applies it, and the
same path is used at reload, so there is a single apply point.

Verification: logs carry `sdk_retry_suppressed` with `origins=` and `count=`;
then re-run the 40-check harness against the live pair and require 40/40.

### B.7 Rollback — order is the reverse of deployment

Switchyard's `rollback` verb **restores a stored release and restarts**, and it
**defaults to LAST-KNOWN-GOOD**, which is `20261126T061331Z-65757ec7…`, *not* the
vision release. A bare `rollback` therefore overshoots by two releases and drops
the vision fix. The identity must be named explicitly.

```bash
# 1. Turnstone first: clear the setting, then reload
#    model.sdk_retry_suppressed_origins = ""   ->  POST /v1/api/admin/model-definitions/reload

# 2. Then Switchyard, naming the vision release explicitly
/opt/switchyard/bin/activate-release.sh rollback 20261128T200050Z-0222872abcaecff1-02587e3e
```

Reverse order matters for the same reason as deployment: clearing the setting
before restoring the binary avoids leaving a suppression declaration pointed at
a binary that has no compensating wait semantics.

Exit codes: 0 ok, 1 refused before changing anything, 3 activation failed and the
previous release was restored **and verified running**, 4 restore could not be
verified — manual attention.

---

## C. Credential-free remote and token rotation

Detail and the operator runbook: `TOKEN-ROTATION-PLAN-20261129.md`.

### C.1 Verified state — remediation of the remote is complete

- Scanned every build worktree (`/mnt/turnstone-build-ssd/w-*`, 15 trees).
  **No `.git/config` contains embedded userinfo** (`https://user:secret@github.com`)
  anywhere; **no `remote.origin.pushurl` is set** in any tree.
- All Switchyard trees resolve to `https://github.com/RedEyeNinja-BKK/Switchyard.git`;
  the one gpu-resource-switcher tree to its own repo; `w-hist-int` has no remote.
- `.git` metadata of the affected tree was re-scanned after rewriting the URL:
  clean.
- The token was never committed: it lived in a local `.git/config` remote URL,
  which is not versioned, and no push used it in a form that records it in
  history.

### C.2 Exposure assessment

| Question | Answer |
|---|---|
| Where | `remote.origin.url` in the affected worktree's `.git/config` |
| Persisted in git history? | No — `.git/config` is not tracked |
| Published anywhere? | No |
| Readable by | any local account able to read the worktree's `.git/config` |
| Current state of the token | **still valid; not revoked** |

### C.3 Rotation plan (awaiting authorisation)

The stored credential is `/srv/turnstone/credentials/github/classic.pat`
(`0640 root:turnstone`, 40 B — a classic `ghp_…` token), with
`fine-grained.pat` (`0640 root:turnstone`, 93 B) beside it.

1. Owner issues a replacement token (classic or fine-grained) with the same
   scopes: `repo` (contents + pull requests) for the two RedEyeNinja-BKK repos.
2. Replace the file contents in place, preserving `0640 root:turnstone`; do not
   create a second file and do not widen the mode. Record the new file's sha256
   (never the token itself).
3. Verify with `git ls-remote` and one `git push --dry-run` from a worktree, token
   supplied via a one-shot env-expanded URL, never as a literal argument.
4. Re-scan all worktrees for userinfo after the change.
5. **Then** revoke the old token in GitHub settings. Revocation is terminal and
   must follow a verified replacement, not precede it.
6. Confirm no running process still carries the old value (`/proc/*/environ`
   sweep for the old prefix's first 8 characters, value never printed).

No step of this plan has been executed. Step 5 in particular is the irreversible
one and is the specific item awaiting authorisation.

---

## Authorisation summary

| Item | Status |
|---|---|
| A — plugin registration | proposed, inert copy staged on host, not registered |
| B1 — Switchyard binary deploy | validated, staged, not activated |
| B2 — Turnstone origin setting | value derived and evidenced, not written |
| C — remote sanitisation | **done** |
| C — token rotation/revocation | planned, not executed |

One decision per row, or one decision covering all four open rows.
