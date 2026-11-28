# Activation packets — 2026-11-29 (revision B, review corrections applied)

Supersedes `ACTIVATION-PROPOSALS-20261129.md`. That document's A-section design, its
B-section ordering and its C-section repository list were all wrong in ways this revision
corrects; the older file is marked superseded rather than edited.

Nothing here is activated, registered, revoked or deployed. Every command is written to be
copied by an operator, not run by the agent.

## Approval rows

| Row | Item | Type | Reversible by | Status |
|---|---|---|---|---|
| **R-A1** | Register `st-google` (3 keys + restart) | additive config | remove the same 3 keys + restart | **executed, verified** — see A.8 |
| **R-B1** | Turnstone runtime overlay (5 servers, 2 base slots) | code | `rb1-runtime.sh --rollback`, restart | **staged + verified**, awaiting authorisation |
| **R-B2** | Switchyard binary deploy `3e97812` | binary swap | `rollback 20261128T200050Z-0222872abcaecff1-02587e3e` | proposed |
| **R-B3** | Turnstone setting `model.sdk_retry_suppressed_origins` | one setting + reload | clear setting + reload | proposed, blocked on R-B1+R-B2 |
| **R-C1** | Install least-privilege fine-grained PAT | credential replace | restore prior file bytes | proposed |
| **R-C2** | Revoke the current classic PAT | **terminal** | none | **separately authorised, last** |

---

# A. `st-google` registration

## A.1 What changed since the proposal

The reviewer's seven defects are fixed in the source and covered by tests. Each row names the
defect, the fix, and the control that fails if the fix is removed.

| Defect | Fix | Control |
|---|---|---|
| `request.model ?? model` forwarded any id | `lib/policy.js`: per-lane allowlist, checked at the adapter boundary | 5 policy tests; mutation 2 |
| CONFIG env overrides unconstrained | `configuredLane()` validates at **load**; a bad override refuses registration | `configured lane fails closed at load` |
| Robotics read arbitrary absolute path before size/MIME | reads through `context.fsPolicy`, canonical path, containment, regular file, bounded read, magic sniff | 5 robotics tests; mutation 3 |
| Adapter limits disagreed with lane limits | audio 15 MiB / 300 s, image 8 MiB, music 1..120 s | oversized / too-long tests |
| Music clamped the requested duration | refuses out-of-range; reports **measured** duration, not requested | 2 music tests; mutations 4, 5 |
| Music had no connect deadline | 15 s connect deadline, cleared on open | `music abandons a socket that never opens` |
| Tool name mismatch (`stephen_spatial` vs `google_spatial_reason`) | one name, no registerTool override | `contract.mjs` asserts `google_spatial_reason` |

Two further corrections came from reading the installed contract rather than the types alone:

- **The keyed path would have been skipped.** For `capability === "audio"`, the host checks
  `hasProviderAuthAvailable` unless the provider implements `transcribeAudioWithContext`. A
  provider holding no Google key therefore implements the **context** form, which the host
  calls without credential resolution (verified in `runner.entries`, the `if (provider.
  transcribeAudioWithContext)` branch). Both forms are present; both enforce the same policy.
- **`autoPriority` is deliberately unset**, so registering does not promote this provider above
  an existing audio provider.

## A.2 Exact staged identities

Source tree `integrations/openclaw-st-google/` (committed at the hash recorded in the ledger),
host copy `/home/stephen/.openclaw/plugins/st-google/`, **parity verified file by file**:

```
de150eea80b0d803ed7bf0ec23e2d437c91f0ee4e243fda2a5fdf2c8dc304f3b  index.js
483cd2cae86d054e07f8ae6a8f4c8564d4ed6d9a919c6a648405283a77293754  package.json
5729182b0d1a83dcb0826bca14af189203eb623a8c98211e29a1a3a2aff85f85  openclaw.plugin.json
a1102a95d2bea193a4791e15208f00ce705d42ec79a5711a09d65b8683191fc0  lib/common.js
5aeb86380596fc65f4147880a41ed5e6173baad2565826070913d2610f8e7eef  lib/live.js
52e9308e15290be702578960d451112db020a3b5f17e69af55ad3bcfeee0ab98  lib/music.js
65e0f4d0af5e077644aeaf0cce8c8998ce112fbce6c5345d02669fc4e0379d72  lib/policy.js
8618ad63b55c814dadfa56a6c98b8995fe3c3868cb6cad3184c984fbbff8d990  lib/robotics.js
5b4ac6250f87381a798872619063224e57b26f552b1aa7685952e6568b4fa54e  lib/transcription.js
```

On the OpenClaw host: node v24.22.1, OpenClaw 2026.10.7 (`/home/stephen/.npm-global/lib/node_modules/openclaw`),
gateway `openclaw-gateway.service` active (PID 352440, user unit), no build step, no dependencies
beyond `openclaw/plugin-sdk`.

## A.3 Verification performed (no provider spend)

- **Unit + negative controls:** `node --test test/policy.test.mjs` → **22/22 pass**.
- **Mutation controls:** `test/mutate.py` → **5/5 killed**, baseline green first.
  ```
  lane allowlist disabled                KILLED
  transcription forwards request.model   KILLED
  robotics containment disabled          KILLED
  music duration clamped instead of refused  KILLED
  music reports requested seconds        KILLED
  ```
- **Registration contract:** `test/contract.mjs` imports the *installed*
  `openclaw/plugin-sdk/plugin-entry` and calls `register()` with a recording api:
  ```
  media-understanding  switchyard-stephen  capabilities ["audio"]  autoPriority null
                       callbacks [transcribeAudio, transcribeAudioWithContext]
  music-generation     switchyard-stephen  defaultModel stephen-gemini-music-lyria-realtime
  tool                 google_spatial_reason (registeredAs null, parameters+execute)
  live                 — none registered (ST_GOOGLE_ENABLE_LIVE unset)
  problems: []
  ```

## A.4 Pre-activation state to pin (measured)

Captured so the change can be compared against it, not repaired after it:

| Item | Value |
|---|---|
| `openclaw.json` sha256 | `d39ee797b8cfcc02d95eda22315841a21b4114b3ef546fc77a367ebac8b2627b` |
| `plugins.load.paths` | `oc-comfyninja`, `st-decisions` |
| `plugins.allow` | device-pair, discord, kimi, memory-core, telegram, admin-http-rpc, oc-comfyninja, st-decisions, active-memory |
| `plugins.entries` | active-memory, admin-http-rpc, device-pair, discord, kimi, memory-core, oc-comfyninja, st-decisions |
| `oc-comfyninja` | enabled true |
| `tools.media` | `{}` — **no** media provider configured |
| `tools.fs` | `{"workspaceOnly": true}` |

`tools.media` being empty is the reason A.6 must measure rather than assume: today no media
attachment is routed to a specialist provider at all, so registering one adds a candidate the
host will select by its own ordering. The pin is the observed serving provider per modality,
before and after — not a config field that does not exist.

## A.5 The change

```jsonc
// plugins.load.paths  += "/home/stephen/.openclaw/plugins/st-google"
// plugins.entries     += "st-google": { "enabled": true }
// plugins.allow       += "st-google"
```

Three keys, because the live config keeps them coordinated and `allow` is the real gate.
Applied as: `config.get` (capture `payload.hash`) → `config.patch {raw, baseHash,
replacePaths: ["plugins.load.paths","plugins.entries","plugins.allow"]}` → `config validate`
→ one gateway restart. `replacePaths` is mandatory: patch deep-merges and cannot append to an
array without naming it.

Backup before the write (operator, root):
```bash
install -m 0400 -o root -g root \
  /home/stephen/.openclaw/openclaw.json \
  /var/lib/openclaw-reliability-20261129/openclaw.json.pre-R-A1
sha256sum /var/lib/openclaw-reliability-20261129/openclaw.json.pre-R-A1   # expect d39ee797…
```

Rollback: the same `replacePaths` patch removing the three values, `config validate`, restart;
or restore the backup file and restart. Either path restores the sha256 above.

## A.6 Agent-level test plan (after registration, before declaring done)

1. Restart and confirm the gateway starts clean; `/v1/models` unchanged (74, default `ST_Free`).
2. Confirm `oc-comfyninja`, `st-decisions`, `memory-core`, `active-memory` still enabled and
   their tools still listed.
3. **Audio modality:** send one WAV caption/voice note and record which provider served it. If
   it is not `switchyard-stephen`, that is the measured default and must be stated, not
   "repaired" by removing the existing provider.
4. Ask the agent to call `google_spatial_reason` on a PNG inside the workspace → expect items.
   Then ask it to call it on `/etc/hostname` → expect `outside-workspace`/`no policy`, no call.
5. Ask for 30 s of music → confirm returned file duration is reported as measured, and that a
   300 s request is **refused** rather than shortened.
6. Confirm TTS, ComfyNinja image/video/music and the `ST_Embed` memory binding are unchanged.

## A.7 Not in scope

Live remains disabled (`ST_GOOGLE_ENABLE_LIVE` unset; `registerRealtimeVoiceProvider` not
reached). No new provider beyond the one Stephen-keyed Google adapter. No privacy change.

## A.8 Execution record — R-A1 (2026-11-28T22:45Z → 22:57Z)

Applied exactly as A.5 describes: `config.get` → `config.patch {raw, baseHash, replacePaths}`
on the three keys → hot reload → restart. Nothing else was written.

| Item | Value |
|---|---|
| pre-change config sha256 | `d39ee797b8cfcc02…` |
| pre-change gateway hash | `hmac-sha256:v1:yW_r1jeAyEVdjAZJIZKwqLthPhovWSekjbyDbT8vSDg` |
| patch id | `a76f15cb-c7bf-4cdb-b788-8f7228c1203c` |
| post-change gateway hash | `hmac-sha256:v1:jTUkTNLD4AZwZgwBsB5aoL4zUHQqOn1cpjl6og0ay1Q` |
| backup | `/home/stephen/.openclaw/openclaw.json.pre-ra1-20261128T224521Z` |
| structural diff | **3 differences only** — `plugins.entries.st-google` added, `plugins.allow` += `st-google`, `plugins.load.paths` += the plugin dir |

The backup lives under `/home/stephen/.openclaw/`, not the root-owned
`/var/lib/openclaw-reliability-20261129/` path predicted in A.5, because the write was made by
the gateway through its own client on loopback rather than by a root-installed file. It was
taken on the same channel immediately before the patch and is owned `stephen` (the gateway's
own user), which is the identity that must be able to restore it.

### Two defects found at first load, fixed, re-verified

**1. `contracts.tools` was not declared — the agent tool silently vanished.**

```
[plugins] plugin must declare contracts.tools before registering agent tools
        (plugin=st-google, source=/home/stephen/.openclaw/plugins/st-google/index.js)
```

The manifest declared `mediaUnderstandingProviders` and `musicGenerationProviders` but not
`tools`. OpenClaw 2026.10.7 checks the declaration before admitting the factory
(`registry-BwDJiK-z.mjs:2712`), reports a **log line only**, and still lists the plugin as
loaded — so the plugin passed every load-level check while one of its three capabilities did
not exist.

**2. The entry's own `contracts` block was inert — the decoy that produced defect 1.**

`definePluginEntry()` destructures a fixed key set
(`id, name, description, kind, configSchema, reload, nodeHostCommands, securityAuditCollectors,
register`) and **silently drops** everything else, including `contracts`. The host authorises
registrations from the manifest alone. `index.js` carried a `contracts` object that was never
read: it read as the declaration, the manifest was copied from it minus `tools`, and only the
manifest was enforced.

Fix: `contracts.tools: ["google_spatial_reason"]` in `openclaw.plugin.json`; the inert block in
`index.js` removed and replaced with a comment naming the manifest as the only authority.

### Verification after the fix

| Check | Result |
|---|---|
| `test/contract.mjs` (real `openclaw/plugin-sdk`, node v24.22.1) | 0 problems — 1 media provider, 1 music provider, 1 tool `google_spatial_reason`, Live not registered |
| negative control M1: manifest with `contracts.tools` removed | exit 1 — `tool google_spatial_reason registers but contracts.tools does not declare it` **and** `contracts.tools declares 0 name(s), register() has 1 tool(s)` |
| `node --test test/policy.test.mjs` | 22/22 pass |
| `openclaw plugins list --json` → st-google | `status: loaded`; `contracts.tools: ["google_spatial_reason"]`; **`toolNames: ["google_spatial_reason"]`** (populated only after the declaration check passes and the factory is admitted) |
| journal since boot | **0** registration errors / `must declare` / plugin failures |
| `openclaw capability audio providers` | `switchyard-stephen` — `available: true`, `defaultModels.audio = stephen-gemini-transcribe` |
| gateway | `active`, MainPID `455293`, `2026-11-28 22:57:16 UTC`, 10 plugins |

The music provider is registered from the same declared contract and produced no error, but the
CLI exposes no music-provider listing, so its registration is evidenced by the load (no error)
rather than by a positive surface.

### Artifact identity as deployed

```
23cc2c2aa90f7cba5625726e919720a32b5d96758d64e45f28ff2d4c5b32b455  index.js
e73949477022944b0f6f73fcc1fcbb5ee7157f65dbdb29a865e1c6f8488c9b1b  openclaw.plugin.json
91587fdf41248dcd1c2b1f3551277d7c7ddd5b25cb15d379c7c70674d6070b4f  test/contract.mjs
7c5b4850da6674fbb973a916c9ed316a59a321c895dda8b43701bbd0192daa61  test/policy.test.mjs
a1102a95d2bea193a4791e15208f00ce705d42ec79a5711a09d65b8683191fc0  lib/common.js
5aeb86380596fc65f4147880a41ed5e6173baad2565826070913d2610f8e7eef  lib/live.js
52e9308e15290be702578960d451112db020a3b5f17e69af55ad3bcfeee0ab98  lib/music.js
65e0f4d0af5e077644aeaf0cce8c8998ce112fbce6c5345d02669fc4e0379d72  lib/policy.js
8618ad63b55c814dadfa56a6c98b8995fe3c3868cb6cad3184c984fbbff8d990  lib/robotics.js
5b4ac6250f87381a798872619063224e57b26f552b1aa7685952e6568b4fa54e  lib/transcription.js
```

### A.6 results (measured 2026-11-29)

A.6 items 2–6 are executed; full numbers in `A6-BEHAVIOURAL-TESTS-20261129.md`.

| A.6 step | Outcome |
|---|---|
| 2. other plugins still enabled and listing | pass — `oc-comfyninja` enabled with image / music / video providers, tools listed |
| 3. which provider serves audio | `tools.media` is `{}`, so none is selected; an unselected run would have used the only configured provider (`openai`). The lane was named explicitly; no paid run was made |
| 4a. in-workspace PNG | pass — `point` 3 items / 7,251 ms; `trajectory` 3 steps / 14,628 ms |
| 4b. `/etc/hostname` and a symlink to it | pass — `outside-workspace` on the canonical path; no call; also `no-fs-policy` with no context |
| 4c. task `boxes` | **fail (router)** — 502 `spatial_contract_error`, item 0 carries `box_2d` which the task does not define |
| 5. 30 s music / 300 s request | pass — 5,760,044 B = 30.000 s; 300 s, 121 s, 0 s refused with a named reason, not shortened; 12.5 s refused as non-integer |
| 6. TTS / ComfyNinja / `ST_Embed` | pass — `openai` still the selected TTS provider, `ST_Embed` configured, `ST_Route` present in catalogue and allowlist |
| transcription | pass twice — TTS wav → `stephen-gemini-transcribe` returned the identical sentence (1,522 ms on the router; same via `infer audio transcribe`) |
| Live | still not registered — `ST_GOOGLE_ENABLE_LIVE` absent from gateway PID 455293's environ; `st-google` exposes no realtime-voice capability |

One finding leaves this workstream: `spatial_contract_error` on the `boxes` task belongs to the
router's spatial contract, not the plugin.

### What remains unmeasured

Nothing in A.6 remains. The open item is the `boxes` contract defect, which is routing-side.
Agent-turn behaviour of these capabilities stays unmeasurable until a Stephen free lane can
admit an OpenClaw turn.


---

# B. Retry contract — Turnstone runtime + Switchyard binary

## B.1 The gap the review identified, confirmed

**The Turnstone runtime change is installed on zero of the five servers.**

| Evidence | Result |
|---|---|
| `grep -rl sdk_retry_suppressed_origins /opt/turnstone-overlays/*/` | **0 files, 21 slots** |
| Servers | `turnstone-server` (head, `:8080`) + `turnstone-node@2..5` (`:8082`–`:8085`) |
| Head, node2, node4 PYTHONPATH | `turnstone-v1.9.4-5776e0453a8cab67` |
| node3, node5 PYTHONPATH | `turnstone-v1.9.4-bd249efb662dca89` |

So writing the setting today would be a row in `system_settings` that no process reads. The
review's "critical missing step" is correct, and B2 alone cannot deliver the contract.

The two live slots differ by exactly one file — `turnstone/core/session.py`
(`bd249efb` = `5776e045` + history-boundary patch, per its `PATCH-NOTE.json`, sha
`62792ba964389f49…`). A coordinated install therefore needs two new slots, not one.

## B.2 What the runtime change is, precisely

Against the deployed slot, the feature is four paths:

```
turnstone/core/providers/_retry_scope.py      (added)
turnstone/core/providers/__init__.py          (import + registration)
turnstone/core/settings_registry.py           (setting declaration)
turnstone/server.py                           (apply at boot, and in the reload path)
```

They **cannot be copied wholesale** from the source tree: the deployed slot carries changes the
source tree lacks (`model.openai_oauth_store` in `settings_registry.py`; a `workspace_id`
parameter in `providers/__init__.py`). Copying files would delete them. The packet is therefore
an **anchored patch applied to the deployed bytes** — insert-only, with the deployed file
hashed before and after and the patch refused if the anchor is absent.

## B.3 Switchyard side — published and read back

The reviewer's `422` is resolved: the combined commit is now on the remote.

| Item | Value |
|---|---|
| branch | `feat/retry-contract-combined-20261129` |
| head (read back from API) | `3e978123a0cc1e3e842a8b59d22de4b8f2184ec1` |
| compare vs `3f72ab74…` | ahead_by 5, **26 files, +2222 / −65** |
| binary | `f817a97e3516fd04c642435ad2005a4d8d2fba5357f6bef4f128ec5003c8c4de` (31,334,776 B) |
| `routes.toml` | `02587e3e…` — **byte-identical to production** |
| `capabilities.json` | `98f14ce622434e73121d52afa7735e56cd25ab739e3adde84c567354a388f861` |
| `release_validate.py` / `capability_contract.py` | `19670d34…` / `c489db7b…` (installed, unchanged) |

**Vision preserved:** `crates/switchyard-runner/src/request_fit.rs` is sha256
`e4bf5b1cc8e6723edfba1db4…` at **both** `3f72ab74` (deployed) and `3e97812` (candidate); the
diff for that path is empty.

**Retry contract elements covered by the harness** (upstream #1323): upstream `Retry-After`
is parsed and honoured locally; the wait is rendered to the client on the wire; SDK retry is
suppressed only for declared origins; cancellation during the wait is safe.

## B.4 Admin access — established before B1, as required

The previous blocker is resolved, and the recorded invocation was wrong.

| Step | Result |
|---|---|
| `sudo -n -l` | self-admin launcher granted `NOPASSWD` |
| Launcher with `""` argument | `sudo: a password is required` — **grant does not match an empty arg** |
| Launcher with **no argument** | matches; MCP `initialize` + `tools/list` succeed |
| Tools | `turnstone_api_read`, `turnstone_api_change`; targets console, head, worker_2..worker_5 |
| Authenticated read | `GET /v1/api/admin/model-definitions` on **console** → **HTTP 200** |

Two corrections for the record: the grant matches a **zero-argument** invocation (the sudoers
`""` denotes no argument, not an empty one), and the admin model-definition routes live on the
**console** spec, not on head (head answers 404 for them).

## B.5 Order of operations (each step gated on the previous)

1. **R-B1 — runtime first, setting empty.** Install the two staged slots (`B.10`), verify by
   import + manifest, then re-point the five units and restart. The setting is **absent**
   throughout.
2. **Verify R-B1.** All five servers report the new slot; `settings_registry` exposes the key;
   a read of the effective config shows the origin list empty; no node logs
   `sdk_retry_suppressed` yet.
3. **R-B2 — Switchyard binary.** `activate-release.sh deploy` with the positional form only.
4. **Verify R-B2.** New PID, CURRENT names the new release, `verify` re-checks stored bytes,
   live `routes.toml` still `02587e3e…`, P9 green, one ordinary request served.
5. **R-B3 — setting, only now.** Write
   `model.sdk_retry_suppressed_origins = https://switchyard-vm.tailc8ef7b.ts.net`, then
   `POST /v1/api/admin/model-definitions/reload` on **all five** targets (a write does not fan
   out by itself; the Discord channel also caches `/v1/models` for 30 s).
6. **Verify R-B3.** Logs carry `sdk_retry_suppressed origins=… count=…` on each node; the
   paired harness passes 40/40 against the live pair.

Why this order and not the reverse: the 2×2 measured that the declaration on the **deployed**
binary scores 29/40 — worse than 34/40 without it. Suppression without the candidate's
published-wait handling converts a duplicate request into a bare failure.

## B.6 Step 1 (Switchyard) — exact command

```bash
cd /var/tmp/retry-combined-release        # staged, SHA256SUMS verified
/opt/switchyard/bin/activate-release.sh deploy \
  ./routes.toml       02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145 \
  ./switchyard-server f817a97e3516fd04c642435ad2005a4d8d2fba5357f6bef4f128ec5003c8c4de \
  --label retry-contract-3e97812 \
  --source-commit 3e978123a0cc1e3e842a8b59d22de4b8f2184ec1 \
  --source-branch feat/retry-contract-combined-20261129 \
  --capabilities ./capabilities.json
```

- Positional `deploy` form only — the documented one.
- `--source-branch` names the real branch, not an ambiguous `HEAD`.
- **No `--promote`**: promotion moves `LAST-KNOWN-GOOD` onto the candidate and removes the
  rollback path.
- **No `--capability-approvals`**: the manifest is unchanged; P9 is 55/55/0.

## B.7 Rollback — reverse order, explicit identity

`rollback [<id>]` restores a stored release and restarts, defaulting to **LAST-KNOWN-GOOD**
(`20261126T061331Z-65757ec7…`), which is two releases behind. A bare `rollback` would drop the
vision fix.

```bash
# 1. setting first: clear it, reload every server, confirm the log line stops
#    model.sdk_retry_suppressed_origins = ""  ->  POST /v1/api/admin/model-definitions/reload ×5

# 2. then the binary, naming the vision release explicitly
/opt/switchyard/bin/activate-release.sh rollback 20261128T200050Z-0222872abcaecff1-02587e3e

# 3. only if the runtime itself must go: re-pin drop-ins to the previous slots and restart
#    5776e0453a8cab67 (head, node2, node4)   bd249efb662dca89 (node3, node5)
```

Closing the setting before reverting the binary avoids leaving a suppression declaration
pointed at a binary with no compensating wait semantics. Exit codes: 0 ok, 1 refused before
change, 3 failed-but-previous-restored-and-verified, 4 manual attention.

## B.8 Test plan and blast-radius limits

- Paired harness on the **exact isolated build**: 40/40 (the retry contract) plus the prior
  **58/58** regression, no destructive or stub harness against production.
- Bounded, **non-paid** production sanity: one ordinary request through a normal route, then
  one request that provokes a 429 on a free leg to observe the forwarded wait. No paid probe.
- Rollback rehearsed on the isolated pair before the first production step.

## B.9 Supersession

`RETRY-CONTRACT-DEPLOY-PROPOSAL-20261129.md` is superseded by this section wherever it
disagrees: it used a bare `rollback`, treated deployment as binary-only with the setting
treated as installable by write, and did not include the runtime overlay.

## B.10 The runtime artifact — built, and verified

R-B1 is no longer a description of work to be done. Both slots exist, both carry a
self-consistent manifest, and the installer refuses rather than guesses.

| Item | `…-rb1-5776e0453a8cab67` | `…-rb1-bd249efb662dca89` |
|---|---|---|
| installed on | head (:8080), node2 (:8082), node4 (:8084) | node3 (:8083), node5 (:8085) |
| base slot | `turnstone-v1.9.4-5776e0453a8cab67` | `turnstone-v1.9.4-bd249efb662dca89` |
| tree | 516 files, `sha256sum -c MANIFEST.sha256` passes | same |

The four retry files are **byte-identical in both slots** — the bases differ only in
`core/session.py`, which this change does not touch:

```
77e214cd78fbd00d17f8e2766b7efcb4d2ed5ebaf34d51ac604baa9a015d2196  turnstone/core/providers/__init__.py
724f831c4c199cd9453d18ed6abdb0ee1f32db6672f3850caa21feec38649206  turnstone/core/providers/_retry_scope.py
bdb7efc760ff451e59d0fe550183e26be2cae9e1ad2b725c2791033e6350a5aa  turnstone/core/settings_registry.py
c254624814dd6275ad931553cf4301322f0d08f1272fa289be06deefa2f4b398  turnstone/server.py
```

**How it was built.** `build_rb1.py --base <slot> --out <slot>` copies the deployed tree and
applies eight anchored edits plus one added module. Anchors are exact and must match **once**;
the manifest rule is the platform's own — proven by regenerating the base's `MANIFEST.sha256`
byte-for-byte with it (515/515). The inherited `IDENTITY.json` is removed and replaced by
`PATCH-NOTE.json`, because keeping a file that names the base artifact would misstate the tree.

**Why an anchored patch and not a copy.** The source tree is *ahead in one direction and behind
in another*: it lacks `model.openai_oauth_store` (removed) and `endpoint_bound_bearer`
(removed), both live in the deployed bytes. Copying `settings_registry.py` or
`providers/__init__.py` wholesale would silently delete two shipped features. The backwards
probe asserts all three survivors on every build.

**Controls actually run** (each one is a failure path, not a claim):

| Control | Result |
|---|---|
| forward probe, both slots (13 assertions: default-port match, no widening to a non-default port, empty base_url, unparseable input, list-vs-string-vs-None, raising store keeps the declaration) | rc 0 on both |
| backward probe — `model.openai_oauth_store`, `endpoint_bound_bearer`, `_reload_model_registry_locked` present | 3/3 both slots |
| anchor removed from the base | REFUSED, slot removed |
| anchor duplicated in the base | REFUSED, slot removed |
| slot edited to lose `model.openai_oauth_store` | backward probe names the file |
| new module deleted from a slot | forward probe fails to import |
| one byte flipped in `_retry_scope.py` in the staged tree | installer REFUSED on the pin |
| one byte flipped in a non-retry asset (`console/static/app.js`) | installer REFUSED on the manifest |
| rebuild from the same base | identical file hashes |

**The installer is per-instance on purpose.** The five units do not share one drop-in:
`turnstone-node@.service.d/99-v194.conf` names the `5776e045` slot for every instance, while
`turnstone-node@3` and `@5` override it with `99a-history-boundary.conf`. The installer writes
`99z-rb1-retry-scope.conf` into each unit's own directory — later in sort order than both — so
the change cannot move an instance that is not in scope, and a future template edit cannot
silently relocate the fleet.

```bash
# 0. read-only: verify staged bytes, print the plan, report the current slots
/var/tmp/p4-20261129/rb1/rb1-runtime.sh --check

# 1. install both slots, re-point five units, restart, verify each, roll back on any failure
/var/tmp/p4-20261129/rb1/rb1-runtime.sh --apply

# 2. if anything must be undone
/var/tmp/p4-20261129/rb1/rb1-runtime.sh --rollback
```

`--check` has been run: stage verified, plan printed, current state correctly reported as
*not yet on the R-B1 slots*. `--apply` has **not** been run — it needs root and is R-B1.

`--apply` saves the previous drop-ins under `/var/lib/turnstone/rb1-<stamp>/units/`, installs a
`trap … ERR` that rolls back mid-flight, verifies each unit's resolved `ExecStart`, `MainPID`
and `/health`, and refuses to finish if any node has already logged `sdk_retry_suppressed`. That
last check is what keeps R-B1 from quietly becoming R-B3.

---

# C. Credential rotation

## C.1 Consumers — enumerated, not assumed

| Consumer | What it does | Credential path used |
|---|---|---|
| `/var/lib/turnstone/post_gh.py` | creates issue comments / PR posts | classic.pat |
| `/var/lib/turnstone/post-issue-comment.py` | issue comments | classic.pat |
| `/var/lib/turnstone/tmp/post_reports.py` | report posting | classic.pat |
| `/var/lib/turnstone/build-disk/gh_runs.py` | reads Actions runs | classic.pat |
| `/var/lib/turnstone/build-disk/gh_run_jobs.py` | reads Actions job logs | classic.pat |
| `/var/lib/turnstone/github/askpass-classic.sh` | git credential helper | classic.pat |
| `/var/lib/turnstone/github/askpass-fine.sh` | git credential helper | fine-grained.pat |

The prior proposal's "two repositories" was wrong. Repositories referenced across consumers and
this workstream: `Switchyard`, `agent-stack-private-development` (used by the comment/PR
helpers), plus `metrics-stack`, `gpu-resource-switcher` and `turnstone` in earlier workstreams.

## C.2 What each token can actually do (measured)

`GET https://api.github.com/` with each token:

| Token | Type | Reported capability |
|---|---|---|
| `classic.pat` (40 ch, `ghp_`) | classic | `delete:packages, project, repo, workflow, write:packages` |
| `fine-grained.pat` (93 ch, `github_pat_`) | fine-grained | no scope header; metadata **and Actions read = 200** on all four probed repos |

The classic token's `repo` scope covers **every** repository the account can reach, plus
`workflow` (editable CI) and package deletion. That is the opposite of least privilege, and it
is why a classic token cannot be made two-repo-limited.

## C.3 Least-privilege replacement

A **fine-grained** PAT is the supported mechanism and is already in use by the second helper.
Required permissions, per repository, for the operations above:

| Permission | Level | Because |
|---|---|---|
| Contents | Read and write | push |
| Pull requests | Read and write | open/update PRs |
| Issues | Read and write | issue/PR comments (`post_gh.py`, `post-issue-comment.py`) |
| Actions | Read | `gh_runs.py`, `gh_run_jobs.py` |
| Metadata | Read | mandatory for any fine-grained token |

Repository selection: exactly the repositories the consumers target — `Switchyard`,
`agent-stack-private-development`, and any of `metrics-stack` / `gpu-resource-switcher` /
`turnstone` that remain active; everything else **not selected**. No `workflow`, no package
scopes.

## C.4 Install procedure

1. Owner issues the fine-grained token with C.3's permissions and repository list.
2. Replace **in place**, preserving owner and mode (never create a second file, never widen):
   ```bash
   install -m 0640 -o root -g turnstone <new-file> /srv/turnstone/credentials/github/fine-grained.pat
   ```
   Record the new file's `sha256sum` only.
3. Point `askpass-classic.sh` at the fine-grained path (or retire it and keep one helper),
   so exactly one token remains in use.
4. Verify with a **real contained write**, not a dry run alone: post one comment to a scratch
   issue and read it back; read one Actions run. A dry-run push does not prove `Issues: write`.
5. Re-scan worktrees for credential-bearing URLs.

## C.5 Revocation — separate and last

Revocation is terminal. It happens only after C.4 step 4 passes, and only under its own
authorisation (row **R-C2**). Sequence: revoke in GitHub → sweep `/proc/*/environ` for the
retired prefix (8 chars, value never printed) → confirm no consumer authenticates with it.

## C.6 Residual risk, stated plainly

The token lived in an untracked `.git/config` remote URL. That it is untracked means it was
never committed or published; it does **not** mean it was never read. Any local account with
read access to that directory could have used it, and GitHub's audit log is the only way to
establish otherwise. Rotation is therefore warranted on its own merits, and the log check is
part of the closure evidence.

---

## Summary

| Packet | Ready to run | Blocked on |
|---|---|---|
| A — plugin registration | yes (22/22, 5/5 mutants, contract OK, parity OK) | R-A1 |
| B — runtime then binary then setting | yes — runtime artifact built and verified (`B.10`) | R-B1, then R-B2, then R-B3 |
| C — credential replace | yes (consumers and scopes measured) | R-C1; R-C2 separate |
