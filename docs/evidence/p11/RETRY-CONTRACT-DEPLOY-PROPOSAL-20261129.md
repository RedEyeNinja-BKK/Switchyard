# Coordinated retry contract — deployment proposal (2026-11-29)

Status: **proposal only. Nothing deployed, restarted, promoted or activated.**
Owner authorization required for each step.

## 1. What changes and why both halves are needed

Two defects, one contract:

1. **Switchyard did not publish its own wait.** A temporary refusal (429 from a metered
   upstream) was rendered without `Retry-After`, so a client had no interval to honour.
   Fixed on branch `feat/nemotron-ultra-peer-recovery-20261127` by four commits
   (`a2625a3` publish the wait, `66499db` upstream header forwarding, `3b5a050` preserve the
   local retry renderer contract, `3e97812` forward an upstream `Retry-After` through the
   wire render).
2. **Turnstone retried on top of the router.** `958af94` set `max_retries = 0` for *every*
   SDK client, which is right only where the router owns the interval and wrong for direct
   `api.openai.com` / `api.anthropic.com` / local vLLM / OpenRouter lanes. Replaced by a
   declaration-scoped suppression: only origins an operator names are suppressed.

Neither half is useful alone: suppressing the client retry without a published wait trades a
duplicate request for a bare failure, and publishing a wait nobody honours is inert.

## 2. Switchyard candidate

| item | value |
|---|---|
| staging path (on switchyard-vm) | `/var/tmp/retry-combined-release/` |
| binary | `f817a97e3516fd04c642435ad2005a4d8d2fba5357f6bef4f128ec5003c8c4de`, 31,334,776 B |
| source commit | `3e978123a0cc1e3e842a8b59d22de4b8f2184ec1` |
| `routes.toml` | `02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145` — **byte-identical to live** |
| `capabilities.json` | `98f14ce6…` |
| live base | release `20261128T200050Z-0222872abcaecff1-02587e3e`, binary `0222872a…`, source `3f72ab74` |
| rollback target | `20261128T200050Z-0222872abcaecff1-02587e3e` (the release currently serving) |

Because the manifest is unchanged, this is a **binary-only release with zero configuration
delta**. The vision correction already in production (`3f72ab74`) is the base the retry
commits were replayed onto, so it is preserved by construction — the four commits sit on top
of it, not beside it.

Validation already run against the candidate on `switchyard-vm`:

- `release_validate.py` → **EXIT=0**, `candidate validates: server OK`
- P9 direct-capability gate → **PASS**, `direct=55 qualified=55 failures=0`,
  `manifest_sha256=02587e3e…`
- quota isolation → `isolated tmpfs … 72 existing counter(s) opened read-write as
  switchyard(999):switchyard(988)`
- root-owned counter census → **0** (`find /var/lib/switchyard/quota -user root`)

Activation shape (unchanged from the established procedure):

```bash
# on switchyard-vm, as turnstone-mgmt with sudo -n
sudo -n /opt/deploy/activate-release.sh deploy \
  --release /var/tmp/retry-combined-release \
  --capabilities /var/tmp/retry-combined-release/capabilities.json \
  --env-file /etc/switchyard/secrets/providers.env \
  --env-file /var/lib/switchyard/oauth/switchyard-openai.env \
  --env-file /etc/switchyard-gemini-secrets/gemini.env \
  --env-file /etc/switchyard-gemini-secrets/stephen.env
# LKG is NOT promoted by deploy; promote is a separate, deliberate act.
```

## 3. Turnstone side

Branch `integration/turnstone-v1.9.4-alignment`, commits `8d66ea7` and `1aa7ced`, pushed.

- Setting: `model.sdk_retry_suppressed_origins` (type `str`, section `model`, default `""`).
- Empty declaration = **exactly** the pre-existing behaviour. Nothing changes until an
  operator writes the setting.
- A bare host expands to the two origins it names — `https://host:443` and `http://host:80`.
  A router listening on a non-default port must be declared with that port, e.g.
  `https://switchyard-vm.tailc8ef7b.ts.net` covers `:443` only; a `:4000` listener needs
  `http://switchyard-vm.tailc8ef7b.ts.net:4000`.
- Comma-separated; entries that do not parse as an origin are logged and ignored rather than
  silently dropped.
- Applied at boot and on registry reload through one function,
  `_apply_retry_scope(config_store)`, called from `_reload_model_registry_locked`. A settings
  change therefore takes effect on the next
  `POST /v1/api/admin/model-definitions/reload` — no restart required.
- When non-empty it logs `sdk_retry_suppressed` with `origins=` and `count=`.

Recommended declaration for this fleet, *after* the Switchyard half is live:

```
model.sdk_retry_suppressed_origins = https://switchyard-vm.tailc8ef7b.ts.net
```

That suppresses SDK-level retries only for calls Turnstone makes to the router on 443. Direct
provider lanes keep the vendor default. If any lane reaches the router on another port, name
that origin explicitly.

## 4. Order of operations

1. Switchyard deploy (§2). Verify: `CURRENT` = new release, `PID` changed, `NRestarts=0`,
   `/v1/models` still 74, `routes.toml` sha still `02587e3e`.
2. Measure one controlled refusal: a metered lane refusal must now carry `Retry-After` on
   the wire. This is the whole point of the Switchyard half and is the go/no-go for step 3.
3. Write the Turnstone setting, reload, and confirm the `sdk_retry_suppressed` log line names
   the expected origin and count.
4. Watch one cold window of smart-route traffic: duplicate dispatches per request should not
   rise, and the pre-suppression abort rate should not return.

## 5. Rollback

- Switchyard: `activate-release.sh rollback --to 20261128T200050Z-0222872abcaecff1-02587e3e`
  (the release serving now). Binary and manifest revert together; no config to restore.
- Turnstone: set `model.sdk_retry_suppressed_origins` back to empty and reload. That is a
  setting write, not a code rollback — the code path is inert when the declaration is empty.

## 6. Explicit non-goals

No new routes, no model additions, no OpenRouter fallbacks, no credential change, no privacy
change, no LKG promotion, no dashboard change unless a measurable delta appears, no paid
probe. The retry contract is the only behaviour in scope.
