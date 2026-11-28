# Token rotation plan — 2026-11-29

Scope: the GitHub credential that was previously embedded in a build worktree's
`remote.origin.url`. No revocation has been performed. This document is the
operator runbook and the record of what was verified.

## 1. Verified state

Run 2026-11-29 across every build worktree.

| Check | Result |
|---|---|
| `.git/config` containing `https://user:secret@github.com` | **none** (15 worktrees scanned) |
| `remote.origin.pushurl` set anywhere | **none** |
| Switchyard worktrees remote | `https://github.com/RedEyeNinja-BKK/Switchyard.git` |
| gpu-resource-switcher worktree remote | `https://github.com/RedEyeNinja-BKK/gpu-resource-switcher.git` |
| `w-hist-int` remote | none |
| Affected tree's `.git` metadata re-scan after rewrite | clean |

The token path is closed: the URL was rewritten to the credential-free form, the
`pushurl` override that carried it was unset, and the metadata directory was
re-scanned for the `@github.com` and `ghp_` / `github_pat_` patterns after the
edit.

## 2. Exposure assessment

| Question | Answer |
|---|---|
| Where the token sat | `remote.origin.url` (and a `pushurl` override) in one worktree's `.git/config` |
| Committed to git history? | No — `.git/config` is untracked and never pushed |
| Published in a PR, issue or log? | No |
| Reachable by | any local account that could read that directory |
| Token validity now | **valid** |

The residual risk is local read access during the window it existed, not public
disclosure. That is why rotation is recommended rather than treated as an
emergency, and why revocation is sequenced behind a verified replacement.

## 3. Credential store facts

```
/srv/turnstone/credentials/github/
  classic.pat       0640 root:turnstone    40 B   (ghp_… classic token)
  fine-grained.pat  0640 root:turnstone    93 B   (github_pat_… fine-grained)
```

The repository is consumed by push scripts and PR helpers; there is no git
credential helper, no netrc, and no `gh` CLI on the host. Tokens are supplied as
a one-shot URL that is expanded from an environment variable, never as a literal
argument (a literal would be visible in the process table and in shell history).

## 4. Runbook

Steps 1–4 are reversible. Step 5 is terminal.

1. **Issue the replacement.** Owner-side, GitHub settings. Scopes: `repo`
   (contents read/write, pull requests read/write) for `Switchyard` and
   `gpu-resource-switcher`. Nothing broader.

2. **Install it in place.** Overwrite `/srv/turnstone/credentials/github/classic.pat`
   (or `fine-grained.pat` if the replacement is fine-grained) as
   `root:turnstone`, mode `0640` — unchanged from today. Do not add a third file;
   do not widen the mode. Record `sha256sum` of the new file, never the token.

3. **Prove it works before anything is lost.**

   ```bash
   # The rewrite is passed through GIT_CONFIG_* environment variables, not
   # `git -c`, so the token never appears in argv (and therefore never in
   # `ps` or shell history).
   read -r TOKEN < /srv/turnstone/credentials/github/classic.pat
   export GIT_CONFIG_COUNT=1
   export GIT_CONFIG_KEY_0="url.https://x-access-token:${TOKEN}@github.com/.insteadOf"
   export GIT_CONFIG_VALUE_0="https://github.com/"

   git -C /mnt/turnstone-build-ssd/w-fit-esc ls-remote --heads origin >/dev/null \
     && echo "read OK"
   git -C /mnt/turnstone-build-ssd/w-fit-esc push --dry-run origin HEAD \
     && echo "write OK"

   unset TOKEN GIT_CONFIG_COUNT GIT_CONFIG_KEY_0 GIT_CONFIG_VALUE_0
   ```

   Both must pass. A dry-run push proves write scope without creating a ref.

4. **Re-scan for userinfo** across all worktrees. No `.git/config` may contain
   `@github.com` userinfo, and no `pushurl` may be set.

5. **Revoke the old token** in GitHub settings. Do this only after step 3 passed.
   Revocation cannot be undone.

6. **Confirm nothing still holds the old value.**

   ```bash
   # process sweep by 8-character prefix; the value is never printed
   sudo -n grep -l "ghp_XXXXXXXX" /proc/[0-9]*/environ 2>/dev/null | head
   ```

   Expect no output. Any hit names a PID still carrying the retired credential.

7. **Record** in the ledger: date of revocation, which file was replaced, the new
   file's sha256, and the confirmation that the userinfo scan was clean
   afterwards. The token value itself is never recorded.

## 5. Why this order

Revoking first is the common mistake: it takes the push path down immediately,
and the replacement then has to be debugged under time pressure with no ability
to verify against the live repository. Installing and proving first means the
only remaining irreversible act — revocation — happens when everything else is
already known good.

## 6. Status

| Step | Status |
|---|---|
| 1 issue replacement | not started (owner action) |
| 2 install in place | not started |
| 3 prove read + write | not started |
| 4 re-scan userinfo | **clean today**, must be re-run after step 2 |
| 5 revoke old token | **not performed — awaiting authorisation** |
| 6 process sweep | not started |
| 7 ledger record | pending steps 2–6 |
