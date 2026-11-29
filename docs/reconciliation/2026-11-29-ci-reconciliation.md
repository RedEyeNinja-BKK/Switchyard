# CI reconciliation — direct verification record (2026-11-29)

This record exists because the repository cannot produce hosted CI right now. Everything
below is **direct verification**, performed on a build host, and is labelled as such: it is
not, and must not be read as, a GitHub Actions result.

## 1. Why there is no hosted CI

`POST /repos/{owner}/switchyard/actions/workflows/upstream-drift.yml/dispatches` returns
`HTTP 422 {"message":"Actions has been disabled for this repository."}`.

The metadata endpoints disagree with that, which is why the condition went unnoticed:

| Read | Result |
| --- | --- |
| `GET /repos/…/actions/permissions` | `{"enabled": true, "allowed_actions": "all"}` |
| `GET /repos/…/actions/workflows` | 10 workflows, every one `state: "active"` |
| `GET /repos/…/actions/runs?per_page=1` | `total_count: 696`, newest run 2026-11-11 |

Causes ruled out:

* **Organisation policy** — the owner is a user account, not an organisation; the
  organisation endpoints return `404 Not Found`.
* **Account restrictions or billing** — two other repositories owned by the same account
  (`chummythailand-storefront`, `agent-stack-private-development`) run Actions normally on
  the same self-hosted runner fleet.
* **Repository state** — `archived: false`, `disabled: false`.

What remains: this repository is a **fork** of `NVIDIA-NeMo/Switchyard`, and GitHub does not
run workflows on a fork until the fork owner enables them. The repository's own state is
consistent with that: the last run is 2026-11-11, after which no event of any kind scheduled
a workflow, including the 228-commit pull request that is open today.

Corrective action, requiring the owner: enable Actions for this repository (repository
Settings → Actions → General, the fork banner's "I understand my workflows, go ahead and
enable them"; API equivalent `PUT /repos/{owner}/switchyard/actions/permissions` with
`{"enabled": true, "allowed_actions": "all"}`). Enabling runs workflows defined in the
fork's own content, which is why this is an owner decision and not an operator one. If a
dispatch still returns 422 after that, the condition is GitHub-side and needs support
escalation rather than another code change.

## 2. The three revisions

| Revision | Commit | Role |
| --- | --- | --- |
| Production release | `20261129T034225Z-57d8c8fa4747d3ef-02587e3e` | what serves traffic |
| Deployed source | `f1550470956b34132394dd1ccec60fdc05ae5f3c` | `fix/p11-allowance-cap-and-box2d` |
| Pull request head | `0d150b4a8f6d` | `feat/nemotron-ultra-peer-recovery-20261127` |
| `main` | `02cd4adbdf5d` | redacted-projection manifest tooling |

Deployed artefact identity, read from the release directory:

```
binary      57d8c8fa4747d3ef7bbe99f7d45b8602635cf21a3d22ec7f72f62cd116b5951d  31,330,328 B
manifest    02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145     145,413 B
capabilities cdef48e80ac139291fd9cce3713e109f42e51a23d621fb22dda7b7ced79d032b
last known good 20261126T061331Z-65757ec7aaa51166-737a6887
```

The release's own provenance file states the attestation basis explicitly:

> attested true (declared-at-deploy) … The build has not been shown to be reproducible: no
> rebuild of that commit was compared against this binary.

That claim was accurate when written. Section 4 closes it.

## 3. The integration branch

`integration/ci-reconcile-20261129`, two merges on top of the deployed commit:

1. `0d150b4a` (pull request head) — 27 commits the deployed line does not have.
2. `02cd4adb` (`main`) — the redacted-projection manifest tooling; merged cleanly.

The deployed line already contains the quota-isolation work (`4ff4401d` is an ancestor of
`f1550470`), so no separate carry was needed.

Conflicts, all resolved deliberately:

| File | Kind | Resolution |
| --- | --- | --- |
| `crates/libsy-llm-client/src/client.rs` | content, 4 hunks | every hunk was a `UpstreamHttp` pattern that omitted `retry_after_secs`; the field is part of the deployed enum, so the deployed side was kept. The other edits in the file are auto-merged and preserved. |
| `crates/libsy-llm-client/src/run.rs` | content, 10 hunks | same shape, same resolution. |
| `docs/evidence/p11/qualification/RETRY-STAGING-20261129.md` | add/add | the pull-request copy is the later revision of the same document (148 more lines); took it. |
| `docs/evidence/p11/qualification/retry-stage-20261129/harness.py` | add/add | pull-request copy is a superset (217 more lines); took it. |
| `docs/evidence/p11/qualification/retry-stage-20261129/results-fixed.json` | add/add | pull-request copy is a superset (41 more lines); took it. |

A property worth recording, because it shapes everything below:

```
git diff <deployed> HEAD -- '*.rs'  →  0 bytes
```

**The integration tree contains no Rust change relative to production.** The pull request's
divergence is Python tooling, evidence and manifest material; its Rust view of the retry
work was the pre-`retry_after_secs` shape, which the merge correctly discarded.

The specific properties the reconciliation was required to preserve, each with the artefact
that shows it rather than an assurance:

| Property | Carried by | Evidence in this tree |
| --- | --- | --- |
| Routing behaviour | `routes.toml` + Rust | manifest byte-identical to production (`02587e3e…`, 145,413 B); Rust diff 0 bytes |
| Quota isolation | `[quota]` in the manifest + `release_validate.py` | section 6a: isolate-before-validate executed against production state, state unchanged |
| Image-token accounting | estimator in `libsy-llm-client` (Rust) | unchanged from the deployed binary. Note precisely: the undeployed estimator fix `4afc439e` is **not** an ancestor of this tree either, so this branch neither carries it nor regresses the deployed behaviour |
| P11 retry staging | `docs/evidence/p11/` + `retry_after_secs` in Rust | evidence documents retained through the add/add resolutions; 117 `retry_after_secs` occurrences in the crates |
| `Retry-After` | `libsy-llm-client/src/{client,run}.rs` | the 4 + 10 conflict hunks were all the pre-`retry_after_secs` shape and were resolved to the deployed side, so the field is intact |
| Pacing | `f1550470` | the merge base of this branch is the pacing commit itself: *fix(pacing): position-aware estimate and frequency-independent decay* |
| Redacted projection | `scripts/deploy/production/` | `main`'s tooling merged; round trip of the live manifest measured at `02587e3e…` → `7669ac0e…` (section 5) |


## 4. Provenance: declared attestation vs reproduced build

Rebuilding the deployed source on the build host:

```
git checkout f1550470   (detached worktree)
cargo build --release -p switchyard-server --locked      rustc 1.99.1 (58cf8f9c3 2026-10-13)
→ 57d8c8fa4747d3ef7bbe99f7d45b8602635cf21a3d22ec7f72f62cd116b5951d   31,330,328 B
```

The rebuild is **bit-identical** to the deployed binary. The binary-to-source binding is
therefore independently established for this release, not merely declared at deploy time.

Two controls were run against a stale-target-dir trap (a shared build directory can silently
reuse another tree's artefacts):

* the integration tree was also built from a clean, separate build directory, under the same
  toolchain, and produced the same digest — consistent with the zero-Rust-diff property in
  section 3 rather than with artefact reuse;
* the integration branch's Python changes are covered separately in section 6.

## 5. Manifest reconciliation

The reviewable projection tracked in this repository
(`scripts/deploy/production/routes.redacted.toml`, digest `c8785fb7…`) is **18 days behind
production**. Comparing the deployed manifest (`02587e3e…`) with it:

| Section | Deployed | Tracked projection |
| --- | --- | --- |
| `llm_clients` | 15 | 8 |
| `targets` | 60 | 36 |
| `routes` | 74 | 42 |
| `composites` | 1 | 5 (two pairs retired since) |
| `capabilities` | 38 | 6 |
| `quota` | present | absent |

Both directions carry content: the projection still lists retired composites (`tier1`,
`tier2` and their variants) and the `ST_Tier*` routes, while production carries the Google
lanes, the no-thinking local leg and the quota section that post-date it.

Round trip through the repository's own redactor, against the live manifest:

```
input  02587e3e…  (145,413 B)
output 7669ac0e…  (145,142 B)   structure preserved · nothing private survives ·
                                fixed point · deterministic        (4 endpoints rewritten)
```

The projection was **not** overwritten here. Re-pointing it changes a published digest that
`scripts/deploy/production/README.md` states by hand, and republishing a fresh snapshot of
production topology is an owner decision, not a reconciliation side effect. The exact
command is:

```
python3 scripts/deploy/production/sanitize_manifest.py <deployed routes.toml> \
    scripts/deploy/production/routes.redacted.toml
# then update the digest in scripts/deploy/production/README.md
```

Checks run against the integrated binary:

* **Dry run of the live manifest:** `switchyard-server --config <live manifest> --dry-run`
  → exit 0, server OK, 74 routes. (The quota `state_dir` was redirected to an isolated
  scratch directory for this run, so no production state could be created.)
* **P9 direct-route gate:** `PASS direct=55 qualified=55 failures=0`, checker
  `72838c34…` — the same installed gate revision production uses.

What these do not prove: P9 is the declaration gate, not live provider evidence, and a dry
run proves the binary accepts the configuration, not that routing behaves identically.

## 6. Test evidence

| Suite | Result |
| --- | --- |
| `cargo test --workspace` (integration branch) | 2,102 passed, 0 failed, 0 ignored, 70 test binaries |
| Python suite, integration branch | 297 passed, 52 failed, 3 skipped |
| Python suite, deployed tree (control, same environment) | 276 passed, 52 failed, 3 skipped |
| Failure-set difference between the two | **none** (identical 52 test ids) |

The 52 failures are environmental and pre-date this work: 48 are `test_activate_release.py`
(needs root, systemd and a release store), 2 are `test_release_validate_p9.py`, plus one
package-name and one identifier test. The integration branch adds 21 passing Python tests
and changes no failure identity.

Not covered: `tests/test_libsy_minimal_bindings.py` cannot be collected without the built
native extension.

*Superseded 2026-11-29:* this paragraph originally recorded that the quota-isolation branch
of `release_validate.py` could not run on the build host (`setpriv: setgroups failed:
Operation not permitted`). It was subsequently exercised on the production host, against
production state, without modifying it — section 6a.

## 6a. Host-side validation of the quota-isolation branch

Run on `switchyard-vm`, as root, with the validator staged as root-owned code rather than
executed from an agent-writable path:

```
/var/tmp/qseam-root/                  root:root 0700
  release_validate.py                 root:root 0555   sha256 19670d34cec74be5…
```

The staged file is byte-identical to `scripts/release/release_validate.py` in this branch
(`19670d34…`), so the code exercised is the code under review.

Full deployable path — deployed binary, deployed manifest, the unit's four environment
files, no `--command` seam:

```
release_validate.py --binary /var/lib/switchyard/releases/CURRENT/switchyard-server
                    --manifest /var/lib/switchyard/releases/CURRENT/routes.toml
                    --env-file /etc/switchyard/secrets/providers.env
                    --env-file /var/lib/switchyard/oauth/switchyard-openai.env
                    --env-file /etc/switchyard-gemini-secrets/gemini.env
                    --env-file /etc/switchyard-gemini-secrets/stephen.env

candidate validates: server OK: ST_Free, ST_Gemini_Free, ST_Paid, …
P9 PASS direct=55 qualified=55 failures=0 manifest_sha256=02587e3e… checker_sha256=72838c34…
quota: isolated tmpfs over /var/lib/switchyard/quota; 72 existing counter(s) opened
       read-write as switchyard(999):switchyard(988)
exit 0
```

Production quota state, censused before and after by owner:group, mode, size and name:

```
before  72 entries      after  72 entries      diff  empty
service switchyard-neutral-green.service        active
```

Controls, same host, scratch state directory only:

| Control | Result |
| --- | --- |
| State directory owned by root | refused, exit 1: "owned by root; the accounting files must belong to the account the service runs as" |
| Child writes a file into the state directory inside the namespace | write visible to the child, **absent from the host directory afterwards** — the tmpfs discards it |
| Post-run re-read of the state directory | no root-owned file, so the isolation-held check passes rather than fires |

One observation, not a defect: an unprivileged invocation refuses earlier than the namespace
step, in the identity probe (`setpriv: setgroups failed: Operation not permitted`), and the
message then blames directory ownership with a `chown` repair suggestion. The refusal is
correct and fail-closed; only the diagnosis is imprecise for a caller that was never going
to be allowed to switch identity. The validator is a root-run deploy tool, so this is
outside its contract rather than a bug in it.

## 7. Defect found while verifying (pre-existing, not introduced here)

`tests/test_no_leaked_identifiers.py::test_no_credentials_or_private_hostnames_are_tracked`
**fails on the deployed lineage**, identically on the deployed tree and on this branch. It
reports private network hostnames committed in evidence and fixture files, including
`docs/evidence/p11/routes-ling-out.toml`, `docs/evidence/p11/routes-ultra-out.toml`,
`crates/switchyard-server/tests/fixtures/routes.candidate.p10.toml` and
`deploy/stephen-st-routing-v1/apply_smart_judge_three_tier.py`.

This repository is public. The guard that exists to prevent exactly this is red on the
branch that was deployed. Fixing it means either rewriting evidence artefacts (which carry
their own digests) or widening an exemption — both are decisions, so neither was taken here.

## 8. Decisions required

1. **Enable Actions for this repository** (or record that hosted CI stays off). Until then
   no pull request in this repository can be gated by CI, and the integration branch has no
   hosted evidence.
2. **Re-pin the reviewable manifest projection** to production, or declare the tracked copy
   historical. Command and measured delta in section 5.
3. **The identifier guard is red on the deployed lineage** (section 7): scrub, exempt, or
   accept.

Nothing was merged and nothing was deployed.
