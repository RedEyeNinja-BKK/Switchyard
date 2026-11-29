# R-B1 — retry-contract runtime: staged artifact, evidence, operator block

Status: **STAGED — not installed, not applied.** Nothing in this directory has been executed
against the live fleet. Production routing, credentials, settings and release store are unchanged.

## 1. What is being installed

Two immutable Turnstone overlay slots, installed beside the live bases, and five per-instance
systemd drop-ins that point the units at them. The only functional change is the retry contract:

| File (both slots, byte-identical) | sha256 |
|---|---|
| `turnstone/core/providers/_retry_scope.py` | `724f831c4c199cd9453d18ed6abdb0ee1f32db6672f3850caa21feec38649206` |
| `turnstone/core/settings_registry.py` | `bdb7efc760ff451e59d0fe550183e26be2cae9e1ad2b725c2791033e6350a5aa` |

Plus `turnstone/core/providers/base.py` (`77e214cd…`) and `turnstone/server.py` (`c2546248…`) as
pinned in `rb1-runtime.sh`. The script re-hashes all four in both slots before it copies anything.

Slots: `turnstone-v1.9.4-rb1-5776e0453a8cab67`, `turnstone-v1.9.4-rb1-bd249efb662dca89`.
Bases they are derived from: `turnstone-v1.9.4-5776e0453a8cab67` (nodes: server:8080, node@2:8082,
node@4:8084) and `turnstone-v1.9.4-bd249efb662dca89` (node@3:8083, node@5:8085).

The script reads each unit's **actual** PYTHONPATH at apply time and records it as the rollback base;
it does not assume the table above. It refuses if the effective
`model.sdk_retry_suppressed_origins` is non-empty (probed read-only through the service account),
if any unit has active workstreams, or if any pinned manifest/inventory drifts.

The setting stays **absent** after this step. R-B1 only makes the key readable.

## 2. Artifact identity (immutable)

| Artifact | sha256 | Bytes |
|---|---|---|
| `rb1-runtime.sh` | `f5501cdd02f77a0e6e48481c51aae8d3456c742e78528ffa2b0c811b364468aa` | 29,174 |
| `probe_pacing.py` | `7693565b86643223cfa0f19d119673213975770b098c3c100b4e03f1f5271a70` | 15,170 |
| `probe_setting.py` | `d131c28f01856dece943c2de5d4982626b9a508aac92725dd47c50ad006d4fd2` | 2,057 |
| `SHA256SUMS` (payload) | `0ed8eb64d66f2b817c1fef199152525a848262b7286fcafe58d0c3492af95f79` | 246 |
| `rb1-stage-20261129.tar.gz` | `b026da5399abbab73faaeb79853820a0999a800d32492f245e40f7ae043defc2` | 13,529,865 |

The tarball lives at `/var/tmp/rb1-payload/rb1-stage-20261129.tar.gz`; the three scripts and
`SHA256SUMS` at `/var/tmp/rb1-payload/`. The tarball was extracted and compared tree-by-tree with
the tested slots: every file is identical (the only difference is `__pycache__` that the pytest
runs created in the working copies; the tarball itself is clean).

Pinned slot manifests: `ed4ca744c0fb3c60c3e44074c8c65fb92f707191f004d09a064113094198a410` (A),
`12a7afee3cec8be0487943f5313689455b144b40a990baeb57bc6d014165c7c8` (B), inventory 516 entries each.

## 3. Test results

| Test | Result | Log |
|---|---|---|
| Installer refusal/rollback suite (`test_rb1_runtime.py`) | **9/9 passed** | `rb1-tests-9.log` |
| Turnstone retry suite against slot A (import origin asserted) | **119 passed** | `pytest-artifact-5776e0453a8cab67.log` |
| Turnstone retry suite against slot B (import origin asserted) | **119 passed** | `pytest-artifact-bd249efb662dca89.log` |
| Paired retry regression, shipped 40-check protocol vs `f817a97e` | **40/40** | `paired-40.log` |
| Paired retry regression, extended 58-check protocol vs `f817a97e` | **58/58** | `paired-58.log` |

The 9 refusal tests cover: inert `--check`; tampered staged byte refused; group/other-writable stage
refused; stale base slot refused; non-empty setting refused; active work refused; rollback restores
the **recorded** base; a restore failure is counted and reported as `ROLLBACK INCOMPLETE`; an in-use
slot is never deleted.

The pytest runs are re-run from the **extracted tarball**, not from a working copy, and each asserts
`turnstone.__file__` inside its slot before collecting. An earlier run that pointed `PYTHONPATH` at a
nonexistent path silently imported the development tree; that result was discarded.

`harness/` holds the exact harness sources: `harness40.py` is the shipped
`docs/evidence/p11/qualification/retry-stage-20261129/harness.py` plus one line
(`_retry_scope.configure("http://127.0.0.1:18992")`); `harness-repo.py`/`harness-A.py`/`harness-B.py`
add scenarios M (autonomous recovery) and N (healthy sibling). Without that configure line the
shipped harness scores 35/40; the gap is in the harness, not the product.

## 4. Operator block (root, on turnstone-vm)

```
install -d -m 0755 /usr/local/lib/turnstone-rb1
install -m 0644 /var/tmp/rb1-payload/rb1-runtime.sh /var/tmp/rb1-payload/probe_pacing.py \
                 /var/tmp/rb1-payload/probe_setting.py /var/tmp/rb1-payload/SHA256SUMS \
                 /usr/local/lib/turnstone-rb1/
cd /usr/local/lib/turnstone-rb1 && sha256sum -c SHA256SUMS
install -d -m 0755 /usr/local/lib/turnstone-rb1/stage
tar -xzf /var/tmp/rb1-payload/rb1-stage-20261129.tar.gz -C /usr/local/lib/turnstone-rb1/stage
chown -R root:root /usr/local/lib/turnstone-rb1
RB1_STAGE=/usr/local/lib/turnstone-rb1/stage /usr/local/lib/turnstone-rb1/rb1-runtime.sh --check
RB1_STAGE=/usr/local/lib/turnstone-rb1/stage /usr/local/lib/turnstone-rb1/rb1-runtime.sh --apply
```

`--check` is read-only and prints the plan. `--apply` installs both slots, re-points the five units
sequentially with a 90 s health gate each, and writes a transaction pointer at
`/var/lib/turnstone/rb1-current` so `--rollback` can find its backups after a crash or reboot.
If any step fails, the script rolls back automatically and reports `ROLLBACK INCOMPLETE` rather than
pretending success.

Reverse path: `RB1_STAGE=… rb1-runtime.sh --rollback` returns every unit to the slot recorded at
apply time. Nothing else is needed for R-B1.

## 5. Why this supersedes the rejected artifact

The first revision (`ea2a78da…`) executed from a writable staging path, derived its rollback
directory from the current clock, and trapped only `ERR`. This revision installs to a root-owned
path, refuses writable payload/stage, pins complete manifests plus entry counts, records actual
bases, proves the setting empty, counts restore failures, and protects in-use slots. It is a
different file with a different hash, and the difference is covered by the 9 tests above.
