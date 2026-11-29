# Retry staging — round 2, upstream `Retry-After` forwarding (2026-11-29)

Round 1 (`RETRY-STAGING-20261128.md`) recorded A4 as a NOTE: an upstream 429 reached the
caller with its message and code but without the provider's `Retry-After`, while
`max_retries = 1` still waited the advertised interval — so the interval was parsed and
then lost. This round identifies where it was lost, fixes it, and turns A4 into a graded
assertion with a deployment-level negative control.

## Root cause (measured, code-level)

`upstream_error()` built the response with `error_response(...)` and then painted
`RETRY_AFTER` onto that response. Every LLM endpoint hands its response through
`render_error_response()` (`crates/switchyard-server/src/lib.rs`), which removes the
`ApiError` extension and **rebuilds** the response via `ApiError::into_response(wire_format)`
to reach the caller's wire format. The rebuild only knows what is on the `ApiError`; a
header set on the first render does not survive. The existing unit test called
`upstream_error()` directly and never went through the renderer, which is why the suite was
green while the wire was empty.

The renderer is the right single authority: `ApiError` already carries
`retry_after_secs: Option<u64>` and already publishes it (that is the path Switchyard's own
minute-window and cooldown refusals use).

## Fix

`upstream_error()` now constructs the `ApiError` with `.with_retry_after(seconds)` instead of
setting a header, so every render — the first and the wire-format re-render — publishes the
interval. `None` still publishes nothing: no interval is invented for a refusal whose
recovery time is unknown.

- File: `crates/switchyard-server/src/lib.rs` (`upstream_error`), plus a test-only import of
  `RETRY_AFTER` in `mod tests`.
- New test: `upstream_retry_after_survives_the_wire_format_render` — renders the error again
  for `OpenAiChat`, `OpenAiResponses` and `AnthropicMessages`, asserting the header equals the
  advertised value and the `ApiError` extension remains available to a further render.

## Harness rounds (real HTTP, staged candidate, scripted stub, no production contact)

| run | binary | checks | result |
| --- | --- | --- | --- |
| round 2, fixed | `f403ef48…` (debug, this tree) | 40 | **40/40** (48/48 after round 2b) |
| round 2, pre-fix | `e4784cc9…` (mutant rebuilt and preserved at `/var/tmp/sy-prefix-20261129`) | 40 | 38/40 — exactly `A4` and `G2` fail (45/48 with `K3` added in 2b) |

The pre-fix run is the negative control: the two assertions that name forwarding are the
only ones that move, so they discriminate the defect rather than the environment.

New coverage added this round:

- **G — streaming**: a streaming caller receives the upstream status, the provider code and
  `retry-after` (`G1`–`G3`); a streamed success stays `text/event-stream`, assembles
  `stub ok` and terminates with `[DONE]` (`G4`–`G6`).
- **H — cancellation at the wire**: a caller that connects, receives the first attempt and
  closes its socket during the advertised wait leaves exactly one outbound attempt (`H1`).
- **I — tool-replay safety**: a tool-carrying turn refused once with `retry_after = 2` is
  replayed **byte for byte** (equal body SHA-256), with the same roles, the same single tool
  call id and the same tool definition, and waits the advertised 2 s (`I1`–`I7`).

`A4` is a `grade`, not a `note`: a run where forwarding regresses cannot pass.

## Unit and mutation evidence

- `cargo test -p switchyard-server --lib` → **163 passed, 0 failed**.
- Render mutants (`mutate_render.py`, log kept): `M1` restores the pre-fix shape → new test
  fails (rc 101) while the old direct-render test still passes (rc 0), reproducing the exact
  blind spot; `M2` keeps the `ApiError` route but drops the interval → both fail. Both KILLED;
  source restored and the suite re-run green.
- Turnstone client (`/var/tmp/audit-v194/privdev/workspace/turnstone`):
  `tests/test_retry_after_pacing.py` + `tests/test_retry_after_cancellation.py` → **13 passed**.
  The new cancellation test drives a real `ChatSession.send()` into a 20 s advertised wait and
  asserts a Stop returns in under 2 s, spends no retry and never consumes the second scripted
  stream. Mutant: replacing the cancel-aware wait with `time.sleep(delay)` fails the test with
  "the worker outlived the Stop by more than 5 s" (KILLED; source restored, suite green).

## Artefacts (sha256, this directory)

```
fd7410f7d0bb56fd9e369f8c3eeea9ad95f548407319390bd882a33ebbd25c85  harness.py
15dd62a584621cf284b95716ca0168b84c00021a698d04cad7e09c53f49b5ee7  stub_scripted.py
2097cde4fb213063bf123479d964fa72fbe4211320d54f15a677a36a12d38051  results-fixed.json
fecbd0bee8d3348e4597a7f1311ed47ac832fa8584175e81db16663629b940ea  run-20261129g.log
1a68f7c2356a59e03eae872797d674128d007a7548e9fa868d0c66032df50a01  run-prefix-20261129.log
acae1113df3369e5ce2c2ad87b7a2915ec4365f775d79c86506ba9d8be4696be  results.json  (pre-fix run)
797bec2c766d5b9b35a661eac481555777e4f4a3adc82f5d302946c28bdb6ffb  run-20261129f.log
e43ea5bb8f9b2d1eb231c846b3ec0c630e1659f0875df10302599072cbb0a21d  mutate_render.py
bbd9ce8f232973bacfe7efb3898e7db460cd709729b789c5a2bb3937164052fd  mutate_render.log
96085960865becde03cb2cfeb101f13668ebb3eac048fbcbced9a363377603f7  mutate_cancel.py
73be4bf64a3b75cd63190595e6f5d2b7e1e129096a70fb3b78febd0552d7a383  test_retry_after_cancellation.py
```

Binary identities: fixed `f403ef4875ac3b943e8208edb9efcfc5beeb06811ffac7488a70d40ee98880d4`
(debug, 326,246,304 B); pre-fix control `e4784cc95b46e3193a2268f49db313a8b7019225499cd5006c6dce7e1c8c4d75`.

## What this does NOT prove

- The stub is a scripted local upstream; no provider was contacted. Vendor-specific header
  spelling beyond `Retry-After` is out of scope, and no production runtime was activated.
- The streaming assertions use the `openai_chat` wire end to end; `OpenAiResponses` and
  `AnthropicMessages` forwarding is proven at render level only (the unit test), not over HTTP.
- Cancellation is proven for a disconnect during the wait and for a Stop in the Turnstone
  session; a disconnect during the provider call itself is covered by the existing stream
  cancellation path, not re-measured here.

## Round 2b - the same contract driven by the SDK, and both protocol arms

The first round-2 run stopped at the HTTP wire. The retry contract is only real if the
client Turnstone actually builds inherits it, so two scenarios now drive the stock OpenAI
SDK through Switchyard:

- **K - SDK streaming**: `chat.completions.create(stream=True)` assembles `stub ok` from the
  SSE frames in one outbound attempt (`K1`, `K2`), and a refused stream still raises
  `RateLimitError` whose response carries `retry-after: 6` without the SDK re-issuing the
  request (`K3`, `K4`).
- **L - SDK tool replay**: a tool-carrying turn is refused once with `retry_after: 2` and
  then served; the two outbound bodies are byte-identical, the tool call id is not
  duplicated and the tool definition still accompanies the replay (`L1`-`L4`).

Totals: **48/48** on the fixed build (`run-20261129i.log`, `results-fixed.json`), and
**45/48** on the pre-fix control (`run-prefix-20261129b.log`, `results-prefix.json`) with
exactly `A4`, `G2` and `K3` failing - the three assertions that name forwarding.

SDK retry suppression is now complete across both protocol arms. `create_client` set
`max_retries=0` for the OpenAI family only; the Anthropic arm still let its SDK retry
beneath the ladder. Both arms now suppress it, and
`tests/test_switchyard_sdk_retry.py` asserts it **through the factory** for the routed and
direct shape of each protocol - the previous test constructed `OpenAI(max_retries=0)`
itself, so it could not have failed if the factory regressed. Mutation proof
(`mutate_sdk_suppression.py`): removing either arm's suppression fails exactly that arm's
two cases (KILLED twice; restored suite 5 passed).

Turnstone regression sweep for the touched surfaces: `test_switchyard_sdk_retry`,
`test_retry_after_pacing`, `test_retry_after_cancellation`, `test_midstream_retry`,
`test_cancel` → **204 passed**.

Artefact hashes updated in this round:

```
e8893058c881ad1b4e375f64589e903567aab42138a8de061fb56eaa519e3fd2  harness.py
a8d0be73244d79483a844828ac037bd1ffe64171bea0dd10882b32f98fa2d4df  results-fixed.json
6bda84f84cac7fbe39e3bfd9b5b485f5c92a03bde18d4a1972249af9fee6a369  results-prefix.json
a13a39646beb99d1864d80dbd6d7d67d6c7415abbe245feb9dae0d5c499d7808  run-20261129i.log
8c5522cf5659cb622f07644a0471edff590f328cc74dc32e785537aba51d48df  run-prefix-20261129b.log
ef53da4a18ea3dc8aa648c9b58a79aba8ebc34ab1c2584e6bf35523decc45849  mutate_sdk_suppression.py
24bdaf1ebf413a812f4d3fd69346a76f76589ff7775bd336f50becd7d9e17ca4  test_switchyard_sdk_retry.py
```

The earlier `results.json` name in the table above belongs to the first pre-fix run; the
60-check count there is superseded by these totals, not contradicted by them.

## Round 2c - autonomous recovery, a healthy sibling, and the suppression's real scope

Round 2b drove the SDK by hand and let the harness do the waiting (`scenario_f` calls
`time.sleep` on the interval it read). That proves the interval arrives and can be read;
it does not prove Turnstone recovers on its own. Two scenario groups close that gap, and a
third finding came out of running them.

### M - the ladder, not the harness, does the waiting

`scenario_m_autonomous_recovery` hands a real `ChatSession` a real SDK client pointed at the
staged server and calls `send()` **once**. The stub refuses twice with `Retry-After: 2` and
then streams a success. Nothing in the harness sleeps: `time.sleep` is instrumented so a call
made from this file would be recorded, and `ChatSession._backoff_or_cancelled` is wrapped so
the delay the session's own cancel-aware wait asks for is recorded too (the ladder does not
use `time.sleep`, so wall-clock alone could not distinguish it from an SDK retry).

| check | result |
| --- | --- |
| M1 the turn completed | PASS `completed` |
| M2 the ladder re-issued twice on its own | PASS 3 stub hits |
| M3 every gap is the advertised 2 s | PASS `gaps=[2.02, 2.02]` |
| M4 the answer was served after the waits | PASS `stub ok` |
| M5 the harness itself never slept | PASS `harness sleeps=[]` |
| M6 the ladder asked for exactly the advertised waits | PASS `ladder waits=[2.0, 2.0] wall=4.10s` |

### N - a refused leg does not park the route

`scenario_n_healthy_sibling` puts one target behind another (`rn-route`: `target = "tm"`,
`candidates = ["tn"]`). The first leg answers `429` with `Retry-After: 30`; the caller must be
served by the sibling immediately rather than waiting on the refused leg's interval.

| check | result |
| --- | --- |
| N1 the sibling served the request | PASS `200`, `model: tn` |
| N2 two attempts: the refused leg then the sibling | PASS 2 stub hits |
| N3 nothing slept the refused leg's 30 s | PASS `elapsed=0.01s` |
| N4 the served answer carries no interval | PASS `retry-after=None` |

### The suppression's scope, found by running M

The first round-2c run failed D2-D5 and F: the SDK client Turnstone builds for the staged
server re-issued beneath the ladder (`stub hits=2`, `elapsed=60.02s`). The cause is the
Turnstone-side correction shipped alongside this round:

`958af94` built **every** SDK client with `max_retries = 0`. That is only correct for a
router that states its own interval on Turnstone's behalf; it also disabled the vendor's
retry default for a direct `api.openai.com`, `api.anthropic.com`, a local vLLM or an
OpenRouter endpoint, which is outside the retry contract. Suppression is now a declaration
of router origins (`model.sdk_retry_suppressed_origins`, compared on scheme/host/port), read
by both protocol arms and applied at boot and after every settings re-read.

The harness therefore reproduces the deployment's declaration
(`_retry_scope.configure("http://127.0.0.1:%d" % SRV_PORT)`) in `turnstone_client()`. The
D2-D5/F failure above is that change working as designed: with nothing declared the SDK keeps
its own retries. It also makes the whole set discriminate - a deployment that forgets to
declare its router would show extra outbound attempts here.

Turnstone-side evidence for the scope change (tree `/var/tmp/audit-v194/privdev/workspace/turnstone`,
commit `f6923ac`): 23 cases in `tests/test_switchyard_sdk_retry.py`, 4 wiring cases in
`tests/test_sdk_retry_scope_wiring.py`, 11/11 mutants killed, and 1365 related tests green
(providers, settings, retry pacing/cancellation, model registry).

### Totals, and the negative control

| run | binary | checks | result |
| --- | --- | --- | --- |
| round 2c, fixed | `f403ef48...` | 58 | **58/58** (`results-round2c.json`, `run-20261129k.log`) |
| round 2c, pre-fix | `e4784cc9...` | 58 | **53/58** (`results-prefix-round2c.json`, `run-prefix-20261129c.log`) |

The control fails exactly the five assertions that name forwarding: `A4`, `G2`, `K3` on the
wire, and now `M3`, `M6` on the client ladder - where the missing header is replaced by the
ladder's own exponential backoff (`ladder waits=[1.0, 2.0]`, `gaps=[1.02, 2.02]`). Every
other check, including all of N, is invariant, so the set discriminates the defect rather
than the environment.

### What round 2c still does not prove

- The stub is still a scripted local upstream; no provider was contacted and no production
  runtime was activated. `Retry-After` is the only interval spelling exercised.
- M drives the creation ladder through the `openai_chat` wire; the `anthropic` arm's pacing
  is proven by the same shared code path and by its unit tests, not over HTTP here.
- N proves the sibling is reachable while the first leg is refused; it does not measure what
  Switchyard does with the refused leg's cooldown after the request ends.

### Round 2c artefacts (sha256, this directory)

```
b1d36280c88d4bda43914524f1aeb6b406cf366766876eca99802a0f4976b752  retry-stage-20261129/harness.py
15dd62a584621cf284b95716ca0168b84c00021a698d04cad7e09c53f49b5ee7  retry-stage-20261129/stub_scripted.py
ef867de327dddf1013c2d0801932f2a6a832117d3c71943baa2abfc99814255a  retry-stage-20261129/results-round2c.json
2e77d66c0587f208201c1200bc6ed70e6bbb8fa655e73c0f1c268bc21294471b  retry-stage-20261129/results-prefix-round2c.json
16d880de9e0907bf5ea1a6994a429c9487a24ebaabf842ebb21b306bd52077a2  retry-stage-20261129/test_switchyard_sdk_retry.py
2711e16a8c60630be194e277d0a301695ece2d22f44ff2bbc3268f2ec46672a7  retry-stage-20261129/test_sdk_retry_scope_wiring.py
9b4b48998df025a2b83b767d39cc461a42636735b449e1fa44f069260c422f83  retry-stage-20261129/_retry_scope.py
```

Host-side run logs (gitignored, kept beside the run): `run-20261129k.log` (fixed) and
`run-prefix-20261129c.log` (pre-fix control), in `/var/tmp/retry-stage-20261129/`.

