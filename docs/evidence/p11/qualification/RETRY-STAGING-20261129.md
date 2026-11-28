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
| round 2, fixed | `f403ef48…` (debug, this tree) | 40 | **40/40** |
| round 2, pre-fix | `e4784cc9…` (mutant rebuilt and preserved at `/var/tmp/sy-prefix-20261129`) | 40 | 38/40 — exactly `A4` and `G2` fail |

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
