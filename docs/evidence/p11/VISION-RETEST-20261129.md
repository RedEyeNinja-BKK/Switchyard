# Vision estimator — end-to-end retest and a controlled measurement (2026-11-29)

Deployed build under test: `20261128T200050Z-0222872abcaecff1-02587e3e`,
binary `0222872abcaecff13c50ad3cc5346ea4896269d559cb1cea88f32f6b44013bf0`
(31,276,304 B), source `3f72ab74`, manifest `02587e3e`. `CURRENT` read from the release
directory, not from memory. Nothing was deployed, restarted or promoted for this work.

## 1. Human retest — closed

A real Discord attachment was sent into the live agent session at 03:49 BKK
(2026-11-28T20:49Z): one 1440x1440 picture, 2,730 KB, with a one-line caption. The agent
answered at 03:50 BKK with a correct description of the scene — plants, ground cover,
structure, lighting, and an explicit statement that no text appeared in the image.

- Admitted: yes. Answered: yes. Described the image: yes.
- No refusal about input size. No estimate in the 100k-250k band.
- Session was not reset, so this exercised the accumulated-context path.

The describing call was an `ST_Route` call: `tools.media` is null in `openclaw.json` and the
agent default model is `switchyard-vm/ST_Route` with `input: ["text","image"]`, so the
attachment rides inside the main agent request rather than through a separate media provider.

## 2. Controlled A/B — the number the retest could not isolate

The decision log records no image marker, so a single historical row cannot be attributed to
the attachment by inspection. Rather than infer, the estimator was measured directly on the
same binary and the same lane (`direct-google-stephen-gemini-3.5-flash-lite`, a single
Stephen free target, chosen so no composite crossing is possible). Identical caption, two
requests differing only by the image:

| request | body | gate estimate `input_tokens` | provider `prompt_tokens` |
|---|---|---|---|
| caption only | 213 B | **46** | 18 |
| caption + 2.8 MB PNG (inline data URI) | 3,741,344 B | **4,148** | 1,107 |

Image charge = 4,148 − 46 = **4,102 tokens**, with provider usage confirming the image was
actually transmitted (18 → 1,107 prompt tokens). Against the pre-fix behaviour that priced
base64 as text, the same body would have been ~935,000 tokens.

The estimator is conservative in the safe direction: it charges a flat ~4,096 per inline
image where the provider billed ~1,089. Admission therefore errs toward refusal, not toward
over-admission.

Note on the pass criterion: "estimate near 4,096 + caption/4" holds for a request whose
context is small. In the live session the same image sat inside a ~95k-token context, so the
*absolute* estimate there is context-dominated. The delta is the meaningful quantity, and the
A/B isolates it.

## 3. `ST_Route` uses Stephen's routes only — verified

Requested invariant: `ST_Route` must never use the operator's routes. It holds in the deployed
manifest, and it held in traffic.

Static composition, read from the deployed `routes.toml`:

- `ST_Route` = composite of children `ST_Free`, `ST_Paid`; `cross_on = credential_block`.
- `ST_Free`: 12 targets, clients `google_gemini_stephen`, `google_gemma_31b_stephen`,
  `openrouter_stephen`. Non-Stephen targets: **none**.
- `ST_Paid`: 3 targets, all `openrouter_stephen`. Non-Stephen targets: **none**.
- Union of the two pools: 15 targets, 0 non-Stephen.

Traffic, 2026-11-28 onward: 23 `ST_Route` calls, `child_route = ST_Free` for 23/23,
crossings to `ST_Paid`: **0**, `cross_child_reason` empty throughout.

Credential separation is real, not naming: `google_gemini` reads
`SWITCHYARD_GEMINI_API_KEY` while `google_gemini_stephen` reads
`SWITCHYARD_GEMINI_STEPHEN_API_KEY`; likewise `openrouter` vs `openrouter_stephen`.

Measurement trap worth recording: the routing logs report `served` and `final_target` as the
**model id**, and the operator and Stephen Google twins share `id = "gemini-3.5-flash-lite"`.
The model name therefore cannot identify whose credential answered. The identifying fields are
`child_route` in `routing.jsonl` and `llm_client` on the target — read those, not the model id.

`ST_Paid` is Stephen's own paid OpenRouter key, not the operator's credential, so a crossing
would be Stephen's spend rather than the operator's. If the invariant is meant to forbid
*any* spend, that is a different change (`cross_on` removed / `ST_Paid` dropped from the
composite) and is not implied by the requirement as stated.

## 4. Free capacity at the time of the test

Local budget counters for Stephen's free Google lanes, day 20785:
`gemini-3.5-flash-lite` 14/500 spent, `gemini-3.1-flash-lite` 7/500 spent. No paid capacity was
used by the retest or by the A/B; the A/B consumed two requests on
`direct-google-stephen-gemini-3.5-flash-lite`.

## 5. What this round does not prove

- Agent-level invocation of the `st-google` plugin adapters (§8 of
  `OPENCLAW-STEPHEN-CAPABILITIES.md`) — still requires registration, which is an activation.
- That a *historical* retest row carried the image, by row inspection alone. The A/B supplies
  the number; the log cannot supply attribution because it records no image marker. If row-level
  attribution is required, the durable fix is to record an image-part count on the decision
  record, which is a source change.
