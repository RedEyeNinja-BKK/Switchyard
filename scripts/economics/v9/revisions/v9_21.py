#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""V9.21 - minimal 2026-11-30 routing/account text delta on live V9.20/r30.

Source of truth: the live V9.20 raw Grafana readback at revision 30 and the
deployed Switchyard manifest 4bfdbfb5 (routes-20261130-4bfdbfb5.toml). This
revision changes only three text panels nested under panel 91011:

  1048  owner/Stephen OpenRouter boundary and current free-lane membership
  11001 owner/Stephen Google account boundary and dated read boundaries
  1084  account-read freshness is not a liveness or task-completion signal

Every target, panel ID, query and layout field is preserved. The dashboard
version/title advance is CAS-bound to expected_version 30.

Usage:
  v9_21.py --base v9-rev30-server-export.json --emit v9-21-write-request.json
  v9_21.py --verify v9-rev31-server-export.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys

BASE_TITLE = "SWITCHYARD ECONOMICS & TOKEN ACCOUNTING V9.20"
TITLE = "SWITCHYARD ECONOMICS & TOKEN ACCOUNTING V9.21"
BASE_VERSION = 30
UID = "turnstone-switchyard-economics-v9"
MESSAGE = (
    "V9.21: current owner/Stephen routing and account boundaries; preserve all "
    "metrics and panel IDs"
)
MANIFEST_SHA = "4bfdbfb52ee81bc1a1aef4c51d82faccbdd99021ec1547bdbcdaac2b8668cc64"
RELEASE = "20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5"

REPLACEMENTS = {
    1048: (
        "Both OpenRouter accounts are shown because **they are separate billing identities**. "
        "`openrouter` and `openrouter_stephen` hold separately purchased credit; one running "
        "out does not affect the other, so merging them would hide which one is close to "
        "empty and would misstate the exposure.\n\n"
        "Within one account, four figures are easy to confuse and are deliberately kept "
        "apart: **remaining** (what is left), **purchased credit** (what was ever bought), "
        "**total usage** (lifetime consumption) and **this month** (consumption inside the "
        "provider's current month). Remaining is not the difference between the other two "
        "unless no top-up has ever been partial, and this month is not a fraction of total "
        "usage in any fixed way.\n\n"
        "**Scope is not a second account.** The same balance is published under "
        "`scope=\"account\"` and `scope=\"key\"`. They describe the same money from two "
        "vantage points, so adding them would double count it. Every panel here names "
        "the scope it reads.\n\n"
        f"### CURRENT ROUTING ACCOUNT BOUNDARY ({RELEASE})\n\n"
        "The deployed manifest sha256 `4bfdbfb52ee8...` keeps owner and Stephen OpenRouter "
        "lanes separate. Owner `smart-route` is an ordered grouped ladder at 262,144 ctx: "
        "`smart-gemini-chat` (hydrogen, Gemini 3.8, 3.6, 3.5-lite, 3.1-lite), "
        "`smart-openrouter-free` (ERNIE 5.5 Free, owner Particle 1 Free), "
        "`smart-deepseek-flash` (DeepSeek Flash), then `smart-openrouter-paid` "
        "(Tencent HY4 Flash, GLM 5.3 Flash). Stephen `ST_Route` is a callable but "
        "non-advertised composite over `ST_Free` (13 leaves) and `ST_Paid` (3 leaves); "
        "`ST_Gemini_Free` is its 8-leaf peer pool. Automatic owner selection remains "
        "`smart-nt -> smart-route -> smart`; Stephen routes and aliases require explicit "
        "owner selection.\n\n"
        "The owner free lane now shares one owner OpenRouter allowance across ERNIE and "
        "Particle; it does not borrow Stephen's allowance. Stephen Particle remains on the "
        "Stephen credential. Nemotron 3.5 Super VL has `groups=[]` and is absent from "
        "owner automatic agent pools; its direct visual alias remains. Ultra remains "
        "direct-only. Owner Particle is config-admitted and one bounded transport smoke "
        "passed; that is not blanket runtime qualification.\n\n"
        "### SHARED FREE-ALLOWANCE DOMAIN (one budget, not one per leaf)\n\n"
        "Every `:free` OpenRouter leaf on a given credential draws on that account-wide "
        "allowance: owner `llm_clients.openrouter_free` declares "
        "`quota_group = \"openrouter-free-owner\"`, `quota_scope = \"account\"`, "
        "`quota_provider = \"openrouter_free_models\"`, and each leaf carries "
        "`daily_request_limit = 1000` as the owner-supplied per-day budget for that shared "
        "pool. The leaves do not each own 1000 requests: the number is the same pool budget "
        "stated on each member, which is why no per-leaf bucket exists and none may be "
        "added. The Nemotron 3 Ultra leaf is **not deployed** - it is a held candidate and "
        "appears in no count on this dashboard.\n\n"
        "### OPENAI / CODEX IS A SUBSCRIPTION ALLOWANCE, NOT A BALANCE\n\n"
        "The OpenAI figures are an **included subscription allowance** expressed as rate "
        "windows (primary 5-hour, secondary weekly). They are not money, not a purchased "
        "credit, and not interchangeable with the DeepSeek CNY balance or the OpenRouter "
        "USD credit. A window at N% remaining is throughput headroom, not a spend figure."
    ),
    11001: (
        "**GOOGLE DIRECT — OWNER PROJECT `gen-lang-client-0334950145` (number "
        "`728220464386`).** Two independent Google reads, both persisted on disk, "
        "neither of them a live collector:\n\n"
        "- **Cloud Quotas `quotaInfos`** — one authenticated read returned **200 / "
        "113 entries**, recorded 2026-11-22T20:21:39Z. This is a LIMIT definition "
        "snapshot. It is not consumption and not remaining headroom.\n"
        "- **Cloud Monitoring `timeSeries`** — one authenticated read of "
        "`generativelanguage.googleapis.com/generate_content_usage_output_token_count` "
        "returned **200 / 7 series**, recorded 2026-11-22T20:30:00Z, hourly alignment, "
        "summed per model.\n\n"
        "**No exporter is deployed, so nothing on this row is live and nothing "
        "refreshes.** The proposed `switchyard_google_*` contract is NOT emitted by any "
        "process. Every figure below carries the time it was read; a stale figure is "
        "shown as stale rather than smoothed into a green number.\n\n"
        f"**CURRENT MANIFEST BOUNDARY ({RELEASE}).** The deployed manifest sha256 "
        "`4bfdbfb52ee8...` keeps owner Google chat, owner Google typed lanes, Stephen "
        "Google chat (`ST_Gemini_Free`, 8 native aliases) and Stephen Google typed lanes "
        "on separate credentials and quota scopes. Owner `smart-route` contains five "
        "owner Gemini chat leaves; `smart-nt` keeps its separate bounded membership. "
        "Google capability lanes (decisions, speech, transcription, translate, Live, "
        "music, embed and rerank) are typed operations, never chat candidates. A declared "
        "capability is an admission gate, not proof of a completed task.\n\n"
        "**Credential note (measured this run, correcting an earlier assumption):** "
        "Monitoring answered **200 without any `x-goog-user-project` header** and **403 "
        "with it** — `This API method requires billing to be enabled ... project "
        "#259069107957`. So the durable consumer project is still undecided, and a "
        "one-time read is not a durable unattended credential. Nothing here is "
        "authorised to run on a schedule."
    ),
    1084: (
        "`switchyard.economics_account_freshness_seconds` is recorded **only when "
        "a read succeeds**, and its value is the elapsed time since the previous "
        "success. Two consequences follow, and both matter for reading this "
        "dashboard.\n\n"
        "It reports the **polling cadence** — roughly five minutes for a healthy "
        "provider — not the age of the balance on screen. A panel labelled \"Status\" "
        "showing `5 mins` was reporting the cadence, not saying the account was "
        "healthy five minutes ago.\n\n"
        "It **cannot reveal staleness**. When reads start failing, no new value is "
        "recorded, so the gauge keeps its last interval and the panel goes on showing "
        "a healthy-looking number while the balance it describes gets older. That is "
        "why read health is shown from `account_fetch_total` by outcome instead: a "
        "flat `ok` count beside a rising failure count is the actual signal, and it "
        "is what section 1's ACCOUNT READ HEALTH table displays.\n\n"
        "**It is not a task-completion signal.** A healthy scrape, HTTP 200, a tool "
        "call and a final text fragment do not prove an agent finished its objective "
        "or wrote the required artifact. Durable completion checking must compare "
        "the requested objective and artifact, checkpoint progress before a risky "
        "hand-off, and resume only through an eligible route when an earlier route "
        "cannot serve (including prompt refusal). Never silently drop a declared "
        "capability or borrow a Stephen account for owner work."
    ),
}


def walk(panels):
    for panel in panels:
        yield panel
        if isinstance(panel.get("panels"), list):
            yield from walk(panel["panels"])


def panel_by_id(document, panel_id):
    found = [p for p in walk(document.get("panels", [])) if p.get("id") == panel_id]
    if len(found) != 1:
        raise SystemExit(f"REFUSED: expected exactly one panel {panel_id}, found {len(found)}")
    return found[0]


def snapshot(document):
    """Everything the writer must not change: ids, queries and layout."""
    out = []
    for p in walk(document.get("panels", [])):
        out.append((
            p.get("id"), p.get("type"), p.get("title"),
            json.dumps(p.get("gridPos"), sort_keys=True),
            json.dumps(p.get("targets"), sort_keys=True),
        ))
    return out


def derive(base):
    if base["document"].get("title") != BASE_TITLE:
        raise SystemExit("REFUSED: base title is %r" % base["document"].get("title"))
    if base["meta"]["version"] != BASE_VERSION:
        raise SystemExit("REFUSED: base version is %r" % base["meta"]["version"])
    document = copy.deepcopy(base["document"])
    before = snapshot(document)
    for panel_id, text in REPLACEMENTS.items():
        p = panel_by_id(document, panel_id)
        if p.get("type") != "text":
            raise SystemExit(f"REFUSED: panel {panel_id} is not text")
        opts = p.get("options") or {}
        if "content" in p and p.get("content") != opts.get("content"):
            raise SystemExit(f"REFUSED: legacy and options content differ in {panel_id}")
        opts["content"] = text
        p["options"] = opts
        if "content" in p:
            p["content"] = text
    if snapshot(document) != before:
        raise SystemExit("REFUSED: ids/types/titles/layout/targets changed")
    if document.get("title") != BASE_TITLE:
        raise SystemExit("REFUSED: source title changed unexpectedly")
    document["title"] = TITLE
    tags = document.setdefault("tags", [])
    if "v9.21" not in tags:
        tags.append("v9.21")
    return {
        "op": "update",
        "uid": UID,
        "expected_version": BASE_VERSION,
        "folder_uid": None,
        "message": MESSAGE,
        "dashboard": document,
    }


def verify(published):
    doc = published["document"]
    if doc.get("title") != TITLE or published["meta"]["version"] != BASE_VERSION + 1:
        raise SystemExit("FAIL: title/version mismatch: %r / %r" % (
            doc.get("title"), published["meta"]["version"]))
    for panel_id, text in REPLACEMENTS.items():
        p = panel_by_id(doc, panel_id)
        if (p.get("options") or {}).get("content") != text:
            raise SystemExit(f"FAIL: panel {panel_id} content mismatch")
        if "content" in p and p.get("content") != text:
            raise SystemExit(f"FAIL: panel {panel_id} legacy content mismatch")
    for needle in (RELEASE, "smart-nt -> smart-route -> smart", "ST_Route",
                   "owner Particle 1 Free", "task-completion signal"):
        blob = "".join((p.get("options") or {}).get("content", "")
                       for p in walk(doc.get("panels", [])))
        if needle not in blob:
            raise SystemExit("FAIL: missing %r" % needle)
    print("VERIFIED: %s version %d, 3 text panels updated, all panel IDs/targets preserved" % (
        TITLE, published["meta"]["version"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--emit")
    ap.add_argument("--verify")
    args = ap.parse_args(argv)
    if bool(args.emit) == bool(args.verify):
        return 2
    if args.emit:
        if not args.base:
            raise SystemExit("--emit requires --base")
        request = derive(json.load(open(args.base)))
        with open(args.emit, "w", encoding="utf-8") as f:
            json.dump(request, f, indent=1)
            f.write("\n")
        print("wrote %s sha256=%s" % (
            args.emit, hashlib.sha256(open(args.emit, "rb").read()).hexdigest()))
    if args.verify:
        verify(json.load(open(args.verify)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
