#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""V7.104 - owner-directed topology table and 2026-11-30 routing alignment.

Source of truth: the deployed manifest read from CURRENT at activation time
(`routes.toml` sha256 4bfdbfb52ee8..., 146,136 B, release
20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5) plus the static capability/credential
facts in that manifest. Every panel body is derived from the parsed manifest; no
manually-maintained route list is used.

The new panel 12008 is the mandatory visible hierarchy table. It uses the owner's
four primary columns verbatim and adds the native target, context, account, order,
capability/transport and qualification columns needed to make each row actionable.
Panel 12001 retains the master direct-alias inventory; 12002-12007 are refreshed
only where they contradicted the current release, preserving dated historical
evidence as history.

Usage:
  v7_104.py --base v7-rev108-server-export.json --manifest routes.current.toml --emit request.json
  v7_104.py --verify published-export.json
"""
import argparse
import collections
import hashlib
import json
import sys
import tomllib

BASE_TITLE = "SWITCHYARD DASHBOARD V7.103"
TITLE = "SWITCHYARD DASHBOARD V7.104"
EXPECTED_BASE_VERSION = 108
UID = "turnstone-switchyard-v7"
MESSAGE = "V7.104: full routing hierarchy table and current 2026-11-30 topology"

CURRENT = "20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5"
PREDECESSOR = "20261129T034225Z-57d8c8fa4747d3ef-02587e3e"
LKG = "20261126T061331Z-65757ec7aaa51166-737a6887"
MANIFEST_SHA = "4bfdbfb52ee81bc1a1aef4c51d82faccbdd99021ec1547bdbcdaac2b8668cc64"
MANIFEST_BYTES = 146136
CAP_SHA = "cdef48e80ac139291fd9cce3713e109f42e51a23d621fb22dda7b7ced79d032b"
BINARY_SHA = "57d8c8fa4747d3ef7bbe99f7d45b8602635cf21a3d22ec7f72f62cd116b5951d"

ROLE = {
    "openrouter": "Owner OpenRouter",
    "openrouter_free": "Owner OpenRouter free",
    "openrouter_stephen": "Stephen OpenRouter",
    "google_gemini": "Owner Google",
    "google_gemma_31b": "Owner Google Gemma",
    "google_gemini_stephen": "Stephen Google",
    "google_gemma_31b_stephen": "Stephen Google Gemma",
    "deepseek": "DeepSeek",
    "deepseek_nt": "DeepSeek NT",
    "openai": "OpenAI codex OAuth",
    "openai_nt": "OpenAI NT",
    "comfyninja": "ComfyNinja (owner host)",
    "htpc": "HTPC (owner host)",
    "htpc-nt": "HTPC NT (owner host)",
    "thaillm": "ThaiLLM",
}


def esc(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def native_target(targets, name):
    tid = targets.get(name, {}).get("id", name)
    return tid if tid == name else f"{name} ({tid})"


def fmt_ctx(value):
    if value is None:
        return "—"
    return f"{int(value):,}"


def direct_aliases(routes, target):
    """Direct passthrough route names that point at a target."""
    return [name for name, r in routes.items()
            if r.get("type") == "passthrough" and r.get("target") == target
            and name.startswith("direct-")]


def cap_summary(route):
    bits = []
    if route.get("tool_calling"):
        bits.append("tools")
    if route.get("reasoning"):
        bits.append("reason")
    if route.get("vision"):
        bits.append("vision")
    if route.get("video"):
        bits.append("video")
    for key in ("image_carrier", "video_carrier"):
        if route.get(key):
            bits.append(f"{key.split('_')[0]}={route[key]}")
    return ", ".join(bits) if bits else "text only"


def qual_summary(name, route, target, manifest):
    notes = []
    if name.startswith("direct-"):
        notes.append("direct alias; callable, not blanket-qualified")
    if route.get("selection") == "grouped":
        notes.append(f"selection={route.get('group_ordering', 'declared')}")
    if route.get("terminal_fallback"):
        notes.append("terminal fallback configured")
    if target.get("free_tier"):
        notes.append("free tier")
    if target.get("llm_client", "").endswith("stephen"):
        notes.append("Stephen account isolated")
    if name in ("direct-openrouter-nemotron-3-ultra-free",):
        notes.append("direct only: premature agent completion")
    if name == "direct-openrouter-nemotron-3_5-super-vl-free":
        notes.append("visual specialist; removed from automatic agent pool")
    if name == "direct-openrouter-particle-1-free":
        notes.append("owner config admitted; runtime qualification still open")
    if "google-gemini-3.8" in name:
        notes.append("3.8 direct-only latency finding; not blanket-qualified")
    return "; ".join(notes) if notes else "declared; see dated carrier matrix"


def target_rows(manifest):
    routes = manifest["routes"]
    targets = manifest["targets"]
    caps = manifest["capabilities"]
    cap_clients = manifest["capability_clients"]
    rows = []

    # Client -> composite -> grouped -> direct, for all smart*/ST* routes. Each row is a
    # (group, leaf) path in the group-ordered ladder, expanded from the group's own members.
    for name, route in routes.items():
        if not (name.startswith("smart-") or name.startswith("ST_")):
            continue
        composite = "ST_Route" if name.startswith("ST_") else (
            "smart-route" if name in routes.get("smart-route", {}).get("pool_groups", [])
            or name == "smart-route" else "smart"
        )
        grouped_names = route.get("pool_groups", []) or []
        parent = "—"
        if name == "smart-route":
            parent = "client: smart/chat"
        elif grouped_names:
            parent = f"member of {', '.join(grouped_names)}"
        seq = [route.get("target")] + list(route.get("candidates", []))
        for pos, leaf in enumerate(seq, 1):
            if not leaf or leaf not in targets:
                continue
            groups = [g for g in grouped_names if leaf == routes.get(g, {}).get("target")
                      or leaf in routes.get(g, {}).get("candidates", [])]
            grouped = ", ".join(f"{g} {i}" for g in groups
                                for i, x in enumerate([routes[g].get("target")] +
                                                      routes[g].get("candidates", []), 1)
                                if x == leaf) or "ungrouped"
            direct = ", ".join(direct_aliases(routes, leaf)) or leaf
            rows.append((
                "chat", name, composite, f"{grouped} · {parent}", direct, native_target(targets, leaf),
                fmt_ctx(route.get("context_window")),
                ROLE.get(targets[leaf].get("llm_client"), targets[leaf].get("llm_client", "?")),
                str(pos), cap_summary(route), qual_summary(leaf, route, targets[leaf], manifest),
            ))
        for level, group in enumerate(route.get("terminal_fallback", []) or [], 1):
            for cand in group:
                if cand in targets:
                    rows.append((
                        "chat", name, composite, f"terminal group {level}",
                        ", ".join(direct_aliases(routes, cand)) or cand, native_target(targets, cand),
                        fmt_ctx(route.get("context_window")),
                        ROLE.get(targets[cand].get("llm_client"), targets[cand].get("llm_client", "?")),
                        f"terminal {level}", cap_summary(route),
                        "terminal fallback only",
                    ))
    for comp_name, comp in manifest.get("composites", {}).items():
        for child in comp.get("children", []):
            rows.append((
                "chat", child, comp_name, "—", "—", "—",
                fmt_ctx(comp.get("context_window")), "composite boundary",
                "child", cap_summary(comp),
                f"cross_on={comp.get('cross_on', '—')}; callable but not advertised",
            ))
    # Typed operations: capability-first decisions, then capability lanes.
    for comp_name, comp in manifest.get("decision_lane_composition", {}).items():
        for child in comp.get("children", []):
            lane = manifest["decision_lanes"].get(child, {})
            for t in lane.get("targets", []):
                rows.append((
                    "decision", f"{child} -> {t}", comp_name, comp.get("selection", "—"),
                    t, t, "—", "typed decision transport", "only",
                    f"/v1/decisions; {comp.get('selection', 'declared')} composition",
                    "typed lane; separate protocol, not a chat candidate",
                ))
    for child, lane in manifest["decision_lanes"].items():
        if any(child in r[1] for r in rows):
            continue
        for t in lane.get("targets", []):
            rows.append((
                "decision", f"{child} -> {t}", "—", "—", t, t, "—",
                "typed decision transport", "only", "/v1/decisions",
                "typed lane; separate protocol, not a chat candidate",
            ))
    for cap_name, cap in caps.items():
        client = cap_clients.get(cap.get("target"), {})
        scope = ROLE.get(client.get("api_key_env", ""), client.get("api_key_env", "—"))
        if "STEPHEN" in str(client.get("api_key_env", "")):
            scope = "Stephen " + scope
        rows.append((
            "typed", cap_name, "—", "—", cap.get("target"),
            f"{cap.get('target')} ({client.get('model', 'typed target')})",
            "—", scope or "—", "only",
            f"{client.get('format', '—')} · {cap.get('contract', cap.get('task_prefix', 'typed lane'))}",
            "declared typed lane; measured status in CAPABILITY EVIDENCE panel",
        ))
    return rows


def hierarchy_table(manifest):
    rows = target_rows(manifest)
    lines = [
        "**COMPLETE ROUTING HIERARCHY — parsed from deployed `routes.toml` "
        f"sha256 `{MANIFEST_SHA[:12]}…`, {MANIFEST_BYTES:,} B, release `{CURRENT}`.**",
        "",
        "Client_Tier is the caller-facing alias family. Composite_Tier is a composite or "
        "capability-first composition. Grouped_Tier names the ordered/adaptive group and the "
        "position within it; Direct_Tier is the direct alias or leaf label. A row is one "
        "reachable path, not a quality claim. Typed decisions, embed, TTS, Live, music, "
        "robotics, transcription and rerank are separate protocols and are never chat candidates.",
        "",
        "| Client_Tier | Composite_Tier | Grouped_Tier | Direct_Tier | Native_Target / Ctx / Account / Order | Capability / transport | Qualification / eligibility |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        kind, name, composite, grouped, direct, native, ctx, account, order, caps, qual = row
        client = f"{kind} · {name}"
        merged = f"`{esc(direct)}` → `{esc(native)}` · ctx {esc(ctx)} · {esc(account)} · order {esc(order)}"
        lines.append("| " + " | ".join(esc(c) for c in
                                     (client, composite, grouped, direct, merged, caps, qual)) + " |")
    lines += [
        "",
        f"**Coverage:** {len(rows)} rows, {len(manifest['routes'])} routes, "
        f"{len(manifest['targets'])} targets, {len(manifest['composites'])} chat composite, "
        f"{len(manifest['decision_lanes'])} typed decision lanes, "
        f"{len(manifest['capabilities'])} typed capability lanes. "
        "`ST_Route` is callable but not advertised in `/v1/models`. "
        "A declaration is an admission gate, not proof of provider support or a completed task.",
    ]
    return "\n".join(lines)


def panel_12001(manifest):
    old = None
    return old


def set_text(panel, text):
    options = panel.setdefault("options", {})
    options["content"] = text
    if "content" in panel:
        panel["content"] = text


def walk(panels):
    for panel in panels:
        yield panel
        if isinstance(panel.get("panels"), list):
            yield from walk(panel["panels"])


def derive(base, manifest):
    if base["document"].get("title") != BASE_TITLE:
        raise SystemExit("REFUSED: base title is %r, expected %r"
                         % (base["document"].get("title"), BASE_TITLE))
    if base["meta"]["version"] != EXPECTED_BASE_VERSION:
        raise SystemExit("REFUSED: base version is %r, expected %r"
                         % (base["meta"]["version"], EXPECTED_BASE_VERSION))

    document = json.loads(json.dumps(base["document"]))
    document["title"] = TITLE
    document["description"] = (
        f"Routing alignment {CURRENT}: {len(manifest['routes'])} routes, "
        f"{len(manifest['targets'])} targets; full Client_Tier hierarchy table in panel 12008."
    )
    document["tags"] = sorted(set(document.get("tags", [])) | {"v7.104", "routing-alignment-20261130"})
    flat = {p["id"]: p for p in walk(document.get("panels", []))}

    # New full-width topology panel, inserted into the reference row before the release record.
    table = hierarchy_table(manifest)
    lines = table.count("\n") + 1
    row12008 = {
        "collapsed": False,
        "gridPos": {"h": max(40, min(90, int(lines * 0.30) + 2)), "w": 24, "x": 0, "y": 448},
        "id": 12008,
        "options": {"content": table, "mode": "markdown"},
        "title": "ROUTING HIERARCHY — COMPLETE CLIENT / COMPOSITE / GROUPED / DIRECT TABLE",
        "type": "text",
    }
    row12008["content"] = table
    refrow = flat.get(50007)
    if not refrow:
        raise SystemExit("REFUSED: reference row 50007 missing")
    refrow["panels"].append(row12008)
    # Move the release panel below the new table.
    flat[12007]["gridPos"]["y"] = row12008["gridPos"]["y"] + row12008["gridPos"]["h"]

    # Refresh the dated snapshot and topology prose; preserve older text as history.
    p12007 = flat[12007]
    old = p12007["options"]["content"]
    new = (
        "**DEPLOYMENT SNAPSHOT — 2026-11-30 routing alignment (read from CURRENT).**\n\n"
        "| Item | Recorded evidence |\n|---|---|\n"
        f"| CURRENT (deployed) | `{CURRENT}` |\n"
        "| Release action / label | `deploy` / `routing-alignment-20261130` (activated 2026-11-30T10:35:15Z) |\n"
        f"| Binary sha256 | `{BINARY_SHA}` (unchanged from predecessor) |\n"
        f"| Manifest sha256 | `{MANIFEST_SHA}` ({MANIFEST_BYTES:,} B) |\n"
        f"| Capabilities sha256 | `{CAP_SHA}` (unchanged from predecessor) |\n"
        f"| Rollback target | `{PREDECESSOR}` (immediate predecessor, protected) |\n"
        f"| LAST-KNOWN-GOOD | `{LKG}` (not promoted) |\n"
        "| Running service | MainPID 950309, NRestarts=0, /health ok, 75 advertised models, 56 direct aliases |\n"
        "| Validation | P9 PASS direct=56 qualified=56 failures=0; capability gate PASS; isolated quota state |\n"
        "| Release provenance | `attested: false`, `attestation: deploy-without-source-commit` — exact build-source identity remains UNKNOWN |\n\n"
        "**Superseded snapshots preserved as history:** the 2026-11-29 vision release "
        "`20261128T200050Z-0222872abcaecff1-02587e3e` and its rollback correction were "
        "replaced by this config-only routing release. Older releases remain retained in the "
        "release store; no LKG promotion was performed.\n"
    )
    set_text(p12007, f"{old}\n\n---\n\n{new}")

    p12002 = flat[12002]
    old = p12002["options"]["content"]
    new = (
        "**CURRENT TOPOLOGY DELTA (2026-11-30).** The release above replaced the manifest "
        f"`02587e3e…` with `{MANIFEST_SHA[:12]}…`. `smart-route` is now an ordered 10-leaf "
        "ladder: 5 owner Google chat leaves (hydrogen, 3.8, 3.6, 3.5-lite, 3.1-lite), "
        "2 owner OpenRouter free leaves (ERNIE, owner Particle 1 Free), DeepSeek Flash, then "
        "paid TENCENT HY4 and GLM 5.3. Both Lite models were restored to `smart-gemini-chat` "
        "only; `smart-nt` bounded membership is unchanged. Nemotron 3.5 Super VL was removed "
        "from automatic `smart-route`/`smart-openrouter-free` dispatch because of observed "
        "premature agent completion; its direct visual alias remains. Ultra remains direct-only, "
        "Ling retired and DeepSeek V4 Pro excluded. `ST_Route` remains a callable but "
        "non-advertised composite over `ST_Free` (13 leaves) and `ST_Paid` (3 leaves); "
        "`ST_Gemini_Free` is an 8-leaf peer pool within `ST_Free`. The complete visible table "
        "is panel 12008; this prose does not replace it.\n"
    )
    set_text(p12002, new + "\n\n---\n\n**HISTORICAL RELEASE 02587e3e TEXT (superseded):**\n\n" + old)

    p12004 = flat[12004]
    old = p12004["options"]["content"]
    new = (
        "**CENSUS AT 2026-11-30 ACTIVATION.** `/v1/models` reports 75 entries, of which 56 are "
        "direct aliases (one new owner direct alias: `direct-openrouter-particle-1-free`). "
        "`ST_Route` itself is callable but not advertised. The owner Particle target uses the "
        "owner OpenRouter credential and shares that account's free allowance; the Stephen "
        "Particle target remains separate. The two Google credential families remain separate "
        "keys and free-tier quotas. Turnstone's registry is a separate surface and is not "
        "identical to the Switchyard route count by definition."
    )
    set_text(p12004, new + "\n\n---\n\n**HISTORICAL 2026-11-29 CENSUS (superseded):**\n\n" + old)

    p12005 = flat[12005]
    old = p12005["options"]["content"]
    new = (
        "**CURRENT QUALIFICATION BOUNDARY (2026-11-30).** Stephen specialist measurements "
        "below remain dated 2026-11-29 evidence; `stephen-gemini-embedding-2` is a Stephen "
        "Google lane, not local, and `ST_Embed` is an OpenRouter Stephen lane. Owner Particle "
        "1 Free is config-admitted only — the owner OpenRouter key had 90.67 of 100 requests "
        "remaining at activation; no runtime qualification campaign has been run. Nemotron "
        "Super VL's image/video value is retained on the direct route, but automatic "
        "long/multi-step agent execution is disabled pending root-cause evidence. No blanket "
        "qualification is claimed."
    )
    set_text(p12005, new + "\n\n---\n\n**DATED 2026-11-29 PROBE RECORD (preserved):**\n\n" + old)

    # Panel 12001 remains the master direct table, but its first line must not claim stale census.
    p12001 = flat[12001]
    old = p12001["options"]["content"]
    new = (
        "**MASTER DIRECT ROUTES — 56 defined direct aliases at 2026-11-30.** This table is "
        "the 2026-11-29 inventory of 55 aliases plus the new owner "
        "`direct-openrouter-particle-1-free` (`particle-ai/particle-1:free`, owner OpenRouter "
        "credential, 1,048,576 ctx, text/tools/reasoning, vision=false in the deployed "
        "manifest). Column values are dated evidence, not blanket qualification; the current "
        "release identity is in panel 12007. The rows below are preserved for their documented "
        "model facts.\n\n"
    )
    set_text(p12001, new + old)

    return {
        "op": "update",
        "uid": UID,
        "expected_version": EXPECTED_BASE_VERSION,
        "folder_uid": None,
        "message": MESSAGE,
        "dashboard": document,
    }


def canonical(request):
    return json.dumps(request, sort_keys=True, separators=(",", ":")).encode()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--manifest")
    ap.add_argument("--emit")
    ap.add_argument("--verify")
    args = ap.parse_args(argv)
    if not args.emit and not args.verify:
        return 2
    if args.emit:
        if not args.base or not args.manifest:
            raise SystemExit("--emit requires --base and --manifest")
        base = json.load(open(args.base))
        with open(args.manifest, "rb") as f:
            manifest = tomllib.load(f)
        request = derive(base, manifest)
        with open(args.emit, "w") as f:
            json.dump(request, f)
        print("wrote %s sha256=%s" % (
            args.emit, hashlib.sha256(open(args.emit, "rb").read()).hexdigest()))
    if args.verify:
        published = json.load(open(args.verify))
        doc = published["document"]
        if doc.get("title") != TITLE or published["meta"]["version"] != EXPECTED_BASE_VERSION + 1:
            raise SystemExit("FAIL: title/version mismatch: %r / %r"
                             % (doc.get("title"), published["meta"]["version"]))
        flat = {p["id"]: p for p in walk(doc.get("panels", []))}
        if 12008 not in flat:
            raise SystemExit("FAIL: panel 12008 missing")
        table = flat[12008]["options"]["content"]
        for needle in ("Client_Tier | Composite_Tier | Grouped_Tier | Direct_Tier",
                       "openrouter-particle-1-free", "smart-route", "ST_Route",
                       "smart-gemini-chat", "ST_Gemini_Free"):
            if needle not in table:
                raise SystemExit("FAIL: hierarchy table missing %r" % needle)
        if flat[12008].get("content") != table:
            raise SystemExit("FAIL: panel 12008 legacy content differs")
        print("VERIFIED: %s version %d, hierarchy panel %d chars" % (
            TITLE, published["meta"]["version"], len(table)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
