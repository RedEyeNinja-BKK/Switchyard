#!/usr/bin/env python3
"""Independent structural checks for the V7.104 topology table."""
import json
import sys

HEADER = "| Client_Tier | Composite_Tier | Grouped_Tier | Direct_Tier | Native_Target / Ctx / Account / Order | Capability / transport | Qualification / eligibility |"
REQUIRED_ROWS = [
    "| chat · smart-route | smart-route | smart-gemini-chat 1",
    "| chat · smart-route | smart-route | smart-gemini-chat 5",
    "| chat · smart-route | smart-route | smart-openrouter-free 1",
    "| chat · smart-route | smart-route | ungrouped · client: smart/chat | direct-openrouter-particle-1-free | `direct-openrouter-particle-1-free` → `openrouter-particle-1-free (particle-ai/particle-1:free)` ·",
    "| chat · ST_Free | ST_Route |",
    "| chat · smart-nt | smart |",
    "| typed · stephen-gemini-live-3-8-flash |",
    "| decision · smart-gemini-decision",
]


def walk(panels):
    for panel in panels:
        yield panel
        if isinstance(panel.get("panels"), list):
            yield from walk(panel["panels"])


def check(path):
    request = json.load(open(path))
    doc = request["dashboard"]
    assert doc["title"].endswith(("V7.104", "V7.105")), doc["title"]
    assert request["expected_version"] in (108, 109)
    assert request["folder_uid"] is None
    flat = {p["id"]: p for p in walk(doc["panels"])}
    panel = flat[12008]
    text = panel["options"]["content"]
    assert panel.get("content") == text
    assert panel["gridPos"]["w"] == 24
    assert HEADER in text
    for needle in REQUIRED_ROWS:
        assert needle in text, needle
    lines = [x for x in text.splitlines() if x.startswith("|")]
    header = lines[0]
    cols = header.count("|") - 1
    assert lines[1].count("|") - 1 == cols, ("delimiter", lines[1])
    for i, line in enumerate(lines):
        assert line.count("|") - 1 == cols, (i, line[:180])
    assert len(lines) > 100, len(lines)
    # No stale release identity is published as CURRENT in the new snapshot block.
    assert "20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5" in flat[12007]["options"]["content"]
    print("V7.104 STRUCTURE PASS: line_rows=%d cols=%d panel_chars=%d" % (len(lines) - 2, cols, len(text)))


if __name__ == "__main__":
    check(sys.argv[1])
