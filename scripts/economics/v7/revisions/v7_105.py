#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""V7.105 - repair the rendered V7.104 Client_Tier table.

V7.104's panel 12008 contains the correct 106 generated rows, but its Markdown
delimiter row had eight cells while the header and each row have seven. Grafana
rendered the whole table as literal pipe text. This revision copies the live
V7.104/r109 document byte-for-byte, changes only that delimiter, and advances
the title/version for a CAS write at expected_version 109.

Usage:
  v7_105.py --base v7-rev109-server-export.json --emit v7-105-write-request.json
  v7_105.py --verify v7-rev110-server-export.json
"""
import argparse
import copy
import hashlib
import json

BASE_TITLE = "SWITCHYARD DASHBOARD V7.104"
TITLE = "SWITCHYARD DASHBOARD V7.105"
BASE_VERSION = 109
UID = "turnstone-switchyard-v7"
MESSAGE = "V7.105: renderable 7-column Client_Tier hierarchy table"
BAD_DELIMITER = "|---|---|---|---|---|---|---|---|"
GOOD_DELIMITER = "|---|---|---|---|---|---|---|"
HEADER = ("| Client_Tier | Composite_Tier | Grouped_Tier | Direct_Tier | "
          "Native_Target / Ctx / Account / Order | Capability / transport | "
          "Qualification / eligibility |")


def walk(panels):
    for panel in panels:
        yield panel
        if isinstance(panel.get("panels"), list):
            yield from walk(panel["panels"])


def panel(document, panel_id=12008):
    found = [p for p in walk(document.get("panels", [])) if p.get("id") == panel_id]
    if len(found) != 1:
        raise SystemExit(f"REFUSED: expected exactly one panel {panel_id}, found {len(found)}")
    return found[0]


def table_lines(text):
    return [line for line in text.splitlines() if line.startswith("|")]


def derive(base):
    if base["document"].get("title") != BASE_TITLE:
        raise SystemExit("REFUSED: base title is %r" % base["document"].get("title"))
    if base["meta"]["version"] != BASE_VERSION:
        raise SystemExit("REFUSED: base version is %r" % base["meta"]["version"])
    document = copy.deepcopy(base["document"])
    p = panel(document)
    text = p["options"]["content"]
    if p.get("content") != text:
        raise SystemExit("REFUSED: legacy and options content differ")
    lines = table_lines(text)
    if lines[0] != HEADER or lines[1] != BAD_DELIMITER:
        raise SystemExit("REFUSED: unexpected table header/delimiter")
    if len(lines) != 109:  # header + delimiter + 107 rendered row lines (106 logical records)
        raise SystemExit("REFUSED: expected 107 row lines, got %d" % (len(lines) - 2))
    for i, line in enumerate(lines):
        if i != 1 and line.count("|") - 1 != 7:
            raise SystemExit("REFUSED: row %d has %d cells" % (i, line.count("|") - 1))
    repaired = text.replace(BAD_DELIMITER, GOOD_DELIMITER, 1)
    if repaired == text:
        raise SystemExit("REFUSED: delimiter not replaced")
    p["options"]["content"] = repaired
    p["content"] = repaired
    document["title"] = TITLE
    document.setdefault("tags", [])
    if "v7.105" not in document["tags"]:
        document["tags"].append("v7.105")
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
    p = panel(doc)
    text = p["options"]["content"]
    if p.get("content") != text:
        raise SystemExit("FAIL: legacy content differs")
    lines = table_lines(text)
    if lines[0] != HEADER or lines[1] != GOOD_DELIMITER:
        raise SystemExit("FAIL: table header/delimiter mismatch")
    if len(lines) != 109:
        raise SystemExit("FAIL: expected 107 row lines, got %d" % (len(lines) - 2))
    for i, line in enumerate(lines):
        if line.count("|") - 1 != 7:
            raise SystemExit("FAIL: row %d has %d cells" % (i, line.count("|") - 1))
    for needle in ("openrouter-particle-1-free", "smart-gemini-chat 5", "ST_Gemini_Free 8",
                   "20261130T103509Z-57d8c8fa4747d3ef-4bfdbfb5"):
        if needle not in text:
            raise SystemExit("FAIL: table missing %r" % needle)
    print("VERIFIED: %s version %d, 106 rows, 7 cells, delimiter repaired" % (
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
        with open(args.emit, "w") as f:
            json.dump(request, f)
        print("wrote %s sha256=%s" % (
            args.emit, hashlib.sha256(open(args.emit, "rb").read()).hexdigest()))
    if args.verify:
        verify(json.load(open(args.verify)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
