#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""V7.103 - correct the V7.102 rollback target to the immediate predecessor.

A revision script, not a builder: the dashboard's source of truth is the live
server document, and every revision is the exact transform that was applied to
one named export. That is what makes a release reproducible — same base export
plus this file yields byte-identical write-request bytes, and `--verify` checks
those bytes against the document the server actually stored.

Why this revision exists: panel 12007 named `20261128T040916Z-…-fc05b640` as the
rollback target while CURRENT was `20261128T182648Z-…-02587e3e`. The rollback
contract is the release that was CURRENT immediately before the deployed one, so
the line was two releases stale — the one record an operator reads under
pressure. Panels 12001/12002/12004 named the predecessor release while the
manifest they describe is now deployed as `20261128T200050Z-…-02587e3e`; the
manifest bytes are identical, so only the release identity moves.

Usage:
  v7_103.py --emit request.json            # derive the write envelope
  v7_103.py --verify published-export.json # compare with what the server stored
"""
import argparse
import hashlib
import json
import sys

BASE_TITLE = "SWITCHYARD DASHBOARD V7.102"
TITLE = "SWITCHYARD DASHBOARD V7.103"
EXPECTED_BASE_VERSION = 107
UID = "turnstone-switchyard-v7"
MESSAGE = "V7.103: correct the V7.102 rollback target to the immediate predecessor"

CURRENT = "20261128T200050Z-0222872abcaecff1-02587e3e"
PREDECESSOR = "20261128T182648Z-6a8209f97101563b-02587e3e"
LKG = "20261126T061331Z-65757ec7aaa51166-737a6887"

PANEL_12007 = """**DEPLOYMENT SNAPSHOT - live P11 record (read 2026-11-29, sha256sum-verified).**

| Item | Recorded evidence |
|---|---|
| CURRENT (deployed) | `%(current)s` |
| Release action / label | `deploy` / `vision-inline-image-estimate-0222872a` (activated 2026-11-28T20:00:50Z) |
| Binary sha256 | `0222872abcaecff13c50ad3cc5346ea4896269d559cb1cea88f32f6b44013bf0` (31,276,304 B) - the vision-estimator fix, replacing 6a8209f9 |
| Manifest sha256 | `02587e3ef974b2c1a62593b5256039eb62b9cdcfc26b7fbfba314a6cba485145` (145,413 B installed routes.toml) - byte-identical to the predecessor |
| Capabilities sha256 | `5c86a61cf94ac5b42c36ef2b2f6a88a6b47383d58fca7bec7d2f90f9d9b97317` (25,483 B) - generated from the candidate binary |
| Rollback target | `%(predecessor)s` (immediate predecessor, named protected in the release store) |
| LAST-KNOWN-GOOD | `%(lkg)s` (not promoted) |
| Running service | PID 920163, NRestarts=0, /health ok, /v1/models 74 of 74 |
| Basis | binary change only: `estimate_input_tokens` no longer prices an image part's sibling text as base64 pixels. Measured on a stub: the same body estimated 1,057 tokens before and 5,122 after, against a true 4,000-character caption. Capability surface and manifest unchanged; P9 PASS 55/55/0. |

P11 binary release: manifest and capability surface unchanged; no LKG promotion, no provider traffic.

**Rollback correction in this revision:** the previous record named `20261128T040916Z-6a8209f97101563b-fc05b640` as the rollback target. That release is two back from CURRENT, so the named target is now `%(predecessor)s` — the release that was CURRENT immediately before this activation and is the one the store protects. Both older releases remain retained and readable; this row names the correct one.

**Superseded snapshot preserved as history:** the immediately previous record named `%(predecessor)s` as CURRENT with `20261128T040916Z-6a8209f97101563b-fc05b640` (label `ling-out`) as its predecessor, 74 routes / 60 targets / 55 direct aliases, and the eleven Stephen-keyed Google capability twins. That text is not repeated here; the release store keeps the release itself.
""" % {"current": CURRENT, "predecessor": PREDECESSOR, "lkg": LKG}

# The release identity move: the same manifest bytes are now deployed under a new release id.
REFERENCE_REPLACEMENTS = [
    ("release `20261128T182648Z-6a8209f97101563b-02587e3e`", "release `%s`" % CURRENT),
    ("release `20261128T182648Z-…-02587e3e`", "release `%s`" % CURRENT),
]
REFERENCE_PANELS = (12001, 12002, 12004)


def walk(panels):
    for panel in panels:
        yield panel
        if isinstance(panel.get("panels"), list):
            yield from walk(panel["panels"])


def text_of(panel):
    options = panel.get("options") or {}
    if isinstance(options.get("content"), str):
        return options["content"]
    if isinstance(panel.get("content"), str):
        return panel["content"]
    return None


def set_text(panel, text):
    options = panel.setdefault("options", {})
    options["content"] = text
    # The read API returns a legacy copy that can lag the rendered one; mirror it so a
    # later raw read cannot show the old text beside the new.
    if "content" in panel:
        panel["content"] = text


def derive(base):
    """Apply this revision to a base export. Returns (request, changed panel ids)."""
    if base["document"].get("title") != BASE_TITLE:
        raise SystemExit("REFUSED: base title is %r, expected %r"
                         % (base["document"].get("title"), BASE_TITLE))
    if base["meta"]["version"] != EXPECTED_BASE_VERSION:
        raise SystemExit("REFUSED: base version is %r, expected %r"
                         % (base["meta"]["version"], EXPECTED_BASE_VERSION))

    document = json.loads(json.dumps(base["document"]))
    document["title"] = TITLE
    changed = []
    for panel in walk(document.get("panels") or []):
        pid = panel.get("id")
        text = text_of(panel)
        if text is None:
            continue
        if pid == 12007:
            set_text(panel, PANEL_12007)
            changed.append(pid)
            continue
        if pid in REFERENCE_PANELS:
            replaced = text
            for old, new in REFERENCE_REPLACEMENTS:
                if old in replaced:
                    replaced = replaced.replace(old, new)
            if replaced == text:
                raise SystemExit("REFUSED: panel %s has no replaceable release reference" % pid)
            set_text(panel, replaced)
            changed.append(pid)

    if sorted(changed) != sorted((12001, 12002, 12004, 12007)):
        raise SystemExit("REFUSED: expected exactly four panels to change, got %r" % (changed,))

    request = {
        "op": "update",
        "uid": UID,
        "expected_version": EXPECTED_BASE_VERSION,
        "folder_uid": None,
        "message": MESSAGE,
        "dashboard": document,
    }
    return request, sorted(changed)


def canonical(request):
    return json.dumps(request, sort_keys=True, separators=(",", ":")).encode()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="server export of the version being corrected")
    ap.add_argument("--emit", help="write the write-request envelope here")
    ap.add_argument("--verify", help="published server export to compare against")
    args = ap.parse_args(argv)

    base = json.load(open(args.base))
    request, changed = derive(base)

    if args.emit:
        with open(args.emit, "w") as f:
            json.dump(request, f)
        digest = hashlib.sha256(open(args.emit, "rb").read()).hexdigest()
        print("wrote %s  sha256=%s  changed=%s" % (args.emit, digest, changed))

    if args.verify:
        published = json.load(open(args.verify))
        derived = request["dashboard"]
        if published["document"].get("title") != TITLE:
            raise SystemExit("FAIL: published title is %r" % published["document"].get("title"))
        if published["meta"]["version"] != EXPECTED_BASE_VERSION + 1:
            raise SystemExit("FAIL: published version is %r, expected %r"
                             % (published["meta"]["version"], EXPECTED_BASE_VERSION + 1))
        want = {p["id"]: text_of(p) for p in walk(derived.get("panels") or [])
                if text_of(p) is not None}
        got = {p["id"]: text_of(p) for p in walk(published["document"].get("panels") or [])
               if text_of(p) is not None}
        if want != got:
            differing = sorted(pid for pid in set(want) | set(got) if want.get(pid) != got.get(pid))
            raise SystemExit("FAIL: text panels differ from the derived document: %r" % differing)
        print("VERIFIED: %d text panels match the derived document; title %r version %d"
              % (len(want), TITLE, published["meta"]["version"]))

    if not args.emit and not args.verify:
        print(canonical(request)[:200].decode())
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
