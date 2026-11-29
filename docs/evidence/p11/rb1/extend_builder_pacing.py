#!/usr/bin/env python3
"""One-shot: extend build_rb1.py with the pacing edits the staged slots carry.

The builder as committed could only produce the declaration half of R-B1. The
staged slots carry two further patched files (`completion_recovery.py`,
`session.py`), so a rebuild from the builder did not reproduce them. This
derives the exact old/new pairs from the deployed base and the verified stage,
writes the insert payload, and rewrites `build_rb1.py` with generated constants.

Run once, from the directory holding build_rb1.py.
"""
import difflib
import pathlib

BASE = pathlib.Path("/opt/turnstone-overlays/turnstone-v1.9.4-5776e0453a8cab67")
STAGE = pathlib.Path("/var/tmp/p4-20261129/rb1/out/turnstone-v1.9.4-rb1-5776e0453a8cab67")
HERE = pathlib.Path(__file__).resolve().parent
BUILDER = HERE / "build_rb1.py"
COMPLETION = "turnstone/core/completion_recovery.py"
SESSION = "turnstone/core/session.py"
COMPLETION_ANCHOR = "@dataclass\nclass CompletionRecovery:"
IMPORT_RETRY_ANCHOR = "    MAX_COMPLETION_REISSUES,\n"
IMPORT_DELAY_ANCHOR = "    local_model_call,\n"


def hunks(rel):
    old = (BASE / rel).read_text()
    new = (STAGE / rel).read_text()
    old_l = old.splitlines(keepends=True)
    new_l = new.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, old_l, new_l, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        out.append((tag, "".join(old_l[i1:i2]), "".join(new_l[j1:j2])))
    return out


def main():
    cr = hunks(COMPLETION)
    assert len(cr) == 1 and cr[0][0] == "insert", cr
    # Take the payload as the exact bytes between the preceding statement and the
    # anchor, so that payload + anchor reproduces the staged file including the
    # blank lines on both sides. A difflib "insert" new-text alone drops them.
    text = (STAGE / COMPLETION).read_text()
    idx = text.index(COMPLETION_ANCHOR)
    cut = text.rindex("    return error\n", 0, idx) + len("    return error\n")
    payload = text[cut:idx].lstrip("\n")
    assert payload.startswith("#:")
    assert payload.endswith("\n\n\n")
    assert (BASE / COMPLETION).read_text().replace(
        COMPLETION_ANCHOR, payload + COMPLETION_ANCHOR, 1
    ) == text, "payload does not reproduce the staged file"
    (HERE / "payloads" / "completion_recovery_pacing.insert").write_text(payload)

    s = hunks(SESSION)
    assert [h[0] for h in s] == ["insert"] * 2 + ["replace"] * 3, [h[0] for h in s]
    assert s[0][1] == "" and s[1][1] == ""
    # A pure insert arrives as new-only, so the replacement is "anchor + inserted
    # line": replacing the anchor with just the inserted text deletes the anchor.
    imp_retry = IMPORT_RETRY_ANCHOR + s[0][2]
    imp_delay = IMPORT_DELAY_ANCHOR + s[1][2]
    reps = [(h[1], h[2]) for h in s[2:]]

    # The generated block. repr() everywhere: these strings carry both quote
    # styles, indentation that matters, and em dashes.
    lines = [
        "# Generated from the deployed base slot and the verified staged slot, so that a",
        "# rebuild reproduces the delivered bytes exactly. Do not hand-edit: the two",
        "# ladders below are the R-B1 pacing fix itself and their text is pinned by the",
        "# slot manifest.",
        "PACING_EDITS = [",
        f"    ({COMPLETION!r}, \"before\", {COMPLETION_ANCHOR!r},",
        "     (\"insert\", \"completion_recovery_pacing.insert\")),",
        f"    ({SESSION!r}, \"replace\", {IMPORT_RETRY_ANCHOR!r}, (\"raw\", {imp_retry!r})),",
        f"    ({SESSION!r}, \"replace\", {IMPORT_DELAY_ANCHOR!r}, (\"raw\", {imp_delay!r})),",
    ]
    for old, new in reps:
        lines.append(f"    ({SESSION!r}, \"replace\", {old!r},")
        lines.append(f"     (\"raw\", {new!r})),")
    lines.append("]")
    lines.append(
        "PATCHED = [SETTINGS, PROVIDERS, SERVER, RETRY, COMPLETION, SESSION]"
    )
    block = "\n".join(lines) + "\n\n"

    text = BUILDER.read_text()
    assert "PACING_EDITS" not in text, "already extended"
    old_const = (
        'SERVER = "turnstone/server.py"\n'
        'RETRY = "turnstone/core/providers/_retry_scope.py"\n'
    )
    assert text.count(old_const) == 1
    text = text.replace(
        old_const,
        old_const
        + f'COMPLETION = {COMPLETION!r}\n'
        + f'SESSION = {SESSION!r}\n',
        1,
    )
    marker = "# (relative file, kind, anchor, payload-or-replacement)\nEDITS = ["
    assert text.count(marker) == 1
    text = text.replace(marker, block + marker, 1)
    tail = "     (\"insert_before_next_blank\",)),\n]\n"
    assert text.count(tail) == 1
    text = text.replace(tail, "     (\"insert_before_next_blank\",)),\n] + PACING_EDITS\n", 1)
    # Every place that enumerates the pinned/patched set must name all six files,
    # or the slot ships with a provenance record that omits two of its edits.
    loops = "for rel in (SETTINGS, PROVIDERS, SERVER, RETRY)"
    assert text.count(loops) == 3
    text = text.replace(loops, "for rel in PATCHED")
    assert text.count('print("syntax: 4/4 compile")') == 1
    text = text.replace(
        'print("syntax: 4/4 compile")',
        'print(f"syntax: {len(PATCHED)}/{len(PATCHED)} compile")',
        1,
    )
    BUILDER.write_text(text)
    print("builder extended; payload", len(payload), "bytes;", len(reps), "replacements")


if __name__ == "__main__":
    main()
