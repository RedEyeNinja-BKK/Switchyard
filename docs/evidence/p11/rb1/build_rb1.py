#!/usr/bin/env python3
"""Build an R-B1 runtime slot from a deployed Turnstone base.

Anchored, insert-only. The four retry paths CANNOT be copied from the source tree:
the deployed bytes carry features the source tree lacks (`model.openai_oauth_store`,
`endpoint_bound_bearer`), so a wholesale copy would silently delete them. This
builder therefore edits the deployed bytes in place, refusing whenever an anchor is
missing or matches more than once, and then proves both directions:

  forward  - the retry scope works (import, configure, suppresses)
  backward - the deployed-only features are still present

Usage:
  build_rb1.py --base <slot> --out <slot> [--apply]

Without --apply it prints the plan only. It never touches the base slot.
"""
import argparse
import hashlib
import pathlib
import py_compile
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PAYLOADS = HERE / "payloads"
FILES = HERE / "files"

PROBE_PY = "/opt/turnstone-venv-v194/bin/python"
SETTINGS = "turnstone/core/settings_registry.py"
PROVIDERS = "turnstone/core/providers/__init__.py"
SERVER = "turnstone/server.py"
RETRY = "turnstone/core/providers/_retry_scope.py"
COMPLETION = 'turnstone/core/completion_recovery.py'
SESSION = 'turnstone/core/session.py'

# The deployed OpenAI returns, replaced to thread **retry_kwargs through.
OPENAI_OLD = (
    "        if base_url:\n"
    "            return OpenAI(base_url=base_url, api_key=openai_key, http_client=http_client)\n"
    "        return OpenAI(api_key=openai_key, http_client=http_client)\n"
)
OPENAI_NEW = (
    "        if base_url:\n"
    "            return OpenAI(\n"
    "                base_url=base_url,\n"
    "                api_key=openai_key,\n"
    "                http_client=http_client,\n"
    "                **retry_kwargs,\n"
    "            )\n"
    "        return OpenAI(api_key=openai_key, http_client=http_client, **retry_kwargs)\n"
)

# Generated from the deployed base slot and the verified staged slot, so that a
# rebuild reproduces the delivered bytes exactly. Do not hand-edit: the two
# ladders below are the R-B1 pacing fix itself and their text is pinned by the
# slot manifest.
PACING_EDITS = [
    ('turnstone/core/completion_recovery.py', "before", '@dataclass\nclass CompletionRecovery:',
     ("insert", "completion_recovery_pacing.insert")),
    ('turnstone/core/session.py', "replace", '    MAX_COMPLETION_REISSUES,\n', ("raw", '    MAX_COMPLETION_REISSUES,\n    RETRY_AFTER_MAX_SECONDS,\n')),
    ('turnstone/core/session.py', "replace", '    local_model_call,\n', ("raw", '    local_model_call,\n    retry_after_delay,\n')),
    ('turnstone/core/session.py', "replace", '                last_err = e\n                delay = self._RETRY_BASE_DELAY * (2**attempt)\n',
     ("raw", '                advertised = retry_after_delay(e)\n                if advertised is not None and advertised > RETRY_AFTER_MAX_SECONDS:\n                    # The upstream named a wait this ladder cannot honour inside one turn.\n                    # Retrying sooner would spend a request it just refused and still fail,\n                    # so the turn ends here; the error keeps its own interval for the caller\n                    # to pace against rather than being shortened into a busy loop.\n                    raise\n                delay = (\n                    advertised\n                    if advertised is not None\n                    else self._RETRY_BASE_DELAY * (2**attempt)\n                )\n')),
    ('turnstone/core/session.py', "replace", '                    terminal = not recovery.consume_reissue(\n                        e,\n                        retryable=lane_error_is_retryable(serving_lane, e),\n                    )\n',
     ("raw", '                    advertised = retry_after_delay(e)\n                    # A named interval the turn cannot afford is terminal, not something to\n                    # shorten: the block below finalizes exactly as any other terminal death.\n                    terminal = advertised is not None and advertised > RETRY_AFTER_MAX_SECONDS\n                    if not terminal:\n                        terminal = not recovery.consume_reissue(\n                            e,\n                            retryable=lane_error_is_retryable(serving_lane, e),\n                        )\n')),
    ('turnstone/core/session.py', "replace", '                    delay = self._RETRY_BASE_DELAY * (2 ** (recovery.reissues - 1))\n',
     ("raw", '                    delay = (\n                        advertised\n                        if advertised is not None\n                        else self._RETRY_BASE_DELAY * (2 ** (recovery.reissues - 1))\n                    )\n')),
]
PATCHED = [SETTINGS, PROVIDERS, SERVER, RETRY, COMPLETION, SESSION]

# (relative file, kind, anchor, payload-or-replacement)
EDITS = [
    (SETTINGS, "before", '        SettingDef(\n            "model.task_effort",',
     ("insert", "settings_registry.insert")),
    (PROVIDERS, "after",
     "from turnstone.core.http_headers import checked_header_value\n",
     ("insert", "providers_import.insert")),
    (PROVIDERS, "after",
     "        http_client = shutdown_on_close(\n"
     "            DefaultHttpxClient(follow_redirects=False)\n"
     "            if endpoint_bound_bearer\n"
     "            else DefaultHttpxClient()\n"
     "        )\n",
     ("insert", "providers_openai.insert")),
    (PROVIDERS, "replace", OPENAI_OLD, ("raw", OPENAI_NEW)),
    (PROVIDERS, "before", "        return anthropic.Anthropic(**kwargs)\n",
     ("insert", "providers_anthropic.insert")),
    (SERVER, "before", "def _reload_model_registry_locked(",
     ("insert", "server_fn.insert")),
    (SERVER, "after",
     "        cs.reload(if_changed=from_timer)  # Ensure latest settings from DB\n",
     ("insert_before_next_blank",)),
    (SERVER, "after",
     "    config_store.reload()  # symmetry with internal_model_reload's cs.reload()\n",
     ("insert_before_next_blank",)),
] + PACING_EDITS

RELOAD_APPLY = (
    "        # Retry scope is a construction-time property of the SDK client, so a\n"
    "        # reloaded declaration has to be applied before any client is rebuilt.\n"
    "        # Cheap and idempotent; the registry drops cached clients below.\n"
    "        _apply_retry_scope(cs)\n"
)
BOOT_APPLY = (
    "    # The retry scope is read off the settings store once here because it is\n"
    "    # consumed at client construction, not per call; internal_model_reload\n"
    "    # applies it again whenever the store is re-read.\n"
    "    _declared_retry_scopes = _apply_retry_scope(config_store)\n"
)

DEPLOYED_ONLY = [
    (SETTINGS, "model.openai_oauth_store"),
    (PROVIDERS, "endpoint_bound_bearer"),
    (SERVER, "_reload_model_registry_locked"),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_edits(root):
    """Apply every edit; return per-file before/after hashes."""
    report = []
    touched = {}
    for rel, kind, anchor, action in EDITS:
        path = root / rel
        text = touched.get(rel) or path.read_text()
        hits = text.count(anchor)
        if hits != 1:
            raise SystemExit(
                f"REFUSED {rel}: anchor matched {hits} times, expected exactly 1\n  {anchor[:80]!r}"
            )
        if action[0] == "raw":
            new = action[1]
        elif action[0] == "insert_before_next_blank":
            body = RELOAD_APPLY if "cs.reload(if_changed" in anchor else BOOT_APPLY
            new = anchor + body
        else:
            payload = (PAYLOADS / action[1]).read_text()
            if kind == "before":
                new = payload + anchor
            elif kind == "after":
                new = anchor + payload
            else:
                raise SystemExit(f"unknown kind {kind}")
        touched[rel] = text.replace(anchor, new, 1)
    for rel, text in touched.items():
        path = root / rel
        before = sha256(path)
        path.write_text(text)
        report.append((rel, before, sha256(path)))
    # The new module.
    dst = root / RETRY
    shutil.copy2(FILES / "_retry_scope.py", dst)
    report.append((RETRY, "(absent)", sha256(dst)))
    return report


def finalize(out, base):
    """Regenerate the manifest and replace the inherited identity with a patch note.

    The base's IDENTITY.json describes the base; leaving it would misstate this
    tree. A derivative slot states its provenance in PATCH-NOTE.json, the idiom
    the history-boundary and channel-attachment slots already use.
    """
    import json

    stale = out / "IDENTITY.json"
    if stale.exists():
        stale.unlink()  # it names the base artifact; keeping it would be a lie
    # The base slot's manifest lists every file under turnstone/ except bytecode,
    # sorted by path. Reproducing that rule (proved by regenerating the base's own
    # manifest byte-for-byte) is what keeps a derivative slot comparable.
    manifest = sorted(
        p for p in (out / "turnstone").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    rows = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n"
            for p in manifest]
    (out / "MANIFEST.sha256").write_text("".join(rows))
    note = {
        "derived_from": base.name,
        "purpose": "retry contract: declare router endpoints whose SDK client must not retry",
        "not_identical_to_source": True,
        "manifest_files": len(rows),
        "patched_files": {
            rel: hashlib.sha256((out / rel).read_bytes()).hexdigest()
            for rel in PATCHED
        },
        "identity_digest": None,
        "identity_digest_note": (
            "not minted: this is a derivative slot. Pinned by MANIFEST.sha256 and "
            "RB1-MANIFEST.txt; the name carries the base's identity short, not a new one."
        ),
    }
    (out / "PATCH-NOTE.json").write_text(json.dumps(note, indent=2, sort_keys=True) + "\n")


def verify_forward(root):
    """Prove the retry scope works, importing only from the built slot."""
    out = subprocess.run(
        [PROBE_PY, str(HERE / "probe.py")],
        env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        capture_output=True, text=True, timeout=120,
    )
    return out.returncode, (out.stdout + out.stderr).strip()


def verify_backward(root):
    """Prove the deployed-only features survived the edit."""
    missing = []
    for rel, needle in DEPLOYED_ONLY:
        if needle not in (root / rel).read_text():
            missing.append(f"{rel}:{needle}")
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    base, out = pathlib.Path(a.base), pathlib.Path(a.out)

    base_hash = hashlib.sha256((base / "PATCH-NOTE.json").read_bytes()).hexdigest() \
        if (base / "PATCH-NOTE.json").exists() else "(no PATCH-NOTE.json)"
    print(f"base {base.name}\n  PATCH-NOTE sha256 {base_hash[:16]}…")

    if not a.apply:
        for rel, kind, anchor, action in EDITS:
            hits = (base / rel).read_text().count(anchor)
            flag = "ok" if hits == 1 else f"ANCHOR x{hits}"
            print(f"  {rel:44s} {kind:24s} {flag}")
        print(f"  {RETRY:44s} {'add':24s} {'ok' if not (base/RETRY).exists() else 'PRESENT'}")
        return 0

    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")
    shutil.copytree(base, out, symlinks=True)
    try:
        return build_into(out, base, base_hash)
    except BaseException:
        # A refused or half-applied slot must never be left where an operator
        # could name it in a drop-in. Remove it, then re-raise.
        shutil.rmtree(out, ignore_errors=True)
        raise


def build_into(out, base, base_hash):
    report = apply_edits(out)
    print("\nedits")
    for rel, before, after in report:
        print(f"  {rel:44s} {before[:16]} -> {after[:16]}")

    for rel in PATCHED:
        py_compile.compile(str(out / rel), doraise=True)
    print(f"syntax: {len(PATCHED)}/{len(PATCHED)} compile")

    missing = verify_backward(out)
    if missing:
        shutil.rmtree(out)
        raise SystemExit(f"REFUSED: deployed-only feature lost: {missing}")
    print(f"backward: {len(DEPLOYED_ONLY)}/{len(DEPLOYED_ONLY)} deployed-only features present")

    rc, out_text = verify_forward(out)
    print(f"forward: rc={rc} {out_text}")
    if rc != 0:
        raise SystemExit("REFUSED: forward probe failed; slot left for inspection at " + str(out))

    finalize(out, base)

    # Manifest.
    lines = [f"slot  {out.name}", f"base  {base.name}", f"base patch-note {base_hash}", ""]
    for rel in PATCHED:
        lines.append(f"{sha256(out/rel)}  {rel}")
    (out / "RB1-MANIFEST.txt").write_text("\n".join(lines) + "\n")
    print("\nmanifest\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
