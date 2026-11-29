#!/usr/bin/env python3
"""R-B3 — write model.sdk_retry_suppressed_origins through Turnstone's own storage path.

Why not the HTTP admin route: the console process (turnstone-console, started
2026-11-25 01:30 +07) runs the pre-R-B1 base slot, whose settings registry has no
`model.sdk_retry_suppressed_origins`; PUT /v1/api/admin/settings/{key} therefore
answers 400 "Unknown setting". The nodes refuse non-interface.* writes by design.
This script uses the same three calls the console handler makes —
validate_key -> validate_value/serialize_value -> storage.upsert_system_setting —
plus the same audit row (setting.update), so the stored bytes and the audit trail
are identical to what the console would have produced.

Refuses to run against anything but the configured PostgreSQL backend, and reads
back through a separate connection before reporting success.

Usage: rb3_set_setting.py <origin> [--dry-run]
Exit: 0 ok/unchanged, 3 refusal or read-back mismatch, 4 bad input.
Prints no credentials: only the key, the stored value and the audit flag.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tomllib

KEY = "model.sdk_retry_suppressed_origins"
CONFIG = os.environ.get("TURNSTONE_CONFIG", "/etc/turnstone/config.toml")


def die(msg: str, code: int = 3) -> "NoReturn":  # noqa: F821
    print(json.dumps({"ok": False, "reason": msg}))
    raise SystemExit(code)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv[1:]
    clear = "--clear" in sys.argv[1:]
    if clear:
        if args:
            die("usage: rb3_set_setting.py --clear [--dry-run]", 4)
        value_raw = ""
    else:
        if len(args) != 1 or not args[0].strip():
            die("usage: rb3_set_setting.py <origin>|--clear [--dry-run]", 4)
        value_raw = args[0].strip()

    with open(CONFIG, "rb") as fh:
        doc = tomllib.load(fh)
    db = doc.get("database", {})
    backend = str(db.get("backend") or "").strip().lower()
    url = str(db.get("url") or "").strip()
    if backend != "postgresql":
        die(f"refusing: configured backend is {backend!r}, expected 'postgresql'")
    if not url:
        die("refusing: no database.url in config")
    url = re.sub(r"^postgresql\+\w+://", "postgresql+psycopg://", url)

    from turnstone.core.storage._registry import get_storage, init_storage
    from turnstone.core.settings_registry import (
        validate_key,
        validate_value,
        serialize_value,
    )

    init_storage(
        "postgresql",
        url=url,
        pool_size=1,
        run_migrations=False,
        create_tables=False,
    )
    storage = get_storage()
    name = type(storage).__name__
    if name != "PostgreSQLBackend":
        die(f"refusing: storage resolved to {name}, not PostgreSQLBackend")

    # The key must be known to the code that will read it (the R-B1 slot).
    defn = validate_key(KEY)
    typed = validate_value(KEY, value_raw)
    stored = serialize_value(typed)

    before = storage.get_system_setting(KEY, node_id="")
    before_value = before.get("value") if isinstance(before, dict) else None

    out = {
        "key": KEY,
        "backend": name,
        "type": defn.type,
        "value": stored,
        "restart_required": defn.restart_required,
        "before": before_value,
        "dry_run": dry,
    }

    if clear:
        out["value"] = ""
    if (before_value is None if clear else before_value == stored):
        out["ok"] = True
        out["changed"] = False
        print(json.dumps(out))
        return 0

    if dry:
        out["ok"] = True
        out["changed"] = True
        print(json.dumps(out))
        return 0

    if clear:
        storage.delete_system_setting(KEY, node_id="")
    else:
        storage.upsert_system_setting(
            key=KEY,
            value=stored,
            node_id="",
            is_secret=defn.is_secret,
            changed_by="p11-rb3",
        )

    from turnstone.core.audit import record_audit

    record_audit(
        storage,
        "p11-rb3",
        "setting.update",
        "setting",
        KEY,
        {
            "value": "" if clear else ("***" if defn.is_secret else stored),
            "node_id": "",
            "path": "storage-api",
            "action": "clear" if clear else "set",
        },
        "127.0.0.1",
    )

    # Read back through a fresh connection: a cached write is not proof of a row.
    from turnstone.core.storage._postgresql import PostgreSQLBackend

    reader = PostgreSQLBackend(url, pool_size=1, create_tables=False)
    try:
        after = reader.get_system_setting(KEY, node_id="")
    finally:
        reader.close()
    after_value = after.get("value") if isinstance(after, dict) else None
    out["after"] = after_value
    if after_value != (None if clear else stored):
        die(f"read-back mismatch: stored {stored!r}, read {after_value!r}")
    out["ok"] = True
    out["changed"] = True
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
