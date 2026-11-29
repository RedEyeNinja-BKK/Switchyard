#!/usr/bin/env python3
"""Read one Turnstone setting, read-only, for the R-B1 pre-flight.

The pre-flight must prove that `model.sdk_retry_suppressed_origins` is EMPTY
before it changes anything. The supported admin API needs a token this script
does not have (the console answers 401 to a local unauthenticated caller), and
guessing from a log line is not proof. So this helper opens the configured
database in a READ ONLY transaction and reports every stored row for the key.

Output: one JSON array on stdout, e.g. `[]` or `[{"node_id": "", "value": "..."}]`.
Exit 0 when the read succeeded (whatever it found), 3 when it could not be read.
A caller must treat exit 3 as a refusal, never as "empty".
"""
import json
import os
import re
import sys
import tomllib

KEY = sys.argv[1] if len(sys.argv) > 1 else "model.sdk_retry_suppressed_origins"
CONFIG = os.environ.get("TURNSTONE_CONFIG", "/etc/turnstone/config.toml")


def dsn() -> str:
    with open(CONFIG, "rb") as fh:
        doc = tomllib.load(fh)
    url = doc.get("database", {}).get("url", "")
    if not url:
        raise RuntimeError("no database.url in %s" % CONFIG)
    url = re.sub(r"^postgresql\+\w+://", "postgresql://", url)
    return url


def main() -> int:
    try:
        import psycopg  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        print("psycopg unavailable: %s" % exc, file=sys.stderr)
        return 3
    try:
        with psycopg.connect(dsn(), connect_timeout=5, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(
                    "SELECT node_id, value FROM system_settings WHERE key = %s ORDER BY node_id",
                    (KEY,),
                )
                rows = [{"node_id": r[0], "value": r[1]} for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        print("read failed: %s" % exc, file=sys.stderr)
        return 3
    print(json.dumps(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
