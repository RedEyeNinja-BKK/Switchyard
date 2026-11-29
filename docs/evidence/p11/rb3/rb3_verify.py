"""R-B3 verification: read the stored setting the way the nodes do.

Opens the configured PostgreSQL backend, builds a ConfigStore for a given
node_id, and applies the retry scope through the same function the node calls
(server._apply_retry_scope -> _retry_scope.configure_from_settings). Prints the
origins in force and the suppression answers for the base URLs actually stored
in the model registry. No credentials are printed.
"""
import json, os, re, sys, tomllib

KEY = "model.sdk_retry_suppressed_origins"
CONFIG = os.environ.get("TURNSTONE_CONFIG", "/etc/turnstone/config.toml")
NODE = sys.argv[1] if len(sys.argv) > 1 else "turnstone-node-2"

doc = tomllib.load(open(CONFIG, "rb"))
url = re.sub(r"^postgresql\+\w+://", "postgresql+psycopg://", doc["database"]["url"])

from turnstone.core.storage._registry import get_storage, init_storage
init_storage("postgresql", url=url, pool_size=1, run_migrations=False, create_tables=False)
storage = get_storage()

from turnstone.core.config_store import ConfigStore
cs = ConfigStore(storage, node_id=NODE)
cs.reload(strict=True)

import turnstone.server as srv
count = srv._apply_retry_scope(cs)
from turnstone.core.providers import _retry_scope

rows = storage.list_model_definitions()
bases = sorted({str(r.get("base_url") or "") for r in rows if r.get("base_url")})
switchyard = [b for b in bases if "switchyard-vm" in b]
out = {
    "node_id": NODE,
    "storage": type(storage).__name__,
    "stored_raw": storage.get_system_setting(KEY, node_id="")["value"],
    "config_store_value": cs.get(KEY),
    "origins_in_force": _retry_scope.described(),
    "count": count,
    "suppression": {b: _retry_scope.suppresses(b) for b in switchyard},
    "distinct_base_urls": len(bases),
}
print(json.dumps(out, indent=1))
