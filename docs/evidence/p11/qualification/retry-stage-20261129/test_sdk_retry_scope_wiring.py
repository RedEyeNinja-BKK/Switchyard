"""The declared retry scope is registered, and the server actually applies it.

``_retry_scope`` is a construction-time property of an SDK client, so it is only
worth having if two things hold outside the provider module itself:

* the declaration has a settings key an operator can write (otherwise the value
  can never arrive), and
* the server applies it — at boot, and again after every settings re-read — because
  the provider factory is never handed the settings store.

The first is asserted against the real registry. The second is asserted from the
server module's syntax tree: the call has to be reachable from the boot path and
from the reload path, and a behavioural test cannot reach either without running a
database-backed ASGI app, so the structure is what is pinned here.
"""

from __future__ import annotations

import ast
import pathlib

from turnstone.core.providers import _retry_scope
from turnstone.core.settings_registry import SETTINGS

SERVER = pathlib.Path(__file__).resolve().parent.parent / "turnstone" / "server.py"

# The two functions that must apply the declaration: the module's boot entry point
# and the model-registry reload the settings re-read runs through.
BOOT = "main"
RELOAD = "_reload_model_registry_locked"


def test_the_declaration_has_a_settings_key():
    definition = SETTINGS.get(_retry_scope.SETTING_KEY)
    assert definition is not None, (
        f"{_retry_scope.SETTING_KEY} is not a registered setting, so an operator cannot "
        "write the declaration and every lane stays on the SDK default"
    )
    assert definition.type == "str"
    assert definition.default == ""
    assert definition.section == "model"


def _call_sites(path: pathlib.Path) -> dict[str, list[str]]:
    """Every ``configure_from_settings(...)`` call, keyed by enclosing function."""
    tree = ast.parse(path.read_text())
    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Call) and _is_apply_call(inner):
                found.setdefault(node.name, []).append(ast.unparse(inner))
    return found


def _is_apply_call(node: ast.Call) -> bool:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    return name == "configure_from_settings"


def test_boot_applies_the_declaration():
    sites = _call_sites(SERVER)
    assert BOOT in sites, f"{BOOT} never applies the retry scope, so a restart ignores it"


def test_a_settings_reload_reapplies_the_declaration():
    sites = _call_sites(SERVER)
    assert RELOAD in sites, (
        f"{RELOAD} never applies the retry scope, so an edited declaration only takes "
        "effect after a process restart"
    )


def test_both_apply_sites_pass_the_settings_store():
    sites = _call_sites(SERVER)
    for function in (BOOT, RELOAD):
        calls = sites.get(function, [])
        assert calls, f"{function} has no apply call"
        for call in calls:
            assert "configure_from_settings(" in call
            assert call.rstrip(")").endswith(("config_store", "cs")), (
                f"{function} applies the retry scope without a settings store: {call}"
            )
