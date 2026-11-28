"""Which SDK clients let Turnstone's own retry ladder own re-issuing.

Turnstone paces a refused call itself: it reads the wait off the wire, sleeps it
and re-issues.  When the vendor SDK *also* retries, one authorised ladder attempt
becomes several outbound requests the ladder never counted, and the advertised
interval is spent unread.  The fix is therefore to build the SDK client with
``max_retries=0`` — but only where Turnstone's ladder is the retry owner.

That is not every client.  A direct commercial lane (``https://api.openai.com``,
``https://api.anthropic.com``, an OpenRouter endpoint, a local vLLM) is not a
router that states its own interval on Turnstone's behalf, and its SDK retry
behaviour is the vendor's default, not ours to change.  Suppression is scoped to
the endpoints an operator declares as router-facing, by *origin* (scheme, host,
port).  With nothing declared the factory behaves exactly as it did before this
module existed: every SDK keeps its own retry defaults.

The declaration is a settings value (``model.sdk_retry_suppressed_origins``),
a comma- or newline-separated list of origins::

    https://switchyard-vm.example.net:4000
    https://router.internal

An entry may also be a bare host, in which case exactly the two default-port
origins match it: ``https://host:443`` and ``http://host:80``.  A bare host does
*not* match a non-default port — a router on ``:4000`` has to be declared as
the full origin it is, because "suppress retries for this host on any port" is a
wider claim than this module documents or should make.
"""

from __future__ import annotations

import threading
from typing import Iterable
from urllib.parse import urlsplit

from turnstone.core.log import get_logger

log = get_logger(__name__)

Origin = tuple[str, str, int]

# The settings key an operator writes the declaration to.  Named here so the
# registry entry, the boot-time apply and the diagnostics all quote one string.
SETTING_KEY = "model.sdk_retry_suppressed_origins"

_DEFAULT_PORTS = {"http": 80, "https": 443}

_lock = threading.Lock()
_suppressed: frozenset[Origin] = frozenset()


def _split_origin(value: str) -> Origin | None:
    """``scheme://host:port`` from a URL, or ``None`` when it is not usable."""
    text = value.strip()
    if not text:
        return None
    if "://" not in text:
        text = "//" + text
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        return None
    host = (parts.hostname or "").strip().lower()
    scheme = (parts.scheme or "").strip().lower()
    if not host or scheme not in _DEFAULT_PORTS:
        return None
    return (scheme, host, port or _DEFAULT_PORTS[scheme])


def _entries(values: str | Iterable[str] | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        raw = values.replace(",", "\n").splitlines()
    else:
        raw = [str(v) for v in values]
    return [item.strip() for item in raw if item and item.strip()]


def configure(values: str | Iterable[str] | None) -> int:
    """Replace the declared router origins. Returns how many origins are in force.

    A bare host (no scheme, no port) expands to its two default-port origins,
    which is the whole of what it claims.  Anything unparseable is ignored and
    logged: a typo must not silently widen the set, must not raise on a settings
    value an operator can edit, and must not disappear either — an operator who
    declared an origin and got no suppression has to be able to read why.
    """
    origins: set[Origin] = set()
    ignored: list[str] = []
    for item in _entries(values):
        parsed = _split_origin(item)
        if parsed is not None:
            origins.add(parsed)
            continue
        host = item.strip().lower().rstrip("/")
        if host and "://" not in host and "/" not in host and ":" not in host:
            for scheme, port in _DEFAULT_PORTS.items():
                origins.add((scheme, host, port))
            continue
        ignored.append(item)
    global _suppressed
    with _lock:
        _suppressed = frozenset(origins)
    if ignored:
        log.warning(
            "retry_scope.entry_ignored",
            key=SETTING_KEY,
            ignored=ignored,
            hint="declare a scheme with a non-default port, e.g. http://host:4000",
        )
    return len(_suppressed)


def reset() -> None:
    """Drop every declaration (the default state)."""
    configure(())


def configure_from_settings(config_store: object | None) -> int:
    """Apply the declaration held by a settings store; returns how many are in force.

    Duck-typed on ``get`` so this module stays free of a ConfigStore import (the
    provider factory is imported by the CLI too, which has no store).  A settings
    read that raises must not break client construction, so the declaration in
    force is kept and its count returned unchanged: the failure is the store's to
    report, and silently widening or narrowing retry scope here would be worse than
    a stale declaration.
    """
    if config_store is None:
        return configure(None)
    try:
        raw = config_store.get(SETTING_KEY)  # type: ignore[attr-defined]
    except Exception:
        log.warning("retry_scope.settings_unreadable", key=SETTING_KEY, exc_info=True)
        return len(described())
    if isinstance(raw, (list, tuple)):
        return configure([str(v) for v in raw])
    if isinstance(raw, str):
        return configure(raw)
    return configure(None)


def origin_of(base_url: str) -> Origin | None:
    """The origin a client would actually connect to, for comparison."""
    return _split_origin(base_url or "")


def suppresses(base_url: str) -> bool:
    """True when *base_url* names a declared router endpoint.

    An empty base_url means "the SDK's own default host" (the commercial API),
    which is never router-facing, so it never suppresses.
    """
    origin = _split_origin(base_url or "")
    if origin is None:
        return False
    with _lock:
        return origin in _suppressed


def described() -> list[str]:
    """The origins in force, for logs and diagnostics."""
    with _lock:
        return sorted(f"{s}://{h}:{p}" for s, h, p in _suppressed)
