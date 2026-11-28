"""SDK retry suppression is scoped to the endpoints Turnstone re-issues onto.

Turnstone owns the retry ladder for a *routed* lane: it reads the wait off the wire
and paces the next attempt itself. An SDK that retries underneath turns one ladder
attempt into several outbound requests the ladder never authorised, and spends the
advertised interval unread — exactly what the retry contract forbids.

The suppression must not reach past that scope. A direct commercial or local lane is
not a router stating its own interval on Turnstone's behalf, so its SDK keeps the
vendor's retry default. The scope is therefore a declaration of router origins, and
every assertion here goes through ``create_client`` — the one place a lane's client
is built — in both protocol arms, because a routed lane can speak either wire.
"""

import anthropic
import httpx2
import openai
import pytest

from turnstone.core.providers import _retry_scope, create_client

ROUTER = "http://switchyard.invalid/v1"
ROUTER_ORIGIN = "http://switchyard.invalid:80"

# Providers that reach a router over the OpenAI wire, then over the Anthropic one.
OPENAI_WIRE = ("openai", "openai-compatible")
ANTHROPIC_WIRE = ("anthropic", "anthropic-compatible")


@pytest.fixture(autouse=True)
def _declared_router():
    """Declare exactly one router origin for the duration of a test."""
    _retry_scope.configure(ROUTER_ORIGIN)
    yield
    _retry_scope.reset()


def _close(client):
    close = getattr(client, "close", None)
    if close is not None:
        close()


@pytest.mark.parametrize("provider", OPENAI_WIRE + ANTHROPIC_WIRE)
def test_a_declared_router_lane_never_retries_on_its_own(provider):
    client = create_client(provider, base_url=ROUTER, api_key="test")
    try:
        assert client.max_retries == 0, f"{provider}: the SDK would retry under the ladder"
    finally:
        _close(client)


@pytest.mark.parametrize(
    "provider,base_url,sdk",
    [
        # The SDK's own default host: no base_url is passed at all.
        ("openai", "", openai),
        ("anthropic", "", anthropic),
        # A direct commercial lane, named explicitly.
        ("openai", "https://api.openai.com/v1", openai),
        ("anthropic", "https://api.anthropic.com", anthropic),
        # A local lane that is not a router.
        ("openai-compatible", "http://vllm.internal:8000/v1", openai),
        ("anthropic-compatible", "http://vllm.internal:8000", anthropic),
    ],
)
def test_an_undeclared_endpoint_keeps_the_vendor_retry_default(provider, base_url, sdk):
    client = create_client(provider, base_url=base_url, api_key="test")
    try:
        assert client.max_retries == sdk.DEFAULT_MAX_RETRIES, (
            f"{provider} at {base_url!r} lost the vendor's retry default: this factory "
            "must not change how a lane that is not router-facing behaves"
        )
    finally:
        _close(client)


@pytest.mark.parametrize("provider", OPENAI_WIRE + ANTHROPIC_WIRE)
def test_with_nothing_declared_every_lane_keeps_its_default(provider):
    """The guard is the declaration, not a global switch on the factory."""
    _retry_scope.reset()
    client = create_client(provider, base_url=ROUTER, api_key="test")
    try:
        assert client.max_retries == 2  # neither SDK default is 0
    finally:
        _close(client)


@pytest.mark.parametrize("url", ["https://router.internal", "http://router.internal:80"])
def test_a_bare_host_declaration_matches_both_default_ports(url):
    _retry_scope.configure("router.internal")
    client = create_client("openai-compatible", base_url=url + "/v1", api_key="test")
    try:
        assert client.max_retries == 0
    finally:
        _close(client)


def test_an_unparseable_entry_never_widens_the_scope():
    """A typo must declare nothing rather than one entry matching everything."""
    assert _retry_scope.configure("ftp://router.internal") == 0
    client = create_client("openai-compatible", base_url=ROUTER, api_key="test")
    try:
        assert client.max_retries != 0, "an ignored entry must not suppress anything"
    finally:
        _close(client)


def test_an_empty_declaration_suppresses_nothing():
    assert _retry_scope.configure("") == 0
    assert _retry_scope.suppresses(ROUTER) is False


def test_the_origin_is_compared_not_the_path():
    """A router origin covers every path it serves, and nothing on another host."""
    assert _retry_scope.suppresses("http://switchyard.invalid:80/v1/messages") is True
    assert _retry_scope.suppresses("http://switchyard.invalid.example:80/v1") is False
    assert _retry_scope.suppresses("https://switchyard.invalid/v1") is False  # other port


def test_configure_from_settings_reads_the_declared_key():
    class Store:
        def __init__(self, value):
            self.value = value

        def get(self, key):
            assert key == _retry_scope.SETTING_KEY
            return self.value

    _retry_scope.reset()
    assert _retry_scope.configure_from_settings(Store(ROUTER_ORIGIN)) == 1
    assert _retry_scope.suppresses(ROUTER) is True

    _retry_scope.configure_from_settings(Store(""))
    assert _retry_scope.suppresses(ROUTER) is False


def test_an_unreadable_settings_store_keeps_the_declaration_in_force():
    class Broken:
        def get(self, key):
            raise RuntimeError("settings unavailable")

    assert _retry_scope.configure_from_settings(Broken()) == 1
    assert _retry_scope.suppresses(ROUTER) is True


@pytest.mark.parametrize(
    "provider,base_url,module",
    [
        ("openai-compatible", ROUTER, openai),
        ("anthropic-compatible", "http://switchyard.invalid", anthropic),
    ],
)
def test_one_ladder_attempt_is_one_outbound_request_through_the_factory(
    monkeypatch, provider, base_url, module
):
    """Drive the SDK exactly as the factory builds it, against a refusing transport."""
    calls = []

    def reject(request):
        calls.append(request)
        return httpx2.Response(
            429,
            headers={"Retry-After": "1"},
            json={"error": {"message": "throttled"}},
        )

    transport = httpx2.MockTransport(reject)
    # The factory imports the SDK's HTTP client class inside the call, so patch it
    # at the source the factory reads.
    monkeypatch.setattr(
        module, "DefaultHttpxClient", lambda *args, **kwargs: httpx2.Client(transport=transport)
    )

    client = create_client(provider, base_url=base_url, api_key="test")
    try:
        with pytest.raises(module.RateLimitError) as caught:
            if provider == "openai-compatible":
                client.chat.completions.create(
                    model="test-model", messages=[{"role": "user", "content": "hello"}]
                )
            else:
                client.messages.create(
                    model="test-model",
                    max_tokens=8,
                    messages=[{"role": "user", "content": "hello"}],
                )
        assert caught.value.status_code == 429
        assert caught.value.response.headers["retry-after"] == "1", (
            "the interval must survive as an exception the ladder can read"
        )
    finally:
        _close(client)
    assert len(calls) == 1, "the SDK retried beneath the ladder"
