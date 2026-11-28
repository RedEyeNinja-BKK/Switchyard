"""The vendor SDKs do not multiply a single Turnstone ladder attempt.

Turnstone owns the retry ladder: it reads the wait off the wire and paces the next
attempt itself. An SDK that retries underneath turns one ladder attempt into several
outbound requests the ladder never authorised, which is exactly what the retry contract
forbids. The suppression must therefore come from Turnstone's own factory, not from a
caller who happens to pass `max_retries=0` — so every assertion here goes through
`create_client`, the one place a lane's client is built, and it covers both protocol
arms because a routed lane can speak either wire.
"""

import httpx2
import openai
import pytest

from turnstone.core.providers import create_client


@pytest.mark.parametrize(
    "provider,base_url",
    [
        ("openai-compatible", "http://switchyard.invalid/v1"),
        ("openai", ""),
        ("anthropic-compatible", "http://switchyard.invalid"),
        ("anthropic", ""),
    ],
)
def test_the_factory_builds_a_client_that_never_retries_on_its_own(provider, base_url):
    client = create_client(provider, base_url=base_url, api_key="test")
    try:
        assert client.max_retries == 0, f"{provider}: the SDK would retry under the ladder"
    finally:
        client.close()


def test_one_ladder_attempt_is_one_outbound_request_through_the_factory(monkeypatch):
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
    # The factory imports the SDK client class inside the call, so patch it at the source.
    monkeypatch.setattr(openai, "DefaultHttpxClient",
                        lambda *args, **kwargs: httpx2.Client(transport=transport))

    client = create_client("openai-compatible", base_url="http://switchyard.invalid/v1",
                           api_key="test")
    try:
        with pytest.raises(openai.RateLimitError) as caught:
            client.chat.completions.create(
                model="test-model", messages=[{"role": "user", "content": "hello"}]
            )
        assert caught.value.status_code == 429
        assert caught.value.response.headers["retry-after"] == "1", (
            "the interval must survive as an exception the ladder can read"
        )
    finally:
        client.close()
    assert len(calls) == 1, "the SDK retried beneath the ladder"
