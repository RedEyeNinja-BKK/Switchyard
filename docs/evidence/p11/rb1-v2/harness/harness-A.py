#!/usr/bin/env python3
"""Retry-contract staging harness: real HTTP, staged candidate, no production contact.

Starts the scripted stub and the candidate `switchyard-server` (debug build from the
retry-contract branch), drives the scenarios, and prints one machine-graded line per
assertion. Everything is local (127.0.0.1), disposable and torn down at the end.

Two facts drive the shape of these scenarios:

* Switchyard states its OWN intervals (minute window, armed cooldown) and Turnstone paces
  on those.
* An upstream's own `Retry-After` is parsed by the client (a retry gap proves it) and must
  reach the caller on every wire format and under streaming. A4 is graded, not noted: the
  pre-fix server dropped it because the endpoint re-rendered the error in the caller's wire
  format, discarding a header painted onto the first render.
* Cancellation must stop a pending retry, and a retry must replay the request byte for byte
  without duplicating a tool call. Both are measured against the scripted stub's per-attempt
  body digests.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

STUB_PORT = 18991
SRV_PORT = 18992
ROOT = "/var/tmp/retry-stage-20261129/run"
SERVER = os.environ.get("SY_SERVER",
                       "/mnt/turnstone-build-ssd/target-w-fit-esc/debug/switchyard-server")
STUB = "/var/tmp/retry-stage-20261129/stub_scripted.py"
TURNSTONE_TREE = "/var/tmp/p4-20261129/rb1/out/turnstone-v1.9.4-rb1-5776e0453a8cab67"

RESULTS = []
PROCS = []

# The staging client must be the alignment tree, not whatever overlay this shell's
# PYTHONPATH points at (the deployed 1.9.4 slot has no retry_after_delay yet).
sys.path.insert(0, TURNSTONE_TREE)


def grade(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print("%-52s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)


def note(name, detail):
    RESULTS.append((name, True, "NOTE " + detail))
    print("%-52s NOTE %s" % (name, detail), flush=True)


def http(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def lower(headers):
    return {k.lower(): v for k, v in (headers or {}).items()}


def chat(model, prompt="Reply with exactly: ok", timeout=90):
    status, headers, body = http(
        "http://127.0.0.1:%d/v1/chat/completions" % SRV_PORT,
        {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 32},
        timeout=timeout,
    )
    try:
        doc = json.loads(body)
    except Exception:  # noqa: BLE001
        doc = {"__raw__": body.decode("utf-8", "replace")[:400]}
    return status, lower(headers), doc


def post_raw(payload, timeout=60):
    return http("http://127.0.0.1:%d/v1/chat/completions" % SRV_PORT, payload, timeout=timeout)


def stub_reset(script):
    http("http://127.0.0.1:%d/control/reset" % STUB_PORT, {"script": script})


def stub_log():
    _, _, body = http("http://127.0.0.1:%d/control/log" % STUB_PORT, None)
    return json.loads(body)["calls"]


CONFIG = """schema_version = 1

[llm_clients.ca]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 0
failure_cooldown_ms = 5000

[llm_clients.cb]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 0
failure_cooldown_ms = 5000

[llm_clients.cc]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 0
failure_cooldown_ms = 5000

[llm_clients.cd]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 0
failure_cooldown_ms = 0

[llm_clients.ce]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 1
failure_cooldown_ms = 0

[llm_clients.cf]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 0
failure_cooldown_ms = 2000

[targets.ta]
id = "ta"
llm_client = "ca"
requests_per_minute = 600
max_input_tokens = 4000
input_tokens_per_minute = 400000

[targets.tb]
id = "tb"
llm_client = "cb"
requests_per_minute = 600
max_input_tokens = 4000
input_tokens_per_minute = 400000

[targets.tc]
id = "tc"
llm_client = "cc"
requests_per_minute = 600
max_input_tokens = 4000
input_tokens_per_minute = 400000

[targets.td]
id = "td"
llm_client = "cd"
requests_per_minute = 600
max_input_tokens = 4000
input_tokens_per_minute = 400000

[targets.te]
id = "te"
llm_client = "ce"
requests_per_minute = 600
max_input_tokens = 4000
input_tokens_per_minute = 400000

[targets.tf]
id = "tf"
llm_client = "cf"
requests_per_minute = 600
max_input_tokens = 4000
input_tokens_per_minute = 400000

[targets.tg]
id = "tg"
llm_client = "cd"
requests_per_minute = 1
max_input_tokens = 4000
input_tokens_per_minute = 400000

[targets.th]
id = "th"
llm_client = "cd"
requests_per_minute = 1
max_input_tokens = 4000
input_tokens_per_minute = 400000

[routes.ra-route]
id = "ra-route"
type = "passthrough"
target = "ta"

[routes.rb-route]
id = "rb-route"
type = "passthrough"
target = "tb"

[routes.rc-route]
id = "rc-route"
type = "passthrough"
target = "tc"

[routes.rd-route]
id = "rd-route"
type = "passthrough"
target = "td"

[routes.re-route]
id = "re-route"
type = "passthrough"
target = "te"

[routes.rf-route]
id = "rf-route"
type = "passthrough"
target = "tf"

[routes.rg-route]
id = "rg-route"
type = "passthrough"
target = "tg"

[routes.rh-route]
id = "rh-route"
type = "passthrough"
target = "th"

[llm_clients.cm]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 0
failure_cooldown_ms = 0

[llm_clients.cn]
format = "openai_chat"
base_url = "http://127.0.0.1:%(stub)d/v1"
max_retries = 0
failure_cooldown_ms = 0

[targets.tm]
id = "tm"
llm_client = "cm"
requests_per_minute = 600
max_input_tokens = 200000
input_tokens_per_minute = 400000

[targets.tn]
id = "tn"
llm_client = "cn"
requests_per_minute = 600
max_input_tokens = 200000
input_tokens_per_minute = 400000

# One owning target, one healthy sibling behind it, so a refused first leg can be
# outrun instead of slept on.
[routes.rm-route]
id = "rm-route"
type = "passthrough"
target = "tm"

[routes.rn-route]
id = "rn-route"
type = "passthrough"
target = "tm"
candidates = ["tn"]
"""


def wait_health(timeout=40):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, _, body = http("http://127.0.0.1:%d/health" % SRV_PORT, None, timeout=3)
            if status == 200:
                return True, body.decode()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.3)
    return False, ""


def start():
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(ROOT + "/stub", exist_ok=True)
    with open(ROOT + "/stage.toml", "w") as f:
        f.write(CONFIG % {"stub": STUB_PORT})

    stub = subprocess.Popen(
        [sys.executable, STUB, ROOT + "/stub", str(STUB_PORT)],
        stdout=subprocess.DEVNULL, stderr=open(ROOT + "/stub.err", "w"),
    )
    PROCS.append(stub)
    time.sleep(0.6)

    srv = subprocess.Popen(
        [SERVER, "--config", ROOT + "/stage.toml", "--host", "127.0.0.1",
         "--port", str(SRV_PORT), "--routing-log-file", ROOT + "/routing.jsonl"],
        stdout=open(ROOT + "/server.out", "w"), stderr=subprocess.STDOUT,
    )
    PROCS.append(srv)
    return wait_health()


def stop():
    for p in reversed(PROCS):
        try:
            p.send_signal(signal.SIGTERM)
            p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass


def header_seconds(headers):
    try:
        return float(headers.get("retry-after"))
    except Exception:  # noqa: BLE001
        return -1.0


def scenario_a_upstream_429():
    """Upstream 429: body preserved, interval parsed internally, header forwarding measured."""
    stub_reset([{"status": 429, "retry_after": "7", "code": "rate_limit_exceeded",
                 "message": "upstream says wait seven"}])
    status, headers, doc = chat("ra-route")
    calls = stub_log()
    msg = str(((doc.get("error") or {}) if isinstance(doc, dict) else {}).get("message", ""))
    code = str(((doc.get("error") or {}) if isinstance(doc, dict) else {}).get("code", ""))
    grade("A1 upstream 429 status preserved", status == 429, "status=%s" % status)
    grade("A2 provider message and code preserved", "seven" in msg and code == "rate_limit_exceeded",
          "code=%r" % code)
    grade("A3 one outbound attempt, no hidden retry", len(calls) == 1, "stub hits=%d" % len(calls))
    grade("A4 upstream interval forwarded verbatim", headers.get("retry-after") == "7",
          "retry-after=%r" % headers.get("retry-after"))


def scenario_e_parse_is_proven_inside():
    """The client parses the upstream interval: a retry gap equals what the upstream stated."""
    stub_reset([{"status": 429, "retry_after": "3", "code": "rate_limit_exceeded",
                 "message": "first"},
                {"status": 429, "retry_after": "3", "code": "rate_limit_exceeded",
                 "message": "second"}])
    status, headers, _ = chat("re-route")
    calls = stub_log()
    gap = round(calls[1]["t"] - calls[0]["t"], 2) if len(calls) > 1 else None
    grade("A5 internal parse: retry gap equals 3 s +-0.6", gap is not None and abs(gap - 3.0) <= 0.6,
          "gap=%r" % gap)
    grade("A6 max_retries=1 spends exactly two attempts", len(calls) == 2, "stub hits=%d" % len(calls))


def scenario_b_cooldown():
    """A 503 arms the cooldown; the next call refuses locally with 1..=6 s and no dispatch."""
    stub_reset([{"status": 503, "code": "unavailable", "message": "backend temporarily unavailable"}])
    s1, _, _ = chat("rb-route")
    t0 = time.time()
    s2, h2, d2 = chat("rb-route")
    elapsed = time.time() - t0
    calls = stub_log()
    secs = header_seconds(h2)
    code = str(((d2.get("error") or {}) if isinstance(d2, dict) else {}).get("code", ""))
    grade("B1 first 503 reaches the caller", s1 == 503, "status=%s" % s1)
    grade("B2 cooldown refuses locally with 503", s2 == 503, "status=%s" % s2)
    grade("B3 retry-after within 1..=6", 1 <= secs <= 6, "retry-after=%r" % h2.get("retry-after"))
    grade("B4 no second outbound while cooling", len(calls) == 1, "stub hits=%d" % len(calls))
    grade("B5 refusal is immediate", elapsed < 1.5, "elapsed=%.2fs" % elapsed)
    grade("B6 refusal keeps the established code", code == "temporarily_unavailable", "code=%r" % code)


def scenario_c_minute_window():
    """Local per-minute admission states its own interval (this target is rpm=1)."""
    stub_reset([])
    s1, _, _ = chat("rg-route")
    s2, h2, d2 = chat("rg-route")
    calls = stub_log()
    secs = header_seconds(h2)
    code = str(((d2.get("error") or {}) if isinstance(d2, dict) else {}).get("code", ""))
    grade("C1 first call served", s1 == 200, "status=%s" % s1)
    grade("C2 second call refused 429", s2 == 429, "status=%s" % s2)
    grade("C3 minute-window code", code == "minute_allowance_throttled", "code=%r" % code)
    grade("C4 retry-after within 1..=60", 1 <= secs <= 60, "retry-after=%r" % h2.get("retry-after"))
    grade("C5 only one outbound issued", len(calls) == 1, "stub hits=%d" % len(calls))


def turnstone_client():
    """A real Turnstone client for the staged server, with the router declared.

    The staged server *is* the router in this harness, so the deployment's declaration is
    reproduced here: its origin is what Turnstone re-issues onto, which is the one place
    the SDK's own retry is suppressed. Without the declaration the SDK keeps its vendor
    default and re-issues beneath the ladder (D4/F would see extra outbound attempts) -
    which is the behaviour this scenario set is meant to catch, not to rely on.
    """
    sys.path.insert(0, TURNSTONE_TREE)
    from turnstone.core.providers import _retry_scope, create_client

    _retry_scope.configure("http://127.0.0.1:%d" % SRV_PORT)
    return create_client("openai-compatible",
                         base_url="http://127.0.0.1:%d/v1" % SRV_PORT,
                         api_key="staging-not-a-secret")


def scenario_d_turnstone_paces_on_switchyard():
    """Turnstone's real client reads Switchyard's own interval off the wire."""
    from turnstone.core.completion_recovery import retry_after_delay

    stub_reset([])
    client = turnstone_client()
    first = client.chat.completions.create(model="rh-route",
                                           messages=[{"role": "user", "content": "hello"}],
                                           max_tokens=16)
    grade("D1 SDK serves the first call", first.choices[0].message.content == "stub ok",
          "content=%r" % first.choices[0].message.content)
    delay = None
    exc_name = ""
    t0 = time.time()
    try:
        client.chat.completions.create(model="rh-route",
                                       messages=[{"role": "user", "content": "hello"}],
                                       max_tokens=16)
    except Exception as exc:  # noqa: BLE001
        exc_name = type(exc).__name__
        delay = retry_after_delay(exc)
    elapsed = time.time() - t0
    calls = stub_log()
    grade("D2 SDK raises RateLimitError", exc_name == "RateLimitError", "exc=%s" % exc_name)
    grade("D3 Turnstone reads the advertised interval", delay is not None and 1 <= delay <= 60,
          "delay=%r" % delay)
    grade("D4 no hidden SDK retry", len(calls) == 1, "stub hits=%d" % len(calls))
    grade("D5 the SDK itself does not sleep", elapsed < 2.0, "elapsed=%.2fs" % elapsed)


def scenario_f_three_windows():
    """Three 2 s cooldown windows paced by the advertised interval, then a closing answer."""
    from turnstone.core.completion_recovery import retry_after_delay

    stub_reset([{"status": 503, "code": "unavailable", "message": "resting"},
                {"status": 503, "code": "unavailable", "message": "resting"},
                {"status": 503, "code": "unavailable", "message": "resting"},
                {"status": 200}])
    client = turnstone_client()
    waits = []
    answer = None
    t0 = time.time()
    for _ in range(12):
        try:
            resp = client.chat.completions.create(
                model="rf-route", messages=[{"role": "user", "content": "hello"}], max_tokens=16)
            answer = resp.choices[0].message.content
            break
        except Exception as exc:  # noqa: BLE001
            delay = retry_after_delay(exc)
            if delay is None:
                # The upstream's own 503 carries no interval; it arms the cooldown, and the
                # next call is refused locally with the remaining wait.
                time.sleep(0.05)
                continue
            waits.append(delay)
            time.sleep(delay)
    calls = stub_log()
    gaps = [round(calls[i + 1]["t"] - calls[i]["t"], 2) for i in range(len(calls) - 1)]
    grade("F1 three advertised waits, each 2 s", waits == [2.0, 2.0, 2.0], "waits=%r" % waits)
    grade("F2 closing answer served", answer == "stub ok", "answer=%r" % answer)
    grade("F3 four attempts, one per window", len(calls) == 4, "stub hits=%d" % len(calls))
    grade("F4 observed gaps are 2 s +-0.8", bool(gaps) and all(abs(g - 2.0) <= 0.8 for g in gaps),
          "gaps=%r" % gaps)
    print("    (total wall %.2fs)" % (time.time() - t0))



def scenario_g_streaming():
    """A streaming caller gets the interval too, and streaming itself still works."""
    stub_reset([{"status": 429, "retry_after": "9", "code": "rate_limit_exceeded",
                 "message": "stream caller must wait"}])
    status, headers, body = http(
        "http://127.0.0.1:%d/v1/chat/completions" % SRV_PORT,
        {"model": "ra-route", "messages": [{"role": "user", "content": "hi"}],
         "max_tokens": 32, "stream": True},
        timeout=60,
    )
    grade("G1 streaming request refused with upstream status", status == 429, "status=%s" % status)
    grade("G2 streaming caller gets retry-after", headers.get("retry-after") == "9",
          "retry-after=%r" % headers.get("retry-after"))
    grade("G3 refusal body still carries the provider code",
          b"rate_limit_exceeded" in body, "bytes=%d" % len(body))

    # A different target: the refusal above armed a 5 s cooldown on `ta`, and a nil
    # retry-after on the next call would prove nothing about streaming.
    stub_reset([{"status": 200, "sse": True}])
    status, headers, body = http(
        "http://127.0.0.1:%d/v1/chat/completions" % SRV_PORT,
        {"model": "rd-route", "messages": [{"role": "user", "content": "hi"}],
         "max_tokens": 32, "stream": True},
        timeout=60,
    )
    text = body.decode("utf-8", "replace")
    events = [line for line in text.splitlines() if line.startswith("data: ")]
    assembled = "".join(
        json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
        for line in events if line != "data: [DONE]"
    )
    grade("G4 streamed answer is served", status == 200 and assembled == "stub ok",
          "status=%s assembled=%r" % (status, assembled))
    grade("G5 stream stays a stream (text/event-stream)",
          "text/event-stream" in str(headers.get("content-type", "")),
          "content-type=%r" % headers.get("content-type"))
    grade("G6 stream terminates with [DONE]", "data: [DONE]" in text, "events=%d" % len(events))


def scenario_h_cancellation():
    """A caller that disconnects during the backoff must not spend the retry."""
    stub_reset([{"status": 429, "retry_after": "3", "code": "rate_limit_exceeded",
                 "message": "first attempt refuses"}])
    import socket

    payload = json.dumps({"model": "re-route",
                          "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 32}).encode()
    request = (
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1:%d\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %d\r\n"
        "Connection: close\r\n\r\n" % (SRV_PORT, len(payload))
    ).encode() + payload

    sock = socket.create_connection(("127.0.0.1", SRV_PORT), timeout=10)
    sock.sendall(request)
    time.sleep(0.6)
    sock.close()
    time.sleep(4.5)
    calls = stub_log()
    grade("H1 cancelled caller spends one outbound attempt", len(calls) == 1,
          "stub hits=%d (a second hit means the wait ignored the disconnect)" % len(calls))


def scenario_i_tool_replay():
    """A retry replays the tool-carrying request byte for byte, exactly once."""
    stub_reset([{"status": 429, "retry_after": "2", "code": "rate_limit_exceeded",
                 "message": "retry after a tool turn"},
                {"status": 200}])
    payload = {
        "model": "re-route",
        "messages": [
            {"role": "user", "content": "what is the weather in Bangkok?"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_abc123", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Bangkok\"}"}}]},
            {"role": "tool", "tool_call_id": "call_abc123", "content": "31 C, humid"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "parameters": {"type": "object", "properties": {}}}}],
        "max_tokens": 32,
    }
    status, headers, doc = post_raw(payload, timeout=60)
    calls = [c for c in stub_log() if c["path"].startswith("/v1/chat")]
    grade("I1 tool turn served after the retry", status == 200, "status=%s" % status)
    grade("I2 exactly two attempts", len(calls) == 2, "stub hits=%d" % len(calls))
    if len(calls) == 2:
        first, second = calls[0], calls[1]
        grade("I3 replay is byte-identical", first["sha256"] == second["sha256"],
              "digests %s vs %s" % (first["sha256"][:12], second["sha256"][:12]))
        expected = ["call_abc123", "tool:call_abc123"]
        grade("I4 tool call is not duplicated",
              first["shape"]["tool_ids"] == second["shape"]["tool_ids"] == expected,
              "tool_ids=%r" % (second["shape"]["tool_ids"],))
        grade("I5 message roles unchanged across the retry",
              first["shape"]["roles"] == second["shape"]["roles"],
              "roles=%r" % (second["shape"]["roles"],))
        grade("I6 the tool definition still accompanies the replay",
              first["shape"]["n_tools"] == second["shape"]["n_tools"] == 1,
              "n_tools=%r" % (second["shape"]["n_tools"],))
        grade("I7 the retry waited the advertised 2 s",
              1.5 <= round(second["t"] - first["t"], 2) <= 3.0,
              "gap=%.2fs" % round(second["t"] - first["t"], 2))



def scenario_k_sdk_streaming():
    """The real SDK streams through Switchyard, and reads the wait off a refused stream."""
    import openai

    client = turnstone_client()
    stub_reset([{"status": 200, "sse": True}])
    stream = client.chat.completions.create(
        model="rd-route", messages=[{"role": "user", "content": "hi"}],
        stream=True, max_tokens=32)
    text = "".join(
        (chunk.choices[0].delta.content or "") for chunk in stream if chunk.choices)
    grade("K1 SDK streams the answer through Switchyard", text == "stub ok", "text=%r" % text)
    calls = stub_log()
    grade("K2 one outbound for the stream", len(calls) == 1, "stub hits=%d" % len(calls))

    stub_reset([{"status": 429, "retry_after": "6", "code": "rate_limit_exceeded",
                 "message": "stream throttled"}])
    header = None
    try:
        client.chat.completions.create(
            model="rd-route", messages=[{"role": "user", "content": "hi"}],
            stream=True, max_tokens=32)
    except openai.RateLimitError as exc:
        header = exc.response.headers.get("retry-after")
    grade("K3 a refused stream still carries the interval", header == "6",
          "retry-after=%r" % header)
    grade("K4 no SDK retry on the refused stream", len(stub_log()) == 1,
          "stub hits=%d" % len(stub_log()))


def scenario_l_sdk_tool_replay():
    """The SDK's tool turn is replayed byte for byte through Switchyard's retry."""
    client = turnstone_client()
    stub_reset([{"status": 429, "retry_after": "2", "code": "rate_limit_exceeded",
                 "message": "retry after a tool turn"},
                {"status": 200}])
    response = client.chat.completions.create(
        model="re-route",
        messages=[
            {"role": "user", "content": "what is the weather in Bangkok?"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_sdk1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Bangkok\"}"}}]},
            {"role": "tool", "tool_call_id": "call_sdk1", "content": "31 C, humid"},
        ],
        tools=[{"type": "function", "function": {
            "name": "get_weather", "parameters": {"type": "object", "properties": {}}}}],
        max_tokens=32,
    )
    calls = [c for c in stub_log() if c["path"].startswith("/v1/chat")]
    grade("L1 SDK tool turn served after the retry",
          response.choices[0].message.content == "stub ok", "reply=%r" % response.choices[0].message.content)
    grade("L2 two attempts", len(calls) == 2, "stub hits=%d" % len(calls))
    if len(calls) == 2:
        grade("L3 SDK replay is byte-identical", calls[0]["sha256"] == calls[1]["sha256"],
              "digests %s vs %s" % (calls[0]["sha256"][:12], calls[1]["sha256"][:12]))
        grade("L4 SDK tool call not duplicated",
              calls[0]["shape"]["tool_ids"] == calls[1]["shape"]["tool_ids"] ==
              ["call_sdk1", "tool:call_sdk1"],
              "tool_ids=%r" % (calls[1]["shape"]["tool_ids"],))


def scenario_m_autonomous_recovery():
    """Turnstone's own ladder waits the advertised interval and re-issues by itself.

    Scenario F paces with a harness ``sleep``. This one does not sleep at all: the session
    is handed a real SDK client pointed at the staged server and calls ``send()`` once, so
    the only code that can wait between attempts is Turnstone's creation ladder reading
    ``Retry-After`` off the refusal. Every recorded gap therefore belongs to the ladder.
    """
    from tests._session_helpers import RecordingUI, make_session

    from turnstone.core.storage import get_storage

    stub_reset([{"status": 429, "retry_after": "2", "code": "rate_limit_exceeded",
                 "message": "wait two"},
                {"status": 429, "retry_after": "2", "code": "rate_limit_exceeded",
                 "message": "wait two again"},
                {"status": 200, "sse": True}])
    client = turnstone_client()
    ui = RecordingUI()
    session = make_session(client=client, model="rm-route", ui=ui)
    get_storage().register_workstream(session.ws_id, user_id=session._user_id,
                                     kind=session._kind)
    session._title_generated = True
    cwd = os.getcwd()
    os.chdir(ROOT)  # ChatSession's storage fallback writes beside the cwd

    # Attribute every wait: ``time.sleep`` calls made by this file (the harness) and the
    # delay the session's own ladder asked its cancel-aware wait to serve. The ladder does
    # not use ``time.sleep`` (it waits on the run's cancel event), so it is instrumented at
    # the method that owns the wait rather than guessed at from wall time.
    from turnstone.core.session import ChatSession

    real_sleep = time.sleep
    harness_sleeps = []
    ladder_waits = []
    real_backoff = ChatSession._backoff_or_cancelled

    def counting_sleep(seconds):
        if sys._getframe(1).f_code.co_filename.endswith("harness.py"):
            harness_sleeps.append(float(seconds))
        real_sleep(seconds)

    def recording_backoff(self, delay, my_generation=0):
        ladder_waits.append(float(delay))
        return real_backoff(self, delay, my_generation)

    time.sleep = counting_sleep
    ChatSession._backoff_or_cancelled = recording_backoff
    try:
        t0 = time.time()
        try:
            session.send("hello there")
            outcome = "completed"
        except BaseException as exc:  # noqa: BLE001
            outcome = type(exc).__name__
        wall = time.time() - t0
    finally:
        time.sleep = real_sleep
        ChatSession._backoff_or_cancelled = real_backoff
        os.chdir(cwd)
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass

    calls = [c for c in stub_log() if c["path"].startswith("/v1/chat")]
    gaps = [round(calls[i + 1]["t"] - calls[i]["t"], 2) for i in range(len(calls) - 1)]
    text = " ".join(str(getattr(m, "content", m)) for m in session.messages)
    grade("M1 the turn completed", outcome == "completed", "outcome=%s" % outcome)
    grade("M2 the ladder re-issued twice on its own", len(calls) == 3, "stub hits=%d" % len(calls))
    grade("M3 every gap is the advertised 2 s +-0.8",
          len(gaps) == 2 and all(abs(g - 2.0) <= 0.8 for g in gaps), "gaps=%r" % gaps)
    grade("M4 the answer was served after the waits", "stub ok" in text, "text=%r" % text[:80])
    grade("M5 the harness itself never slept", not harness_sleeps, "harness sleeps=%r" % harness_sleeps)
    grade("M6 the ladder asked for exactly the advertised waits",
          len(ladder_waits) == 2 and all(abs(d - 2.0) <= 0.05 for d in ladder_waits),
          "ladder waits=%r wall=%.2fs" % (ladder_waits, wall))


def scenario_n_healthy_sibling():
    """A refused leg's interval does not park the route: a healthy sibling still serves.

    The caller must be answered promptly. If the refusal's ``Retry-After`` (30 s here) were
    honoured on the request path instead of paced by the client, this call would either
    block for 30 s or fail; a sibling in the same route must be reachable immediately.
    """
    stub_reset([{"status": 429, "retry_after": "30", "code": "rate_limit_exceeded",
                 "message": "first leg is resting"}])
    t0 = time.time()
    status, headers, doc = chat("rn-route", timeout=25)
    elapsed = time.time() - t0
    calls = [c for c in stub_log() if c["path"].startswith("/v1/chat")]
    body = str(doc)[:160]
    grade("N1 the sibling served the request", status == 200, "status=%s body=%s" % (status, body))
    grade("N2 two attempts: the refused leg then the sibling", len(calls) == 2,
          "stub hits=%d" % len(calls))
    grade("N3 nothing slept the refused leg's 30 s", elapsed < 10.0, "elapsed=%.2fs" % elapsed)
    grade("N4 the served answer carries no interval", headers.get("retry-after") is None,
          "retry-after=%r" % headers.get("retry-after"))


def main():
    ok, body = start()
    if not ok:
        print("SERVER DID NOT START:", body, open(ROOT + "/server.out").read()[-2000:])
        stop()
        return 2
    print("staged server healthy; config %s/stage.toml" % ROOT, flush=True)
    try:
        scenario_a_upstream_429()
        scenario_e_parse_is_proven_inside()
        scenario_b_cooldown()
        scenario_c_minute_window()
        scenario_d_turnstone_paces_on_switchyard()
        scenario_f_three_windows()
        scenario_g_streaming()
        scenario_h_cancellation()
        scenario_i_tool_replay()
        scenario_k_sdk_streaming()
        scenario_l_sdk_tool_replay()
        scenario_m_autonomous_recovery()
        scenario_n_healthy_sibling()
    finally:
        stop()
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("\n%d/%d checks passed" % (passed, len(RESULTS)))
    with open(ROOT + "/results.json", "w") as f:
        json.dump({"checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in RESULTS]},
                  f, indent=1)
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
