"""A Stop during an advertised wait spends no retry.

The advertised interval is the one place the ladder can sleep for tens of seconds. A
cancellation that lands inside it must abort the wait and end the turn: retrying once the
wait elapses would spend a request the upstream already refused, and a Stop-blind sleep
would hold the worker for the full interval. The staging harness proves the wire half (a
disconnected caller leaves one outbound attempt); this pins the client half.
"""

import threading
import time

import httpx2
import pytest

from tests._session_helpers import RecordingUI, arm_session
from tests.test_midstream_retry import _dying_stream, _good_stream, _make_session
from turnstone.core.session import GenerationCancelled


def _advertised(seconds):
    class _Response:
        headers = {"retry-after": seconds}

    error = httpx2.ReadError("upstream asked us to wait")
    error.response = _Response()
    return error


def test_stop_during_the_advertised_wait_spends_no_retry():
    session = _make_session(RecordingUI())
    create = arm_session(
        session,
        _dying_stream("partial", exc=_advertised("20")),
        _good_stream("must never be reached"),
    ).create_streaming

    started = threading.Event()
    original = create.side_effect

    def _counting(**kwargs):
        started.set()
        return original(**kwargs)

    create.side_effect = _counting

    outcome = {}

    def _turn():
        try:
            session.send("test")
            outcome["result"] = "completed"
        except BaseException as exc:  # noqa: BLE001 - GenerationCancelled is a BaseException
            outcome["result"] = type(exc).__name__

    worker = threading.Thread(target=_turn, daemon=True)
    worker.start()
    assert started.wait(5.0), "the first attempt never started"

    # The ladder is now inside a 20 s sleep. A Stop must not wait for it.
    stopped_at = time.monotonic()
    session.cancel()
    worker.join(5.0)
    elapsed = time.monotonic() - stopped_at

    assert not worker.is_alive(), "the worker outlived the Stop by more than 5 s"
    assert elapsed < 2.0, f"Stop took {elapsed:.2f}s inside a 20 s advertised wait"
    assert create.call_count == 1, "the cancelled turn re-issued a request"
    # A Stop ends the turn gracefully; the exception type is not the contract here.
    assert outcome.get("result") in {"completed", "GenerationCancelled"}, outcome
    assert "must never be reached" not in repr(session.messages), (
        "the second scripted stream was consumed after the Stop"
    )
