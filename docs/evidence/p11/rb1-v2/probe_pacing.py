"""Proves the Retry-After pacing ladder and its cancellation vehicle are present,
intact and behaviourally correct in the slot this file is imported from.

Run as:

    PYTHONPATH=<slot-root> <python> probe_pacing.py <slot-root>

Two independent kinds of evidence, because either alone is weak:

* **Structural** -- the AST of each named function in the slot must equal the AST of
  the same function in the reference source tree. A text match would pass on a
  reformatted copy and fail on a renamed local; an AST match fails on either.
  The two ladder call sites are additionally checked for the properties that
  actually make the mechanism correct: the advertised interval must be compared
  with `>` (not `>=`, which would shorten a 60s wait into an immediate retry),
  the delay must prefer `advertised` over the exponential, and ladder 1 must
  publish before it sleeps so a Stop lands during the notification, not after.

* **Behavioural** -- the pure functions are called with real exception shapes
  (delta-seconds, HTTP-date, NaN, inf, negative, a cause chain, a cycle), and
  `_backoff_or_cancelled` is called against a duck-typed self so both of its
  arms are exercised without constructing a session: the event arm must abort
  at once on cancel, and the generation arm must surface a superseded
  generation even when the event itself never fires.

Nothing here makes a network call, reads a credential or starts a process.
"""

from __future__ import annotations

import ast
import hashlib
import os
import sys
import threading
import time
from pathlib import Path

SLOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
REFERENCE = Path(
    "/var/tmp/audit-v194/privdev/workspace/turnstone"
)  # the implementation this slot must carry

problems: list[str] = []

# The slot is proved for the account that will actually run it. Running this as
# root would prove a root-only import path and nothing about the service.
if os.geteuid() == 0:
    print("PACING-FAIL: run the probe as the service account, not as root", file=sys.stderr)
    raise SystemExit(1)


def check(cond: bool, msg: str) -> None:
    if not cond:
        problems.append(msg)


# --------------------------------------------------------------------------
# 1. Import from THIS slot, not from whatever else is on sys.path.
# --------------------------------------------------------------------------
import turnstone.core.completion_recovery as cr
import turnstone.core.session as sess

origin = Path(cr.__file__).resolve()
check(
    str(origin).startswith(str(SLOT.resolve())),
    f"completion_recovery imported from {origin}, not from {SLOT}",
)
sess_origin = Path(sess.__file__).resolve()
check(
    str(sess_origin).startswith(str(SLOT.resolve())),
    f"session imported from {sess_origin}, not from {SLOT}",
)

# --------------------------------------------------------------------------
# 2. completion_recovery: the pacing primitives, behaviourally.
# --------------------------------------------------------------------------
check(
    isinstance(cr.RETRY_AFTER_MAX_SECONDS, float) and cr.RETRY_AFTER_MAX_SECONDS > 0,
    f"RETRY_AFTER_MAX_SECONDS is {cr.RETRY_AFTER_MAX_SECONDS!r}",
)
check(
    cr.RETRY_AFTER_MAX_SECONDS == 60.0,
    f"RETRY_AFTER_MAX_SECONDS is {cr.RETRY_AFTER_MAX_SECONDS!r}, expected 60.0",
)


class _Headers:
    def __init__(self, value):
        self._value = value

    def get(self, key):
        if key.lower() != "retry-after":
            return None
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


class _Response:
    def __init__(self, value):
        self.headers = _Headers(value)


class Upstream(Exception):
    def __init__(self, retry_after=None, *, no_headers=False):
        super().__init__("upstream refused")
        if not no_headers:
            self.response = _Response(retry_after)


# delta-seconds is honoured, unclamped and unmodified
check(cr.retry_after_delay(Upstream("17")) == 17.0, "delta-seconds 17 not returned as 17.0")
check(cr.retry_after_delay(Upstream(" 5 ")) == 5.0, "surrounding whitespace not tolerated")
# an interval above the turn budget is RETURNED, not shortened here
big = cr.retry_after_delay(Upstream("900"))
check(big == 900.0, f"a 900s interval was altered to {big!r} at this layer")
# an HTTP-date is refused rather than guessed at
check(
    cr.retry_after_delay(Upstream("Wed, 21 Oct 2026 07:28:00 GMT")) is None,
    "an HTTP-date was parsed as a number",
)
# nothing named
check(cr.retry_after_delay(None) is None, "None must name no interval")
check(cr.retry_after_delay(Upstream(None)) is None, "absent header must name no interval")
check(cr.retry_after_delay(Upstream("")) is None, "empty header must name no interval")
check(cr.retry_after_delay(Upstream("soon")) is None, "unparsable text must name no interval")
check(cr.retry_after_delay(Upstream(no_headers=True)) is None, "no response must name no interval")
# numeric degenerates
check(cr.retry_after_delay(Upstream("nan")) is None, "nan must be refused")
check(cr.retry_after_delay(Upstream("inf")) is None, "inf must be refused")
check(cr.retry_after_delay(Upstream("-inf")) is None, "-inf must be refused")
check(cr.retry_after_delay(Upstream("-30")) == 0.0, "a negative interval must clamp to 0.0")
# a header object that raises is not a wait we can read
check(
    cr.retry_after_delay(Upstream(RuntimeError("header boom"))) is None,
    "a raising header lookup must name no interval",
)
# the cause chain is walked: the provider's own error sits under a wrapper
inner = Upstream("42")
outer = RuntimeError("wrapped")
outer.__cause__ = inner
check(cr.retry_after_delay(outer) == 42.0, "the cause chain was not walked")
# and a chain longer than the depth budget is not walked forever
deep = Upstream("7")
cur = deep
for _ in range(8):
    nxt = RuntimeError("layer")
    nxt.__cause__ = cur
    cur = nxt
check(cr.retry_after_delay(cur) is None, "a chain deeper than `depth` must not be searched")
check(cr.retry_after_delay(deep, depth=12) == 7.0, "a larger depth budget must find it")
# a cycle must terminate
a = RuntimeError("a")
b = RuntimeError("b")
a.__cause__ = b
b.__cause__ = a
check(cr.retry_after_delay(a, depth=50) is None, "a cyclic cause chain did not terminate")

# --------------------------------------------------------------------------
# 3. session: the two ladders and the cancellation vehicle, structurally.
# --------------------------------------------------------------------------
session_path = SLOT / "turnstone" / "core" / "session.py"
ref_session = REFERENCE / "turnstone" / "core" / "session.py"
ref_cr = REFERENCE / "turnstone" / "core" / "completion_recovery.py"
check(session_path.is_file(), f"no session.py at {session_path}")
check(ref_session.is_file(), f"no reference session.py at {ref_session}")


def fn_asts(path: Path, names: set[str]) -> dict[str, list[str]]:
    tree = ast.parse(path.read_text())
    out: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            out.setdefault(node.name, []).append(
                hashlib.sha256(ast.dump(node).encode()).hexdigest()
            )
    return out


WANTED = {"_backoff_or_cancelled", "_check_cancelled"}
slot_fns = fn_asts(session_path, WANTED)
ref_fns = fn_asts(ref_session, WANTED)
for name in sorted(WANTED):
    check(name in slot_fns, f"session.py in the slot has no {name}")
    check(slot_fns.get(name) == ref_fns.get(name), f"{name} differs from the reference implementation")

CR_WANTED = {"retry_after_delay", "_retry_after_header"}
slot_cr_fns = fn_asts(SLOT / "turnstone" / "core" / "completion_recovery.py", CR_WANTED)
ref_cr_fns = fn_asts(ref_cr, CR_WANTED)
for name in sorted(CR_WANTED):
    check(name in slot_cr_fns, f"completion_recovery.py in the slot has no {name}")
    check(slot_cr_fns.get(name) == ref_cr_fns.get(name), f"{name} differs from the reference")


def enclosing(tree: ast.AST, target: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if sub is target:
                    return node.name
    return None


tree = ast.parse(session_path.read_text())
call_sites: dict[str, list[ast.AST]] = {}
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "retry_after_delay":
        host = enclosing(tree, node)
        check(host is not None, f"a retry_after_delay() call at line {node.lineno} has no enclosing function")
        call_sites.setdefault(host or "<none>", []).append(node)

check(
    set(call_sites) == {"_model_turn_with_retry", "_stream_response"},
    f"ladders found in {sorted(call_sites)}, expected the send ladder and the stream ladder",
)
for host, sites in sorted(call_sites.items()):
    fnode = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == host)
    body = fnode.body

    # `>` against the constant, never `>=`
    threshold_ops: set[type] = set()
    for n in ast.walk(fnode):
        if isinstance(n, ast.Compare) and any(
            isinstance(c, ast.Name) and c.id == "RETRY_AFTER_MAX_SECONDS" for c in n.comparators
        ):
            threshold_ops.update(type(op) for op in n.ops)
    check(threshold_ops == {ast.Gt}, f"{host} compares the interval with {threshold_ops}, expected only Gt (>)" )

    # the delay prefers the advertised interval over the exponential
    prefers = [
        n
        for n in ast.walk(fnode)
        if isinstance(n, ast.IfExp)
        and isinstance(n.body, ast.Name)
        and n.body.id == "advertised"
        and isinstance(n.orelse, ast.BinOp)
        and isinstance(n.orelse.op, ast.Mult)
    ]
    check(prefers, f"{host} does not prefer the advertised interval over the exponential delay")

# ladder 1 publishes before it sleeps: a Stop must land on the notification, not after the sleep.
# The deployed shape is `if not self._publish_for_generation(..., allow_cancelled=False): raise`
# immediately followed by the backoff, so the refusal to publish ENDS the ladder instead of
# sleeping first. Assert that pairing structurally -- a line-number comparison would pass on a
# reordered body that still sleeps before it checks.
send_ladder = next(
    n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_model_turn_with_retry"
)


def _is_publish_guard(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Call)
        and isinstance(node.test.operand.func, ast.Attribute)
        and node.test.operand.func.attr == "_publish_for_generation"
    )


def _raises(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Raise) for n in ast.walk(node))


backoff_calls = [
    n
    for n in ast.walk(send_ladder)
    if isinstance(n, ast.Call)
    and isinstance(n.func, ast.Attribute)
    and n.func.attr == "_backoff_or_cancelled"
]
check(len(backoff_calls) == 1, f"expected one backoff in the send ladder, found {len(backoff_calls)}")

guards = [n for n in ast.walk(send_ladder) if _is_publish_guard(n)]
check(len(guards) == 1, f"expected one publish guard in the send ladder, found {len(guards)}")

for guard in guards:
    kw = {k.arg: k.value for k in guard.test.operand.keywords}
    ok = (
        "allow_cancelled" in kw
        and isinstance(kw["allow_cancelled"], ast.Constant)
        and kw["allow_cancelled"].value is False
    )
    check(ok, f"the retry notification at line {guard.lineno} does not pin allow_cancelled=False")
    check(_raises(guard), f"the publish guard at line {guard.lineno} does not end the ladder on refusal")

if backoff_calls and guards:
    call, guard = backoff_calls[0], guards[0]
    check(
        guard.lineno < call.lineno,
        f"the backoff at {call.lineno} precedes its publish guard at {guard.lineno}",
    )
    # Not inside the guard's body: publishing is checked first, then the sleep runs.
    check(
        not any(n is call for b in guard.body for n in ast.walk(b)),
        "the backoff runs inside the publish guard's body, so a refused publish still sleeps",
    )

# a hand-rolled time.sleep backoff would be Stop-blind; the ladder must not carry one
for host in sorted(call_sites):
    fnode = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == host)
    raw_sleeps = [
        n.lineno
        for n in ast.walk(fnode)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "sleep"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "time"
    ]
    check(not raw_sleeps, f"{host} uses a Stop-blind time.sleep at line(s) {raw_sleeps}")

# --------------------------------------------------------------------------
# 4. _backoff_or_cancelled: both arms, behaviourally, with a duck-typed self.
# --------------------------------------------------------------------------
from turnstone.core.session import GenerationCancelled  # noqa: E402


class _Cancel:
    """Exactly the surface _backoff_or_cancelled touches."""

    def __init__(self, *, cancel_immediately: bool, generation_changed: bool):
        self._cancel_event = threading.Event()
        if cancel_immediately:
            self._cancel_event.set()
        self._generation_changed = generation_changed

    def _check_cancelled(self, my_generation=0):
        if self._generation_changed:
            raise GenerationCancelled()


# event arm, not cancelled: the delay is actually waited
calm = _Cancel(cancel_immediately=False, generation_changed=False)
start = time.monotonic()
sess.ChatSession._backoff_or_cancelled(calm, 0.20, 0)
elapsed = time.monotonic() - start
check(0.15 <= elapsed < 1.0, f"a 0.20s backoff took {elapsed:.3f}s")

# event arm, cancelled: aborts immediately rather than burning the delay
stopped = _Cancel(cancel_immediately=True, generation_changed=False)
start = time.monotonic()
try:
    sess.ChatSession._backoff_or_cancelled(stopped, 5.0, 0)
    problems.append("a cancelled backoff returned instead of raising GenerationCancelled")
except GenerationCancelled:
    pass
elapsed = time.monotonic() - start
check(elapsed < 1.0, f"a cancelled 5.0s backoff burned {elapsed:.3f}s")

# generation arm: the event never fires, but the generation is superseded
superseded = _Cancel(cancel_immediately=False, generation_changed=True)
try:
    sess.ChatSession._backoff_or_cancelled(superseded, 0.01, 7)
    problems.append("a superseded generation survived the backoff")
except GenerationCancelled:
    pass

# --------------------------------------------------------------------------
# 5. Verdict
# --------------------------------------------------------------------------
if problems:
    for p in problems:
        print(f"PACING-FAIL: {p}", file=sys.stderr)
    raise SystemExit(1)
print(f"pacing-ok: {len(call_sites)} ladders, 2 guards, cancellation vehicle "
      f"(imported from {SLOT.name})")
