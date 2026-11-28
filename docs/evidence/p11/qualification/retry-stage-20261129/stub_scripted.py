#!/usr/bin/env python3
"""Scripted upstream stub for retry-contract staging.

Control surface (never proxied):
  POST /control/reset  {"script": [<step>, ...]}   -> {"ok": true, "len": N}
  GET  /control/log                                -> {"calls": [...], "remaining": M}

Each /v1/chat/completions request consumes one step. A step is:
  {"status": 200}                                    fixed success
  {"status": 200, "sse": true}                       streamed success (text/event-stream)
  {"status": 429, "retry_after": "7", "code": "...", "message": "..."}
  {"status": 503, "code": "...", "message": "..."}

Every consumed step is appended to log.jsonl with wall-clock arrival time, the SHA-256 of
the exact request body and a small structural projection of it, so a caller can prove how
many outbound attempts happened, how far apart they were, and whether a retry replayed the
request byte for byte without duplicating a tool call.
"""
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUT_DIR = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18080
os.makedirs(OUT_DIR, exist_ok=True)

state = {"script": [], "calls": []}
lock = threading.Lock()


def ok_body():
    return {
        "id": "stub-1", "object": "chat.completion", "created": 0, "model": "stub",
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": "stub ok"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
    }


def sse_frames():
    frames = []
    for delta, finish in (("stub ", None), ("ok", None), ("", "stop")):
        chunk = {
            "id": "stub-1", "object": "chat.completion.chunk", "created": 0, "model": "stub",
            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": finish}],
        }
        frames.append("data: " + json.dumps(chunk) + "\n\n")
    frames.append("data: [DONE]\n\n")
    return "".join(frames).encode()


def shape(raw):
    """A bounded, content-free projection of the request body."""
    try:
        doc = json.loads(raw or b"{}")
    except Exception:  # noqa: BLE001
        return {"parse": "error"}
    messages = doc.get("messages") or []
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    tool_calls = []
    for m in messages:
        if isinstance(m, dict):
            for call in m.get("tool_calls") or []:
                if isinstance(call, dict):
                    tool_calls.append(call.get("id"))
            if m.get("role") == "tool":
                tool_calls.append("tool:" + str(m.get("tool_call_id")))
    return {
        "parse": "ok",
        "model": doc.get("model"),
        "stream": bool(doc.get("stream")),
        "n_messages": len(messages),
        "roles": roles,
        "tool_ids": tool_calls,
        "n_tools": len(doc.get("tools") or []),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, status, payload, headers=None, raw=None):
        data = raw if raw is not None else json.dumps(payload).encode()
        ctype = "text/event-stream" if raw is not None else "application/json"
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if raw is not None:
            # No length for a stream: the connection close delimits it.
            self.send_header("Connection", "close")
            self.close_connection = True
        else:
            self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") == "/control/log":
            with lock:
                self._send(200, {"calls": list(state["calls"]),
                                 "remaining": len(state["script"])})
            return
        self._send(404, {"error": "no such control path"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        path = self.path.rstrip("/")

        if path == "/control/reset":
            try:
                doc = json.loads(raw or b"{}")
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"error": "bad json: %s" % exc})
                return
            with lock:
                state["script"] = list(doc.get("script") or [])
                state["calls"] = []
            self._send(200, {"ok": True, "len": len(doc.get("script") or [])})
            return

        # any other POST is treated as an upstream inference call
        with lock:
            step = state["script"].pop(0) if state["script"] else {"status": 200}
            idx = len(state["calls"]) + 1
            record = {
                "idx": idx,
                "t": time.time(),
                "path": self.path,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "shape": shape(raw),
                "status": step.get("status", 200),
            }
            state["calls"].append(record)
        with open(os.path.join(OUT_DIR, "log.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")

        status = int(step.get("status", 200))
        if status == 200:
            if step.get("sse"):
                self._send(200, None, raw=sse_frames())
            else:
                self._send(200, ok_body())
            return
        headers = {}
        if step.get("retry_after") is not None:
            headers["Retry-After"] = str(step["retry_after"])
        body = {"error": {"message": step.get("message", "stub refusal"),
                          "type": "rate_limit_error" if status == 429 else "server_error",
                          "code": step.get("code", "stub_%d" % status)}}
        self._send(status, body, headers)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
