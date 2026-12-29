"""A local stand-in for the Anthropic Messages API, for tests.

It listens on 127.0.0.1, answers ``POST /v1/messages`` in the Messages response
shape and records every request it gets. Nothing leaves the machine.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Reply = Callable[[dict[str, Any]], dict[str, Any] | str]


class StubApi:
    """One running stub. ``requests`` holds ``(path, headers, body)`` of every call."""

    def __init__(self, reply: Reply | str | None = None) -> None:
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        text = reply if isinstance(reply, str) else "stub reply"
        self.reply: Reply = reply if callable(reply) else (lambda body: text)
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                headers = {name.lower(): value for name, value in self.headers.items()}
                stub.requests.append((self.path, headers, body))
                if self.path.split("?")[0] != "/v1/messages":
                    self._send(404, {
                        "type": "error",
                        "error": {"type": "not_found_error", "message": "no such endpoint"},
                    })
                    return
                answer = stub.reply(body)
                if isinstance(answer, str):
                    answer = {"content": [{"type": "text", "text": answer}]}
                status = int(answer.pop("_status", 200))
                if status != 200:
                    self._send(status, answer)
                    return
                self._send(200, {
                    "id": f"msg_stub_{len(stub.requests)}",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", "stub"),
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 11, "output_tokens": 7},
                    **answer,
                })

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@contextmanager
def stub_api(reply: Reply | str | None = None) -> Iterator[StubApi]:
    stub = StubApi(reply)
    try:
        yield stub
    finally:
        stub.close()


def sent_key(headers: dict[str, str]) -> str | None:
    """The API key a request carried.

    Current SDK releases send it as ``Authorization: Bearer``; older ones as
    ``x-api-key``. Either way it is the key.
    """
    if "x-api-key" in headers:
        return headers["x-api-key"]
    authorization = headers.get("authorization", "")
    return authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else None
