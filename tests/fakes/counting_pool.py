"""A stand-in for a pool, for a client's tests: it records everything it is asked and answers as it
is told — so a test can say the pool was asked nothing, or what it was sent, or how a refusal the
real router seldom gives is read."""

from __future__ import annotations

import base64
import contextlib
from typing import Any, Iterator

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .harness import BackgroundLoop, ServerHandle

#: The picture it draws: a PNG by its first bytes, 520 bytes long.
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 2


class CountingPool:
    def __init__(self) -> None:
        self.url = ""
        self.asked: list[dict[str, Any]] = []
        #: What a path answers instead, in turn: (status, JSON); the last one repeats.
        self.answers: dict[str, list[tuple[int, Any]]] = {}
        self.app = Starlette(routes=[Route("/{path:path}", self._any, methods=["GET", "POST"])])

    async def _any(self, request: Request) -> Response:
        body = await request.body()
        self.asked.append({"path": request.url.path, "headers": dict(request.headers), "body": body})
        queue = self.answers.get(request.url.path)
        if queue:
            status, payload = queue.pop(0) if len(queue) > 1 else queue[0]
            return JSONResponse(payload, status_code=status)
        if request.url.path == "/pool/status":
            return JSONResponse({"pool": "stand-in", "contract_version": "1", "model_set": ["chat"],
                                 "options": {"priority": ["interactive", "batch"],
                                             "keep_on": ["no_hosted", "owned", "any"], "substitute": ["never"]},
                                 "limits": {}, "capacity": {"hosts_ready": 1}, "supervisor": {"running": True}})
        if request.url.path == "/v1/chat/completions":
            return JSONResponse({"model": "chat", "choices": [{"message": {"role": "assistant", "content": "yes"}}]})
        if request.url.path.startswith("/v1/images/"):
            return JSONResponse({"data": [{"b64_json": base64.b64encode(PNG).decode()}]})
        if request.url.path == "/v1/audio/transcriptions":
            return JSONResponse({"text": "words"})
        return JSONResponse({"reason": "unknown_path"}, status_code=404)

    def inference(self) -> list[dict[str, Any]]:
        """What it was asked besides its status."""
        return [a for a in self.asked if a["path"] != "/pool/status"]


@contextlib.contextmanager
def counting_pool() -> Iterator[CountingPool]:
    loop = BackgroundLoop()
    fake = CountingPool()
    server = ServerHandle(fake.app, loop)
    fake.url = server.base_url
    try:
        yield fake
    finally:
        server.stop()
        loop.stop()
