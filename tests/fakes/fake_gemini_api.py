"""Google's Gemini API in its own format, as the pool meets it (D231): `x-goog-api-key`, a paged
`models` list, `generateContent` (text, function calls with thought signatures, pictures with an
interim thought picture), `streamGenerateContent?alt=sse` with a running usage in every chunk,
`batchEmbedContents`, and Google's error answers.

What it was sent it remembers (`seen`); what it is told (`behaviour`) it does next.
"""

from __future__ import annotations

import json
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

KEY = "test-gemini-key"
PICTURE = "iVBORw0KGgo="


class FakeGeminiApi:
    def __init__(self, models: tuple[str, ...] = ("models/gemini-chat", "models/gemini-picture", "models/gemini-embed")):
        self.models = models
        self.seen: list[dict[str, Any]] = []
        #: The next answers: "ok", "tool", "out_of_funds", "bad", "busy" — the last one repeats.
        self.behaviour: list[str] = ["ok"]
        #: Models a page of the list holds, so a list of three is read across pages.
        self.page = 2
        self.app = Starlette(routes=[
            Route("/v1beta/models", self._models, methods=["GET"]),
            Route("/v1beta/models/{rest:path}", self._call, methods=["POST"]),
        ])

    def _authorised(self, request: Request) -> bool:
        return request.headers.get("x-goog-api-key") == KEY and "authorization" not in request.headers

    def _next(self) -> str:
        return self.behaviour.pop(0) if len(self.behaviour) > 1 else self.behaviour[0]

    async def _models(self, request: Request) -> Response:
        if not self._authorised(request):
            return JSONResponse({"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}},
                                status_code=400)
        start = int(request.query_params.get("pageToken") or 0)
        size = min(int(request.query_params.get("pageSize") or 50), self.page)
        chunk = self.models[start:start + size]
        body: dict[str, Any] = {"models": [{"name": m, "displayName": m, "supportedGenerationMethods": ["generateContent"]}
                                           for m in chunk]}
        if start + size < len(self.models):
            body["nextPageToken"] = str(start + size)
        return JSONResponse(body)

    @staticmethod
    def _error(code: int, status: str, message: str) -> Response:
        return JSONResponse({"error": {"code": code, "message": message, "status": status}}, status_code=code)

    async def _call(self, request: Request) -> Response:
        rest = request.path_params["rest"]
        body = json.loads(await request.body())
        self.seen.append({"path": request.url.path, "rest": rest, "query": dict(request.query_params),
                          "headers": dict(request.headers), "body": body})
        if not self._authorised(request):
            return self._error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.")
        model, _, method = rest.partition(":")
        what = self._next()
        if what == "out_of_funds":
            return self._error(402, "RESOURCE_EXHAUSTED", "Your Prepay credit balance is depleted.")
        if what == "busy":
            return self._error(429, "RESOURCE_EXHAUSTED", "Resource has been exhausted (e.g. check quota).")
        if what == "bad":
            return self._error(400, "INVALID_ARGUMENT", "Invalid JSON payload received.")
        if method == "batchEmbedContents":
            return JSONResponse({"embeddings": [{"values": [0.1 * (i + 1), 0.2]} for i, _ in enumerate(body["requests"])],
                                 "usageMetadata": {"promptTokenCount": 8}})
        config = body.get("generationConfig") or {}
        if config.get("responseModalities") == ["IMAGE"]:
            return JSONResponse({"candidates": [{"content": {"role": "model", "parts": [
                {"inlineData": {"mimeType": "image/png", "data": "VEhPVUdIVA=="}, "thought": True},
                {"inlineData": {"mimeType": "image/png", "data": PICTURE}, "thoughtSignature": "sig-picture"}]},
                "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 1120, "thoughtsTokenCount": 100,
                                  "totalTokenCount": 1240,
                                  "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}]},
                "modelVersion": model})
        usage = {"promptTokenCount": 12, "candidatesTokenCount": 30, "thoughtsTokenCount": 50, "totalTokenCount": 92}
        if method == "streamGenerateContent":
            big = what == "big_call"

            async def events():
                first = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hel"}]}}],
                         "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 1}, "modelVersion": model}
                last_parts = ([{"functionCall": {"name": "write", "args": {"code": "x" * 9000}}, "thoughtSignature": "sig"}]
                              if big else [{"text": "lo", "thoughtSignature": "sig-text"}])
                final_usage = {**usage, "candidatesTokenCount": 3000} if big else usage
                last = {"candidates": [{"content": {"role": "model", "parts": last_parts}, "finishReason": "STOP"}],
                        "usageMetadata": final_usage, "modelVersion": model}
                for event in (first, last):
                    yield b"data: " + json.dumps(event).encode() + b"\r\n\r\n"
            return StreamingResponse(events(), media_type="text/event-stream")
        if what == "tool":
            parts = [{"functionCall": {"name": "weather", "args": {"city": "Paris"}, "id": "fc-1"},
                      "thoughtSignature": "sig-call"}]
            reason = "STOP"
        else:
            parts = [{"text": "Hello from Gemini.", "thoughtSignature": "sig-text"}]
            reason = "STOP"
        return JSONResponse({"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": reason}],
                             "usageMetadata": usage, "modelVersion": model, "responseId": "r-1"})
