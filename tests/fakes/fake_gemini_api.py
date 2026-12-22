"""Google's Gemini API in its own format, as the pool meets it (D231): `x-goog-api-key`, a paged
`models` list, `generateContent` (text, function calls with thought signatures, pictures with an
interim thought picture), `streamGenerateContent?alt=sse` with a running usage in every chunk,
`batchEmbedContents`, Google's error answers — and clips made as background operations of its
Interactions API: started, read, cancelled and removed (D340).

What it was sent it remembers (`seen`); what it is told (`behaviour`) it does next.
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import time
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
        #: The next answers: "ok", "tool", "out_of_funds", "bad", "busy" — the last one repeats. A
        #: picture may also be refused for what it shows (D383): "prohibited" (a candidate finished
        #: `PROHIBITED_CONTENT`, no picture — as the provider answered a refused prompt, seen live),
        #: "image_safety" (finished `IMAGE_SAFETY`, its blocking rating said), "prompt_blocked"
        #: (`promptFeedback.blockReason`, no candidate), or drawn nothing for no such reason: "no_image".
        self.behaviour: list[str] = ["ok"]
        #: Models a page of the list holds, so a list of three is read across pages.
        self.page = 2
        #: Clips (D340): what the next start does — "ok" (made after `reads_to_make` reads),
        #: "never" (still being made), "busy", "no_access", "free_tier" (a rate limit of 0), "out_of_funds",
        #: "bad", "unsafe" (a start refused `content_blocked`), "server" (a 500 to the start), "later_busy" / "later_free_tier" / "later_unsafe" /
        #: "later_server" (started, then failed so), "addressed" (made, named by an address alone),
        #: "long" (made, its file saying it lasts for ever), "gateway" (a proxy's 502), "unavailable" (a 503),
        #: "server_made" (started, and answered 500 all the same), "odd" (ends in a status no clip's
        #: does) — the last one repeats. Every operation it has, and what was asked of the operations API.
        self.video_behaviour: list[str] = ["ok"]
        self.reads_to_make = 1
        #: How long a start is answered after, as a slow provider's.
        self.start_delay = 0.0
        self.operations: dict[str, dict[str, Any]] = {}
        self.video_seen: list[dict[str, Any]] = []
        self.app = Starlette(routes=[
            Route("/v1beta/models", self._models, methods=["GET"]),
            Route("/v1beta/models/{rest:path}", self._call, methods=["POST"]),
            Route("/v1beta/interactions", self._start, methods=["POST"]),
            Route("/v1beta/interactions/{name}", self._operation, methods=["GET", "DELETE"]),
            Route("/v1beta/interactions/{name}/cancel", self._cancel, methods=["POST"]),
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
        if config.get("responseModalities") == ["IMAGE"] and what in _PICTURE_REFUSALS:
            return JSONResponse({**_PICTURE_REFUSALS[what], "modelVersion": model, "responseId": "r-blocked"})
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

    # --- clips: the Interactions API's background operations ---

    @staticmethod
    def _interactions_error(status: int, code: str, message: str) -> Response:
        return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)

    def _next_video(self) -> str:
        return self.video_behaviour.pop(0) if len(self.video_behaviour) > 1 else self.video_behaviour[0]

    async def _start(self, request: Request) -> Response:
        body = json.loads(await request.body())
        self.video_seen.append({"method": "POST", "path": request.url.path, "headers": dict(request.headers),
                                "body": body, "at": time.monotonic()})
        if self.start_delay:
            await asyncio.sleep(self.start_delay)
        if not self._authorised(request):
            return self._interactions_error(401, "authentication", "API key not valid.")
        what = self._next_video()
        if what == "busy":
            return JSONResponse({"error": {"code": "rate_limit_exceeded", "message": "Too many requests."}},
                                status_code=429, headers={"retry-after": "0.2"})
        if what == "no_access":
            return self._interactions_error(403, "permission_denied",
                                            "Your project does not have access to this model.")
        if what == "free_tier":
            return self._interactions_error(429, "quota_exceeded", "Quota exceeded for metric: "
                                            "generate_requests_per_model_per_day, limit: 0, model: gemini-clip")
        if what == "out_of_funds":
            return self._interactions_error(402, "payment_required", "Your Prepay credit balance is depleted.")
        if what == "bad":
            return self._interactions_error(400, "invalid_request", "The prompt is not one this model takes.")
        if what == "unsafe":
            return self._interactions_error(400, "content_blocked", "The request was blocked by a content policy.")
        if what == "server":
            return self._interactions_error(500, "api_error", "An internal error has occurred.")
        if what == "gateway":
            return Response("<html>Bad Gateway</html>", status_code=502, media_type="text/html")
        if what == "unavailable":
            return self._interactions_error(503, "service_unavailable", "The service is overloaded.")
        name = f"v1_op{len(self.operations) + 1}"
        seconds = int(str(body["response_format"]["duration"]).rstrip("s"))
        self.operations[name] = {"what": what, "reads": 0, "status": "in_progress", "seconds": seconds,
                                 "model": body["model"]}
        if what == "server_made":
            # Made, and its answer an error all the same: what a client cannot tell from "server".
            self.operations[name]["what"] = "never"
            return self._interactions_error(500, "api_error", "An internal error has occurred.")
        return JSONResponse({"id": name, "status": "in_progress", "model": body["model"], "object": "interaction"})

    async def _operation(self, request: Request) -> Response:
        name = request.path_params["name"]
        self.video_seen.append({"method": request.method, "path": request.url.path, "headers": dict(request.headers),
                                "at": time.monotonic()})
        if not self._authorised(request):
            return self._interactions_error(401, "authentication", "API key not valid.")
        operation = self.operations.get(name)
        if operation is None or operation.get("deleted"):
            return self._interactions_error(404, "not_found", "Interaction not found.")
        if request.method == "DELETE":
            operation["deleted"] = True
            return JSONResponse({})
        operation["reads"] += 1
        answer: dict[str, Any] = {"id": name, "model": operation["model"], "object": "interaction"}
        what = operation["what"]
        if operation["status"] == "in_progress" and what != "never" and operation["reads"] >= self.reads_to_make:
            operation["status"] = ("failed" if what.startswith("later_") else "incomplete" if what == "odd"
                                   else "completed")
        answer["status"] = operation["status"]
        if operation["status"] == "completed":
            seconds = operation["seconds"]
            content: dict[str, Any] = {"type": "video", "mime_type": "video/mp4"}
            if what == "addressed":
                content["uri"] = f"https://example.invalid/v1beta/files/{name}:download?alt=media"
            elif what == "long":
                content["data"] = base64.b64encode(mp4(0xFFFFFFFE, timescale=1)).decode()
            else:
                content["data"] = base64.b64encode(mp4(seconds)).decode()
            answer["steps"] = [{"type": "user_input", "content": [{"type": "text", "text": "..."}]},
                               {"type": "thought", "content": [{"type": "thought", "text": "planning"}]},
                               {"type": "model_output", "content": [content]}]
            answer["usage"] = {"total_input_tokens": 50, "total_output_tokens": CLIP_TOKENS_A_SECOND * seconds + 20,
                               "total_thought_tokens": 300,
                               "output_tokens_by_modality": [{"modality": "video", "tokens": CLIP_TOKENS_A_SECOND * seconds},
                                                             {"modality": "text", "tokens": 20}]}
        elif operation["status"] == "failed":
            answer["errors"] = [{
                "later_busy": {"code": "RESOURCE_EXHAUSTED", "message": "Resource has been exhausted."},
                "later_free_tier": {"code": "RESOURCE_EXHAUSTED", "message": "Quota exceeded for metric: "
                                    "generate_requests_per_model_per_day, limit: 0"},
                "later_unsafe": {"code": "content_blocked", "message": "The prompt was blocked."},
                "later_server": {"code": "internal", "message": "An internal error has occurred."},
            }[what]]
        return JSONResponse(answer)

    async def _cancel(self, request: Request) -> Response:
        name = request.path_params["name"]
        self.video_seen.append({"method": "POST", "path": request.url.path, "headers": dict(request.headers),
                                "at": time.monotonic()})
        if not self._authorised(request):
            return self._interactions_error(401, "authentication", "API key not valid.")
        operation = self.operations.get(name)
        if operation is None:
            return self._interactions_error(404, "not_found", "Interaction not found.")
        operation["status"] = "cancelled"
        return JSONResponse({"id": name, "status": "cancelled"})


#: A picture answer that holds none, by what the next request was told to meet (D383).
_PROMPT_USAGE = {"promptTokenCount": 19, "totalTokenCount": 19,
                 "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 19}]}
_PICTURE_REFUSALS: dict[str, dict[str, Any]] = {
    "prohibited": {"candidates": [{"finishReason": "PROHIBITED_CONTENT", "index": 0}], "usageMetadata": _PROMPT_USAGE},
    "image_safety": {"candidates": [{"content": {"role": "model", "parts": []}, "finishReason": "IMAGE_SAFETY",
                                     "finishMessage": "Unable to show the generated image.", "index": 0,
                                     "safetyRatings": [
                                         {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "HIGH",
                                          "blocked": True},
                                         {"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"}]}],
                     "usageMetadata": {**_PROMPT_USAGE, "thoughtsTokenCount": 200, "totalTokenCount": 219}},
    "prompt_blocked": {"promptFeedback": {"blockReason": "SAFETY", "safetyRatings": [
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "probability": "HIGH", "blocked": True}]},
        "usageMetadata": _PROMPT_USAGE},
    "no_image": {"candidates": [{"content": {"role": "model", "parts": [{"text": "I drew nothing."}]},
                                 "finishReason": "NO_IMAGE", "index": 0}], "usageMetadata": _PROMPT_USAGE},
}

#: What the provider says a second of 720p clip is, in tokens.
CLIP_TOKENS_A_SECOND = 5792


def mp4(seconds: float, timescale: int = 1000) -> bytes:
    """A file with an MP4's boxes and a movie header saying how long it lasts: all the pool reads
    of a clip — no frame, since the provider here is a fake."""
    def box(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", 8 + len(data)) + kind + data
    header = bytes(4) + bytes(8) + struct.pack(">II", timescale, int(seconds * timescale)) + bytes(80)
    return box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2mp41") + box(b"mdat", b"\x00" * 64) + box(b"moov", box(b"mvhd", header))
