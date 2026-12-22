"""A hosted model API as the pool meets one (S11): OpenAI-shaped `/v1`, a Bearer key, token usage
in every answer and, when asked, at the end of a stream — and the refusals providers give. It
speaks Anthropic's Messages format too (`/v1/messages`, S12): its answers, its stream of typed
events, its usage with cache reads and writes, its refusals.

What it is told (`behaviour`) it does to the next requests (a stream `cut` after its first word,
or `cut_after_end` after the chunk that ends it, its connection dropped); what it was sent it remembers
(`seen`), so a test can say exactly what left the pool for a provider.
"""

from __future__ import annotations

import json
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

KEY = "test-hosted-key"
#: The words of OpenAI's picture refusal for what was asked (D383), its request id made up.
MODERATED_MESSAGE = ("Your request was rejected by the safety system. If you believe this is an error, contact us at "
                     "help.openai.com and include the request ID req_test0001.")


class FakeHostedApi:
    def __init__(self, models: tuple[str, ...] = ("provider-llama", "provider-claude")) -> None:
        self.models = models
        #: What its `/models` says each costs, as a provider that lists prices does (D176).
        self.pricing: dict[str, dict[str, Any]] = {}
        self.seen: list[dict[str, Any]] = []
        #: The next answers: "ok", "busy", "out_of_funds", "refused" — the last one repeats. Pictures
        #: also "moderated" and "policy": refused for what was asked (D383).
        self.behaviour: list[str] = ["ok"]
        self.usage = {"prompt_tokens": 1000, "completion_tokens": 500, "cached": 200}
        self.app = Starlette(routes=[
            Route("/v1/models", self._models, methods=["GET"]),
            Route("/v1/chat/completions", self._chat, methods=["POST"]),
            Route("/v1/messages", self._messages, methods=["POST"]),
            Route("/v1/messages/count_tokens", self._count, methods=["POST"]),
            # Pictures and speech (S21); `/v1/images` is OpenRouter's place for pictures.
            Route("/v1/images/generations", self._pictures, methods=["POST"]),
            Route("/v1/images/edits", self._pictures, methods=["POST"]),
            Route("/v1/images", self._pictures, methods=["POST"]),
            Route("/v1/audio/speech", self._speech, methods=["POST"]),
            # A live voice session (S21): OpenAI's Realtime API over a WebSocket.
            WebSocketRoute("/v1/realtime", self._realtime),
            # What is left in the account (D188), in the shapes OpenRouter's and DeepSeek's API
            # references give: `GET /api/v1/credits`, `GET /user/balance`.
            Route("/v1/credits", self._credits, methods=["GET"]),
            Route("/user/balance", self._user_balance, methods=["GET"]),
        ])
        self.credits: dict[str, Any] = {"data": {"total_credits": 10.0, "total_usage": 2.5}}
        self.user_balance: dict[str, Any] = {"is_available": True, "balance_infos": [
            {"currency": "USD", "total_balance": "7.50", "granted_balance": "0.00", "topped_up_balance": "7.50"}]}
        #: What the balance addresses answer with instead, where a test says (403: not a management key).
        self.balance_status = 200
        #: A picture answer's `usage`, as OpenAI's gpt-image gives it — None for a provider that says
        #: none (S21) — and whether pictures come inline or as links to `picture_link`.
        self.picture_usage: Any = {"input_tokens": 50, "input_tokens_details": {"text_tokens": 50, "image_tokens": 0},
                                   "output_tokens": 4000, "total_tokens": 4050}
        self.pictures_as = "b64"
        #: Each picture of an inline answer, as base64 (b"ABC" unless a test gives a real picture).
        self.picture_b64 = "QUJD"
        self.picture_link = "https://pictures.example/abc.png"
        self.speech_bytes = b"ID3-not-really-audio"
        #: Each answer's usage in a live session, as `response.done` carries it, and what the
        #: session was sent by the app (through the pool).
        self.answer_usage: dict[str, Any] = {
            "total_tokens": 1500, "input_tokens": 1000, "output_tokens": 500,
            "input_token_details": {"text_tokens": 200, "audio_tokens": 800, "cached_tokens": 0},
            "output_token_details": {"text_tokens": 100, "audio_tokens": 400}}
        self.session_events: list[dict[str, Any]] = []
        #: Whether a live session begins answers by itself (turn detection on).
        self.answers_by_itself = False
        self.sessions: list[dict[str, Any]] = []
        #: Anthropic's counts: input after the last cache mark, read from and written to the cache.
        #: A structured output's text, in the pieces a stream sends it in.
        self.structured_parts = ('{"city": ', '"Paris", "warm": true}')
        self.anthropic_usage = {"input_tokens": 100, "cache_read_input_tokens": 700,
                                "cache_creation_input_tokens": 200, "output_tokens": 500}

    def _authorised(self, request: Request) -> bool:
        return request.headers.get("authorization") == f"Bearer {KEY}"

    async def _models(self, request: Request) -> Response:
        if not self._authorised(request):
            return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
        return JSONResponse({"object": "list", "data": [
            {"id": m, "object": "model", **({"pricing": self.pricing[m]} if m in self.pricing else {})} for m in self.models]})

    async def _credits(self, request: Request) -> Response:
        self.seen.append({"path": request.url.path, "headers": dict(request.headers)})
        if not self._authorised(request):
            return JSONResponse({"error": {"code": 401, "message": "Missing Authentication header"}}, status_code=401)
        if self.balance_status != 200:
            return JSONResponse({"error": {"code": self.balance_status, "message": "Only management keys can perform this operation"}},
                                status_code=self.balance_status)
        return JSONResponse(self.credits)

    async def _user_balance(self, request: Request) -> Response:
        self.seen.append({"path": request.url.path, "headers": dict(request.headers)})
        if not self._authorised(request):
            return JSONResponse({"error": {"message": "Authentication Fails"}}, status_code=401)
        return JSONResponse(self.user_balance, status_code=self.balance_status)

    async def _pictures(self, request: Request) -> Response:
        body = await request.body()
        form = (request.headers.get("content-type") or "").startswith("multipart/")
        self.seen.append({"headers": dict(request.headers), "path": request.url.path,
                          "body": None if form else json.loads(body), "raw": body})
        if not self._authorised(request):
            return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
        what = self._next()
        if what == "busy":
            return JSONResponse({"error": {"message": "Rate limit reached"}}, status_code=429, headers={"retry-after": "1"})
        if what == "moderated":
            # OpenAI's picture refusal for what was asked (D383), as its picture API answered one
            # through the pool (2026-12-22), the request id made up.
            return JSONResponse({"error": {
                "message": MODERATED_MESSAGE, "type": "image_generation_user_error", "param": None,
                "code": "moderation_blocked",
                "moderation_details": {"moderation_stage": "input", "categories": ["other"]}}}, status_code=400)
        if what == "policy":
            # The older picture API's word for the same.
            return JSONResponse({"error": {"message": "Your request was rejected as a result of our safety system.",
                                           "type": "invalid_request_error", "code": "content_policy_violation"}},
                                status_code=400)
        if what == "refused":
            return JSONResponse({"error": {"message": "Invalid size '999x999'. Supported sizes are 1024x1024.",
                                           "type": "invalid_request_error", "param": "size",
                                           "code": "invalid_value"}}, status_code=400)
        n = 1
        if not form:
            asked = json.loads(body)
            n = asked.get("n") or 1
            if asked.get("stream"):
                async def frames():
                    yield b'event: image_generation.partial_image\ndata: {"type":"image_generation.partial_image","b64_json":"UEFSVA=="}\n\n'
                    done = {"type": "image_generation.completed", "b64_json": "QUJD" * 2000, "usage": self.picture_usage}
                    yield b"event: image_generation.completed\ndata: " + json.dumps(done).encode() + b"\n\n"
                return StreamingResponse(frames(), media_type="text/event-stream")
        item = {"b64_json": self.picture_b64} if self.pictures_as == "b64" else {"url": self.picture_link}
        answer: dict[str, Any] = {"created": 1, "data": [dict(item) for _ in range(n)]}
        if self.picture_usage is not None:
            answer["usage"] = self.picture_usage
        return JSONResponse(answer)

    async def _speech(self, request: Request) -> Response:
        body = await request.body()
        self.seen.append({"headers": dict(request.headers), "path": request.url.path, "body": json.loads(body)})
        if not self._authorised(request):
            return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
        return Response(self.speech_bytes, media_type="audio/mpeg")

    async def _realtime(self, websocket: WebSocket) -> None:
        self.sessions.append({"headers": dict(websocket.headers), "query": dict(websocket.query_params)})
        if websocket.headers.get("authorization") != f"Bearer {KEY}":
            await websocket.close(code=1008)
            return
        await websocket.accept()
        # Turn detection as the provider says it: off unless a test turns it on, so the app's own
        # `response.create` is what begins an answer.
        detection = {"type": "server_vad"} if self.answers_by_itself else None
        await websocket.send_json({"type": "session.created", "session": {
            "model": websocket.query_params.get("model"), "audio": {"input": {"turn_detection": detection}}}})
        answers = 0
        try:
            while True:
                event = await websocket.receive_json()
                self.session_events.append(event)
                if event.get("type") == "response.create":
                    answers += 1
                    rid = f"resp_{answers}"
                    await websocket.send_json({"type": "response.created", "response": {"id": rid, "status": "in_progress"}})
                    await websocket.send_json({"type": "response.output_audio.delta", "delta": "AAAA"})
                    await websocket.send_json({"type": "response.done", "response": {
                        "id": rid, "status": "completed", "usage": self.answer_usage}})
                elif event.get("type") == "input_audio_buffer.commit" and self.answers_by_itself:
                    # What turn detection does when the app has spoken: an answer begun unasked.
                    answers += 1
                    rid = f"resp_{answers}"
                    await websocket.send_json({"type": "response.created", "response": {"id": rid, "status": "in_progress"}})
                    await websocket.send_json({"type": "response.done", "response": {
                        "id": rid, "status": "completed", "usage": self.answer_usage}})
                elif event.get("type") == "conversation.item.create":
                    # The provider's echo of what the app said, quoting its words as they were.
                    await websocket.send_json({"type": "conversation.item.created", "item": event.get("item")})
                elif event.get("type") == "response.cancel":
                    await websocket.send_json({"type": "response.done", "response": {
                        "id": f"resp_{answers}", "status": "cancelled", "usage": self.answer_usage}})
        except WebSocketDisconnect:
            return

    def _next(self) -> str:
        return self.behaviour.pop(0) if len(self.behaviour) > 1 else self.behaviour[0]

    def _usage(self) -> dict[str, Any]:
        u = self.usage
        return {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
                "total_tokens": u["prompt_tokens"] + u["completion_tokens"],
                "prompt_tokens_details": {"cached_tokens": u["cached"]}}

    async def _chat(self, request: Request) -> Response:
        body = await request.body()
        self.seen.append({"headers": dict(request.headers), "body": json.loads(body), "path": request.url.path})
        if not self._authorised(request):
            return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
        what = self._next()
        if what == "busy":
            return JSONResponse({"error": {"message": "Rate limit reached", "type": "rate_limit"}},
                                status_code=429, headers={"retry-after": "1"})
        if what == "no_quota":
            # Google's answer for a model the key may never use as it stands (no free tier).
            return JSONResponse([{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": (
                "You exceeded your current quota, please check your plan and billing details. Quota exceeded "
                "for metric: generate_content_free_tier_requests, limit: 0, model: provider-claude")}}],
                status_code=429)
        if what == "out_of_funds":
            return JSONResponse({"error": {"message": "You exceeded your project's spend limit",
                                           "code": "project_spend_limit_exceeded"}}, status_code=429)
        if what == "refused":
            return JSONResponse({"error": {"message": "'temperature' must be 1 for this model",
                                           "type": "invalid_request_error"}}, status_code=400)
        asked = json.loads(body)
        model = asked.get("model")
        if what == "tool":
            call = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}
            if not asked.get("stream"):
                return JSONResponse({
                    "id": "chatcmpl-1", "object": "chat.completion", "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                                 "finish_reason": "tool_calls"}],
                    "usage": self._usage(),
                })

            async def tool_frames():
                first = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "weather", "arguments": ""}}
                for delta in ({"tool_calls": [first]},
                              {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]},
                              {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}):
                    chunk = {"id": "c", "object": "chat.completion.chunk", "model": model,
                             "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                end = {"id": "c", "object": "chat.completion.chunk", "model": model,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
                yield f"data: {json.dumps(end)}\n\n".encode()
                if (asked.get("stream_options") or {}).get("include_usage") is True:
                    yield f"data: {json.dumps({'id': 'c', 'choices': [], 'usage': self._usage()})}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(tool_frames(), media_type="text/event-stream")
        if not asked.get("stream"):
            return JSONResponse({
                "id": "chatcmpl-1", "object": "chat.completion", "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello from the provider"},
                             "finish_reason": "stop"}],
                "usage": self._usage(),
            })
        with_usage = (asked.get("stream_options") or {}).get("include_usage") is True

        async def frames():
            for word in ("hello", " from", " the", " provider"):
                chunk = {"id": "c", "object": "chat.completion.chunk", "model": model,
                         "choices": [{"index": 0, "delta": {"content": word}, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                if what == "cut":
                    raise RuntimeError("the connection is lost mid-answer")
            # The chunk that ends the choice, as OpenAI sends it: an empty delta and its reason.
            done = {"id": "c", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(done)}\n\n".encode()
            if what == "cut_after_end":
                raise RuntimeError("the connection is lost after the answer ended, before [DONE]")
            if with_usage:
                yield f"data: {json.dumps({'id': 'c', 'object': 'chat.completion.chunk', 'choices': [], 'usage': self._usage()})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(frames(), media_type="text/event-stream")

    # --- Anthropic's Messages format (S12) ---

    @staticmethod
    def _event(kind: str, data: dict[str, Any]) -> bytes:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode()

    async def _count(self, request: Request) -> Response:
        body = await request.body()
        self.seen.append({"headers": dict(request.headers), "body": json.loads(body), "path": request.url.path})
        return JSONResponse({"input_tokens": 1234})

    async def _messages(self, request: Request) -> Response:
        body = await request.body()
        self.seen.append({"headers": dict(request.headers), "body": json.loads(body), "path": request.url.path})
        if not self._authorised(request):
            return JSONResponse({"type": "error", "error": {"type": "authentication_error", "message": "bad key"}},
                                status_code=401)
        if not request.headers.get("anthropic-version"):
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error",
                                                            "message": "anthropic-version: header is required"}},
                                status_code=400)
        what = self._next()
        if what == "busy":
            return JSONResponse({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
                                status_code=529, headers={"retry-after": "1"})
        if what == "out_of_funds":
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error",
                                                            "message": "Your credit balance is too low to access the API"}},
                                status_code=400)
        if what == "refused":
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error",
                                                            "message": "max_tokens: Field required"}},
                                status_code=400)
        asked = json.loads(body)
        model = asked.get("model")
        usage = dict(self.anthropic_usage)
        tool = what == "tool"
        # A structured output asked for (`output_config.format`): the text is JSON, as the schema says.
        structured = isinstance((asked.get("output_config") or {}).get("format"), dict)
        words = (self.structured_parts if structured else ("hello", " from", " the", " provider"))
        content = ([{"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Paris"}}] if tool
                   else [{"type": "text", "text": "".join(words)}])
        stop = "tool_use" if tool else "end_turn"
        if not asked.get("stream"):
            return JSONResponse({"id": "msg_1", "type": "message", "role": "assistant", "model": model,
                                 "content": content, "stop_reason": stop, "stop_sequence": None, "usage": usage})

        async def events():
            start = {k: v for k, v in usage.items()}
            start["output_tokens"] = 1
            yield self._event("message_start", {"message": {"id": "msg_1", "type": "message", "role": "assistant",
                                                            "model": model, "content": [], "stop_reason": None,
                                                            "stop_sequence": None, "usage": start}})
            yield b'event: ping\ndata: {"type": "ping"}\n\n'
            if tool:
                yield self._event("content_block_start", {"index": 0, "content_block": {
                    "type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}}})
                for part in ('{"city": ', '"Paris"}'):
                    yield self._event("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta",
                                                                                    "partial_json": part}})
            else:
                yield self._event("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})
                for word in words:
                    yield self._event("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": word}})
            yield self._event("content_block_stop", {"index": 0})
            yield self._event("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None},
                                                "usage": {"output_tokens": usage["output_tokens"]}})
            yield self._event("message_stop", {})

        return StreamingResponse(events(), media_type="text/event-stream")
