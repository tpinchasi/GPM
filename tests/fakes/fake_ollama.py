"""A fake inference engine speaking Ollama's HTTP API.

Every test in the default suite runs against this — no cloud account, no GPU. It is
deterministic: the same request always produces the same bytes, which is what makes
"identical through the router and direct to the engine" a meaningful assertion.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

_CREATED_AT = "2026-01-01T00:00:00.000000Z"


def inference_seen(fake) -> list:
    """What reached an engine besides the pool asking what its builds take (`/api/show`, D143) —
    metadata, which a probe sends to every host whatever requests arrive."""
    return [entry for entry in fake.received if entry[0] != "/api/show"]


class FakeOllama:
    def __init__(
        self,
        *,
        resident: set[str] | frozenset[str] = frozenset(),
        available: set[str] | frozenset[str] | None = None,
        chunk_delay_s: float = 0.0,
        chunks: int = 3,
        healthy: bool = True,
    ):
        #: Loaded in memory (`/api/ps`). A tag can only be loaded if it is on disk.
        self.resident: set[str] = set(resident)
        #: On disk (`/api/tags`), loaded or not. A request for a tag on disk loads it, as the
        #: engine does; a request for one that is not is a 404 — never a download.
        self.available: set[str] = set(resident) | set(available or ())
        self.chunk_delay_s = chunk_delay_s
        self.chunks = chunks
        self.healthy = healthy
        #: Scripted: a host that cannot fetch the model set must not join the pool.
        self.refuse_pull = False
        #: Scripted: the next chat answers' content, in order, where a test writes them.
        self.scripted: list[str] = []
        #: Extra capabilities a tag reports from `/api/show` — `vision`, `audio` — as this
        #: version of the engine would (D143). Set by a test; empty means text only.
        self.capabilities: dict[str, list[str]] = {}
        #: Scripted: what a pull reports as its size, and a pause between its progress frames.
        self.pull_bytes = 1_000_000_000
        self.pull_delay_s = 0.0
        #: Small layers after the large one, as a real pull reports them: each its own `completed`
        #: of its own `total`, starting again near nothing (template, parameters, licence).
        self.pull_small_layers: list[int] = []
        #: How long a load takes, so an overlap can be seen.
        self.load_delay_s = 0.0
        #: Whether a download and a load were ever in flight together (D83).
        self.pulling_now = 0
        self.loading_now = 0
        self.both_at_once = False
        #: Tags this engine is pretending to serve from the processor, not the card.
        self.on_cpu: set[str] = set()
        #: Scripted: how many pulls are cut partway, with the connection dropped mid-body the
        #: way a real one was — and how many end quietly without the engine saying "success".
        self.pull_cut_times = 0
        #: Scripted: how many generations are cut mid-stream, as a host taken away does it.
        self.cut_stream_times = 0
        self.pull_end_early_times = 0
        self.pulls = 0
        #: Scripted: how long one generation takes, and whether the engine runs them one at a
        #: time whatever it was asked for — an engine left at parallelism 1.
        self.generate_delay_s = 0.0
        self.serialise = False
        self._one_at_a_time = asyncio.Lock()
        #: Tags held with `keep_alive: -1` — what "pinned" means to this engine.
        self.pinned: set[str] = set()
        #: What each loaded tag takes in memory, as `/api/ps` says (`size`); 1 where unset.
        self.sizes: dict[str, int] = {}
        #: What each tag's files take on disk, as `/api/tags` says, where a test makes it differ from
        #: `sizes` — a runner whose figure leaves the weights out (D288); `sizes` where unset.
        self.disk_sizes: dict[str, int] = {}
        #: Tags unloaded with `keep_alive: 0`, in order (D274).
        self.unloaded: list[str] = []
        #: Every request as it arrived: (path, raw body bytes, headers).
        self.received: list[tuple[str, bytes, dict[str, str]]] = []
        self.started = 0
        self.completed = 0
        self.cancelled = 0
        #: Scripted: a whole (not streamed) chat notices its caller going while it works — its
        #: connection closed — and stops, counted in `cancelled`, as a real engine stops a request
        #: whose connection closed within its step (D312). Unset, it sleeps its time out.
        self.notice_gone = False
        self.app = Starlette(
            routes=[
                Route("/api/version", self._version, methods=["GET"]),
                Route("/api/ps", self._ps, methods=["GET"]),
                Route("/api/tags", self._tags, methods=["GET"]),
                Route("/api/chat", self._chat, methods=["POST"]),
                Route("/api/generate", self._generate, methods=["POST"]),
                Route("/api/embed", self._embed, methods=["POST"]),
                Route("/api/show", self._show, methods=["POST"]),
                Route("/api/pull", self._pull, methods=["POST"]),
                Route("/api/delete", self._delete, methods=["DELETE"]),
                # The real engine serves an OpenAI-shaped surface beside its own, and the pool
                # now routes over it (D89). A fake that offered only the native paths would let
                # a pool ship that could not answer the SDK's default call.
                Route("/v1/models", self._v1_models, methods=["GET"]),
                Route("/v1/chat/completions", self._v1_chat, methods=["POST"]),
                # Anthropic's Messages format, which Ollama serves itself from 0.14.0 (S12).
                Route("/v1/messages", self._v1_messages, methods=["POST"]),
                Route("/v1/embeddings", self._v1_embeddings, methods=["POST"]),
            ]
        )

    # --- engine state the probe reads ---

    async def _version(self, request: Request) -> Response:
        if not self.healthy:
            return JSONResponse({"error": "engine down"}, status_code=500)
        return JSONResponse({"version": "0.0.0-fake"})

    def _model_list(self, tags: set[str], *, on_disk: bool = False) -> dict[str, Any]:
        # `size_vram` is how this engine says where a loaded model actually runs: zero means
        # the processor is serving it (D81). Scripted, so a host on the CPU can be drilled.
        # `expires_at` as the engine says it: centuries away for a model held for ever.
        return {
            "models": [
                {"name": tag, "model": tag,
                 "size": self.disk_sizes.get(tag, self.sizes.get(tag, 1)) if on_disk else self.sizes.get(tag, 1),
                 "size_vram": 0 if tag in self.on_cpu else self.sizes.get(tag, 1),
                 "expires_at": "2318-11-30T12:00:00Z" if tag in self.pinned else "2026-12-05T12:05:00Z"}
                for tag in sorted(tags)
            ]
        }

    def _unload(self, model: str) -> Response:
        """`keep_alive: 0` with nothing to answer: the engine lets the model go now."""
        self.resident.discard(model)
        self.pinned.discard(model)
        self.unloaded.append(model)
        return JSONResponse({"model": model, "done": True, "done_reason": "unload"})

    async def _ps(self, request: Request) -> Response:
        if not self.healthy:
            return JSONResponse({"error": "engine down"}, status_code=500)
        return JSONResponse(self._model_list(self.resident))

    async def _tags(self, request: Request) -> Response:
        # A loaded tag is on disk by definition, however the test put it in memory.
        return JSONResponse(self._model_list(self.available | self.resident, on_disk=True))

    def _use(self, model: str) -> Optional[Response]:
        """What the engine does with the model field of an inference call: a tag on disk is
        loaded if it was not; a tag not on disk is refused. It is never fetched."""
        if model not in self.available | self.resident:
            return JSONResponse({"error": f"model '{model}' not found"}, status_code=404)
        self.resident.add(model)
        return None

    # --- inference ---

    async def _record(self, request: Request) -> tuple[bytes, dict[str, Any]]:
        body = await request.body()
        self.received.append((request.url.path, body, dict(request.headers)))
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = {}
        return body, parsed

    def _content_for(self, parsed: dict[str, Any]) -> str:
        if self.scripted:
            # Answers a test wrote, in order: what a model would have said.
            return self.scripted.pop(0)
        if isinstance(parsed.get("format"), dict):
            return '{"answer":"42"}'
        messages = parsed.get("messages") or []
        last = messages[-1].get("content", "") if messages else parsed.get("prompt", "")
        return f"echo:{last}"

    def _message(self, parsed: dict[str, Any]) -> dict[str, Any]:
        if parsed.get("tools"):
            tool = parsed["tools"][0]["function"]["name"]
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": tool, "arguments": {"city": "Paris"}}}],
            }
        return {"role": "assistant", "content": self._content_for(parsed)}

    async def _work(self, request: Request) -> bool:
        """A whole answer's generation, `chunk_delay_s` long: False where its caller went first —
        noticed only where the test asks (`notice_gone`)."""
        if not self.notice_gone:
            if self.chunk_delay_s:
                await asyncio.sleep(self.chunk_delay_s)
            return True
        until = asyncio.get_running_loop().time() + self.chunk_delay_s
        while asyncio.get_running_loop().time() < until:
            if await request.is_disconnected():
                self.cancelled += 1
                return False
            await asyncio.sleep(0.02)
        return True

    async def _chat(self, request: Request) -> Response:
        _, parsed = await self._record(request)
        if "messages" not in parsed:
            return JSONResponse({"error": "messages must be provided"}, status_code=400)
        model = parsed.get("model", "")
        refused = self._use(model)
        if refused is not None:
            return refused
        message = self._message(parsed)
        if not parsed.get("stream", True):
            self.started += 1
            if not await self._work(request):
                return Response(status_code=499)
            self.completed += 1
            return JSONResponse(self._final(model, message))
        return self._stream(model, message)

    async def _generate(self, request: Request) -> Response:
        _, parsed = await self._record(request)
        model = parsed.get("model", "")
        if self.load_delay_s:
            # A load takes real time on a real host — about a minute for a large model — and a
            # test that loads instantly cannot show whether anything overlapped it.
            self.loading_now += 1
            self.both_at_once = self.both_at_once or (self.pulling_now > 0)
            try:
                await asyncio.sleep(self.load_delay_s)
            finally:
                self.loading_now -= 1
        if _is_embedding(model):
            # What the real engine answers (seen live).
            return JSONResponse({"error": f'"{model}" does not support generate'}, status_code=400)
        if parsed.get("keep_alive") == 0 and "prompt" not in parsed:
            return self._unload(model)
        refused = self._use(model)
        if refused is not None:
            return refused
        if "keep_alive" in parsed:
            (self.pinned.add if parsed["keep_alive"] == -1 else self.pinned.discard)(model)
        if "prompt" not in parsed and "keep_alive" in parsed:
            return JSONResponse({"model": model, "done": True, "done_reason": "load"})
        content = self._content_for(parsed)
        if not parsed.get("stream", True):
            self.started += 1
            if self.serialise:
                async with self._one_at_a_time:
                    await asyncio.sleep(self.generate_delay_s)
            else:
                await asyncio.sleep(self.generate_delay_s)
            self.completed += 1
            return JSONResponse(
                {
                    "model": model,
                    "created_at": _CREATED_AT,
                    "response": content,
                    "done": True,
                    "eval_count": 3,
                    "eval_duration": 30_000_000,
                }
            )
        return self._stream(model, {"role": "assistant", "content": content}, generate=True)

    # --- the OpenAI-shaped surface (D89) ---

    async def _v1_models(self, request: Request) -> Response:
        return JSONResponse({
            "object": "list",
            "data": [{"id": tag, "object": "model"} for tag in sorted(self.available | self.resident)],
        })

    async def _v1_chat(self, request: Request) -> Response:
        """The same generation as the native path, in this protocol's shape — and with this
        protocol's opposite default: whole unless the request asked for a stream."""
        _, parsed = await self._record(request)
        if "messages" not in parsed:
            return JSONResponse({"error": {"message": "messages must be provided"}}, status_code=400)
        model = parsed.get("model", "")
        refused = self._use(model)
        if refused is not None:
            return refused
        message = self._message(parsed)
        if parsed.get("stream", False):
            return self._v1_stream(model, message)
        self.started += 1
        if not await self._work(request):
            return Response(status_code=499)
        self.completed += 1
        return JSONResponse({
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 7, "total_tokens": 10},
        })

    def _v1_stream(self, model: str, message: dict[str, Any]) -> Response:
        async def frames() -> AsyncIterator[bytes]:
            self.started += 1
            try:
                for piece in (message.get("content") or "").split(" "):
                    if self.chunk_delay_s:
                        await asyncio.sleep(self.chunk_delay_s)
                    frame = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": model,
                             "choices": [{"index": 0, "delta": {"content": piece + " "}}]}
                    yield b"data: " + json.dumps(frame).encode() + b"\n\n"
                yield (b"data: " + json.dumps({
                    "id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": model,
                    "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 7},
                }).encode() + b"\n\n")
                yield b"data: [DONE]\n\n"
                self.completed += 1
            except asyncio.CancelledError:
                self.cancelled += 1
                raise

        return StreamingResponse(frames(), media_type="text/event-stream")

    async def _v1_messages(self, request: Request) -> Response:
        """Anthropic's Messages format, whole: the same echo, in that format's shape."""
        _, parsed = await self._record(request)
        model = parsed.get("model", "")
        refused = self._use(model)
        if refused is not None:
            return refused
        messages = parsed.get("messages") or []
        last = messages[-1].get("content", "") if messages else ""
        if isinstance(last, list):
            last = "".join(b.get("text", "") for b in last if isinstance(b, dict))
        self.started += 1
        self.completed += 1
        return JSONResponse({"id": "msg_fake", "type": "message", "role": "assistant", "model": model,
                             "content": [{"type": "text", "text": f"echo:{last}"}], "stop_reason": "end_turn",
                             "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 7}})

    async def _v1_embeddings(self, request: Request) -> Response:
        _, parsed = await self._record(request)
        texts = parsed.get("input") or []
        if isinstance(texts, str):
            texts = [texts]
        model = parsed.get("model", "")
        refused = self._use(model)
        if refused is not None:
            return refused
        return JSONResponse({
            "object": "list",
            "model": model,
            "data": [
                {"object": "embedding", "index": i, "embedding": [0.1, 0.2, 0.3]}
                for i, _ in enumerate(texts)
            ],
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        })

    async def _embed(self, request: Request) -> Response:
        _, parsed = await self._record(request)
        texts = parsed.get("input") or []
        if isinstance(texts, str):
            texts = [texts]
        model = parsed.get("model", "")
        if parsed.get("keep_alive") == 0 and not texts:
            return self._unload(model)
        refused = self._use(model)
        if refused is not None:
            return refused
        if "keep_alive" in parsed:
            (self.pinned.add if parsed["keep_alive"] == -1 else self.pinned.discard)(model)
        self.started += 1
        self.completed += 1
        return JSONResponse(
            {
                "model": model,
                "embeddings": [[float(len(text)), 0.5, 0.25] for text in texts],
            }
        )

    async def _show(self, request: Request) -> Response:
        _, parsed = await self._record(request)
        model = parsed.get("model", "")
        if model not in self.available:
            return JSONResponse({"error": f"model '{model}' not found"}, status_code=404)
        base = ["embedding"] if _is_embedding(model) else ["completion"]
        return JSONResponse({"capabilities": base + self.capabilities.get(model, [])})

    async def _pull(self, request: Request) -> Response:
        _, parsed = await self._record(request)
        tag = parsed.get("model", "")
        self.pulls += 1
        if self.refuse_pull:
            return JSONResponse({"error": f"no such model {tag}"}, status_code=404)

        cut = self.pull_cut_times > 0
        early = not cut and self.pull_end_early_times > 0
        if cut:
            self.pull_cut_times -= 1
        elif early:
            self.pull_end_early_times -= 1

        async def frames():
            # A pull puts the model on disk. It does not load it: that is a separate act.
            size = self.pull_bytes
            if cut or early:
                frame = {"status": "pulling", "digest": "sha256:layer", "total": size, "completed": size // 3}
                yield (json.dumps(frame) + "\n").encode()
                if cut:
                    # Raised inside the body after headers went out: the server drops the
                    # connection, and the client sees an incomplete chunked read — as seen live.
                    raise ConnectionResetError("fake: download cut")
                return
            for done in (0, size // 2, size):
                frame = {"status": "pulling", "digest": "sha256:layer", "total": size, "completed": done}
                yield (json.dumps(frame) + "\n").encode()
                if self.pull_delay_s:
                    self.pulling_now += 1
                    self.both_at_once = self.both_at_once or (self.loading_now > 0)
                    try:
                        await asyncio.sleep(self.pull_delay_s)
                    finally:
                        self.pulling_now -= 1
            for small in self.pull_small_layers:
                for done in (0, small):
                    frame = {"status": "pulling", "digest": f"sha256:small{small}", "total": small, "completed": done}
                    yield (json.dumps(frame) + "\n").encode()
            self.available.add(tag)
            yield (json.dumps({"status": "success"}) + "\n").encode()

        return StreamingResponse(frames(), media_type="application/x-ndjson")

    async def _delete(self, request: Request) -> Response:
        _, parsed = await self._record(request)
        tag = parsed.get("model", "")
        if tag not in self.available | self.resident:
            return JSONResponse({"error": f"model '{tag}' not found"}, status_code=404)
        for held in (self.available, self.resident, self.pinned):
            held.discard(tag)
        return JSONResponse({})

    def _final(self, model: str, message: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": model,
            "created_at": _CREATED_AT,
            "message": message,
            "done": True,
            "done_reason": "stop",
            # What every engine reports of its own work, and what the pool reads to judge a
            # host by throughput rather than by latency (D67).
            "eval_count": 3,
            "eval_duration": 30_000_000,
        }

    def _stream(self, model: str, message: dict[str, Any], generate: bool = False) -> StreamingResponse:
        content = message.get("content", "")
        pieces = _split(content, self.chunks)

        async def body():
            self.started += 1
            cut = self.cut_stream_times > 0
            if cut:
                self.cut_stream_times -= 1
            try:
                for index, piece in enumerate(pieces):
                    if cut and index == 1:
                        # What an interruptible host does when it is taken away: some frames,
                        # then the connection dies with no ending frame.
                        raise ConnectionResetError("fake: host taken away mid-generation")
                    if self.chunk_delay_s:
                        await asyncio.sleep(self.chunk_delay_s)
                    if generate:
                        frame = {"model": model, "created_at": _CREATED_AT, "response": piece, "done": False}
                    else:
                        frame = {
                            "model": model,
                            "created_at": _CREATED_AT,
                            "message": {"role": "assistant", "content": piece},
                            "done": False,
                        }
                    yield (json.dumps(frame) + "\n").encode()
                if generate:
                    tail: dict[str, Any] = {
                        "model": model,
                        "created_at": _CREATED_AT,
                        "response": "",
                        "done": True,
                        "done_reason": "stop",
                    }
                else:
                    tail = self._final(model, {"role": "assistant", "content": "", **_tool_calls(message)})
                yield (json.dumps(tail) + "\n").encode()
                self.completed += 1
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
            except GeneratorExit:
                self.cancelled += 1
                raise

        return StreamingResponse(body(), media_type="application/x-ndjson")


def _tool_calls(message: dict[str, Any]) -> dict[str, Any]:
    return {"tool_calls": message["tool_calls"]} if "tool_calls" in message else {}


def _split(text: str, parts: int) -> list[str]:
    if parts <= 1 or not text:
        return [text]
    size = max(1, len(text) // parts)
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    return pieces or [""]


def unused_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_embedding(model: str) -> bool:
    """The fake's stand-in for what the real engine reads from the model file."""
    return "embed" in model
