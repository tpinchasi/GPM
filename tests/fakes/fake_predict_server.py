"""What serves a trained model, as the pool sees it (D178–D180): the pool's own ONNX server or an
operator's container image. `GET /health` answers once it is up; `POST /v1/predict` answers with
outputs; it cannot be trusted to say which builds it holds — the host's agent says."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from typing import Any, Iterable, Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

#: The bytes a fake text-to-video build hands back as its clip.
FAKE_CLIP = b"\x00\x00\x00\x18ftypmp42" + b"a fake clip " * 64
#: What a fake container build giving a clip sound puts after the clip it was sent (D-CONTAINER-CLIP),
#: as a muxer that copies the video stream and adds a sound stream would leave the frames as they were.
FAKE_SOUND = b" and a fake sound track"


class FakePredictServer:
    def __init__(self) -> None:
        self.running = False
        self.received: list[tuple[str, dict[str, Any]]] = []
        #: The headers of each request in `received`, in the same order.
        self.headers_seen: list[dict[str, str]] = []
        #: A text-to-video build (S25): how it answers a clip asked with `progress` — `ok` (its steps,
        #: then the clip), `whole` (the clip alone, no steps), `drop` (the connection cut after its
        #: first step), `silent` (no line at all until let go), `error` (an error line), `no_room`
        #: (an error line saying the machine has no room now), `refuse` (a 400), `crash` (a 500),
        #: `junk` (a line that is not JSON).
        self.video_mode = "ok"
        self.video_steps = 4
        self.video_step_delay_s = 0.0
        self.video_clip = FAKE_CLIP
        self.video_format = "mp4"
        #: Held after its first step until set, where a test sets it unset (from its own thread).
        self.video_gate = threading.Event()
        self.video_gate.set()
        #: Clips asked for, clips whose caller went away mid-way, and clips handed back.
        self.video_asked = 0
        self.video_cancelled = 0
        self.video_made = 0
        #: Set: every predict is refused with this status and body (D261), as an engine refuses one
        #: that does not fit.
        self.refuse_with: Optional[tuple[int, dict[str, Any]]] = None
        #: The models it was started with, which `GET /v1/models` lists (D331); set
        #: `models_answer` to a status and body to answer it otherwise.
        self.models: list[str] = []
        self.models_answer: Optional[tuple[int, Any]] = None
        #: How long each predict takes before it is answered, in seconds.
        self.predict_delay_s = 0.0
        #: A container build giving a finished clip sound (D-CONTAINER-CLIP), asked with `inputs.video`:
        #: `ok` answers the clip it was sent with `FAKE_SOUND` after it — or `foley_clip`, where set —
        #: whole, as the predict contract answers; `none` answers outputs with no clip; `refuse` a 400.
        self.foley_mode = "ok"
        self.foley_clip: Optional[bytes] = None
        self.app = Starlette(routes=[
            Route("/health", self._health, methods=["GET"]),
            Route("/v1/models", self._models, methods=["GET"]),
            Route("/v1/predict", self._predict, methods=["POST"]),
        ])

    def start(self, models: Iterable[str]) -> None:
        self.models = sorted(set(models))
        self.running = bool(self.models)

    async def _models(self, request: Request) -> Response:
        if self.models_answer is not None:
            return JSONResponse(self.models_answer[1], status_code=self.models_answer[0])
        if not self.running:
            return JSONResponse({"error": "not started"}, status_code=503)
        return JSONResponse({"object": "list", "data": [{"id": model} for model in self.models]})

    async def _health(self, request: Request) -> Response:
        if not self.running:
            return JSONResponse({"error": "not started"}, status_code=503)
        return JSONResponse({"ok": True})

    async def _video(self, body: dict[str, Any]) -> Response:
        """A clip, as the `text-to-video` task's runner is to answer one (S25): a step event a line
        on the held connection, then the clip — or one of the ways an engine fails."""
        # Read once, as the request arrives: a test that changes the mode once it sees a request
        # asked changes the next request's, never this one's halfway through its stream.
        mode = self.video_mode
        self.video_asked += 1
        clip = {"outputs": {"video": base64.b64encode(self.video_clip).decode(), "format": self.video_format,
                            "frames": body["inputs"]["frames"], "seed": 7}}
        if mode == "refuse":
            return JSONResponse({"error": {"message": "frames is from 1 to 121", "type": "bad_input"}}, status_code=400)
        if mode == "crash":
            return JSONResponse({"error": "the server fell over"}, status_code=500)
        if mode == "whole":
            self.video_made += 1
            return JSONResponse({"model": body.get("model"), **clip})

        async def lines():
            try:
                if mode == "silent":
                    while not self.video_gate.is_set():
                        await asyncio.sleep(0.02)
                for step in range(1, self.video_steps + 1):
                    yield json.dumps({"step": step, "steps": self.video_steps}).encode() + b"\n"
                    if step == 1:
                        if mode == "drop":
                            raise RuntimeError("the machine went away")
                        while not self.video_gate.is_set():
                            await asyncio.sleep(0.02)
                            yield b"{}\n"  # a keep-alive
                    await asyncio.sleep(self.video_step_delay_s)
                if mode == "error":
                    yield json.dumps({"error": {"message": "out of memory at frame 9"}}).encode() + b"\n"
                    return
                if mode == "no_room":
                    yield json.dumps({"error": {"message": "does_not_fit: a clip needs 20 GB",
                                                "type": "does_not_fit"}}).encode() + b"\n"
                    return
                if mode == "junk":
                    yield b"this is not json\n"
                    return
                self.video_made += 1
                yield json.dumps(clip).encode() + b"\n"
            except asyncio.CancelledError:
                self.video_cancelled += 1
                raise

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    def _foley(self, body: dict[str, Any], inputs: dict[str, Any]) -> Response:
        """A clip given sound, as an operator's video-to-audio image is to answer one: whole, the
        finished clip as base64 in `outputs.video`."""
        if self.foley_mode == "refuse":
            return JSONResponse({"error": {"message": "the clip is longer than 15 s"}}, status_code=400)
        if self.foley_mode == "none":
            return JSONResponse({"model": body.get("model"), "outputs": {"sound": "made"}})
        clip = self.foley_clip if self.foley_clip is not None else base64.b64decode(inputs["video"]) + FAKE_SOUND
        self.video_made += 1
        return JSONResponse({"model": body.get("model"), "outputs": {"video": base64.b64encode(clip).decode()}})

    async def _predict(self, request: Request) -> Response:
        body = json.loads(await request.body())
        self.received.append((request.url.path, body))
        self.headers_seen.append(dict(request.headers))
        if self.predict_delay_s:
            await asyncio.sleep(self.predict_delay_s)
        if self.refuse_with is not None:
            return JSONResponse(self.refuse_with[1], status_code=self.refuse_with[0])
        inputs = body.get("inputs") or {}
        if body.get("progress") and "frames" in inputs:
            return await self._video(body)
        if "video" in inputs and not body.get("progress"):
            return self._foley(body, inputs)
        if body.get("ask") == "answer" and not 1 <= inputs.get("max_tokens", 512) <= 2048:
            # As the real server holds it to its task's shape.
            return JSONResponse({"error": {"message": "max_tokens is from 1 to 2048", "type": "bad_input"}}, status_code=400)
        if body.get("ask") == "answer":
            # A build that answers in words (D243): its words, and the tokens it counted.
            return JSONResponse({"model": body.get("model"), "outputs": {
                "text": "two children on a yellow cover", "prompt_tokens": 600, "completion_tokens": 7,
                "stopped": "stop", "seconds": 0.5}})
        if "prompt" in inputs:
            # A text-to-image build (D216): its picture as base64 PNG, and what it drew it at.
            return JSONResponse({"model": body.get("model"), "outputs": {
                "image": "iVBORw0KGgo=", "seed": 7, "width": inputs.get("width", 1024),
                "height": inputs.get("height", 1024), "steps": inputs.get("steps", 30), "seconds": 1.5}})
        return JSONResponse({"model": body.get("model"), "outputs": {"seen": sorted(inputs)}})
