"""A text-to-image model behind GPM's predict contract, for a container build (D180).

    POST /v1/predict  {"model": "...", "inputs": {"prompt": "...", "steps": 4, "width": 1024,
                       "height": 1024, "seed": 7, "guidance": 0.0}}
                      -> {"model": "...", "outputs": {"image": "<base64 PNG>", "seed": 7,
                          "width": 1024, "height": 1024, "steps": 4, "seconds": 1.9}}
    GET  /v1/models   -> {"object": "list", "data": [{"id": "<model>"}]}
    GET  /health      -> 200 once the weights are loaded and one image has been made; 503 before

Any diffusers text-to-image pipeline loads: the directory the pool's agent fetched from the hub
(`GPM_WEIGHTS`, read-only, with HF_HUB_OFFLINE=1 — D208), any other directory (`--model`), or a
public hub repository. One image is made at a time — the pool sends one request per worker, and
this server is one worker.

Standard library HTTP only, so the image carries nothing beyond the model's own libraries.
"""

from __future__ import annotations

import argparse
import base64
import inspect
import io
import json
import logging
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

log = logging.getLogger("image-server")

MAX_BODY = 64 * 1024          # a prompt and a few numbers
MAX_PROMPT = 4000             # characters
SIDES = (64, 2048)            # the least and most pixels a side may have
STEPS = (1, 100)


class Model:
    """The pipeline, loaded once in the background; one generation at a time."""

    def __init__(self, source: str, name: str, dtype: str, device: str, offload: str, default_steps: int,
                 default_side: int):
        self.source, self.name, self.dtype_name = source, name, dtype
        self.device_wanted, self.offload, self.default_steps, self.default_side = device, offload, default_steps, default_side
        self.pipeline: Any = None
        self.device: Optional[str] = None
        self.error: Optional[str] = None
        self.ready = False
        self.lock = threading.Lock()
        self.accepts: set[str] = set()

    def load(self) -> None:
        try:
            import torch
            from diffusers import DiffusionPipeline

            device = self.device_wanted
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[self.dtype_name]
            if device == "cpu" and dtype != torch.float32:
                dtype = torch.float32  # half precision on a processor is slow or unsupported
            started = time.monotonic()
            pipeline = DiffusionPipeline.from_pretrained(self.source, torch_dtype=dtype)
            offload = self.offload
            if offload == "auto":
                offload = "none"
                if device == "cuda":
                    card = torch.cuda.get_device_properties(0).total_memory
                    weights = sum(p.numel() * p.element_size() for m in pipeline.components.values()
                                  if hasattr(m, "parameters") for p in m.parameters())
                    # Room for the weights and the activations of one image, else keep only the
                    # part in use on the card.
                    offload = "model" if weights * 1.2 > card else "none"
                    log.info("weights %.1f GB, card %.1f GB: offload %s", weights / 1e9, card / 1e9, offload)
            if offload == "model":
                pipeline.enable_model_cpu_offload()
            else:
                pipeline.to(device)
            self.accepts = set(inspect.signature(pipeline.__call__).parameters)
            self.pipeline, self.device = pipeline, device
            log.info("loaded %s on %s (%s, offload %s) in %.0fs", self.source, device, str(dtype).replace("torch.", ""),
                     offload, time.monotonic() - started)
            # Loaded means answered: one small image before /health says ready.
            self.generate({"prompt": "a test", "steps": 1, "width": 256, "height": 256, "seed": 0})
            self.ready = True
            log.info("ready")
        except Exception as exc:  # noqa: BLE001 - said on /health, never a crash loop
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("could not load %s", self.source)

    def generate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        import torch

        prompt = inputs["prompt"]
        steps = int(inputs.get("steps", self.default_steps))
        width = int(inputs.get("width", self.default_side))
        height = int(inputs.get("height", self.default_side))
        seed = int(inputs["seed"]) if inputs.get("seed") is not None else random.randrange(2**31)
        kwargs: dict[str, Any] = {"prompt": prompt, "num_inference_steps": steps, "width": width, "height": height,
                                  "generator": torch.Generator("cpu").manual_seed(seed)}
        if inputs.get("guidance") is not None and "guidance_scale" in self.accepts:
            kwargs["guidance_scale"] = float(inputs["guidance"])
        if inputs.get("negative_prompt") and "negative_prompt" in self.accepts:
            kwargs["negative_prompt"] = str(inputs["negative_prompt"])
        with self.lock:
            started = time.monotonic()
            image = self.pipeline(**{k: v for k, v in kwargs.items() if k in self.accepts}).images[0]
            seconds = time.monotonic() - started
        out = io.BytesIO()
        image.save(out, format="PNG")
        return {"image": base64.b64encode(out.getvalue()).decode("ascii"), "seed": seed, "width": image.width,
                "height": image.height, "steps": steps, "seconds": round(seconds, 3)}


def checked(inputs: Any) -> dict[str, Any]:
    """The inputs, or ValueError saying what is wrong."""
    if not isinstance(inputs, dict):
        raise ValueError("inputs is an object")
    unknown = set(inputs) - {"prompt", "steps", "width", "height", "seed", "guidance", "negative_prompt"}
    if unknown:
        raise ValueError(f"unknown inputs: {', '.join(sorted(unknown))}")
    prompt = inputs.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
        raise ValueError(f"prompt is text of 1 to {MAX_PROMPT} characters")
    for side in ("width", "height"):
        value = inputs.get(side)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)
                                  or not SIDES[0] <= value <= SIDES[1] or value % 16):
            raise ValueError(f"{side} is a whole number of pixels from {SIDES[0]} to {SIDES[1]}, a multiple of 16")
    steps = inputs.get("steps")
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not STEPS[0] <= steps <= STEPS[1]):
        raise ValueError(f"steps is a whole number from {STEPS[0]} to {STEPS[1]}")
    seed = inputs.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63):
        raise ValueError("seed is a whole number from 0")
    guidance = inputs.get("guidance")
    if guidance is not None and (isinstance(guidance, bool) or not isinstance(guidance, (int, float))
                                 or not 0 <= guidance <= 50):
        raise ValueError("guidance is a number from 0 to 50")
    return inputs


def handler(model: Model) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # the pool logs requests
            return

        def send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                if model.ready:
                    self.send(200, {"ok": True, "device": model.device})
                else:
                    self.send(503, {"ok": False, "detail": model.error or "loading"})
            elif self.path == "/v1/models":
                self.send(200, {"object": "list", "data": [{"id": model.name}]})
            else:
                self.send(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/predict":
                self.send(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                self.send(413 if length > MAX_BODY else 400, {"error": "bad_request", "detail": "a JSON body of at most 64 KB"})
                return
            try:
                body = json.loads(self.rfile.read(length))
                inputs = checked(body.get("inputs") if isinstance(body, dict) else None)
            except ValueError as exc:
                self.send(400, {"error": "bad_request", "detail": str(exc)})
                return
            if not model.ready:
                self.send(503, {"error": "not_ready", "detail": model.error or "loading"})
                return
            try:
                outputs = model.generate(inputs)
            except Exception as exc:  # noqa: BLE001 - one request's failure, said to it
                log.exception("generation failed")
                self.send(500, {"error": "generation_failed", "detail": f"{type(exc).__name__}: {exc}"[:500]})
                return
            self.send(200, {"model": body.get("model") or model.name, "outputs": outputs})

    return Handler


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # GPM_WEIGHTS: where the pool's agent put a build's weights from the hub (D208), read-only.
    parser.add_argument("--model", default=os.environ.get("GPM_WEIGHTS") or os.environ.get("MODEL"),
                        help="a directory of diffusers weights, or a public hub repository "
                             "(default: $GPM_WEIGHTS, where the pool put them, else $MODEL)")
    parser.add_argument("--name", help="the name /v1/models answers; the model's by default")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0", help="the container's own interface; the pool publishes it on loopback")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--offload", choices=("auto", "none", "model"), default="auto",
                        help="keep only the part in use on the card (model), when the weights do not fit (auto)")
    parser.add_argument("--steps", type=int, default=4, help="steps when a request names none")
    parser.add_argument("--side", type=int, default=int(os.environ.get("SIDE", "1024")),
                        help="width and height when a request names none (default: $SIDE, else 1024)")
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("name the model: --model, or GPM_WEIGHTS or MODEL in the environment")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)
    model = Model(args.model, args.name or args.model.rstrip("/").rsplit("/", 1)[-1], args.dtype, args.device,
                  args.offload, args.steps, args.side)
    threading.Thread(target=model.load, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), handler(model))
    log.info("listening on %s:%d", args.host, args.port)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
