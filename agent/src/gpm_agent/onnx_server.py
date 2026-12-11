"""The pool's own server for ONNX builds (S15, D179).

Run by the host's agent with the Python of the private environment it installed ONNX Runtime into
— never the agent's own — on loopback only. It serves the builds a plan file names (written by the
agent: each build's file on disk, its declarations and its largest batch), answers

- `GET /health` — 200 once it is up;
- `GET /v1/models` — each planned build, whether it is loaded, and why not;
- `POST /v1/predict` — `{"model": tag, "inputs": {...}}` → `{"model": tag, "outputs": {...}}`,

and prepares each input and reads each output as the build declares (D179): a picture decoded,
resized and normalised; named features put in the model's order; scores softmaxed, labelled and cut
to the best *k*. Requests for one build that arrive together run as one batch.

**A caller that goes stops its work** (D312): a request whose connection closed
before its batch ran is left out of it, and a batch running when every request in it has gone is
ended by ONNX Runtime's own terminate flag (`RunOptions.terminate`), set from the waiting request's
thread. A batch with one request still waiting runs on for it.

Only the runtime's own operators run: no custom-operator library is ever registered, so a file
runs no code. The one library registered beside the runtime is AMD's MIGraphX execution provider,
on a machine whose locked set installed it (D-AMD-ONNX), from the path its own wheel gives. This
module imports nothing from the agent: it is copied into the private environment and run there
with `python -I`.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import logging
import os
import queue
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

log = logging.getLogger("gpm-onnx-server")

#: The most a request body may hold; the pool's router refuses more long before (24 MB default).
MAX_BODY = 64 * 1024 * 1024
#: A picture's pixels, at most — a small file that decodes to gigabytes is refused (a "bomb").
MAX_PIXELS = 64 * 1024 * 1024
#: How long the first request of a batch waits for others to join it.
BATCH_WINDOW_S = 0.005
#: How often a request waiting for its batch looks whether its caller is still there.
GONE_LOOK_S = 0.1

#: ONNX Runtime's element type names, and numpy's.
_DTYPES = {
    "tensor(float)": "float32", "tensor(float16)": "float16", "tensor(double)": "float64",
    "tensor(int64)": "int64", "tensor(int32)": "int32", "tensor(int16)": "int16", "tensor(int8)": "int8",
    "tensor(uint8)": "uint8", "tensor(uint16)": "uint16", "tensor(bool)": "bool",
}


class BadInput(ValueError):
    """The request's own fault, said in words: answered 400."""


class ModelFault(RuntimeError):
    """The build does not match what it declares (a label count, a shape): answered 500."""


class Cancelled(Exception):
    """The caller went before its answer was ready (D312)."""


# --- preparing inputs (D179) ---


def _np():
    import numpy

    return numpy


def _picture(value: Any, decl: dict[str, Any], dtype: str):
    np = _np()
    from PIL import Image

    if not isinstance(value, str):
        raise BadInput("a picture is a base64 string")
    if value.startswith(("http://", "https://", "file:")):
        raise BadInput("a picture is sent inline, as base64, never as a link")
    if value.startswith("data:"):
        value = value.split(",", 1)[-1]
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadInput("a picture is not valid base64") from exc
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            mode = "L" if decl["channels"] == "gray" else "RGB"
            picture = opened.convert(mode)
    except Image.DecompressionBombError as exc:
        raise BadInput("the picture is too large to decode") from exc
    except Exception as exc:  # noqa: BLE001 — anything Pillow cannot read is the request's
        raise BadInput(f"the picture could not be read: {exc.__class__.__name__}") from exc
    width, height = decl["size"]
    picture = picture.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    array = np.asarray(picture, dtype="float32")
    if array.ndim == 2:
        array = array[:, :, None]
    if decl["channels"] == "bgr":
        array = array[:, :, ::-1]
    if decl.get("scale"):
        array = array / float(decl["scale"])
    if decl.get("mean") is not None:
        array = array - np.asarray(decl["mean"], dtype="float32")
    if decl.get("std") is not None:
        array = array / np.asarray(decl["std"], dtype="float32")
    if decl["layout"] == "nchw":
        array = np.transpose(array, (2, 0, 1))
    if dtype in ("uint8", "int8"):
        array = np.clip(np.rint(array), 0, 255 if dtype == "uint8" else 127)
    return np.ascontiguousarray(array.astype(dtype))


def _features(value: Any, decl: dict[str, Any], dtype: str):
    np = _np()
    if not isinstance(value, dict):
        raise BadInput("features are an object of each feature's name to its value")
    names = decl["names"]
    missing = [n for n in names if n not in value]
    unknown = sorted(set(value) - set(names))
    if missing or unknown:
        raise BadInput(f"features missing {missing[:10]}, unknown {unknown[:10]}" if unknown else f"features missing {missing[:10]}")
    try:
        row = [float(value[n]) for n in names]
    except (TypeError, ValueError) as exc:
        raise BadInput("every feature is a number") from exc
    return np.asarray(row, dtype=dtype)


def _tensor(value: Any, dtype: str, rank: Optional[int]):
    np = _np()
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise BadInput(f"the tensor is not numbers of type {dtype}") from exc
    if array.dtype == object:
        raise BadInput("the tensor's rows are not all the same length")
    if rank is not None and array.ndim != rank - 1:
        raise BadInput(f"the tensor has {array.ndim} dimensions; one example of this input has {rank - 1}")
    return array


class Build:
    """One ONNX build, loaded: its session, what it declares, and how to batch it."""

    def __init__(self, tag: str, path: str, spec: dict[str, Any], max_batch: int, providers: list[str],
                 needs_card: bool = False):
        import onnxruntime

        if needs_card and providers[:1] == ["CPUExecutionProvider"]:
            raise ModelFault("it needs a card, and this machine runs ONNX builds on the processor")

        self.tag, self.spec, self.max_batch = tag, spec, max(1, int(max_batch or 1))
        #: Each batch's own run options, so the batch alone can be told to end (D312).
        self.run_options = onnxruntime.RunOptions
        #: Held while a request is marked gone or a batch is chosen and begun: never both at once.
        self.lock = threading.Lock()
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self.session = session_for(onnxruntime, path, options, providers)
        if needs_card and self.session.get_providers()[:1] == ["CPUExecutionProvider"]:
            # Asked for a card and given the processor — CUDA that would not start, say.
            raise ModelFault("it needs a card, and ONNX Runtime could only run it on the processor here")
        if self.session.get_providers()[:1] == [AMD_PROVIDER] and self.max_batch > 1:
            # MIGraphX compiles a graph for each input shape it is given: this build's requests are
            # not stacked, so no batch size but one is asked of it (D-AMD-ONNX). It holds per build,
            # not per card — builds in one server still share the card — and a request whose other
            # dynamic dimensions differ from the warm-up's (filled with 1) still compiles as it runs.
            log.info("%s runs on AMD's MIGraphX, which compiles for each input shape: its requests are not "
                     "batched", tag)
            self.max_batch = 1
        self.inputs = {meta.name: meta for meta in self.session.get_inputs()}
        self.outputs = {meta.name for meta in self.session.get_outputs()}
        for name, decl in spec["inputs"].items():
            if decl["input"] not in self.inputs:
                raise ModelFault(f"input {name!r} names {decl['input']!r}, which the file has not: {sorted(self.inputs)}")
        for name, decl in spec["outputs"].items():
            if decl["output"] not in self.outputs:
                raise ModelFault(f"output {name!r} names {decl['output']!r}, which the file has not: {sorted(self.outputs)}")
        undeclared = sorted(set(self.inputs) - {d["input"] for d in spec["inputs"].values()})
        if undeclared:
            raise ModelFault(f"the file's inputs {undeclared} are not declared")
        fixed = [m.name for m in self.inputs.values() if m.shape and isinstance(m.shape[0], int)]
        if fixed and self.max_batch > 1:
            # Exported without a dynamic batch: requests are run one at a time, never stacked.
            log.info("%s takes batches of a fixed size (%s): requests run one at a time", tag, ", ".join(fixed))
            self.max_batch = 1
        self.queue: "queue.Queue[_Job]" = queue.Queue()
        threading.Thread(target=self._batches, name=f"batch:{tag}", daemon=True).start()
        # Loaded means answered: one input made from what is declared, run before the build is
        # served — a build whose declarations the file does not bear out fails here, not on a request.
        self.run(self.prepare(self.made_up()))

    def made_up(self) -> dict[str, Any]:
        """One input of each declared kind, the shape the file and the declarations say."""
        np = _np()
        made: dict[str, Any] = {}
        for name, decl in self.spec["inputs"].items():
            if decl["as"] == "image":
                from PIL import Image

                buffer = io.BytesIO()
                Image.new("RGB", (8, 8), (128, 128, 128)).save(buffer, format="PNG")
                made[name] = base64.b64encode(buffer.getvalue()).decode()
            elif decl["as"] == "features":
                made[name] = {feature: 0 for feature in decl["names"]}
            else:
                shape = self.inputs[decl["input"]].shape or []
                example = [d if isinstance(d, int) and d > 0 else 1 for d in shape[1:]]
                made[name] = np.zeros(example, dtype=_DTYPES.get(self.inputs[decl["input"]].type, "float32")).tolist()
        return made

    def prepare(self, inputs: Any) -> dict[str, Any]:
        """One example: each model input as an array without its batch dimension."""
        if not isinstance(inputs, dict):
            raise BadInput("`inputs` is an object of the model's input names to their values")
        unknown = sorted(set(inputs) - set(self.spec["inputs"]))
        if unknown:
            raise BadInput(f"inputs this model does not take: {unknown[:10]}")
        prepared = {}
        for name, decl in self.spec["inputs"].items():
            if name not in inputs:
                raise BadInput(f"input {name!r} is missing")
            meta = self.inputs[decl["input"]]
            dtype = _DTYPES.get(meta.type)
            if dtype is None:
                raise ModelFault(f"input {decl['input']!r} is of type {meta.type}, which this server does not prepare")
            rank = len(meta.shape) if meta.shape is not None else None
            if decl["as"] == "image":
                array = _picture(inputs[name], decl, dtype)
            elif decl["as"] == "features":
                array = _features(inputs[name], decl, dtype)
            else:
                array = _tensor(inputs[name], dtype, rank)
            if rank is not None and array.ndim != rank - 1:
                raise ModelFault(f"input {decl['input']!r} takes {rank} dimensions with its batch; "
                                 f"what is declared makes {array.ndim + 1}")
            prepared[decl["input"]] = array
        return prepared

    def read(self, results: dict[str, Any], row: int) -> dict[str, Any]:
        np = _np()
        answer: dict[str, Any] = {}
        for name, decl in self.spec["outputs"].items():
            value = results[decl["output"]][row]
            kind = decl["as"]
            if kind == "scores":
                scores = np.asarray(value, dtype="float64").reshape(-1)
                if decl.get("softmax"):
                    shifted = np.exp(scores - scores.max())
                    scores = shifted / shifted.sum()
                labels = decl.get("labels")
                if labels is not None and len(labels) != scores.size:
                    raise ModelFault(f"output {name!r} has {scores.size} scores and {len(labels)} labels")
                order = np.argsort(-scores, kind="stable")[: decl.get("top_k") or scores.size]
                answer[name] = [{"label": labels[i] if labels else int(i), "score": float(scores[i])} for i in order]
            elif kind == "vector":
                answer[name] = np.asarray(value, dtype="float64").reshape(-1).tolist()
            elif kind == "value":
                flat = np.asarray(value).reshape(-1).tolist()
                answer[name] = flat[0] if len(flat) == 1 else flat
            else:
                answer[name] = np.asarray(value).tolist()
        return answer

    def run(self, prepared: dict[str, Any], gone: Optional[Any] = None) -> dict[str, Any]:
        """One example, batched with any others that arrive within the window. With `gone`, its
        caller is looked for while it waits: gone, the example is left out of a batch not yet begun,
        a running batch whose every example's caller has gone is told to end, and `Cancelled` is
        raised (D312)."""
        job = _Job(prepared)
        self.queue.put(job)
        while not job.done.wait(GONE_LOOK_S if gone is not None else None):
            if gone():
                self._abandon(job)
                raise Cancelled("the caller went")
        if job.error is not None:
            raise job.error
        return job.answer

    def _abandon(self, job: "_Job") -> None:
        with self.lock:
            job.abandoned = True
            batch = job.batch
            if batch is not None and all(other.abandoned for other in batch.jobs):
                batch.options.terminate = True
                batch.ended = True

    def _batches(self) -> None:
        np = _np()
        while True:
            first = self.queue.get()
            jobs = [first]
            deadline = time.monotonic() + BATCH_WINDOW_S
            while len(jobs) < self.max_batch:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    jobs.append(self.queue.get(timeout=left))
                except queue.Empty:
                    break
            # Only examples of one shape stack; any other runs on its own.
            groups: dict[tuple, list[_Job]] = {}
            for job in jobs:
                key = tuple(sorted((name, array.shape) for name, array in job.prepared.items()))
                groups.setdefault(key, []).append(job)
            for chosen in groups.values():
                with self.lock:
                    # An example whose caller went before its batch began is never run.
                    group = [job for job in chosen if not job.abandoned]
                    batch = _Batch(group, self.run_options())
                    for job in group:
                        job.batch = batch
                for job in chosen:
                    if job.abandoned:
                        job.done.set()
                if not group:
                    continue
                try:
                    feeds = {name: np.stack([job.prepared[name] for job in group]) for name in group[0].prepared}
                    names = sorted({d["output"] for d in self.spec["outputs"].values()})
                    produced = dict(zip(names, self.session.run(names, feeds, batch.options), strict=True))
                    for row, job in enumerate(group):
                        job.answer = self.read(produced, row)
                except Exception as exc:  # noqa: BLE001 — one batch's failure is its requests', never the server's
                    if batch.ended:
                        log.info("a batch of %s was ended: every caller in it had gone", self.tag)
                    for job in group:
                        job.error = exc if isinstance(exc, (BadInput, ModelFault)) else ModelFault(
                            f"the model failed to run: {exc.__class__.__name__}: {str(exc)[:300]}")
                for job in group:
                    job.batch = None
                    job.done.set()


class _Job:
    def __init__(self, prepared: dict[str, Any]):
        self.prepared = prepared
        self.answer: dict[str, Any] = {}
        self.error: Optional[Exception] = None
        self.done = threading.Event()
        #: Whether its caller went; and the batch it runs in, while it runs.
        self.abandoned = False
        self.batch: Optional[_Batch] = None


class _Batch:
    """The examples run together, and the run options that can tell their run to end."""

    def __init__(self, jobs: list[_Job], options: Any):
        self.jobs, self.options, self.ended = jobs, options, False


# --- the server ---


class Builds:
    """Every planned build: loaded, or why not."""

    def __init__(self, plan: dict[str, dict[str, Any]], providers: list[str]):
        self.loaded: dict[str, Build] = {}
        self.failed: dict[str, str] = {}
        for tag, entry in plan.items():
            try:
                self.loaded[tag] = Build(tag, entry["path"], entry["spec"], entry.get("max_batch") or 1, providers,
                                         needs_card=bool(entry.get("card")))
            except Exception as exc:  # noqa: BLE001 — one build that will not load is that build's failure
                self.failed[tag] = f"{exc.__class__.__name__}: {str(exc)[:500]}"
                log.error("build %s did not load: %s", tag, self.failed[tag])


def _handler(builds: Builds) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "gpm-onnx-server"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # requests are the pool's to log
            return

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, separators=(",", ":")).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                self.close_connection = True  # the caller went

        def gone(self) -> bool:
            """Whether the caller has closed its connection: readable, with nothing to read. By poll
            where the system has it: select reaches no descriptor past 1023, and raises for one."""
            try:
                if hasattr(select, "poll"):
                    poller = select.poll()
                    poller.register(self.connection, select.POLLIN)
                    readable = bool(poller.poll(0))
                else:
                    readable = bool(select.select([self.connection], [], [], 0)[0])
                return readable and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, {"ok": True})
            elif self.path == "/v1/models":
                rows = [{"id": tag, "loaded": True} for tag in builds.loaded]
                rows += [{"id": tag, "loaded": False, "error": why} for tag, why in builds.failed.items()]
                self._send(200, {"object": "list", "data": rows})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/predict":
                self._send(404, {"error": {"message": "not found"}})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._send(413, {"error": {"message": "the request is too large"}})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                self._send(400, {"error": {"message": "the body is not JSON"}})
                return
            if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                self._send(400, {"error": {"message": "send `model` and `inputs`"}})
                return
            tag = body["model"]
            build = builds.loaded.get(tag)
            if build is None:
                why = builds.failed.get(tag)
                self._send(503 if why else 404, {"error": {"message": f"{tag} did not load: {why}" if why else f"{tag} is not served here"}})
                return
            try:
                answer = build.run(build.prepare(body.get("inputs")), gone=self.gone)
            except Cancelled as exc:
                self.close_connection = True
                self._send(504, {"error": {"message": str(exc), "type": "cancelled"}})
                return
            except BadInput as exc:
                self._send(400, {"error": {"message": str(exc), "type": "bad_input"}})
                return
            except ModelFault as exc:
                self._send(500, {"error": {"message": str(exc), "type": "model_fault"}})
                return
            self._send(200, {"model": tag, "outputs": answer})

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    #: The standard library keeps 5 connections waiting; requests arriving together — what batching
    #: is for — would be reset.
    request_queue_size = 256


def serve(plan: dict[str, dict[str, Any]], port: int, providers: list[str]) -> ThreadingHTTPServer:
    """The server on loopback, its builds loaded; not yet serving (call `serve_forever`)."""
    return _Server(("127.0.0.1", port), _handler(Builds(plan, providers)))


#: AMD's provider for its cards (D-AMD-ONNX): a plugin library that ONNX Runtime's ROCm set installs
#: as a wheel of its own, registered from the path that wheel gives — never a path from a plan or a
#: build's file — and given one device ONNX Runtime finds for it, in place of a name.
AMD_PROVIDER = "MIGraphXExecutionProvider"
#: The file the agent writes beside this server, in an installed version, where its install's check
#: ran a session on AMD's provider: without it the provider is never registered — a version whose
#: provider was not proved serves on the processor, and a provider that broke the check never
#: breaks the server (D-AMD-ONNX).
AMD_PROVED = "amd-provider-proved"
#: What a provider is proved with: a graph of one `Add` (`y = x + x`, float, [1, 4], opset 13).
CHECK_MODEL = base64.b64decode(
    "CAgSA2dwbTpBCg4KAXgKAXgSAXkiA0FkZBIFY2hlY2taEwoBeBIOCgwIARIICgIIAQoCCARiEwoBeRIOCgwIARIICgIIAQoCCARCBAoAEA0=")
#: The one device each registered plugin provider runs sessions on, by its name (`plugin_providers`).
_PLUGIN_DEVICES: dict[str, list[Any]] = {}


def amd_device(onnxruntime: Any) -> tuple[Optional[Any], Optional[str]]:
    """AMD's MIGraphX provider registered from its own wheel, and the one card sessions run on: the
    first device ONNX Runtime finds for it, where a session of `CHECK_MODEL` runs there and answers
    right. Else None, and why — None too where the provider is not installed at all. The same code
    is the install's check (`onnx_install.ROCM_CHECK`) and the server's, at each start."""
    import importlib.util

    if importlib.util.find_spec("onnxruntime_ep_migraphx") is None:
        return None, None
    try:
        import numpy
        import onnxruntime_ep_migraphx as plugin

        names, paths = plugin.get_ep_names(), plugin.get_library_paths()
        names = [names] if isinstance(names, str) else list(names)
        paths = [paths] if isinstance(paths, str) else list(paths)
        for name, path in zip(names, paths, strict=True):
            onnxruntime.register_execution_provider_library(name, path)
        devices = [device for device in onnxruntime.get_ep_devices() if device.ep_name == AMD_PROVIDER]
        if not devices:
            return None, f"AMD's {AMD_PROVIDER} finds no card here"
        options = onnxruntime.SessionOptions()
        options.add_provider_for_devices(devices[:1], {})
        session = onnxruntime.InferenceSession(CHECK_MODEL, sess_options=options)
        if session.get_providers()[:1] != [AMD_PROVIDER]:
            return None, (f"AMD's {AMD_PROVIDER} took no session on the card (ONNX Runtime ran it on "
                          f"{', '.join(session.get_providers()[:1]) or 'nothing'})")
        answer = session.run(None, {"x": numpy.ones((1, 4), numpy.float32)})[0]
        if float(numpy.asarray(answer).sum()) != 8.0:
            return None, f"AMD's {AMD_PROVIDER} ran a session on the card and answered wrong"
    except Exception as exc:  # noqa: BLE001 — said: the processor serves
        return None, (f"AMD's {AMD_PROVIDER} could not run a session on the card: {type(exc).__name__}: "
                      + " ".join(str(exc).split())[:200])
    return devices[0], None


def plugin_providers(proved: bool = True) -> list[str]:
    """AMD's MIGraphX provider, where the set installed its wheel and its install's check proved it
    (`proved`): named, with the one device a session ran on at this start — else nothing, and why
    said on the error stream."""
    if not proved:
        return []
    import onnxruntime

    device, why = amd_device(onnxruntime)
    if device is None:
        if why:
            print(f"gpm-onnx-server: {why}; builds run on the processor", file=sys.stderr)
        return []
    _PLUGIN_DEVICES[AMD_PROVIDER] = [device]
    return [AMD_PROVIDER]


def session_for(onnxruntime: Any, path: str, options: Any, providers: list[str]) -> Any:
    """A build's session on the first of `providers`: a plugin provider on its one device, added to
    the session's options (ONNX Runtime then falls back to the processor itself), else by name."""
    if providers[:1] and providers[0] in _PLUGIN_DEVICES:
        options.add_provider_for_devices(_PLUGIN_DEVICES[providers[0]], {})
        return onnxruntime.InferenceSession(path, sess_options=options)
    return onnxruntime.InferenceSession(path, sess_options=options, providers=providers)


def providers_here() -> list[str]:
    """What runs the graph on this machine, best first: a card where there is one, else the processor."""
    import onnxruntime

    # Proved by the install's check, beside this file (`AMD_PROVED`); never for the owner's own Python.
    here = os.path.dirname(os.path.abspath(__file__))
    plugins = plugin_providers(os.path.isfile(os.path.join(here, AMD_PROVED)))
    if plugins:
        return [*plugins, "CPUExecutionProvider"]
    available = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in available and callable(getattr(onnxruntime, "preload_dlls", None)):
        # CUDA's and cuDNN's libraries came as wheels (the locked set, D179, D185): ONNX Runtime's
        # own loader for them, since neither Windows nor Linux searches those folders by itself — a
        # session asked for CUDA would otherwise fall back to the processor without a word.
        try:
            onnxruntime.preload_dlls()
        except Exception as exc:  # noqa: BLE001 — said; a build that needs a card still refuses to load
            print(f"gpm-onnx-server: CUDA's libraries could not be loaded: {exc}", file=sys.stderr)
    preferred = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in available] or ["CPUExecutionProvider"]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="gpm-onnx-server", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--plan", required=True, help="the agent's plan: each build's file, declarations and batch")
    parser.add_argument("--processor-only", action="store_true", help="never use a card")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(args.plan, encoding="utf-8") as handle:
        plan = json.load(handle)
    providers = ["CPUExecutionProvider"] if args.processor_only else providers_here()
    server = serve(plan, args.port, providers)
    log.info("serving %d build(s) on 127.0.0.1:%d with %s", len(plan), args.port, providers)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
