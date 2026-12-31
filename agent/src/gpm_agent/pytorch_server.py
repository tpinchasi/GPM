"""The pool's own server for `pytorch` builds (D216), with its own memory fit check (D215).

Run by the host's agent with the Python of the private environment it installed PyTorch into —
never the agent's own — on loopback only. It serves the builds the agent's plan file names (each
build's directory, already checked on the machine by the agent; its task, precision, pipeline class
and the classes its task accepts; the memory it needs; whether the pool holds it pinned), reads the
plan again whenever the agent rewrites it, and answers

- `GET /health` — 200 once it is up;
- `GET /v1/models` — each planned build: whether it is loaded, the memory it holds, why it is not;
  the plan it has read, and the machine's memory as it counts it;
- `POST /v1/predict` — `{"model": tag, "inputs": {...}}` → `{"model": tag, "outputs": {...}}`, the
  task's inputs checked against its shape (the agent's `pytorch_tasks.json`) and anything else refused.
  Asked with `"progress": true`, it answers `application/x-ndjson` once the run is under way: a step
  event a line (`{"step": n, "steps": total}`), a keep-alive (`{}`) every `KEEPALIVE_S` between
  them, and last the answer (`{"model", "outputs"}`) or `{"error": {"message", "type"}}` (D262).
  A refusal said before its first line is a plain answer, as without it. A speech build is
  refused on this path (D268);
- `POST /v1/speech` — the same body, for a speech build alone (S24): text read aloud, in a voice
  of the build's own or one from a voice sample the router set from a registered voice, every
  output marked by the build's watermark before it is encoded (D266, D268). With `"read_as": true`
  among its inputs it answers `{"model", "outputs": {"read_as", "hebrew"}}` instead: the text the build would hand
  its model (its Hebrew in Latin letters, no stress marked: D291), from its Hebrew step alone — no speech,
  no audio, and no wait on a generation running (D280).
- `POST /v1/enhance` — the same body, for an enhancement build alone (S29 (c)): a recording made
  better — read from its header, decoded as the kind it says, mixed to one channel, cleaned by a
  network from a package its locked set pins (RE-USE's, `semamba-torch`: D363), and
  encoded in one channel (D359, D360).
- `POST /v1/cutout` — the same body, for a cutout build alone (D386): a picture's foreground cut
  out — read and decoded at its own size, its mask made by a network whose code comes from a
  package of its own (BiRefNet's, `birefnet-torch`), and answered as a PNG: the picture with the
  mask as its alpha, or the mask alone.

**No code from the pool or the hub runs** (D216 (3)): a build is loaded from its local directory
only, with the task's concrete pipeline class from the list — never `DiffusionPipeline`, an
`Auto*` class or `pipeline()` — its text encoders by their own concrete classes, safetensors only
(`use_safetensors=True`), `local_files_only=True`, `trust_remote_code=False` passed explicitly,
`attn_implementation="sdpa"`; the hub is offline (`HF_HUB_OFFLINE=1`), diffusers' remote code
switched off (`DIFFUSERS_DISABLE_REMOTE_CODE=1`) and `TRUST_REMOTE_CODE` removed, before either
library is imported. Nothing is compiled: PyTorch's compiler is off before `torch` is imported (D271).

**A build loads only where it fits** (D215, D220): the memory it needs (the pool's figure, the
agent's own measurement, or D207's estimate — the plan says) must fit both what is left of the
budget — on Apple silicon the working set Metal recommends, until read three quarters of the
machine's memory — less what this server's loaded builds may use, and what the machine has
available now less the owner's reserve and what the loaded builds' requests may still take. Each
loaded build is counted at the most it was seen to need (its load and warm-up, or any request's
peak), never at what it holds idle: any of them may run a request at any moment. Where it does not
fit, the least recently used builds not pinned and not serving a request are unloaded first; then
it is refused as `does_not_fit`, with the numbers. On a Mac the kernel's count may already take an
idle build's memory as free, or — once macOS has compressed it — as used, so an unload gives back
from nothing to all it holds: builds are unloaded where the load would fit were all of it given
back, and the figure is read again after each (D305). Nothing is ever offloaded to the processor: on
shared memory an offload keeps a second copy. PyTorch itself is held to the same working set, so a
load past it fails rather than swaps.

**On an NVIDIA card** (Linux, D295) the builds run on the one card the agent leaves this process
(`CUDA_VISIBLE_DEVICES`), CUDA's `cuda:0`: the budget is the card's whole memory, what is available
its free memory — which leaves out what this process holds there, so nothing is taken off it — and
PyTorch is held to the card less the reserve. A clip's frames, which are the machine's own memory
and not the card's, are counted against the machine's `MemAvailable` less a margin, apart. A
bfloat16 build is refused on a card below compute capability 8.0. **On an AMD card** (Linux, ROCm,
D335) the same, through the same `torch.cuda` interface, on the card HIP puts first — the
agent pins none — and no build is refused for its precision.

**A request's memory counts, and is given back** (D220): before it runs, the machine must have
available beyond the reserve what the build needs beyond what it holds idle — read again each
second for up to 30 s while it does not, since the machine's count lags what was just freed
(D222) — else `does_not_fit`;
after it — answered, failed or cancelled — the peak it reached is read (Metal's driver-allocated
memory, or on a card the memory PyTorch has reserved, its cache included, before the cache is
emptied), raises the build's figure where it is
more, and the cache is emptied so the memory goes back to the machine.

One worker per build. A request runs to a deadline — the pool's own run limit where its router says
one (`X-GPM-Run-Limit-S`, D314; on every request since D324), else its task's own (a clip's,
speech's), else the server's: the fallbacks behind a pool that says none — never past what the
request says (D262) — and is cancelled between steps when its caller goes.

**A clip** (`text-to-video`, D262–D264) is a run of minutes or hours: its steps are streamed as
they come, its memory is counted by its pixels and frames — the frames handed back counted beside
what the GPU takes — and the first run of a size never measured here runs alone; its frames are
encoded to a clip with PyAV, in this process, cancellable between frames. The library's own pass
that decodes the frames, after the last step, cannot be stopped. A text-to-video build whose plan
names a pipeline built from it (D282) also starts a clip from a picture sent: that pipeline is made
for the clip from the build's own loaded components — the same modules, no memory more. A build of
a pipeline that draws what reference pictures show into a new scene (D284) takes up to three of
them, or none: each is counted as the frames its pipeline draws it as, ahead of the clip's.

**A clip a conversation asks about** (D334), sent to a build whose reader's processor reads
one as video, is never decoded in this process: this file is run again as a child (`--read-clip`),
with an empty environment, in the system's sandbox where there is one (on macOS: no network, no file
written, no process started, nothing of the home folder read but its own Python), handed the clip's bytes on its input — never a path — its container
forced from its first bytes and its decoders from a short list. It is killed past its time, past the
memory it may take (watched from here), or when the request is cancelled. It is run twice: before
the build is loaded, to read the clip's header and count its frames — a clip past the task's bounds
refused there, and its frames counted as the pictures they are handed as — and once the request
runs, to decode the frames the reader's own video processor samples. Its sound is never read: the
answer says so (`dropped`).

**A build that says `quantized: int8`** (D292) holds some of its diffusers models' linear layers in
GPM's own 8-bit format: each such model is built empty from its `config.json` by its own concrete
class, its 8-bit linears replaced by this server's own layer (`Int8Linear`: an int8 weight and a
float32 scale a row, the weight made the build's precision just before each matmul and freed after),
and every tensor read one at a time onto the device from the files diffusers would read (its index's
shards, or its one file; never a variant's beside them) — never a quantiser's
library, never a second copy of a layer in the build's precision. The pipeline is then loaded around
it as any build is, so a build in turns loads it so at every turn.

This module imports nothing from the agent: it is copied into the private environment and run
there with `python -I`.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gc
import hashlib
import inspect
import io
import itertools
import json
import logging
import math
import numbers
import os
import random
import re
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Collection, Iterable, Iterator, Optional

log = logging.getLogger("gpm-pytorch-server")

#: The most a request body may hold: a prompt, a few numbers, and the reference pictures a request
#: may send (D242) — four of 4 MB each, as base64 — under the pool's own default for a request.
MAX_BODY = 72 * 1024 * 1024
#: Text an input's shape leaves unbounded is held to this.
MAX_TEXT = 4000
#: Reference pictures (D242). How many one request may send and the bytes of each, where the
#: task's shape names neither; the formats read; the most pixels a file may declare before any of
#: it is decoded; and the most pixels one is handed to a pipeline with — a larger one is scaled
#: down here, so what a request may take is known before it runs.
PICTURES_MOST = 4
PICTURE_BYTES = 4 * 1024 * 1024
PICTURE_FORMATS = ("PNG", "JPEG", "WEBP")
PICTURE_DECLARED_PIXELS = 16_000_000
#: The longest a picture's side may be to its shortest: beyond it a picture scaled to a count of
#: pixels keeps a side no scaling shortens.
PICTURE_SIDES_RATIO = 8
REFERENCE_PIXELS = 1024 * 1024
#: An answer in words (D243). What a request for one is counted at, at least, where it shows no
#: picture; the tokens it may generate where it names no limit; and what `ask` says for one.
ANSWER = "answer"
ANSWER_PIXELS_LEAST = 256 * 256
ANSWER_TOKENS = 512
#: What each character of a conversation, and each token it may generate, is counted at: the pixels
#: of one token of a picture drawn — so a long conversation is counted as the many tokens it is.
ANSWER_PIXELS_A_TOKEN = 256
#: The most tokens a conversation may be once its template is applied; a longer one is refused.
ANSWER_PROMPT_TOKENS = 8192
#: The grid a pipeline pads a reference picture to: what it is counted at.
REFERENCE_GRID = 16
#: How long one request may run, waiting for its build's worker and its load included — where its
#: task names no deadline of its own (D262) and the pool says none (`RUN_LIMIT_HEADER`). The
#: fallback behind a pool that says nothing — one from before gpm-server 0.125.0, or a caller that
#: is not a pool: the pool's router says one on every request it sends here (D324).
DEADLINE_S = 600.0
#: The longest deadline a task may name; a plan saying more is the build's failure. Also the
#: longest a request may run here at all, whatever the pool says (D314).
MOST_DEADLINE_S = 7 * 86400.0
#: Where the pool's router says how long a request may run, as its own word (D314): seconds, or
#: `none` for the longest a request may run here (`MOST_DEADLINE_S`). It takes the place of the
#: task's or the server's own deadline, longer as well as shorter; the request's `deadline_s` still
#: only shortens it. Only the pool sets it — its router drops an application's `X-GPM-*` headers
#: before a request reaches an engine — so no app lengthens its own run. Said on a clip since
#: D314, and on every request the pool's router sends since D324: a little past the router's own
#: wait for the model on this machine — set, or learned from its runs here — so the router's answer
#: comes first and its close ends the run; `none` for a stream, which the router bounds by silence.
RUN_LIMIT_HEADER = "X-GPM-Run-Limit-S"
#: How often a streamed answer says it is still there when it has nothing else to say (D262): well
#: within the time the pool waits for a line before it takes the machine for lost.
KEEPALIVE_S = 15.0
#: What a streamed answer is: one JSON object a line.
NDJSON = "application/x-ndjson"
#: The path a build's task is asked on (D178); a speech build is asked on `SPEECH_PATH` alone.
PREDICT_PATH = "/v1/predict"
#: The agent's ask to unload one idle build, for room another engine on the machine needs (D274).
UNLOAD_PATH = "/v1/unload"
#: How long a request that does not fit waits for the machine's figure to settle before it is
#: refused (D222): `vm_stat`'s pages lag — macOS ages pages a load or a request just used from
#: active to inactive over some 20 seconds, and only then counts them available (the 2026-11-30
#: check read 17.6 GB two seconds after SDXL's load and 20.4 GB twenty seconds later). Those pages
#: are read only where `kern.memorystatus_level` cannot be (D251); whether the level lags is not
#: measured, so the wait is kept.
SETTLE_S = 30.0
SETTLE_POLL_S = 1.0
#: After a request waited the whole of `SETTLE_S` and was refused, the requests queued behind it on
#: the same build are checked once and refused at once for this long, rather than each waiting its
#: own 30 s in turn (D222).
SETTLED_SHORT_S = 5.0
#: How often the plan file is looked at.
PLAN_POLL_S = 0.5
#: What a build is loaded for when no request asked: one made-up input, the least work there is.
WARM_UP = {"prompt": "a test", "steps": 1, "width": 256, "height": 256, "seed": 0}

#: The task that makes a clip from words, or from a picture to start from (S25, D262).
TEXT_TO_VIDEO = "text-to-video"
#: A clip's warm-up: one frame, one step — and encoded, so a load also proves the encoder.
CLIP_WARM_UP = {"prompt": "a test", "steps": 1, "width": 256, "height": 256, "frames": 1, "fps": 8, "seed": 0}
#: The frames a second a clip is encoded at where the request names none.
CLIP_FPS = 24
#: What a clip is encoded with (D264): **one name to change** — `libx264` (H.264 in MP4),
#: `libvpx-vp9` (VP9 in WebM) or `libsvtav1` (AV1 in MP4). Each with its container and the
#: settings it is run at: near-lossless for what a model drew, at an encoder's usual speed.
CLIP_CODEC = "libx264"
#: Each with the encoder of a clip's sound beside it, where its build makes one (D297): one every
#: player of its container reads — AAC in an MP4, Opus in a WebM.
CLIP_ENCODERS: dict[str, dict[str, Any]] = {
    "libx264": {"format": "mp4", "options": {"crf": "18", "preset": "medium"}, "audio": "aac"},
    "libvpx-vp9": {"format": "webm", "options": {"crf": "30", "b": "0", "deadline": "good", "cpu-used": "4"},
                   "audio": "libopus"},
    "libsvtav1": {"format": "mp4", "options": {"crf": "30"}, "audio": "aac"},
}
#: A clip's sound is encoded at this many bits a second for each of its channels (D297): AAC's and
#: Opus's own transparent rates for music, a few percent of a near-lossless clip's size.
CLIP_AUDIO_BIT_RATE = 128_000
#: The samples a second of sound a pipeline may hand back, least and most: telephone to studio.
CLIP_AUDIO_RATES = (8_000, 192_000)
#: An MP4's index written at its front, so a player starts before the whole clip is in (D264).
CLIP_CONTAINER_OPTIONS = {"mp4": {"movflags": "+faststart"}}
#: What a clip's frames take in this process's own memory, beyond the GPU's, in bytes for each
#: pixel of each frame (D263): at the most, while the pipeline turns its decoded frames into the
#: array it hands back — the frames copied off the GPU at 16 bits (three colours, 6), made float32
#: (12) and stacked into one array (12 more) — and then the encoder's copies, the clip and its base64
#: answer (under 3 for noise, the hardest picture to compress, measured); counted beside what the
#: GPU takes, which Metal's figure does not see.
CLIP_BYTES_A_PIXEL = 32
#: The largest clip this server hands back; past it the run fails rather than holds more.
MOST_CLIP_BYTES = 1024 * 1024 * 1024
#: The share of the machine's memory taken as the budget until Metal's figure is read (D215 (1)).
UNREAD_BUDGET_SHARE = 0.75
#: The least compute capability the server runs builds on a card at: CUDA 13's own floor, Turing
#: onward — the agent's (`pytorch_install.MIN_CAPABILITY`), held equal by a test (D294).
MIN_CAPABILITY = (7, 5)
#: The least compute capability with bfloat16 of its own (Ampere): a bfloat16 build is refused on a
#: card below it (D295) — the agent's (`pytorch_engine.BFLOAT16_CAPABILITY`), held equal by a test.
BFLOAT16_CAPABILITY = (8, 0)
#: On a card, what of the machine's own memory is kept for the system when a clip's frames are
#: counted against it (D295): a fifth of it, and at least 4 GB — the agent's default reserve where
#: memory is shared (`pytorch_engine.RESERVE_SHARE`, `LEAST_RESERVE`), held equal by a test.
HOST_MARGIN_SHARE = 0.2
LEAST_HOST_MARGIN = 4 * 10**9
GB = 1e9

#: The environment both libraries read as they are imported (D216 (3)).
OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DIFFUSERS_DISABLE_REMOTE_CODE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}
#: No library a build loads compiles its code (D271): PyTorch's compiler off as `torch` is imported
#: — `torch.compile` then hands back the function it was given — and AudioSeal's own switch, read
#: as its modules are defined. A compile on Metal can fail where the same code runs eagerly, and
#: takes minutes no load or first request is counted for.
COMPILE_ENVIRONMENT = {"TORCH_COMPILE_DISABLE": "1", "TORCHDYNAMO_DISABLE": "1", "NO_TORCH_COMPILE": "1"}
#: Names never left in the server's environment, whatever started it.
REMOVED_ENVIRONMENT = ("TRUST_REMOTE_CODE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "DIFFUSERS_SDNQ_TRANSFORMERS")
#: A class name the server never loads, whatever a plan says: the factories that pick a class from
#: what a repository's files say.
_NEVER = re.compile(r"^(DiffusionPipeline|Auto(?!encoder)[A-Za-z0-9_]*|pipeline)$")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,99}$")


#: The quantized forms a plan may name (D292) — `pytorch_builds.QUANTIZED`, held equal by a test.
QUANTIZED_FORMS = ("int8",)
#: An 8-bit weight's name ends so, and its scale's is the weight's and `_scale` (D292).
INT8_WEIGHT_SUFFIX = ".weight"
INT8_SCALE_SUFFIX = "_scale"
#: The longest safetensors header the server reads for 8-bit weights, as the agent's check reads.
MAX_HEADER_BYTES = 16 * 2**20
#: A diffusers model's weights: one file, or the shards its index names (diffusers' own names).
DIFFUSERS_WEIGHTS = "diffusion_pytorch_model.safetensors"
DIFFUSERS_WEIGHTS_INDEX = "diffusion_pytorch_model.safetensors.index.json"


#: Libraries no environment that runs a build may hold (D218): code fetched at run time, quantisers,
#: adapters. The installed set never has them; an owner's own Python (`engine_binary`) is checked.
FORBIDDEN_MODULES = ("kernels", "bitsandbytes", "peft", "optimum", "torchao", "auto_gptq", "gptqmodel", "awq",
                     "hqq", "compressed_tensors", "llmcompressor", "auto_round", "fbgemm_gpu", "gguf", "modelopt",
                     "sdnq", "nunchaku")


def forbidden_present(find: Optional[Callable[[str], Any]] = None) -> list[str]:
    """Which of `FORBIDDEN_MODULES` this interpreter could import — found, never imported."""
    import importlib.util

    find = find or importlib.util.find_spec
    found = []
    for name in FORBIDDEN_MODULES:
        try:
            if find(name) is not None:
                found.append(name)
        except (ImportError, ValueError):
            continue
    return found


class BadInput(ValueError):
    """The request's own fault, said in words: answered 400."""


class ModelFault(RuntimeError):
    """The build could not be loaded or run: answered 500, or 503 where it is not loaded."""


class OutputFault(RuntimeError):
    """What a run made cannot be handed back — frames of the wrong shape, a clip too large: the
    run's failure (`500`, `model_fault`), which running it again would not mend (D262)."""


class DoesNotFit(RuntimeError):
    """The build needs more memory than the machine can give it now (D215): answered 503, with the
    figures it was refused by (D261) — numbers only, for the pool's request log."""

    def __init__(self, message: str, figures: Optional[dict[str, Optional[int]]] = None) -> None:
        super().__init__(message)
        self.figures = {k: int(v) for k, v in (figures or {}).items() if v is not None}


class RunningAlone(DoesNotFit):
    """Refused because another build's clip runs alone (D263): a clip waits for it instead."""


class Cancelled(Exception):
    """The caller went, or the deadline passed, between two steps."""


class BuildPinned(Exception):
    """An unload asked of a build its plan holds pinned (D274)."""


class BuildBusy(Exception):
    """An unload asked of a build with a request in it (D274)."""


class DeadlinePassed(Cancelled):
    """The request's deadline passed (D262): said as such, so a job is not run again for it."""


def run_limit_of(said: Optional[str]) -> Optional[float]:
    """The pool's run limit for a request, from `RUN_LIMIT_HEADER` (D314): seconds, `none` for the
    longest a request may run here, or None where the pool said nothing."""
    if said is None:
        return None
    words = said.strip().lower()
    if words == "none":
        return MOST_DEADLINE_S
    try:
        value = float(words)
    except ValueError:
        value = float("nan")
    if not 0 < value <= MOST_DEADLINE_S:  # a NaN is neither
        raise BadInput(f"`{RUN_LIMIT_HEADER}` is a number of seconds above 0, at most {MOST_DEADLINE_S:.0f}, "
                       "or none")
    return value


def harden_environment(environ: Any = None) -> None:
    """Before diffusers or transformers is imported: the hub offline, remote code off, and no
    credential or switch that would turn it on (D216 (3)); and nothing compiled (D271)."""
    environ = os.environ if environ is None else environ
    for name in REMOVED_ENVIRONMENT:
        environ.pop(name, None)
    environ.update(OFFLINE_ENVIRONMENT)
    environ.update(COMPILE_ENVIRONMENT)


# --- inputs (the task's shape, D216 (4)) ---


def read_picture(data: Any, name: str, most_bytes: int, one: bool = False, least_side: int = 1) -> Any:
    """One reference picture (D242), from base64 to an RGB image of at most `REFERENCE_PIXELS`:
    its length held before it is decoded, its format one of three read by name, its declared size
    held before its pixels are read — its shorter side at least `least_side` (a clip's reference
    pictures, which their pipeline sizes on its grid: D284) — turned as its camera says, flattened
    onto white. `one`: the input is a single picture (a clip's to start from, D262), and its
    refusals say so."""
    name = name if one else f"each of {name}"
    if not isinstance(data, str) or not data or len(data) > (most_bytes + 2) // 3 * 4:
        raise BadInput(f"{name} is a picture as base64, of at most {most_bytes // (1024 * 1024)} MB")
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise BadInput(f"{name} is a picture as base64") from None
    from PIL import Image, ImageOps

    try:
        picture = Image.open(io.BytesIO(raw), formats=PICTURE_FORMATS)
        width, height = picture.size
        if width < 1 or height < 1 or width * height > PICTURE_DECLARED_PIXELS:
            raise BadInput(f"{name} is a picture of at most {PICTURE_DECLARED_PIXELS // 1_000_000} megapixels")
        if max(width, height) > PICTURE_SIDES_RATIO * min(width, height):
            raise BadInput(f"{name} is a picture no more than {PICTURE_SIDES_RATIO} times as long as it is wide")
        if min(width, height) < least_side:
            raise BadInput(f"{name} is a picture at least {least_side} pixels on its shorter side")
        # A JPEG carrying further images (MPF: a phone's gain map or depth map, a second view) is
        # read by its first, the picture itself, which Pillow opens on; they are no frames of it
        # (D284). An animated PNG or WebP is refused.
        if getattr(picture, "n_frames", 1) != 1 and picture.format != "MPO":
            raise BadInput(f"{name} is one still picture")
        if width * height > REFERENCE_PIXELS:
            # A JPEG is decoded at a half, a quarter or an eighth where that still holds the size it
            # is scaled to: less held while it is read.
            scale = (REFERENCE_PIXELS / (width * height)) ** 0.5
            picture.draft("RGB", (int(width * scale) + 1, int(height * scale) + 1))
        picture.load()
        picture = ImageOps.exif_transpose(picture)
        if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
            picture = picture.convert("RGBA")
            flat = Image.new("RGB", picture.size, (255, 255, 255))
            flat.paste(picture, mask=picture.getchannel("A"))
            picture = flat
        else:
            picture = picture.convert("RGB")
        width, height = picture.size
        if width * height > REFERENCE_PIXELS:
            scale = (REFERENCE_PIXELS / (width * height)) ** 0.5
            picture = picture.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS)
        if picture.width * picture.height > REFERENCE_PIXELS:
            raise BadInput(f"{name} is a PNG, JPEG or WebP picture")
    except BadInput:
        raise
    except Exception:  # noqa: BLE001 — whatever a file that is not a picture makes a decoder say
        raise BadInput(f"{name} is a PNG, JPEG or WebP picture") from None
    return picture


def read_messages(value: Any, name: str, rule: dict[str, Any]) -> list[dict[str, Any]]:
    """A conversation to answer (D243): a list of `{"role", "content", "images"}` — the roles three,
    the words text, the pictures a user's alone and read as reference pictures are — held to the
    shape's most messages, characters and pictures, and ending with the user's. Where the shape
    says the build reads a clip (`video`, D334), one user message may carry one, as base64,
    in a conversation that shows no picture: its bytes are held here, and nothing of it is read."""
    most = int(rule.get("max") or 32)
    if not isinstance(value, list) or not 1 <= len(value) <= most:
        raise BadInput(f"{name} is a list of 1 to {most} messages")
    clip_rule = rule.get("video")
    characters, pictures, clips, out = 0, 0, 0, []
    for message in value:
        role = message.get("role") if isinstance(message, dict) else None
        words = message.get("content") if isinstance(message, dict) else None
        if role not in ("system", "user", "assistant") or not isinstance(words, str) \
                or set(message) - {"role", "content", "images", "video"}:
            raise BadInput(f"each of {name} is {{role: system, user or assistant; content: text; images: pictures; "
                           "video: a clip}")
        shown = message.get("images")
        if shown is not None and (role != "user" or not isinstance(shown, list) or not shown):
            raise BadInput(f"`images` in {name} is a user message's list of pictures, each as base64")
        clip = message.get("video")
        if clip is not None:
            if not isinstance(clip_rule, dict):
                raise BadInput("this build reads no clip: send its frames as pictures")
            if role != "user" or not isinstance(clip, str):
                raise BadInput(f"`video` in {name} is a user message's clip, as base64")
            clips += 1
        characters += len(words)
        pictures += len(shown or ())
        if characters > int(rule.get("max_characters") or MAX_TEXT) or pictures > int(rule.get("max_pictures") or PICTURES_MOST):
            raise BadInput(f"{name} holds at most {rule.get('max_characters') or MAX_TEXT} characters and "
                           f"{rule.get('max_pictures') or PICTURES_MOST} pictures in all")
        out.append({"role": role, "content": words, "images": list(shown or ()),
                    **({"video": clip} if clip is not None else {})})
    if out[-1]["role"] != "user":
        raise BadInput(f"{name} ends with the user's message: the one to answer")
    if clips > 1:
        raise BadInput(f"{name} shows one clip at most")
    if clips and pictures:
        raise BadInput(f"{name} shows a clip or pictures, not both")
    # Every message's shape held before any picture is decoded, or any clip's bytes are.
    for message in out:
        message["images"] = [read_picture(item, name, int(rule.get("max_bytes") or PICTURE_BYTES))
                             for item in message["images"]]
        if "video" in message:
            message["video"] = Clip(read_clip_bytes(message["video"], name, clip_rule))
    most = int(rule.get("max_pixels") or 0)
    if most:
        shown = held_together([p for message in out for p in message["images"]], most)
        for message in out:
            message["images"], shown = shown[:len(message["images"])], shown[len(message["images"]):]
    return out


# --- a clip, read as video (D334) ---

#: The decoders a clip's pictures may be read by — H.264, HEVC (a phone's own), VP8 and VP9 (a
#: browser's recording), AV1 (by dav1d) — by the name FFmpeg's decoder goes by. Any other is refused
#: before a frame is decoded; a clip's sound is never decoded at all.
CLIP_DECODERS = ("h264", "hevc", "vp8", "vp9", "libdav1d")
#: What FFmpeg opens a clip with: only those decoders while it reads the clip's header, and no other
#: file named inside it (an MP4's data references are off by default; said again). Its container is
#: forced from the clip's first bytes, and any other file it would open is refused by the reader.
CLIP_OPEN_OPTIONS = {"codec_whitelist": ",".join(CLIP_DECODERS), "enable_drefs": "0"}
#: The most frames a second a clip may hold over its length: more is a clip of many tiny frames.
CLIP_MOST_RATE = 120
#: The fewest frames a clip holds: one frame is a picture.
CLIP_LEAST_FRAMES = 2
#: How long the clip's reader may take to read its header and count its frames, and to decode the
#: frames asked for; the most memory it may be seen to hold — counted beside the build's own while
#: it decodes; how often it is looked at.
CLIP_PROBE_S = 20.0
CLIP_DECODE_S = 120.0
CLIP_READER_BYTES = 1536 * 1024 * 1024
CLIP_POLL_S = 0.02
#: How many looks in a row may not see what the reader holds before it is stopped.
CLIP_UNSEEN_POLLS = 10
#: How many clip readers run at once in this server: a probe runs before the build's own turn, so
#: requests arriving together would otherwise each start one, each holding its clip.
CLIP_READERS_AT_ONCE = 1
_CLIP_READING = threading.BoundedSemaphore(CLIP_READERS_AT_ONCE)
#: The slice threads a decoder may use (never frame threads, which hold a frame's worth of memory each).
CLIP_DECODE_THREADS = 4
#: How this file is run to read a clip, as a child of the server.
READ_CLIP = "--read-clip"
#: The child's whole environment: nothing of the server's — no token, no path — and no thread pool
#: started by a numerical library before its fences are set.
CLIP_READER_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
#: On macOS the child runs in the system's sandbox, built from nothing allowed (`clip_sandbox_profile`).
CLIP_SANDBOX = "/usr/bin/sandbox-exec"
#: Built from nothing allowed. `deny default` leaves some operations open, so those are refused by
#: name: another process's arguments, environment, path and list (`process-info*`, which
#: `KERN_PROCARGS2` and `proc_pidpath` are), the hardware registry's properties (its serial number)
#: and the firmware's variables (`nvram*`). Of the system's settings, only the names `os.uname`
#: reads (it fails without the host name).
CLIP_SANDBOX_PROFILE = ('(version 1)(deny default)(allow sysctl-read (sysctl-name "kern.ostype" "kern.hostname" '
                        '"kern.osrelease" "kern.version" "hw.machine"))'
                        '(deny process-info*)(deny iokit-get-properties)(deny nvram*)')
#: What of the system the child reads besides its own Python and this file: the system's
#: libraries, and where the dynamic loader's shared cache is kept.
CLIP_SANDBOX_SYSTEM = ("/usr/lib", "/System/Library", "/System/Cryptexes", "/System/Volumes/Preboot/Cryptexes")
#: Why no host but a Mac reads a clip in this release, in the words its log and refusals say.
CLIP_NOT_HERE = ("a clip's reader is fenced on macOS only in this release: on Linux it needs a seccomp filter "
                 "(sockets, namespaces, tracing, keys, BPF, io_uring and the superuser refused), not built")
#: How long a fence check that failed is kept before it is tried again: a machine busy at its
#: first may answer the next.
CLIP_FENCES_RETRY_S = 300.0
#: The most the reader's first line — what it found, or why not — may be: a few numbers or a name.
CLIP_HEAD_MOST = 4096
#: Why a clip could not be read, as the child names it — never in its own words, which a child that
#: read untrusted bytes chose: the server says each in its own (`clip_refusal`).
CLIP_REFUSALS = ("asked", "short", "open", "streams", "decoder", "size", "frames", "seconds", "decode", "unread")
#: The child's fences, by name, as it answers which did not hold (`_clip_reader_fences`).
CLIP_FENCES = ("limits", "sandbox", "processes", "platform")


class Clip:
    """A clip a conversation shows (D334): its bytes, held to the shape's size, and what its
    reader found in its header once it has read it (`facts`: the decoder, the size of its pictures,
    its frames, its seconds, and whether it has sound)."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.facts: Optional[dict[str, Any]] = None


def clip_rule_of(entry: dict[str, Any]) -> Any:
    """How a planned build's plan bounds a clip its reader reads as video (D334), or None
    where it reads none."""
    answers = entry.get("answers")
    inputs = answers.get("inputs") if isinstance(answers, dict) else None
    messages = inputs.get("messages") if isinstance(inputs, dict) else None
    return messages.get("video") if isinstance(messages, dict) else None


def reads_clips(entry: dict[str, Any]) -> bool:
    """Whether a planned build's reader reads a clip as video: its plan bounds one (D334)."""
    return isinstance(clip_rule_of(entry), dict)


_CLIP_READER: dict[str, Optional[str]] = {}


def clip_reader_missing() -> Optional[str]:
    """Why this environment cannot read a clip — PyAV not in it (D264) — or None; found once."""
    if "why" not in _CLIP_READER:
        _CLIP_READER["why"] = encoder_missing()
    return _CLIP_READER["why"]


def clip_container(data: bytes) -> Optional[str]:
    """The container a clip is read as, by its first bytes — MP4/MOV, or Matroska/WebM — or None."""
    if data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
        return "mov"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"
    return None


def read_clip_bytes(data: Any, name: str, rule: dict[str, Any]) -> bytes:
    """A clip's bytes from base64, held to the shape's size before they are decoded, and of a
    container the reader opens — nothing of it read beyond its first bytes."""
    most = int(rule.get("max_bytes") or 0)
    said = f"`video` in {name} is a clip as base64, of at most {most / 1e6:g} MB"
    if not isinstance(data, str) or not data or len(data) > (most + 2) // 3 * 4:
        raise BadInput(said)
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise BadInput(said) from None
    if len(raw) > most:
        raise BadInput(said)
    if clip_container(raw) is None:
        raise BadInput(f"`video` in {name} is an MP4, MOV, MKV or WebM clip")
    return raw


def clip_counted(facts: dict[str, Any], rule: dict[str, Any]) -> int:
    """What a clip is counted at before it runs (D334): its frames as pictures — the most
    a reader may be handed of it, at their own size on the grid each is padded to, held to
    `max_pixels`. Never less than it is handed: fewer frames, each no larger, together no more."""
    frames = min(int(facts["frames"]), int(rule.get("max_frames") or facts["frames"]))
    whole = frames * _up(int(facts["width"])) * _up(int(facts["height"]))
    most = int(rule.get("max_pixels") or 0)
    return min(whole, most) if most else whole


def clip_size(width: int, height: int, frames: int, most: int) -> tuple[int, int]:
    """One size for a clip's frames: their own where together they are counted at no more than
    `most` pixels on the grid a reader's pictures are padded to (D249), else scaled down alike to
    it, their shape kept — never up."""
    def counted(w: int, h: int) -> int:
        return frames * _up(w) * _up(h)

    if not most or counted(width, height) <= most:
        return width, height
    scale = (most / counted(width, height)) ** 0.5
    while True:
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        if counted(w, h) <= most or (w, h) == (1, 1):
            return w, h
        scale *= 0.97


def _sandbox_path(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _links_to(path: str) -> list[str]:
    """A path and each a symbolic link at its end leads to, in turn — a virtual environment's
    interpreter, linked to the one it was made from."""
    hops = [os.path.abspath(path)]
    while os.path.islink(hops[-1]) and len(hops) < 16:
        hops.append(os.path.normpath(os.path.join(os.path.dirname(hops[-1]), os.readlink(hops[-1]))))
    return [*hops, os.path.realpath(path)]


def _above(path: str) -> list[str]:
    """Every folder a path is inside, to the root."""
    above = []
    while path not in ("/", ""):
        path = os.path.dirname(path)
        above.append(path)
    return above


def clip_reader_reads() -> tuple[list[str], list[str]]:
    """What the clip's reader reads, as folders and as files: its own Python — the real folders of
    the environment it runs in and of the one that was made from, whole (a conda base's holds
    every environment made from it) — the system's libraries, and this file alone of the folder it
    is in. Nothing else: not the owner's settings, keys, models or a request's files."""
    folders = sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix)} | set(CLIP_SANDBOX_SYSTEM))
    files = sorted({os.path.abspath(__file__), os.path.realpath(__file__)})
    return folders, files


def clip_sandbox_profile() -> str:
    """The macOS sandbox the clip's reader runs in (D334), built from nothing allowed: its
    own interpreter started, and nothing else run; what `clip_reader_reads` names read and mapped,
    and the names of the folders above them seen; the system's settings read. No network, no file
    written, no process started, no service of the system's looked up — not the pasteboard, not
    the keychain — and no other file read: not another request's temporary files, not the home folder."""
    folders, files = clip_reader_reads()
    runs = sorted(set(_links_to(sys.executable)))
    seen = sorted({p for path in [*folders, *files, *runs] for p in _above(path)} | set(runs))

    def each(kind: str, paths: Iterable[str]) -> str:
        return " ".join(f"({kind} {_sandbox_path(p)})" for p in paths)

    # The root folder itself is read by the interpreter's start: its names are the system's own.
    read = each("subpath", folders) + " " + each("literal", files) + ' (literal "/dev/null") (literal "/")'
    return (CLIP_SANDBOX_PROFILE + f"(allow process-exec {each('literal', runs)})"
            + f"(allow file-read* {read})(allow file-map-executable {each('subpath', folders)})"
            + f"(allow file-read-metadata {each('literal', seen)})")


def clip_reader_argv() -> list[str]:
    """How the clip's reader is started: this file, by this Python, isolated and writing no bytecode
    — on macOS in the system's sandbox, the one platform a clip is read on (`clip_fences_missing`)."""
    argv = [sys.executable, "-I", "-B", os.path.abspath(__file__), READ_CLIP]
    if sys.platform == "darwin":
        return [CLIP_SANDBOX, "-p", clip_sandbox_profile(), *argv]
    return argv


_CLIP_FENCED: dict[str, Any] = {}


def clip_fences_missing() -> Optional[str]:
    """Why a clip's reader here would not be fenced as a child reading untrusted bytes must be, in
    words — or None where it is. A build that reads clips says so only where it is (D334):
    on a Mac whose sandbox a reader was seen to run in — one child, asked only whether it is
    fenced — and whose memory can be watched. Not on Linux in this release: it needs a seccomp
    filter, not built (`CLIP_NOT_HERE`). Found fenced, it is kept so; found not, it is said in the
    server's log and tried again after `CLIP_FENCES_RETRY_S` — a first check on a busy machine may
    have run out of time."""
    now = time.monotonic()
    if "why" in _CLIP_FENCED and (_CLIP_FENCED["why"] is None
                                  or now - _CLIP_FENCED.get("at", now) < CLIP_FENCES_RETRY_S):
        return _CLIP_FENCED["why"]
    why: Optional[str] = None
    if sys.platform != "darwin":
        why = CLIP_NOT_HERE
    elif not os.access(CLIP_SANDBOX, os.X_OK):
        why = "this Mac has no sandbox-exec to fence a clip's reader in"
    elif process_memory(os.getpid()) is None:
        why = "this Mac does not say what a process holds, so a clip's reader's memory cannot be watched"
    else:
        try:
            # Not behind another clip's reader: nothing of a clip is read, and the caller waits on it.
            said, _ = run_clip_reader({"do": "fences"}, b"", CLIP_PROBE_S, CLIP_HEAD_MOST, queued=False)
            why = None if said.get("fenced") is True else "a clip's reader did not say it was fenced"
        except (BadInput, ModelFault) as exc:
            why = f"a clip's reader could not be run in its sandbox: {exc}"
    if why and why != _CLIP_FENCED.get("said"):
        log.warning("this engine reads no clip as video (D334): %s", why)
        _CLIP_FENCED["said"] = why
    _CLIP_FENCED.update(why=why, at=now)
    return why


_FOOTPRINT: dict[str, Any] = {}


def process_memory(pid: int) -> Optional[int]:
    """What a process holds, as the system says, or None where it cannot be read: on macOS its
    physical footprint (`proc_pid_rusage`, the figure Activity Monitor shows), on Linux its resident
    pages."""
    if sys.platform == "darwin":
        import ctypes

        if "info" not in _FOOTPRINT:
            names = ("ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
                     "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
                     "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time",
                     "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
                     "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten")
            _FOOTPRINT["info"] = type("RusageInfoV2", (ctypes.Structure,), {
                "_fields_": [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in names]})
            try:
                _FOOTPRINT["proc"] = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            except OSError:
                _FOOTPRINT["proc"] = None
        if _FOOTPRINT["proc"] is None:
            return None
        info = _FOOTPRINT["info"]()
        try:
            if _FOOTPRINT["proc"].proc_pid_rusage(ctypes.c_int(int(pid)), ctypes.c_int(2), ctypes.byref(info)) != 0:
                return None
        except (AttributeError, ValueError, OverflowError):
            return None
        return int(info.ri_phys_footprint) or None
    try:
        with open(f"/proc/{int(pid)}/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def clip_refusal(kind: Any, asked: dict[str, Any]) -> str:
    """Why a clip could not be read, in the server's own words for the reason its reader named —
    with the bounds the server itself asked it to hold — never in the reader's (D334)."""
    pixels, ratio = asked.get("most_pixels", 0) / 1e6, asked.get("most_ratio", 0)
    words = {
        "asked": "the clip's reader was asked something it does not do",
        "short": "the clip was cut short",
        "open": "the clip could not be opened as an MP4, MOV, MKV or WebM clip",
        "streams": "a clip holds one stream of pictures",
        "decoder": "a clip's pictures are H.264, HEVC, VP8, VP9 or AV1",
        "size": f"a clip's pictures are at most {pixels:g} megapixels, their longer side at most {ratio} times "
                "the shorter",
        "frames": f"a clip holds {CLIP_LEAST_FRAMES} frames at least and {asked.get('most_frames', 0)} at most",
        "seconds": f"a clip is {asked.get('most_seconds', 0):g} seconds at most, over a length it says",
        "decode": "the clip's frames could not be decoded",
    }
    return words.get(kind, "the clip could not be read") if isinstance(kind, str) else "the clip could not be read"


def _kill_group(child: Any) -> None:
    """The child killed, and every process it started: it leads a group of its own."""
    with contextlib.suppress(OSError, AttributeError):  # no process groups: the child alone
        os.killpg(child.pid, 9)
    with contextlib.suppress(OSError):
        child.kill()


def _ended(child: Any) -> bool:
    """Whether the child has ended — seen without reaping it, so the number of its process group is
    still its own, never another's, when the group is killed."""
    if not hasattr(os, "waitid"):  # no process groups either: nothing to mistake it for
        return child.poll() is not None
    try:
        return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True


def run_clip_reader(asked: dict[str, Any], data: bytes, seconds: float, most_out: int,
                    check: Callable[[], None] = lambda: None, queued: bool = True) -> tuple[dict[str, Any], bytes]:
    """One run of the clip's reader (D334): this file in a child process — one at a time in
    this server — with nothing of the server's environment, in a process group of its own, handed
    what is asked and the clip's bytes — never a path — on its input; its answer a JSON line, and for
    frames their bytes after it. **Killed**, with anything it started, past `seconds`, past the
    memory a clip may take to read (watched here: an address-space limit is not enforced on macOS;
    a child whose memory cannot be read is not left to run), past `most_out` bytes of answer, or
    when `check` raises — the caller gone, the deadline passed. What it could not read is the clip's
    fault, said in the server's words (`clip_refusal`), never the child's. Only a run that reads no
    clip — the fence check — is not `queued` behind another."""
    payload = json.dumps({**asked, "bytes": len(data)}).encode() + b"\n" + data
    if not queued:
        return _run_clip_reader(asked, payload, seconds, most_out, check)
    while not _CLIP_READING.acquire(timeout=CLIP_POLL_S * 5):
        check()  # behind another clip's reader: the caller may go meanwhile
    try:
        return _run_clip_reader(asked, payload, seconds, most_out, check)
    finally:
        _CLIP_READING.release()


def _run_clip_reader(asked: dict[str, Any], payload: bytes, seconds: float, most_out: int,
                     check: Callable[[], None]) -> tuple[dict[str, Any], bytes]:
    try:
        # Unbuffered: no reader object holds a lock another thread waits on when the pipes are closed.
        child = subprocess.Popen(clip_reader_argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, env=dict(CLIP_READER_ENV), close_fds=True,
                                 start_new_session=True, bufsize=0)
    except OSError as exc:
        raise ModelFault(f"this engine could not start a clip's reader: {exc.strerror or exc}") from None
    out = bytearray()
    over = threading.Event()

    def feed() -> None:
        view = memoryview(payload)
        try:
            while view:
                view = view[child.stdin.write(view) or 0:]
            child.stdin.close()
        except (OSError, ValueError):
            pass  # it stopped reading, or was killed: what it says, or how it ended, says why

    def drain() -> None:
        try:
            while True:
                chunk = child.stdout.read(1 << 16)
                if not chunk:
                    return
                if len(out) + len(chunk) > most_out:
                    over.set()
                    _kill_group(child)
                    return
                out.extend(chunk)
        except (OSError, ValueError):
            return  # its pipe closed under it

    threads = [threading.Thread(target=feed, daemon=True), threading.Thread(target=drain, daemon=True)]
    for thread in threads:
        thread.start()
    why, fault, began, unseen = None, None, time.monotonic(), 0
    try:
        while not _ended(child):
            if time.monotonic() - began > seconds:
                why = f"the clip took more than {seconds:.0f} s to read"
                break
            held = process_memory(child.pid)
            # Not seen while it starts or ends is a moment; not seen on, it is not left to run.
            unseen = unseen + 1 if held is None else 0
            if unseen > CLIP_UNSEEN_POLLS and not _ended(child):
                fault = "this engine could not see what a clip's reader holds, so it stopped it"
                break
            if held is not None and held > CLIP_READER_BYTES:
                why = f"the clip took more than {CLIP_READER_BYTES / 2**30:.1f} GiB to read"
                break
            check()
            time.sleep(CLIP_POLL_S)
    finally:
        # Every process of its group, the child ended or not: one it started may hold its pipes.
        _kill_group(child)
        child.wait()
        for thread in threads:
            thread.join(2)
        for pipe in (child.stdin, child.stdout):
            with contextlib.suppress(OSError):
                pipe.close()
    if fault is not None:
        raise ModelFault(fault)
    if why is not None:
        raise BadInput(why)
    if over.is_set():
        raise BadInput("the clip's reader answered more than a clip's frames are")
    # Its first line read only within a few KiB, and parsed with nothing it can grow or nest past.
    cut = out.find(b"\n", 0, CLIP_HEAD_MOST)
    try:
        said = json.loads(bytes(out[:cut])) if cut > 0 else None
    except (ValueError, RecursionError, MemoryError):
        said = None
    rest = bytes(out[cut + 1:]) if cut > 0 else b""
    if isinstance(said, dict) and "unfenced" in said:
        named = said["unfenced"] if isinstance(said["unfenced"], list) else []
        missing = [name for name in CLIP_FENCES if name in named] or ["some"]
        raise ModelFault("a clip's reader here could not fence itself: " + ", ".join(missing)
                         + " not held (D334)")
    if isinstance(said, dict) and "refused" in said:
        raise BadInput(clip_refusal(said["refused"], asked))
    if not isinstance(said, dict) or child.returncode != 0:
        raise BadInput("the clip could not be read (its reader stopped)")
    return said, rest


def probe_clip(clip: Clip, rule: dict[str, Any], check: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """A clip's header, read by its reader without decoding a frame: the decoder its pictures need
    and their size, held to a picture's bounds (D242) before anything else; its frames, counted from
    its packets — never from what its header claims, which a browser's recording does not hold —
    and its seconds, each held to the shape's; and whether it has sound. Held again here from the
    reader's answer, as anything a child that read untrusted bytes says is."""
    most_seconds = float(rule.get("max_seconds") or 0)
    most_frames = int(most_seconds * CLIP_MOST_RATE)
    said, _ = run_clip_reader({"do": "probe", "most_pixels": PICTURE_DECLARED_PIXELS,
                               "most_ratio": PICTURE_SIDES_RATIO, "most_frames": most_frames,
                               "most_seconds": most_seconds}, clip.data, CLIP_PROBE_S, 64 * 1024, check)
    try:
        facts = {"decoder": str(said["decoder"]), "width": int(said["width"]), "height": int(said["height"]),
                 "frames": int(said["frames"]), "seconds": float(said["seconds"]), "sound": said["sound"] is True}
    except (KeyError, TypeError, ValueError):
        raise BadInput("the clip could not be read (its reader's answer was not one)") from None
    width, height = facts["width"], facts["height"]
    if facts["decoder"] not in CLIP_DECODERS or min(width, height) < 1 or width * height > PICTURE_DECLARED_PIXELS \
            or max(width, height) > PICTURE_SIDES_RATIO * min(width, height) \
            or not CLIP_LEAST_FRAMES <= facts["frames"] <= most_frames \
            or not 0 < facts["seconds"] <= most_seconds + CLIP_SECONDS_SLACK:
        raise BadInput("the clip could not be read (its reader's answer was out of bounds)")
    clip.facts = facts
    return facts


#: How far past `max_seconds` a clip's frames may run: a clip cut at a minute ends a frame or two past it.
CLIP_SECONDS_SLACK = 0.5
#: What a plan's clip bounds are, and the most each may be: the reader's bytes, ten minutes, the
#: most frames a reader's video processor samples, and as many pixels as a clip's frames may decode to.
CLIP_RULE_FIELDS = {"max_bytes": 64 * 1024 * 1024, "max_seconds": 600, "max_frames": 768, "max_pixels": 64 * 1024 * 1024}


def clip_frames(clip: Clip, indices: list[int], width: int, height: int,
                check: Callable[[], None] = lambda: None) -> Any:
    """The frames of a clip at `indices` — counted from its first, in the order it is shown —
    decoded by its reader at `width` x `height` (each turned upright as the clip says it is shown,
    which swaps its sides), as one array of frames x height x width x 3 colours."""
    asked = {"do": "frames", "indices": indices, "width": width, "height": height,
             "most_pixels": PICTURE_DECLARED_PIXELS, "most_ratio": PICTURE_SIDES_RATIO,
             "most_frames": int(clip.facts["frames"]) if clip.facts else 0}
    said, raw = run_clip_reader(asked, clip.data, CLIP_DECODE_S, len(indices) * width * height * 3 + 4096, check)
    try:
        count, wide, high = int(said["frames"]), int(said["width"]), int(said["height"])
    except (KeyError, TypeError, ValueError):
        raise BadInput("the clip could not be read (its reader's answer was not one)") from None
    if count != len(indices) or (wide, high) not in ((width, height), (height, width)) \
            or len(raw) != count * wide * high * 3:
        raise BadInput("the clip could not be read (its reader's frames were not those asked for)")
    import numpy

    return numpy.frombuffer(raw, dtype=numpy.uint8).reshape(count, high, wide, 3)


def _clip_metadata(**fields: Any) -> Any:
    """A clip's metadata as a reader's video processor reads it: transformers' own, where it is."""
    try:
        from transformers.video_utils import VideoMetadata
    except ImportError:  # a stand-in processor's test: the same fields, read by name
        return types.SimpleNamespace(**fields)
    return VideoMetadata(**fields)


def clip_for_reader(processor: Any, clip: Clip, rule: dict[str, Any],
                    check: Callable[[], None] = lambda: None) -> tuple[Any, Any]:
    """A clip as a reader is handed it (D334): the frames its own video processor's sampling
    picks — its own rate and its own most, from the clip's frames and frames a second — at most the
    shape's `max_frames`, evenly among them; decoded by the clip's reader at one size, scaled down
    alike so that together they hold `max_pixels`, never up; and the metadata the processor reads
    their times by — each frame's place in the clip, and its frames a second — so the times the
    model is shown are written its own way."""
    video = getattr(processor, "video_processor", None)
    if video is None or not callable(getattr(video, "sample_frames", None)):
        raise ModelFault("the build's processor holds no video processor, though its plan says it reads a clip")
    facts = clip.facts or {}
    total = int(facts["frames"])
    metadata = _clip_metadata(total_num_frames=total, fps=total / float(facts["seconds"]), width=int(facts["width"]),
                              height=int(facts["height"]), duration=float(facts["seconds"]), video_backend="pyav")
    try:
        picked = sorted({int(i) for i in video.sample_frames(metadata=metadata)})
    except Exception as exc:  # noqa: BLE001 — what a processor says of a clip it cannot sample
        raise BadInput(f"this build's video processor could not sample the clip: {str(exc)[:200]}") from None
    picked = [i for i in picked if 0 <= i < total]
    most = int(rule.get("max_frames") or len(picked))
    if len(picked) > most:
        picked = [picked[round(k * (len(picked) - 1) / max(most - 1, 1))] for k in range(most)]
    if not picked:
        raise BadInput("this build's video processor picked no frame of the clip")
    width, height = clip_size(int(facts["width"]), int(facts["height"]), len(picked), int(rule.get("max_pixels") or 0))
    frames = clip_frames(clip, picked, width, height, check)
    metadata.frames_indices = picked
    metadata.height, metadata.width = int(frames.shape[1]), int(frames.shape[2])
    return frames, metadata


#: The most a clip's reader reads of what it is handed: the line saying what is asked, and the clip.
CLIP_ASKED_MOST = 64 * 1024
CLIP_BYTES_MOST = 64 * 1024 * 1024


def _clip_reader_fences() -> list[str]:
    """The fences the clip's reader holds to before it reads a byte of the clip, and the names of
    those that did not hold (`CLIP_FENCES`) — a reader with any missing reads nothing.

    The system's sandbox (`clip_sandbox_profile`), set before this file runs: the reader asks the
    system whether it is in one. Then no file grows past nothing, no core is dumped and no process
    is started (`RLIMIT_NPROC`, a second fence behind the sandbox's). On macOS alone: anywhere else
    a reader reads nothing in this release (`CLIP_NOT_HERE`)."""
    if sys.platform != "darwin":
        return ["platform"]
    import ctypes
    import resource
    import signal

    missing: list[str] = []
    try:
        system = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        if not system.sandbox_check(os.getpid(), None, 0):
            missing.append("sandbox")
    except (OSError, AttributeError):
        missing.append("sandbox")
    with contextlib.suppress(AttributeError, OSError, ValueError):
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)  # a write past the limit fails, never kills unsaid
    for name, kind in (("RLIMIT_FSIZE", "limits"), ("RLIMIT_CORE", "limits"), ("RLIMIT_NPROC", "processes")):
        try:
            resource.setrlimit(getattr(resource, name), (0, 0))
        except (AttributeError, OSError, ValueError):
            missing.append(kind)
    return [name for name in CLIP_FENCES if name in missing]


def _read_exactly(source: Any, count: int) -> bytes:
    data = bytearray()
    while len(data) < count:
        chunk = source.read(count - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


class ClipRefused(Exception):
    """Why the clip's reader would not read a clip, by one of `CLIP_REFUSALS`: all it answers."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def _clip_open(av: Any, data: bytes) -> Any:
    """A clip opened by PyAV from its bytes in memory: its container forced from its first bytes,
    only the listed decoders while its header is read, and any other file it would open refused."""
    def refuse(*_: Any) -> Any:
        raise PermissionError("a clip names another file to read; none is read")

    try:
        return av.open(io.BytesIO(data), mode="r", format=clip_container(data), io_open=refuse,
                       container_options=dict(CLIP_OPEN_OPTIONS))
    except Exception:  # noqa: BLE001 — whatever FFmpeg made of it, a clip that would not open
        raise ClipRefused("open") from None


def _clip_stream(container: Any, asked: dict[str, Any]) -> tuple[Any, int, int]:
    """A clip's picture stream, its decoder one of the listed and its pictures held to a picture's
    bounds — said before a frame is decoded."""
    if len(container.streams.video) != 1:
        raise ClipRefused("streams")
    stream = container.streams.video[0]
    if stream.codec_context.name not in CLIP_DECODERS:
        raise ClipRefused("decoder")
    width, height = int(stream.codec_context.width), int(stream.codec_context.height)
    if min(width, height) < 1 or width * height > int(asked["most_pixels"]) \
            or max(width, height) > int(asked["most_ratio"]) * min(width, height):
        raise ClipRefused("size")
    return stream, width, height


def _clip_probe(av: Any, data: bytes, asked: dict[str, Any]) -> dict[str, Any]:
    """A clip's header and packets — no frame decoded: its decoder and size, its frames counted from
    its packets, its seconds from their times, and whether it has sound."""
    with _clip_open(av, data) as container:
        stream, width, height = _clip_stream(container, asked)
        most_frames, most_seconds = int(asked["most_frames"]), float(asked["most_seconds"])
        frames, first, last = 0, None, None
        for packet in container.demux(stream):
            if packet.size == 0:
                continue  # the end of a stream, said by an empty packet
            frames += 1
            if frames > most_frames:
                raise ClipRefused("frames")
            if packet.pts is not None:
                begins = float(packet.pts * packet.time_base)
                ends = begins + float((packet.duration or 0) * packet.time_base)
                first = begins if first is None else min(first, begins)
                last = ends if last is None else max(last, ends)
        seconds = (last - first) if first is not None and last is not None and last > first else None
        if seconds is None and container.duration:
            seconds = float(container.duration) / 1_000_000
        if frames < CLIP_LEAST_FRAMES:
            raise ClipRefused("frames")
        if not seconds or seconds > most_seconds + CLIP_SECONDS_SLACK:
            raise ClipRefused("seconds")
        return {"decoder": stream.codec_context.name, "width": width, "height": height, "frames": frames,
                "seconds": round(seconds, 6), "sound": len(container.streams.audio) > 0}


def _clip_decode(av: Any, data: bytes, asked: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    """The frames of a clip at the indices asked, in the order it is shown, at the size asked —
    each turned upright as the clip says it is shown. Its sound is never decoded. An index past the
    frames it decodes is its last frame's. Decoded by slices of a frame where threads may start,
    never by frames in flight together: what decoding takes stays one frame's."""
    import numpy

    indices = [int(i) for i in asked["indices"]]
    width, height = int(asked["width"]), int(asked["height"])
    if not indices or indices != sorted(set(indices)) or indices[0] < 0 \
            or not 1 <= width * height <= int(asked["most_pixels"]):
        raise ClipRefused("asked")
    wanted, out, last = set(indices), [], None
    with _clip_open(av, data) as container:
        stream, _, _ = _clip_stream(container, asked)
        stream.thread_type = "SLICE"
        stream.thread_count = CLIP_DECODE_THREADS
        most = int(asked["most_frames"]) or indices[-1] + 1
        try:
            for index, frame in enumerate(container.decode(stream)):
                if index >= most:
                    raise ClipRefused("frames")
                if frame.width * frame.height > int(asked["most_pixels"]):
                    raise ClipRefused("size")
                if index in wanted or index == indices[-1]:
                    pixels = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
                    turn = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
                    last = numpy.ascontiguousarray(numpy.rot90(pixels, turn) if turn else pixels)
                    if index in wanted:
                        out.append(last)
                if index >= indices[-1]:
                    break
        except ClipRefused:
            raise
        except Exception:  # noqa: BLE001 — what FFmpeg could not decode of it
            raise ClipRefused("decode") from None
    if last is None:
        raise ClipRefused("decode")
    out.extend(last for _ in range(len(indices) - len(out)))
    high, wide = int(out[0].shape[0]), int(out[0].shape[1])
    return {"frames": len(out), "width": wide, "height": high}, b"".join(frame.tobytes() for frame in out)


def read_clip_main(source: Any = None, sink: Any = None, limited: bool = True) -> int:
    """The clip's reader (D334): this file run with `--read-clip` as a child of the server —
    never inside it — that reads a clip from untrusted bytes. It fences itself first
    (`_clip_reader_fences`; `limited` is only ever left out by a test that calls it in its own
    process) and reads nothing where a fence did not hold — answering which — then reads what is
    asked (a JSON line) and the clip's bytes from its input, and answers a JSON line: the clip's
    facts, or why it refused, by name alone (`CLIP_REFUSALS`); then, for frames, their bytes. Asked
    `fences`, it answers whether they held, and reads nothing."""
    unfenced = _clip_reader_fences() if limited else []
    source = source if source is not None else sys.stdin.buffer
    sink = sink if sink is not None else sys.stdout.buffer
    rest = b""
    try:
        line = source.readline(CLIP_ASKED_MOST)
        asked = json.loads(line) if line.endswith(b"\n") else None
        if not isinstance(asked, dict) or asked.get("do") not in ("probe", "frames", "fences"):
            raise ClipRefused("asked")
        if unfenced:
            answer = {"unfenced": unfenced}
        elif asked["do"] == "fences":
            answer = {"fenced": True}
        else:
            if not isinstance(asked.get("bytes"), int) or not 0 < asked["bytes"] <= CLIP_BYTES_MOST:
                raise ClipRefused("asked")
            data = _read_exactly(source, asked["bytes"])
            if len(data) != asked["bytes"] or clip_container(data) is None:
                raise ClipRefused("short")
            import av

            av.logging.set_level(None)  # FFmpeg says nothing: what went wrong is answered by name
            if asked["do"] == "probe":
                answer = _clip_probe(av, data, asked)
            else:
                answer, rest = _clip_decode(av, data, asked)
    except ClipRefused as refused:
        answer, rest = {"refused": refused.kind}, b""
    except Exception:  # noqa: BLE001 — anything else of reading it: the clip was not read
        answer, rest = {"refused": "unread"}, b""
    sink.write(json.dumps(answer).encode() + b"\n")
    sink.write(rest)
    sink.flush()
    return 0


#: A voice sample (S24, D268): untrusted audio, set only by the router's speech translation from a
#: voice an app registered. Read only as WAV, FLAC or MP3 — told by its first bytes — its kind,
#: length, rate and channels read from its header before anything decodes it; anything else is
#: refused, never decoded. The bounds are the pool's own reader's (`audio_header`), held equal by a
#: test: what the registry accepted, this reads.
VOICE_RATES = (8000, 48000)
VOICE_CHANNELS = 2
VOICE_BYTES = 16_000_000
#: What a WAV or FLAC file may carry besides the audio its header counts.
VOICE_SPARE_BYTES = 65_536
#: How much less audio than its header counts an MP3 decodes to: its encoder's info frame, delay and
#: padding, which the header's frames include and a gapless decoder leaves out — up to about 3 300
#: samples at 44.1 and 48 kHz, found decoding LAME's own files with libsndfile. Four frames of
#: Layer III. A WAV or FLAC file decodes to what its header says, less nothing but a frame's grace.
MP3_SHORTFALL = 4 * 1152
#: What soundfile must say it opened, for each kind the header was read as.
_DECODED_AS = {"wav": ("WAV", "WAVEX"), "flac": ("FLAC",), "mp3": ("MP3", "MPEG")}
#: Layer III's bitrates in kbit/s by index — MPEG-1, then MPEG-2 and 2.5 — and its rates by version.
_MP3_KBPS = {1: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
             2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)}
_MP3_RATES = {3: (44_100, 48_000, 32_000), 2: (22_050, 24_000, 16_000), 0: (11_025, 12_000, 8_000)}


def audio_facts(data: bytes, name: str) -> tuple[str, float, int, int]:
    """A recording's kind, length in seconds, rate and channels, from its header and never decoded
    — or `BadInput`, in fixed words. The pool's `audio_header.read`, as this server reads it."""
    import struct

    try:
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            found = _wav_facts(data, name, struct)
        elif data[:4] == b"fLaC":
            found = _flac_facts(data, name)
        elif data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
            found = _mp3_facts(data, name)
        else:
            raise BadInput(f"{name} is not WAV, FLAC or MP3")
    except BadInput:
        raise
    except (struct.error, IndexError, ZeroDivisionError, ValueError):
        raise BadInput(f"{name}'s header could not be read") from None
    if not VOICE_RATES[0] <= found[2] <= VOICE_RATES[1]:
        raise BadInput(f"{name}'s rate is outside {VOICE_RATES[0]}–{VOICE_RATES[1]} Hz")
    if not 1 <= found[3] <= VOICE_CHANNELS:
        raise BadInput(f"{name} is neither mono nor stereo")
    return found


def _wav_facts(data: bytes, name: str, struct: Any) -> tuple[str, float, int, int]:
    at, end, fmt = 12, len(data), None
    while at + 8 <= end:
        chunk, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        body = at + 8
        if chunk == b"fmt ":
            if size < 16 or body + size > end:
                raise BadInput(f"{name}'s format chunk is cut short")
            code, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", data, body)
            if code == 0xFFFE:
                if size < 40:
                    raise BadInput(f"{name}'s extended format chunk is cut short")
                code = struct.unpack_from("<H", data, body + 24)[0]
            if code not in (1, 3) or bits not in (8, 16, 24, 32) or (code == 3 and bits != 32):
                raise BadInput(f"{name} is not plain PCM or 32-bit float WAV")
            if rate == 0 or channels < 1 or align != channels * bits // 8 or byte_rate != rate * align:
                raise BadInput(f"{name}'s format chunk does not add up")
            fmt = (channels, rate, byte_rate)
        elif chunk == b"data":
            if fmt is None:
                raise BadInput(f"{name}'s data comes before its format")
            if body + size > end:
                raise BadInput(f"{name} is shorter than its header says")
            if end - size > VOICE_SPARE_BYTES:
                raise BadInput(f"{name} carries more than its audio and a little about it")
            channels, rate, byte_rate = fmt
            return "wav", size / byte_rate, rate, channels
        at = body + size + (size & 1)
    raise BadInput(f"{name} has no data chunk")


def _flac_facts(data: bytes, name: str) -> tuple[str, float, int, int]:
    if len(data) < 8 + 34:
        raise BadInput(f"{name} is cut short")
    if data[4] & 0x7F != 0 or int.from_bytes(data[5:8], "big") != 34:
        raise BadInput(f"{name} does not start with its stream information")
    packed = int.from_bytes(data[18:26], "big")
    rate, channels, total = packed >> 44, ((packed >> 41) & 0x7) + 1, packed & ((1 << 36) - 1)
    depth = ((packed >> 36) & 0x1F) + 1
    if rate == 0 or total == 0:
        raise BadInput(f"{name} does not say its rate or its length")
    if len(data) > total * channels * ((depth + 7) // 8) + VOICE_SPARE_BYTES:
        raise BadInput(f"{name} is larger than the length its header says")
    return "flac", total / rate, rate, channels


def _mp3_frame(data: bytes, at: int) -> Optional[tuple[int, int, int, int]]:
    if at + 4 > len(data):
        return None
    head = int.from_bytes(data[at:at + 4], "big")
    if head >> 21 != 0x7FF:
        return None
    version, layer = (head >> 19) & 0x3, (head >> 17) & 0x3
    rate_index, kbps_index = (head >> 10) & 0x3, (head >> 12) & 0xF
    if version == 1 or layer != 1 or rate_index == 3 or kbps_index in (0, 15):
        return None
    rate = _MP3_RATES[version][rate_index]
    kbps = _MP3_KBPS[1 if version == 3 else 2][kbps_index]
    per_frame = 1152 if version == 3 else 576
    length = (per_frame // 8) * kbps * 1000 // rate + ((head >> 9) & 0x1)
    return length, per_frame, rate, 1 if (head >> 6) & 0x3 == 3 else 2


def _mp3_facts(data: bytes, name: str) -> tuple[str, float, int, int]:
    at, end = 0, len(data)
    if data[:3] == b"ID3":
        if end < 10 or any(b & 0x80 for b in data[6:10]):
            raise BadInput(f"{name}'s tag is malformed")
        at = 10 + ((data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]) + (10 if data[5] & 0x10 else 0)
    first = _mp3_frame(data, at)
    if first is None:
        raise BadInput(f"{name} has no layer III frame where its audio should start")
    _, _, rate, channels = first
    samples = 0
    while at < end:
        if end - at == 128 and data[at:at + 3] == b"TAG":
            break
        found = _mp3_frame(data, at)
        if found is None:
            raise BadInput(f"{name} holds something other than layer III frames")
        length, per_frame, frame_rate, _ = found
        if frame_rate != rate:
            raise BadInput(f"{name} changes its rate")
        if at + length > end:
            break
        samples += per_frame
        at += length
    if samples == 0:
        raise BadInput(f"{name} holds no whole frame")
    return "mp3", samples / rate, rate, channels


def read_voice_sample(data: Any, name: str, rule: dict[str, Any]) -> Any:
    """A voice sample, from base64 to one channel written afresh as a WAV file of this server's own
    (S24, D268): its length held before it is decoded from base64; its kind, length, rate and
    channels read from its header and held to the shape's bounds before anything decodes it; then
    decoded by soundfile (libsndfile) as the kind its header says and nothing else — what it opened
    must be that kind, at that rate and those channels, and no more audio than the header said is
    ever read. What the model's package reads is the file written here, never the one sent."""
    most = int(rule.get("max_bytes") or VOICE_BYTES)
    if not isinstance(data, str) or not data or len(data) > (most + 2) // 3 * 4:
        raise BadInput(f"{name} is a WAV, FLAC or MP3 file as base64, of at most {most / 1_000_000:g} MB")
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise BadInput(f"{name} is a WAV, FLAC or MP3 file as base64") from None
    kind, seconds, rate, channels = audio_facts(raw, name)
    shortest, longest = float(rule.get("min_seconds") or 1), float(rule.get("max_seconds") or 60)
    if not shortest <= seconds <= longest:
        raise BadInput(f"{name} is {shortest:g} to {longest:g} seconds of speech")
    mono = decoded_audio(raw, name, kind, seconds, rate, channels).mean(axis=1)
    return types.SimpleNamespace(wav=wav_bytes(mono, rate), rate=rate, seconds=len(mono) / rate, kind=kind)


def decoded_audio(raw: bytes, name: str, kind: str, seconds: float, rate: int, channels: int) -> Any:
    """A recording whose header was read (`audio_facts`), decoded by soundfile (libsndfile) as the
    kind its header says and nothing else — what it opened must be that kind, at that rate and those
    channels, and no more audio than the header said is ever read: samples × channels, float32."""
    # What the header said, and a frame's grace for an MP3 decoder's own padding: never more.
    limit = int(seconds * rate) + 2304
    try:
        import soundfile

        with soundfile.SoundFile(io.BytesIO(raw)) as audio:
            if audio.format not in _DECODED_AS[kind] or audio.samplerate != rate or audio.channels != channels:
                raise BadInput(f"{name} is not the {kind.upper()} file its header says")
            samples = audio.read(frames=limit + 1, dtype="float32", always_2d=True)
    except BadInput:
        raise
    except Exception:  # noqa: BLE001 — whatever a file that is not what its header says makes the decoder say
        raise BadInput(f"{name} could not be decoded as the {kind.upper()} file its header says") from None
    if len(samples) > limit:
        raise BadInput(f"{name} holds more audio than its header says")
    if len(samples) + (MP3_SHORTFALL if kind == "mp3" else 2304) < int(seconds * rate):
        raise BadInput(f"{name} holds less audio than its header says")
    return samples


class SpeechTrack:
    """A speech track a clip follows (D338), as `checked_inputs` reads it: its bytes, and
    what its header says — its kind, length, rate and channels — never decoded until its clip's
    memory is counted and its build's own limit held (`decode`)."""

    def __init__(self, raw: bytes, name: str, kind: str, seconds: float, rate: int, channels: int) -> None:
        self.raw, self.name, self.kind = raw, name, kind
        self.seconds, self.rate, self.channels = seconds, rate, channels

    @property
    def decoded_bytes(self) -> int:
        """What it takes decoded, at most, in float32 — counted with its frames (D263): its samples
        and a frame's grace, read and turned channel-first (two copies), and beside them one channel
        mixed, then at the model's rate, clipped and cast — each at most twice as many samples, the
        model's 16 kHz from a track's 8."""
        return (int(self.seconds * self.rate) + 2304) * 4 * (2 * self.channels + 7)

    def decode(self) -> tuple[Any, int]:
        """Its samples as channels × samples, float32, and its rate."""
        samples = decoded_audio(self.raw, self.name, self.kind, self.seconds, self.rate, self.channels)
        return samples.T.copy(), self.rate


def read_speech_track(data: Any, name: str, rule: dict[str, Any]) -> SpeechTrack:
    """A speech track (D338): its length held before it is decoded from base64, its kind,
    length, rate and channels read from its header and held to the shape's bounds — the voice
    sample's reader (D268 (2)) — and nothing decoded here."""
    most = int(rule.get("max_bytes") or VOICE_BYTES)
    if not isinstance(data, str) or not data or len(data) > (most + 2) // 3 * 4:
        raise BadInput(f"{name} is a WAV, FLAC or MP3 file as base64, of at most {most / 1_000_000:g} MB")
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise BadInput(f"{name} is a WAV, FLAC or MP3 file as base64") from None
    kind, seconds, rate, channels = audio_facts(raw, name)
    shortest, longest = float(rule.get("min_seconds") or 1), float(rule.get("max_seconds") or 60)
    if not shortest <= seconds <= longest:
        raise BadInput(f"{name} is {shortest:g} to {longest:g} seconds of speech")
    return SpeechTrack(raw, name, kind, seconds, rate, channels)


def channels_of(samples: Any) -> int:
    """How many channels samples hold: one for a flat array, else its second axis's length — samples
    are held as soundfile holds them, `(frames, channels)` (D347). Samples held the other way,
    `(channels, frames)` as a pipeline answers them, are refused: transpose them first."""
    import numpy

    shape = numpy.shape(samples)
    if len(shape) == 1:
        return 1
    if len(shape) == 2 and shape[1] in (1, 2):
        return int(shape[1])
    raise OutputFault("audio is one or two channels, its samples held `(frames, channels)`")


def wav_bytes(samples: Any, rate: int) -> bytes:
    """Samples from -1 to 1 as a WAV file, 16 bits a sample, in their own channels: one, or two held
    `(frames, channels)` and written interleaved (D347)."""
    import wave

    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(channels_of(samples))
        writer.setsampwidth(2)
        writer.setframerate(int(rate))
        writer.writeframes(pcm16(samples))
    return out.getvalue()


def pcm16(samples: Any) -> bytes:
    """Samples from -1 to 1 as 16-bit little-endian integers, no header."""
    import numpy

    return (numpy.clip(numpy.asarray(samples, dtype=numpy.float64), -1.0, 1.0) * 32767).astype("<i2").tobytes()


#: Pillow's modes for one channel deeper than 8 bits — a 16-bit greyscale PNG among them — which its
#: own conversion to RGB clips rather than scales (every value past 255 white).
DEEP_GREY = ("I;16", "I;16B", "I;16L", "I;16N", "I", "F")


def eight_bit_grey(picture: Any) -> Any:
    """A deeper greyscale picture scaled to 8 bits (`L`), never clipped: a 16-bit one from its full
    range; a 32-bit integer one as 8 bits where its values fit them, else as 16 bits where they fit
    those, else from its brightest value; a floating-point one from 0–1 where its values fit that,
    else likewise."""
    import numpy
    from PIL import Image

    values = numpy.asarray(picture, dtype=numpy.float32)
    brightest = float(values.max()) if values.size else 0.0
    if picture.mode.startswith("I;16"):
        top = 65535.0
    elif picture.mode == "F" and brightest <= 1.0:
        top = 1.0
    elif brightest <= 255.0:
        top = 255.0
    elif brightest <= 65535.0:
        top = 65535.0
    else:
        top = brightest
    scaled = numpy.clip(numpy.rint(values * (255.0 / top)), 0, 255).astype(numpy.uint8)
    return Image.fromarray(scaled, "L")


def read_photo(data: Any, name: str, most_bytes: int, most_pixels: int) -> Any:
    """A picture to cut out (D386), from base64 to an RGB image **at its own size**: its length held
    before it is decoded, its format one of three read by name, its declared size held to
    `most_pixels` and D242's sides before its pixels are read, one still picture, turned as its
    camera says, a transparent one laid on white."""
    if not isinstance(data, str) or not data or len(data) > (most_bytes + 2) // 3 * 4:
        raise BadInput(f"{name} is a picture as base64, of at most {most_bytes // 1_000_000} MB")
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise BadInput(f"{name} is a picture as base64") from None
    if len(raw) > most_bytes:
        raise BadInput(f"{name} is a picture of at most {most_bytes // 1_000_000} MB")
    from PIL import Image, ImageOps

    try:
        picture = Image.open(io.BytesIO(raw), formats=PICTURE_FORMATS)
        width, height = picture.size
        if width < 1 or height < 1 or width * height > min(most_pixels, PICTURE_DECLARED_PIXELS):
            raise BadInput(f"{name} is a picture of at most {min(most_pixels, PICTURE_DECLARED_PIXELS):,} pixels")
        if max(width, height) > PICTURE_SIDES_RATIO * min(width, height):
            raise BadInput(f"{name} is a picture no more than {PICTURE_SIDES_RATIO} times as long as it is wide")
        if getattr(picture, "n_frames", 1) != 1 and picture.format != "MPO":
            raise BadInput(f"{name} is one still picture")
        picture.load()
        picture = ImageOps.exif_transpose(picture)
        if picture.mode in DEEP_GREY:
            picture = eight_bit_grey(picture)
        if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
            picture = picture.convert("RGBA")
            flat = Image.new("RGB", picture.size, (255, 255, 255))
            flat.paste(picture, mask=picture.getchannel("A"))
            picture = flat
        else:
            picture = picture.convert("RGB")
    except BadInput:
        raise
    except Exception:  # noqa: BLE001 — whatever a file that is not a picture makes a decoder say
        raise BadInput(f"{name} is a PNG, JPEG or WebP picture") from None
    return picture


def held_together(pictures: list[Any], most: int) -> list[Any]:
    """A conversation's pictures scaled down alike, so that together they are counted at no more
    than `most` pixels (D249) — counted as the memory check counts them, on the grid a pipeline pads
    each to: many small pictures (a video's frames) or a few large ones take what the few largest
    D243 allowed would."""
    def padded(sizes: list[tuple[int, int]]) -> int:
        return sum(_up(w) * _up(h) for w, h in sizes)

    sizes = [(p.width, p.height) for p in pictures]
    if padded(sizes) <= most:
        return pictures
    scale = (most / padded(sizes)) ** 0.5
    while True:
        scaled = [(max(1, int(w * scale)), max(1, int(h * scale))) for w, h in sizes]
        if padded(scaled) <= most:
            break
        scale *= 0.97
    from PIL import Image

    return [p.resize(size, Image.Resampling.LANCZOS) for p, size in zip(pictures, scaled, strict=True)]


def _up(side: int) -> int:
    return -(-side // REFERENCE_GRID) * REFERENCE_GRID


def reference_pixels(pictures: Any) -> int:
    """What reference pictures are counted at (D242): each one's pixels on the grid a pipeline
    pads it to."""
    return sum(_up(p.width) * _up(p.height) for p in pictures or ())


def checked_inputs(inputs: Any, shape: dict[str, Any], speaking: bool = False,
                   enhancing: bool = False, cutting: bool = False) -> dict[str, Any]:
    """`inputs` held to the task's shape: each a declared name, of its type, within its bounds;
    the required ones there; anything else refused. A voice sample (`audio`) is read only for a
    request on the speech path (`speaking`, D268): no predict shape may take one, whatever a plan
    says. A recording to clean (`recording`) is read only on the enhancement path (`enhancing`,
    D359), from its header, and decoded later. A picture to cut out at its own size (`photo`) is
    read only on the cutout path (`cutting`, D386), decoded once every other input is held."""
    if not isinstance(inputs, dict):
        raise BadInput("`inputs` is an object of the task's input names to their values")
    read: dict[str, Any] = {}
    later: list[tuple[str, Any, dict[str, Any]]] = []
    unknown = sorted(set(inputs) - set(shape))
    if unknown:
        raise BadInput(f"inputs this task does not take: {', '.join(str(u)[:40] for u in unknown[:10])}")
    for name, rule in shape.items():
        if name not in inputs or inputs[name] is None:
            # Required, unless the input it is required without is sent (a speech track brings a
            # prompt of its pipeline's own, D338).
            if rule.get("required") and not (rule.get("unless") and inputs.get(rule["unless"]) is not None):
                raise BadInput(f"input {name!r} is missing")
            continue
        value, kind = inputs[name], rule.get("type")
        if kind == "text":
            longest = int(rule.get("max_length") or MAX_TEXT)
            if not isinstance(value, str) or len(value) > longest or len(value.strip()) < int(rule.get("min_length") or 0):
                raise BadInput(f"{name} is text of {rule.get('min_length') or 0} to {longest} characters")
        elif kind in ("integer", "number"):
            ok = isinstance(value, int) if kind == "integer" else isinstance(value, (int, float))
            if isinstance(value, bool) or not ok or value != value:
                raise BadInput(f"{name} is {'a whole number' if kind == 'integer' else 'a number'}")
            low, high = rule.get("min"), rule.get("max")
            if rule.get("max_unless") and inputs.get(rule["max_unless"]) is not None:
                high = None  # bounded by what it goes with instead: a clip's frames by its track's length
            if (low is not None and value < low) or (high is not None and value > high):
                raise BadInput(f"{name} is from {low} to {high}")
            step = rule.get("multiple_of")
            if step and value % step:
                raise BadInput(f"{name} is a multiple of {step}")
        elif kind == "messages":
            read[name] = read_messages(value, name, rule)
        elif kind == "pictures":
            most = int(rule.get("max") or PICTURES_MOST)
            if not isinstance(value, list) or not 1 <= len(value) <= most:
                raise BadInput(f"{name} is a list of 1 to {most} pictures, each as base64")
            later.append((name, value, rule))
        elif kind == "picture":
            later.append((name, value, rule))
        elif kind == "photo":
            if not cutting:
                raise ModelFault(f"the task's shape declares {name!r} as a picture to cut out, which only the cutout "
                                 "path reads")
            later.append((name, value, rule))
        elif kind == "track":
            # A speech track a clip follows (D338): read from its header, decoded later.
            read[name] = read_speech_track(value, name, rule)
        elif kind == "recording":
            if not enhancing:
                raise ModelFault(f"the task's shape declares {name!r} as a recording, which only the enhancement "
                                 "path reads")
            read[name] = read_speech_track(value, name, rule)
        elif kind == "audio":
            if not speaking:
                raise ModelFault(f"the task's predict shape declares {name!r} as audio, which only the speech path reads")
            read[name] = read_voice_sample(value, name, rule)
        elif kind == "choice":
            if not isinstance(value, str) or value not in rule.get("of", ()):
                raise BadInput(f"{name} is one of {', '.join(rule.get('of', ()))}")
        elif kind == "boolean":
            if not isinstance(value, bool):
                raise BadInput(f"{name} is true or false")
        else:
            raise ModelFault(f"the task's shape declares {name!r} of a type this server does not read")
        needed = rule.get("needs")
        if needed and inputs.get(needed) is None:
            raise BadInput(f"{name} goes with {needed}: send them together")
    for name, value, rule in later:
        # Pictures — a clip's one to start from (D262), the references a build draws from (D242,
        # D284) — each held to D242's bounds, decoded only once every other input has been held to
        # its shape.
        most_bytes, least_side = int(rule.get("max_bytes") or PICTURE_BYTES), int(rule.get("min_side") or 1)
        if rule.get("type") == "photo":
            read[name] = read_photo(value, name, most_bytes, int(rule.get("max_pixels") or PICTURE_DECLARED_PIXELS))
        elif rule.get("type") == "pictures":
            read[name] = [read_picture(item, name, most_bytes, least_side=least_side) for item in value]
        else:
            read[name] = read_picture(value, name, most_bytes, one=True, least_side=least_side)
    return {name: read.get(name, value) for name, value in inputs.items() if value is not None}


# --- memory (D215, D251) ---


def parse_memory_level(text: Optional[str], total: Optional[int]) -> Optional[int]:
    """What macOS says it can give (D251): `kern.memorystatus_level`, the share of the machine's
    memory it counts free — what `memory_pressure` shows as free — of `total` bytes. It counts what
    macOS frees by dropping its file cache and compressing, which `vm_stat`'s pages leave out. The
    agent's facts read it the same way (`facts.memory`), held equal by a test."""
    try:
        level = int(str(text).strip())
    except (TypeError, ValueError):
        return None
    if total is None or not 0 <= level <= 100:
        return None
    return total * level // 100


def parse_vm_stat(text: Optional[str]) -> Optional[int]:
    """What macOS's `vm_stat` says is available: free, inactive and purgeable pages, by its page
    size — read only where `kern.memorystatus_level` cannot be (D251). The agent's facts read it
    the same way (`facts.memory`), held equal by a test."""
    if not text:
        return None
    lines = text.splitlines()
    page = 4096
    if lines and "page size of" in lines[0]:
        try:
            page = int(lines[0].split("page size of")[1].split("bytes")[0])
        except ValueError:
            pass
    counts: dict[str, Optional[int]] = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        try:
            counts[name.strip()] = int(value.strip().rstrip("."))
        except ValueError:
            counts[name.strip()] = None
    found = [counts.get(k) for k in ("Pages free", "Pages inactive", "Pages purgeable")]
    return sum(found) * page if all(v is not None for v in found) else None  # type: ignore[misc]


def parse_meminfo(text: Optional[str]) -> Optional[int]:
    for line in (text or "").splitlines():
        name, _, rest = line.partition(":")
        if name == "MemAvailable":
            try:
                return int(rest.strip().split(" ")[0]) * 1024
            except ValueError:
                return None
    return None


def available_memory(held: Callable[[], int] = lambda: 0) -> Optional[int]:
    """Memory available on the machine now, or None where it cannot be read (`read_available`)."""
    return read_available(held)[0]


def read_available(held: Callable[[], int] = lambda: 0) -> tuple[Optional[int], bool]:
    """Memory available on the machine now, or None where it cannot be read — and whether what this
    server's builds have in memory (`held`) was taken off it. On macOS the kernel's count may take
    that memory for free — ordinary memory to it, compressed or swapped when needed — though
    compressing weights is unlikely to give much back and a build in use cannot give it up; so it is
    counted less that (D251). The level counts a build just loaded largely free, and one macOS has
    since compressed as used (D305): taken off again, such a build is counted twice, which errs
    toward refusing; what an unload gives back is then read, not assumed (`Server._make_room`).
    `vm_stat`'s pages and Linux's `MemAvailable` already leave this server's memory out."""
    if sys.platform == "darwin":
        try:
            said = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True,
                                  timeout=5, check=False)
            level = parse_memory_level(said.stdout, total_memory()) if said.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            level = None
        if level is not None:
            return max(level - held(), 0), True
        try:
            said = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError):
            return None, False
        return (parse_vm_stat(said.stdout) if said.returncode == 0 else None), False
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            return parse_meminfo(handle.read()), False
    except OSError:
        return None, False


def total_memory() -> Optional[int]:
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def gb(value: Optional[float]) -> str:
    return "unknown" if value is None else f"{value / GB:.1f} GB"


def fit_problem(need: int, budget: Optional[int], counted: int, available: Optional[int], reserve: int,
                working: int = 0, need_now: Optional[int] = None, where: str = "the machine") -> Optional[str]:
    """Why a build needing `need` bytes does not fit now, with the numbers — or None where it fits
    both what is left of the budget — what the GPU may use less the owner's reserve and what the
    loaded builds are counted at (`counted`) — and what is available beyond the reserve and what
    the loaded builds' requests may still take (`working`) (D215 (1), D220). Against what is
    available it may need less now (`need_now`): a load for a picture of a known size (D234).
    `where` is what has it available: the machine, or a card with memory of its own (D295)."""
    problems = []
    now = need if need_now is None else min(need, need_now)
    needs = f"needs {gb(need)}"
    over_budget = budget is not None and need > budget - reserve - counted
    if budget is not None and over_budget:
        problems.append(f"the budget has {gb(max(budget - reserve - counted, 0))} left ({gb(budget)}, less the "
                        f"{gb(reserve)} reserve and the {gb(counted)} this server's loaded builds may use)")
    if available is not None and now > available - reserve - working:
        kept = f", {gb(working)} kept for the loaded builds' requests" if working else ""
        problems.append(f"{where} has {gb(max(available - reserve - working, 0))} available beyond its reserve "
                        f"({gb(available)} available, {gb(reserve)} reserved{kept})")
        if now < need:
            # The request's own need, and the whole figure the budget is checked at where it is short
            # too (D305): the larger alone hid what this picture needs of the machine.
            needs = (f"needs {gb(now)} for this picture ({gb(need)} for the largest"
                     + (", which the budget is checked at)" if over_budget else ")"))
    if not problems:
        return None
    return f"does_not_fit: {needs}; " + "; ".join(problems)


# --- PyTorch, as the server uses it ---


class _Runtime:
    """What PyTorch's runtimes share, whichever device a build runs on."""

    device = ""
    #: Where the budget is read from, as the server's facts say it (D215 (5)).
    budget_from = ""
    #: Whether the device's memory is its own, apart from the machine's — a card's (D295): what is
    #: available is then the device's, and what the server holds on the processor's side (a clip's
    #: frames) is counted against the machine's memory apart. False on shared memory (a Mac's).
    own_memory = False

    def __init__(self, torch: Any) -> None:
        self.torch = torch

    def dtype(self, name: str) -> Any:
        if name not in ("float16", "bfloat16", "float32"):
            raise ModelFault(f"{name!r} is not a precision this server loads")
        return getattr(self.torch, name)

    def generator(self, seed: int) -> Any:
        return self.torch.Generator("cpu").manual_seed(int(seed))

    def inference(self) -> Any:
        """A context in which nothing is recorded for gradients (D235)."""
        return self.torch.inference_mode()

    def finish_queued(self) -> None:
        """Wait for the work queued on the device, so that a request's check after a step falls where
        the device is, not where the host got to (D311). Nothing here: CUDA's queue of launches is
        bounded, so the host is never far ahead of the card."""

    def refusal(self, entry: dict[str, Any]) -> Optional[str]:
        """Why a planned build cannot run on this device, in fixed words — None where it can."""
        return None


class MpsRuntime(_Runtime):
    """PyTorch on an Apple-silicon Mac's GPU (MPS), its memory the machine's own."""

    device = "mps"
    budget_from = "metal"

    def unavailable(self) -> Optional[str]:
        if not self.torch.backends.mps.is_available():
            return ("PyTorch's Metal backend (MPS) is not available here: the pytorch engine runs builds on an "
                    "Apple-silicon Mac's GPU, or on Linux on an NVIDIA card")
        return None

    def budget(self) -> Optional[int]:
        """The working set Metal recommends for this process, read now — or None where it cannot be."""
        try:
            return int(self.torch.mps.recommended_max_memory())
        except Exception:  # noqa: BLE001 — said as unread; the budget falls back
            return None

    def hold_to_budget(self, reserve: int = 0) -> None:
        """PyTorch's own limit at the recommended working set, not past it (its default lets
        allocations pass it, which is how a machine comes to swap). The reserve is the fit check's
        to keep, on memory the machine shares (D219 (3))."""
        try:
            self.torch.mps.set_per_process_memory_fraction(1.0)
        except Exception as exc:  # noqa: BLE001 — the server's own check still holds
            log.warning("PyTorch's memory limit could not be set: %s", exc)

    def finish_queued(self) -> None:
        """Wait for the work queued on the GPU (D311). PyTorch's Metal backend queues a pipeline's
        steps without waiting for them: seen live, a picture's sixteen steps were queued in a fifth of
        a second, each checked then, and the GPU drew on for a minute and a half after its caller
        went. Waited for, each step's check falls where the GPU is."""
        try:
            self.torch.mps.synchronize()
        except Exception as exc:  # noqa: BLE001 — the check goes on where the host is
            if not getattr(self, "_said_wait_failed", False):
                self._said_wait_failed = True
                log.warning("the GPU's queued work could not be waited for, so a request is checked where the "
                            "host is, not the GPU: %s", exc)

    def allocated(self) -> Optional[int]:
        try:
            self.torch.mps.synchronize()
            return int(self.torch.mps.driver_allocated_memory())
        except Exception:  # noqa: BLE001 — unknown: the plan's figure stands for what it holds
            return None

    def release(self) -> None:
        gc.collect()
        try:
            self.torch.mps.empty_cache()
        except Exception:  # noqa: BLE001
            pass


class CudaRuntime(_Runtime):
    """PyTorch on one NVIDIA card (CUDA, D295), its memory its own: `card` is the card's number as
    this process sees it — the agent leaves it one card (`CUDA_VISIBLE_DEVICES`), which CUDA
    numbers 0. The budget is the card's whole memory and what is available its free memory, which
    leaves out what this process holds there already; PyTorch is held to the card less the reserve."""

    budget_from = "card"
    own_memory = True

    def __init__(self, torch: Any, card: int = 0) -> None:
        super().__init__(torch)
        self.card = int(card)
        self.device = f"cuda:{self.card}"
        #: Whether PyTorch's peak statistics were reset as the last run alone began (`reset_peak`).
        self._peak_from_reset = False

    def unavailable(self) -> Optional[str]:
        if not sys.platform.startswith("linux"):
            return ("PyTorch's Metal backend (MPS) is not available here, and the pytorch engine runs builds on an "
                    "NVIDIA card on Linux only in this release")
        try:
            built_for = self.torch.version.cuda
            seen = bool(built_for) and bool(self.torch.cuda.is_available())
        except Exception:  # noqa: BLE001 — said as not seen
            built_for, seen = None, False
        if not built_for:
            return "this PyTorch is not a CUDA build (torch.version.cuda is not set): it runs no build on a card"
        if not seen:
            return (f"PyTorch (CUDA {built_for}) sees no NVIDIA card here (torch.cuda.is_available() is false): the "
                    "driver does not run it, or the agent's environment hides the card (CUDA_VISIBLE_DEVICES)")
        found = self.capability()
        if found is None:
            return "the NVIDIA card's compute capability could not be read: no build is run on it"
        if found < MIN_CAPABILITY:
            return (f"the NVIDIA card has compute capability {found[0]}.{found[1]}; PyTorch's CUDA here runs on "
                    f"{MIN_CAPABILITY[0]}.{MIN_CAPABILITY[1]} or higher")
        try:
            arches = list(self.torch.cuda.get_arch_list())
        except Exception:  # noqa: BLE001 — unread: the install's own check ran a kernel on the card
            arches = None
        if arches is not None and not runs_on(arches, found):
            return (f"this PyTorch has no kernels for the NVIDIA card's compute capability {found[0]}.{found[1]} "
                    f"(it is built for {', '.join(arches) or 'no card it names'}): no build is run on it")
        return None

    def capability(self) -> Optional[tuple[int, int]]:
        try:
            major, minor = self.torch.cuda.get_device_capability(self.card)
            return int(major), int(minor)
        except Exception:  # noqa: BLE001 — unread
            return None

    def _memory(self) -> Optional[tuple[int, int]]:
        """The card's free and total memory, read now — None where they cannot be."""
        try:
            free, total = self.torch.cuda.mem_get_info(self.card)
            return int(free), int(total)
        except Exception:  # noqa: BLE001 — unread
            return None

    def budget(self) -> Optional[int]:
        """The card's whole memory: the budget on a card (D215 (1))."""
        read = self._memory()
        return read[1] if read else None

    def total(self) -> Optional[int]:
        return self.budget()

    def available(self) -> Optional[int]:
        """The card's free memory now. It already leaves out what this process holds on the card —
        its builds and PyTorch's cache, and of a build loading only what it has allocated so far — so
        nothing is taken off it, as D251 takes a Mac's builds off the figure macOS counts free."""
        read = self._memory()
        return read[0] if read else None

    def hold_to_budget(self, reserve: int = 0) -> None:
        """PyTorch's own limit at the card's memory less the owner's reserve (D219 (3) on a card), so
        a load the check let through and that grows past it fails rather than takes the reserve."""
        total = self.total()
        if not total:
            log.warning("PyTorch's memory limit could not be set: the card's memory could not be read")
            return
        try:
            self.torch.cuda.set_per_process_memory_fraction(max(0.0, min(1.0, (total - int(reserve)) / total)),
                                                            self.card)
        except Exception as exc:  # noqa: BLE001 — the server's own check still holds
            log.warning("PyTorch's memory limit could not be set: %s", exc)

    def allocated(self) -> Optional[int]:
        """What PyTorch holds on the card now, its cache included, after a synchronize."""
        try:
            self.torch.cuda.synchronize(self.card)
            return int(self.torch.cuda.memory_reserved(self.card))
        except Exception:  # noqa: BLE001 — unknown: the plan's figure stands for what it holds
            return None

    def reset_peak(self) -> None:
        """A load or a request begins alone on the card: PyTorch's peak starts again from what it
        holds now, so `peak` at the run's end is that run's (D295 (2))."""
        try:
            self.torch.cuda.reset_peak_memory_stats(self.card)
            self._peak_from_reset = True
        except Exception:  # noqa: BLE001 — then `peak` is what is held at the end, as before
            self._peak_from_reset = False

    def forget_peak(self) -> None:
        """A load or a request begins beside another: no run's peak is kept from here until one begins
        alone again, so `peak` is what is held now — never a peak since an older run's reset."""
        self._peak_from_reset = False

    def peak(self) -> Optional[int]:
        """The most PyTorch reserved on the card since `reset_peak`, after a synchronize — never below
        what it holds now. Not the reserved figure at the run's end: where an allocation meets
        PyTorch's limit or the card's end, the caching allocator frees its cache and tries again, so
        that figure falls below the peak exactly when memory is tight. What is held now where no reset
        was made: a peak since the process began would be no run's."""
        if not self._peak_from_reset:
            return self.allocated()
        try:
            self.torch.cuda.synchronize(self.card)
            return max(int(self.torch.cuda.max_memory_reserved(self.card)),
                       int(self.torch.cuda.memory_reserved(self.card)))
        except Exception:  # noqa: BLE001 — unknown: not measured
            return None

    def release(self) -> None:
        gc.collect()
        try:
            self.torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def refusal(self, entry: dict[str, Any]) -> Optional[str]:
        """A bfloat16 build on a card below compute capability 8.0, which has no bfloat16 of its own."""
        found = self.capability()
        if entry.get("dtype") == "bfloat16" and found is not None and found < BFLOAT16_CAPABILITY:
            return (f"bfloat16 is not run on this card: it has compute capability {found[0]}.{found[1]}, and a card "
                    f"below {BFLOAT16_CAPABILITY[0]}.{BFLOAT16_CAPABILITY[1]} has no bfloat16 of its own — serve "
                    "the build in float16 or float32 here")
        return None

    def dtype(self, name: str) -> Any:
        refused = self.refusal({"dtype": name})
        if refused is not None:
            raise ModelFault(refused)
        return super().dtype(name)


class RocmRuntime(CudaRuntime):
    """PyTorch on an AMD card (ROCm, D335), through the same `torch.cuda` interface — HIP
    answers it, and `cuda:0` is HIP's first card. The agent does not pin the process to a card: it
    runs on the one HIP puts first of those the owner leaves it. Memory is read and held as on an
    NVIDIA card. An AMD card has no compute capability: what is checked is its LLVM target among
    those this PyTorch is built for; and every card ROCm supports runs bfloat16, so none is refused
    it."""

    def unavailable(self) -> Optional[str]:
        if not sys.platform.startswith("linux"):
            return "PyTorch's ROCm runs builds on an AMD card on Linux only"
        try:
            built_with = getattr(self.torch.version, "hip", None)
            seen = bool(built_with) and bool(self.torch.cuda.is_available())
        except Exception:  # noqa: BLE001 — said as not seen
            built_with, seen = None, False
        if not built_with:
            return "this PyTorch is not a ROCm build (torch.version.hip is not set): it runs no build on an AMD card"
        if not seen:
            return (f"PyTorch (HIP {built_with}) sees no AMD card here (torch.cuda.is_available() is false): the "
                    "amdgpu driver does not run it, or the agent's environment hides the card (HIP_VISIBLE_DEVICES, "
                    "ROCR_VISIBLE_DEVICES), or this process may not open /dev/kfd and the card's render node")
        target = self.target()
        if target is None:
            return "the AMD card's LLVM target could not be read: no build is run on it"
        try:
            arches = {str(arch).split(":")[0] for arch in self.torch.cuda.get_arch_list()}
        except Exception:  # noqa: BLE001 — unread: the install's own check ran a kernel on the card
            arches = None
        if arches is not None and target not in arches:
            return (f"this PyTorch has no kernels for the AMD card's LLVM target {target} (it is built for "
                    f"{', '.join(sorted(arches)) or 'no target it names'}): no build is run on it")
        return None

    def target(self) -> Optional[str]:
        """The card's LLVM target (`gfx942`), from what HIP names its architecture (`gfx942:sramecc+:xnack-`)."""
        try:
            name = str(self.torch.cuda.get_device_properties(self.card).gcnArchName).split(":")[0]
        except Exception:  # noqa: BLE001 — unread
            return None
        return name if re.fullmatch(r"gfx[0-9a-f]{3,5}", name) else None

    def capability(self) -> Optional[tuple[int, int]]:
        return None  # an NVIDIA card's measure, which an AMD card has none of

    def refusal(self, entry: dict[str, Any]) -> Optional[str]:
        return None


def runs_on(arches: Iterable[str], found: tuple[int, int]) -> bool:
    """Whether a PyTorch built for `arches` (`torch.cuda.get_arch_list()`) has kernels for a card of
    compute capability `found`: a binary for the same major at or below its minor (`sm_80` runs on
    8.6; one for a family, `sm_100f`, likewise; one for an architecture alone, `sm_90a`, on that
    one only), or code it compiles as it loads (`compute_80`) at or below it — the agent's own
    (`pytorch_install.runs_on`), held equal by a test."""
    for arch in arches:
        binary = re.fullmatch(r"sm_(\d+)(\d)([af]?)", arch)
        if binary and int(binary.group(1)) == found[0]:
            minor = int(binary.group(2))
            if minor == found[1] or (minor < found[1] and binary.group(3) != "a"):
                return True
        code = re.fullmatch(r"compute_(\d+)(\d)", arch)
        if code and (int(code.group(1)), int(code.group(2))) <= found:
            return True
    return False


def TorchRuntime(card: int = 0) -> Any:  # noqa: N802 — what the server runs builds with, as it was named
    """PyTorch's runtime here: MPS where an Apple-silicon Mac's Metal backend is available, else CUDA
    on one card, `card` (D295) — or ROCm's, where this PyTorch is a ROCm build (D335) —
    where none runs, the one whose `unavailable` says why: CUDA's or ROCm's on Linux, Metal's
    elsewhere."""
    import torch

    mps = MpsRuntime(torch)
    if mps.unavailable() is None:
        return mps
    cuda = (RocmRuntime if getattr(torch.version, "hip", None) else CudaRuntime)(torch, card)
    if cuda.unavailable() is None or sys.platform.startswith("linux"):
        return cuda
    return mps


def int8_layout_of(folder: str, names: Optional[Collection[str]] = None) -> dict[str, tuple[int, int]]:
    """The 8-bit weights a component's folder holds in GPM's format (D292), by name, each with its
    rows and columns — read from its safetensors files' headers with the standard library alone. An
    I8 weight that is not two-dimensional, or whose float32 scale of one value a row is not beside
    it in its file, is the build's fault; the agent refused such files before they loaded. Every
    safetensors file of the folder is read, or only those `names` names."""
    found: dict[str, tuple[int, int]] = {}
    for name in sorted(os.listdir(folder) if names is None else names):
        path = os.path.join(folder, name)
        if not name.endswith(".safetensors") or not os.path.isfile(path):
            continue
        with open(path, "rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if not 0 < length <= MAX_HEADER_BYTES:
                raise ModelFault(f"the header of {name} could not be read, so its 8-bit weights could not be found")
            try:
                header = json.loads(handle.read(length))
            except (ValueError, UnicodeDecodeError, RecursionError):
                raise ModelFault(f"the header of {name} could not be read, so its 8-bit weights could not be found") from None
        if not isinstance(header, dict):
            raise ModelFault(f"the header of {name} could not be read, so its 8-bit weights could not be found")
        for key, tensor in header.items():
            if key == "__metadata__" or not isinstance(tensor, dict) or tensor.get("dtype") != "I8" \
                    or not key.endswith(INT8_WEIGHT_SUFFIX):
                continue
            shape, scale = tensor.get("shape"), header.get(key + INT8_SCALE_SUFFIX)
            if not (isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape)) \
                    or not isinstance(scale, dict) or scale.get("dtype") != "F32" or scale.get("shape") != [shape[0]]:
                raise ModelFault(f"the 8-bit weight {key[:100]} is not in the engine's format (D292)")
            found[key] = (shape[0], shape[1])
    return found


def diffusers_weight_files(folder: str) -> list[str]:
    """The safetensors files a diffusers model of no variant loads from its folder, as diffusers
    chooses them: the shards its index names, where it has one, or else its one file of weights. A
    variant's files beside them (`*.fp16.safetensors`) are no part of it and are never read."""
    index_path = os.path.join(folder, DIFFUSERS_WEIGHTS_INDEX)
    what = os.path.basename(folder)
    if os.path.isfile(index_path):
        try:
            with open(index_path, encoding="utf-8") as handle:
                named = json.load(handle).get("weight_map")
        except (OSError, ValueError, AttributeError, RecursionError):
            named = None
        if not isinstance(named, dict) or not named or not all(isinstance(v, str) for v in named.values()):
            raise ModelFault(f"the shards' index of {what} names no shards")
        files = sorted(set(named.values()))
        for name in files:
            if os.path.basename(name) != name or not name.endswith(".safetensors") \
                    or not os.path.isfile(os.path.join(folder, name)):
                raise ModelFault(f"the shards' index of {what} names a file it does not hold")
        return files
    if os.path.isfile(os.path.join(folder, DIFFUSERS_WEIGHTS)):
        return [DIFFUSERS_WEIGHTS]
    raise ModelFault(f"{what} holds neither {DIFFUSERS_WEIGHTS} nor its shards' index")


def _int8_linear(torch: Any) -> Any:
    """GPM's 8-bit linear layer (D292), a class of this server's own code: its weight int8 and its
    scale float32, one value a row — both buffers, so nothing casts them as a model is moved — and
    its bias, where it has one, in the build's precision. Each call makes the weight the input's
    precision and scales it in place (the product at float32, written in that precision), runs the
    matmul and frees it: what a layer holds is a byte a weight, and what a call takes beside is one
    layer's weight in the input's precision."""

    class Int8Linear(torch.nn.Module):
        def __init__(self, in_features: int, out_features: int, bias: bool, dtype: Any) -> None:
            super().__init__()
            self.in_features, self.out_features = in_features, out_features
            self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8, device="meta"))
            self.register_buffer("weight_scale", torch.empty((out_features,), dtype=torch.float32, device="meta"))
            if bias:
                self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=dtype, device="meta"),
                                               requires_grad=False)
            else:
                self.register_parameter("bias", None)

        def forward(self, x: Any) -> Any:
            # A copy always — never the layer's own weight scaled in place, whatever it holds.
            weight = self.weight.to(x.dtype, copy=True)
            weight.mul_(self.weight_scale[:, None])
            return torch.nn.functional.linear(x, weight, self.bias)

        def extra_repr(self) -> str:
            return f"in_features={self.in_features}, out_features={self.out_features}, int8"

    return Int8Linear


def load_int8_model(model_class: Any, folder: str, dtype: Any, runtime: Any) -> Any:
    """One diffusers model of a build that says `quantized: int8` (D292), from its folder: its
    `config.json` read by its own class and the model built from it with no weights (on the meta
    device, by accelerate, which the engine's set holds), each linear layer its files hold 8-bit
    replaced by `Int8Linear`, and every tensor of its safetensors files read one at a time and put on
    the device — only the files diffusers would read (`diffusers_weight_files`), a tensor in two of
    them refused — floating ones in the build's precision, or in float32 where the model keeps a module
    so (its `_keep_in_fp32_modules`, as diffusers loads it); a scale in float32; anything else as
    stored. A tensor in its files the model does not have is passed over where its class says to
    pass it over (its `_keys_to_ignore_on_load_unexpected`, as diffusers loads it) and refused
    otherwise; refused too where one is not its shape, where one the model has is left out, or where
    an 8-bit weight is not one of its linear layers."""
    import accelerate
    import torch
    from safetensors import safe_open

    what = os.path.basename(folder)
    files = diffusers_weight_files(folder)
    layout = int8_layout_of(folder, files)
    if not layout:
        raise ModelFault(f"the files {what} loads from hold no 8-bit weight")
    config = model_class.load_config(folder, local_files_only=True)
    if isinstance(config, tuple):
        config = config[0]
    if not isinstance(config, dict) or config.get("_class_name") not in (None, model_class.__name__):
        raise ModelFault(f"the config of {what} names another class than the one checked")
    with accelerate.init_empty_weights():
        model = model_class.from_config(config)
    linear = _int8_linear(torch)
    for key, (rows, columns) in layout.items():
        parent_name, _, child = key[:-len(INT8_WEIGHT_SUFFIX)].rpartition(".")
        try:
            parent = model.get_submodule(parent_name) if parent_name else model
        except AttributeError:
            parent = None
        old = getattr(parent, child, None) if parent is not None else None
        if not isinstance(old, torch.nn.Linear) or (old.out_features, old.in_features) != (rows, columns):
            raise ModelFault(f"the 8-bit weight {key[:100]} is not one of the model's linear layers")
        setattr(parent, child, linear(columns, rows, old.bias is not None, dtype))
    keep = list(getattr(model_class, "_keep_in_fp32_modules", None) or ())
    ignored = [str(p) for p in getattr(model_class, "_keys_to_ignore_on_load_unexpected", None) or ()]
    own = model.state_dict(keep_vars=True)
    seen: set[str] = set()
    unexpected: list[str] = []
    with torch.no_grad():
        for name in files:
            with safe_open(os.path.join(folder, name), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key in seen:
                        raise ModelFault(f"{what}'s weights hold {key[:100]} twice")
                    target = own.get(key)
                    if target is None:
                        if not any(re.search(pattern, key) for pattern in ignored):
                            unexpected.append(key)
                        continue
                    tensor = handle.get_tensor(key)
                    if tuple(tensor.shape) != tuple(target.shape):
                        raise ModelFault(f"{what}'s weight {key[:100]} is not the shape the model's is")
                    if key in layout:
                        if tensor.dtype != torch.int8:
                            raise ModelFault(f"{what}'s 8-bit weight {key[:100]} is not int8 in its file")
                        made = tensor
                    elif key.endswith(INT8_SCALE_SUFFIX) and key[:-len(INT8_SCALE_SUFFIX)] in layout:
                        made = tensor.to(torch.float32)
                    elif torch.is_floating_point(tensor):
                        made = tensor.to(torch.float32 if any(m in key.split(".") for m in keep) else dtype)
                    else:
                        made = tensor
                    made = made.to(runtime.device)
                    module_name, _, leaf = key.rpartition(".")
                    module = model.get_submodule(module_name) if module_name else model
                    if leaf in module._parameters:
                        module._parameters[leaf] = torch.nn.Parameter(made, requires_grad=False)
                    else:
                        module._buffers[leaf] = made
                    seen.add(key)
                    del tensor, made
    if unexpected:
        raise ModelFault(f"{what}'s weights hold {len(unexpected)} the model does not have, {unexpected[0][:100]} first")
    missing = [key for key in own if key not in seen]
    if missing:
        raise ModelFault(f"{what}'s weights leave out {len(missing)} of the model's, {missing[0][:100]} first")
    left = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if left:
        raise ModelFault(f"{what} left {len(left)} of the model's tensors unloaded, {left[0][:100]} first")
    model.to(runtime.device)  # the buffers the model makes itself, not in its files, made on the processor
    model.eval()
    return model


def _holds_int8(folder: str, library: str) -> bool:
    """Whether a component's folder holds 8-bit weights (D292): a diffusers model's in the files its
    loader reads, so what is found is what loads; any other component's in any of its files, so an
    8-bit weight where none loads is refused, not passed over."""
    if library != "diffusers":
        return bool(int8_layout_of(folder))
    try:
        files = diffusers_weight_files(folder)
    except ModelFault:
        return False  # no weights of its own (a scheduler's folder): the pipeline loads it as before
    return bool(int8_layout_of(folder, files))


def missing_backends(diffusers: Any, index: dict[str, Any], find: Optional[Callable[[str], Any]] = None,
                     leave_out: Collection[str] = ()) -> list[str]:
    """Each diffusers class a pipeline's `model_index.json` names — but those in `leave_out`, never
    loaded — that this Python holds only as the library's stand-in: a class diffusers exports only
    beside packages it can import at a version it takes (its SDE schedulers beside torchsde), each
    said with what it needs — those of them not found here first — so the build is refused before
    any weights are read, not at the class's load (D356)."""
    import importlib.util

    find = find or importlib.util.find_spec
    said = []
    for key, value in sorted(index.items()):
        if (key.startswith("_") or key in leave_out or not isinstance(value, list) or len(value) != 2
                or value[0] != "diffusers"):
            continue
        found = getattr(diffusers, value[1], None) if isinstance(value[1], str) else None
        backends = getattr(found, "_backends", None) if type(found).__name__ == "DummyObject" else None
        if not isinstance(backends, (list, tuple)):
            continue
        names = [str(name) for name in backends]
        lacking = [name for name in names if find(name) is None]
        said.append(f"{value[1]} needs {', '.join(lacking or names)}, not importable here or too old")
    return said


def empty_brownian_query(start: float, end: float, tol: float, ta: Any, tb: Any) -> bool:
    """Whether an increment asked of a torchsde Brownian tree for `ta` to `tb` is over no time at all
    once the times are held to the tree's interval `start`..`end` and rounded to its tolerance — as
    torchsde holds and rounds them, but only after its own check for an empty interval. Such an
    increment is zero; torchsde 0.2.6 instead halves toward the point for ever (`RecursionError`)
    where the unrounded times differ: an SDE scheduler's last step asks from sigma 0 to its least
    sigma, which a 32-bit float can hold a hair above the tree's start (D356). Times given in
    the wrong order are never called empty here: they are left to torchsde."""
    if float(ta) > float(tb):
        return False
    digits = -int(math.log10(tol)) if tol > 0 else None

    def held(t: Any) -> float:
        t = min(max(float(t), start), end)
        return round(t, digits) if digits is not None else t

    return held(ta) >= held(tb)


def mend_brownian_interval() -> None:
    """Make torchsde's `BrownianInterval` answer zero for an increment `ta`..`tb` over no time once
    held and rounded (`empty_brownian_query`), in a tree halved at its midpoints (`halfway_tree`, as
    diffusers' SDE schedulers make theirs, whose samples depend on their seed alone) — every other
    query, and every query of any other tree, left to torchsde unchanged, so the noise is the same
    wherever it did not fail. Done once, where torchsde imports: diffusers' SDE schedulers draw their
    noise from it, whichever model names them. torchsde's warnings for a time outside its tree are
    not said for the queries answered here."""
    import importlib.util

    if importlib.util.find_spec("torchsde") is None:
        return
    try:
        import torch
        import torchsde
    except ImportError:
        return
    interval = torchsde.BrownianInterval
    if getattr(interval.__call__, "_gpm_mended", False):
        return
    original = interval.__call__

    def call(self: Any, ta: Any, tb: Any = None, return_U: bool = False, return_A: bool = False) -> Any:  # noqa: N803 - torchsde's names
        start, end, tol = getattr(self, "_start", None), getattr(self, "_end", None), getattr(self, "_tol", None)
        if (tb is not None and not return_U and not return_A and getattr(self, "_halfway_tree", False) is True
                and isinstance(start, float) and isinstance(end, float) and isinstance(tol, (int, float))
                and empty_brownian_query(start, end, float(tol), ta, tb)):
            return torch.zeros(self.shape, dtype=self.dtype, device=self.device)
        return original(self, ta, tb, return_U=return_U, return_A=return_A)

    call._gpm_mended = True  # type: ignore[attr-defined]
    call.__wrapped_original__ = original  # type: ignore[attr-defined]
    interval.__call__ = call


def load_pipeline(entry: dict[str, Any], runtime: Any, leave_out: Collection[str] = ()) -> Any:
    """A text-to-image build, loaded on the device by its own concrete classes only — those its plan
    names, which the agent found among what the libraries ship (D236) — without the
    components named in `leave_out`, which the pipeline is given as None (D235). A build that says
    `quantized: int8` has each diffusers model whose files hold 8-bit weights loaded first by
    `load_int8_model` and handed to the pipeline (D292)."""
    import diffusers
    import transformers

    name = entry["pipeline"]
    allowed = entry["classes"]
    if name not in allowed.get("pipelines", ()) or _NEVER.match(name) or not hasattr(diffusers, name):
        raise ModelFault(f"the pipeline class {name} is not one this task loads")
    path = entry["path"]
    with open(os.path.join(path, "model_index.json"), encoding="utf-8") as handle:
        index = json.load(handle)
    if index.get("_class_name") != name:
        raise ModelFault("model_index.json names another pipeline than the one checked")
    lacking = missing_backends(diffusers, index, leave_out=leave_out)
    if lacking:
        raise ModelFault(f"this engine's Python cannot load the build: {'; '.join(lacking)}")
    dtype = runtime.dtype(entry["dtype"])
    variant = entry.get("variant")
    quantized = entry.get("quantized")
    components: dict[str, Any] = {}
    for key, value in index.items():
        if key.startswith("_") or not isinstance(value, list) or len(value) != 2 or key in leave_out:
            continue
        folder = os.path.join(path, key)
        if (quantized and value[0] in ("diffusers", "transformers") and _IDENTIFIER.match(key)
                and os.path.isdir(folder) and _holds_int8(folder, value[0])):
            if value[0] != "diffusers":
                raise ModelFault(f"the component {key} holds 8-bit weights; only a diffusers model is loaded so (D292)")
            class_name = value[1]
            model_class = getattr(diffusers, class_name, None) if isinstance(class_name, str) else None
            if (class_name not in allowed.get("diffusers", ()) or _NEVER.match(class_name)
                    or not isinstance(model_class, type) or not issubclass(model_class, diffusers.ModelMixin)):
                raise ModelFault(f"the component class {class_name} is not a model this server loads 8-bit")
            components[key] = load_int8_model(model_class, folder, dtype, runtime)
            continue
        if value[0] != "transformers":
            continue
        class_name = value[1]
        if class_name not in allowed.get("transformers", ()) or _NEVER.match(class_name):
            raise ModelFault(f"the component class {class_name} is not one this task loads")
        model_class = getattr(transformers, class_name, None)
        if not isinstance(model_class, type) or not issubclass(model_class, transformers.PreTrainedModel):
            # A tokenizer or a processor — or a class transformers names otherwise now, which diffusers
            # maps itself: loaded by the pipeline, by the same listed class.
            continue
        components[key] = model_class.from_pretrained(
            os.path.join(path, key), dtype=dtype, use_safetensors=True, local_files_only=True,
            trust_remote_code=False, attn_implementation="sdpa", **({"variant": variant} if variant else {}))
    pipeline = getattr(diffusers, name).from_pretrained(
        path, torch_dtype=dtype, use_safetensors=True, local_files_only=True, trust_remote_code=False,
        **({"variant": variant} if variant else {}), **components, **{key: None for key in leave_out})
    pipeline.to(runtime.device)
    if hasattr(pipeline, "set_progress_bar_config"):
        pipeline.set_progress_bar_config(disable=True)
    if "vae" not in leave_out:
        pipeline.decodes_in_tiles = decode_in_tiles(entry, getattr(pipeline, "vae", None))
    return pipeline


def decode_in_tiles(entry: dict[str, Any], vae: Any) -> bool:
    """A clip's decoder set to decode in tiles (D338, D377): a lower peak for its
    pass, at the cost of faint seams. A clip's build that says nothing decodes in tiles wherever its
    decoder can, and whole where it cannot; one that says `true` and whose decoder cannot is the
    build's fault, never decoded whole instead; one that says `false` decodes whole. Whether it
    decodes in tiles."""
    said = entry.get("decode_in_tiles")
    if said is False:
        whole = getattr(vae, "disable_tiling", None)
        if callable(whole):
            whole()  # a decoder may tile unless told not to (D390)
        return False
    if said is None and entry.get("task") != TEXT_TO_VIDEO:
        return False
    tile = getattr(vae, "enable_tiling", None)
    if not callable(tile):
        if said:
            raise ModelFault("the build says its decoder decodes in tiles (decode_in_tiles), and its decoder cannot")
        return False
    tile()
    return True



def _encode_flux(pipeline: Any, prompt: str) -> dict[str, Any]:
    """Flux's prompt, encoded as its own pipeline encodes it, at its own longest sequence."""
    length = inspect.signature(type(pipeline).__call__).parameters["max_sequence_length"].default
    embeds, pooled, _ = pipeline.encode_prompt(prompt=prompt, prompt_2=None, max_sequence_length=length)
    return {"prompt_embeds": embeds, "pooled_prompt_embeds": pooled, "max_sequence_length": length}


def _encode_flux2_klein(pipeline: Any, prompt: str) -> dict[str, Any]:
    """FLUX.2 [klein]'s prompt, put in its chat template and encoded as its own pipeline encodes it,
    at its own longest sequence and from its own layers — and the empty prompt's too where the
    build is not distilled, since it guides with that one (D237)."""
    parameters = inspect.signature(type(pipeline).__call__).parameters
    length = parameters["max_sequence_length"].default
    layers = parameters["text_encoder_out_layers"].default
    embeds, _ = pipeline.encode_prompt(prompt=prompt, max_sequence_length=length, text_encoder_out_layers=layers)
    found = {"prompt_embeds": embeds, "max_sequence_length": length, "text_encoder_out_layers": layers}
    if not getattr(pipeline.config, "is_distilled", False):
        found["negative_prompt_embeds"], _ = pipeline.encode_prompt(
            prompt="", max_sequence_length=length, text_encoder_out_layers=layers)
    return found


def _encode_wan(pipeline: Any, prompt: str, negative_prompt: Optional[str] = None, guided: bool = True,
                length: Optional[int] = None) -> dict[str, Any]:
    """Wan's prompt, encoded as its own pipeline encodes it, at its own longest sequence (or
    `length`, a build's own where another pipeline encodes for it: D284) — and the negative
    prompt's too (the empty one where none is sent) where the clip is drawn with guidance, since
    the drawing half has no encoder to make it (D262)."""
    if length is None:
        length = inspect.signature(type(pipeline).__call__).parameters["max_sequence_length"].default
    embeds, negative = pipeline.encode_prompt(prompt=prompt, negative_prompt=negative_prompt,
                                              do_classifier_free_guidance=guided, max_sequence_length=length)
    found = {"prompt_embeds": embeds}
    if guided:
        found["negative_prompt_embeds"] = negative
    return found


def _unpadded(embeds: Any, mask: Any) -> Any:
    """One prompt's embeddings cut to its own tokens by its padding mask — as they are where the
    mask is None, nothing padded. Only a mask of one prompt whose tokens come first, then padding,
    is cut so; any other is the build's fault."""
    if mask is None:
        return embeds
    rows = mask.tolist()
    if len(rows) != 1 or not rows[0]:
        raise ModelFault("a prompt's padding mask is not of one prompt")
    row = [bool(kept) for kept in rows[0]]
    tokens = sum(row)
    if not tokens or not all(row[:tokens]):
        raise ModelFault("a prompt's padding mask is not its tokens first, then padding")
    return embeds[:, :tokens]


def _encode_kandinsky6(pipeline: Any, prompt: str, negative_prompt: Optional[str] = None,
                       guided: bool = True) -> dict[str, Any]:
    """Kandinsky 6's prompt, encoded as its own pipeline encodes it — Qwen2.5-VL's tokens in its
    chat template and CLIP's pooled embedding, at its own longest sequence — and the negative
    prompt's too (its own default where none is sent) where the clip is drawn with guidance (D297).
    Its call takes no padding mask with embeddings handed to it, so each is cut to its prompt's own
    tokens: in diffusers 0.43.0 the mask only hides the padding that follows them from every
    attention, and the text's positions count from its first token, so the drawing is the same."""
    length = inspect.signature(type(pipeline).__call__).parameters["max_sequence_length"].default
    embeds, pooled, mask, negative, negative_pooled, negative_mask = pipeline.encode_prompt(
        prompt=prompt, negative_prompt=negative_prompt, do_classifier_free_guidance=guided,
        max_sequence_length=length)
    found = {"prompt_embeds": _unpadded(embeds, mask), "pooled_prompt_embeds": pooled}
    if guided:
        found["negative_prompt_embeds"] = _unpadded(negative, negative_mask)
        found["negative_pooled_prompt_embeds"] = negative_pooled
    return found


#: Pipelines whose own prompt encoding the engine's set cannot run, and the pipeline of their family
#: that encodes for them (D284): read in diffusers 0.43.0, the first's `encode_prompt` and its text
#: step are the second's, copied ("Copied from" in the library's source), but its prompt cleaning
#: calls `ftfy` without checking it is there, which the engine's set does not carry; the second's
#: checks. The encoding pipeline is built from the build's own loaded text components — the same
#: tokenizer and encoder, nothing read from disk — at the build's own longest sequence. A build of
#: one is served in turns only, where every prompt goes through this; loaded whole, its own
#: pipeline would encode it.
ENCODED_BY: dict[str, str] = {"WanVACEPipeline": "WanPipeline"}


def _encoded_by(name: str) -> Callable[..., dict[str, Any]]:
    """How a build of a pipeline on `ENCODED_BY` encodes its prompts: by the pipeline `name`,
    built from the build's own components, with `name`'s encoding."""
    def encode(pipeline: Any, prompt: str, negative_prompt: Optional[str] = None, guided: bool = True) -> dict[str, Any]:
        length = inspect.signature(type(pipeline).__call__).parameters["max_sequence_length"].default
        return ENCODERS[name](picture_pipeline_of(pipeline, name), prompt, negative_prompt=negative_prompt,
                              guided=guided, length=length)

    return encode


#: How each pipeline that may be loaded in turns encodes a prompt apart from drawing (D235). Each
#: family is a decision; the task's `in_turns` list names no pipeline missing here, held by a test.
ENCODERS: dict[str, Callable[..., dict[str, Any]]] = {"FluxPipeline": _encode_flux,
                                                      "Flux2KleinPipeline": _encode_flux2_klein,
                                                      "WanPipeline": _encode_wan,
                                                      "WanImageToVideoPipeline": _encode_wan,
                                                      "Kandinsky6TI2VAPipeline": _encode_kandinsky6,
                                                      **{own: _encoded_by(by) for own, by in ENCODED_BY.items()}}

#: Text-to-video pipelines that draw what reference pictures show into a clip, and how many frames
#: of it each picture is drawn as (D284) — the task's `reference_pictures` list, held equal by a
#: test. Read in diffusers 0.43.0's `WanVACEPipeline`: each picture is placed on a white canvas of
#: the clip's size, VAE-encoded as one latent frame and put ahead of the clip's, and the latents are
#: made for `num_frames + pictures × vae_scale_factor_temporal` frames (4: its VAE halves time twice) — so a
#: clip with references is counted as one of that many more frames. Its call takes them as
#: `reference_images`.
CLIP_REFERENCES: dict[str, int] = {"WanVACEPipeline": 4}

#: Text-to-video pipelines whose family also starts a clip from a picture, and the pipeline that
#: does, built from the loaded one for such a clip (D282) — the task's `start_picture.built_from`,
#: held equal by a test. The agent's plan names one only for a build whose files are of a model that
#: takes a picture that way.
PICTURE_PIPELINES: dict[str, str] = {"WanPipeline": "WanImageToVideoPipeline"}

#: Text-to-video pipelines whose own call starts a clip from a picture or from none, and how many
#: frames of the clip's the picture is drawn as (D297) — the task's `start_picture.optional`, held
#: equal by a test. The agent's plan says `start_picture` only for a build whose files are of a model
#: that takes one. Read in diffusers 0.43.0's `Kandinsky6TI2VAPipeline`: the picture is VAE-encoded
#: as one latent frame and drawn after the clip's, held clean by a mask — so a clip from a picture is
#: counted as one of `vae_scale_factor_temporal` frames more (4: its VAE quarters time).
PICTURE_OR_NONE: dict[str, int] = {"Kandinsky6TI2VAPipeline": 4}

#: Text-to-video pipelines that make a clip's sound with its frames, and the attribute of the loaded
#: pipeline that says the rate of the sound it hands back (D297) — the task's `sound` list, held equal
#: by a test. Read in diffusers 0.43.0's `Kandinsky6TI2VAPipeline`: its call takes `frame_rate`, the
#: rate its frames are played at, which sets its sound's length, and hands back `audio`, one mono
#: waveform for each clip in [-1, 1] at `audio_sample_rate` — its audio VAE's, the rate its vocoder
#: makes. (LTX-2's pipelines say another rate than their vocoder makes — `audio_sampling_rate` is its
#: audio VAE's — which is why the attribute is each pipeline's own decision.)
CLIP_SOUND: dict[str, str] = {"Kandinsky6TI2VAPipeline": "audio_sample_rate"}
#: Modular pipelines that make a clip and its sound together (D390), as the text-to-video task's
#: `modular_clips` list names them (held equal by a test): the library's workflow for a clip from
#: words and for one from a picture; the steps of its blocks that encode the prompt, whose components
#: are the half loaded for it and freed; the steps that make the sound; the rate, frame counts, sides
#: and steps it draws at; and the frames a picture is drawn as. Read in diffusers 0.43.0's
#: `modular_pipelines/minimax_h3`: a count is rounded up to 17n + 5 — what its VAE decodes whole — and
#: held to 5 to 15 seconds at 24 a second; the steps are its schedule's points, the last with no pass;
#: a picture is one latent frame, encoded and drawn beside the clip's, of which 17 frames make five.
MODULAR_CLIPS: dict[str, dict[str, Any]] = {
    "MiniMaxH3ModularPipeline": {
        "workflows": {"text": "t2va", "picture": "fl2va"}, "text_steps": ["before_encode", "text_encoder"],
        "sound_steps": ["decode.audio"], "fps": 24, "frames": {"multiple_of": 17, "plus": 5, "min": 124, "max": 345},
        "side_multiple_of": 32, "least_steps": 2, "evaluations_less": 1, "picture_frames": 4},
}
#: Modular pipelines whose clip follows a speech track (D338), as the text-to-video task's
#: `speech_driven` list names them (held equal by a test): the rate a track is handed to the
#: pipeline at, one channel of floats from -1 to 1, and the frames it draws at a time — each chunk
#: on the card, the whole clip's frames handed back beside it.
SPEECH_DRIVEN: dict[str, dict[str, int]] = {
    "KandinskyS2VModularPipeline": {"rate": 16000, "chunk_frames": 125},
    "KandinskyS2VDistilledModularPipeline": {"rate": 16000, "chunk_frames": 125},
}
#: Where a speech-driven build's processor says the longest track its speech encoder hears: its
#: feature extractor's samples at its rate, in this file of its tokenizer's folder.
SPEECH_LIMIT_FILE = "processor_config.json"

def _unguided(entry: dict[str, Any]) -> bool:
    """Whether a clip's build is distilled to draw without guidance, as its plan says (D297): its
    model_index.json names a scheduler on its task's `unguided` list. It draws each clip at a
    guidance of 1, and is refused more, or a negative prompt, which it would never use."""
    return entry.get("task") == TEXT_TO_VIDEO and entry.get("unguided") is True


def decodes_in_tiles(build: Any) -> bool:
    """Whether a clip's build decodes in tiles (D338, D377): as its entry says where it
    says, else as its load found — false before it is loaded."""
    said = build.entry.get("decode_in_tiles")
    if isinstance(said, bool):
        return said
    return getattr(build.pipeline, "decodes_in_tiles", None) is True


def picture_pipeline_of(pipeline: Any, name: str) -> Any:
    """The pipeline `name`, built from a loaded one's own components and settings (D282): the very
    same modules, nothing read from disk and no memory more — as diffusers' own documentation builds
    one pipeline from another's `components`. Not by its `from_pipe`, whose last step casts the shared
    modules in place to one precision (float32 where none is said): the build held would change for
    every later clip, the modules its model keeps in float32 among them."""
    import diffusers

    made = getattr(diffusers, name, None) if _IDENTIFIER.match(name) and not _NEVER.match(name) else None
    if not isinstance(made, type):
        raise ModelFault(f"the pipeline class {name} is not one this server builds from a loaded build")
    components, config = dict(pipeline.components), dict(pipeline.config)
    given: dict[str, Any] = {}
    for key, parameter in inspect.signature(made.__init__).parameters.items():
        if key == "self" or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if key in components:
            given[key] = components[key]
        elif key in config:
            given[key] = config[key]
        elif parameter.default is parameter.empty:
            raise ModelFault(f"the build has no {key} for {name}")
    built = made(**given)
    if hasattr(built, "set_progress_bar_config"):
        built.set_progress_bar_config(disable=True)
    return built


def _index(entry: dict[str, Any]) -> dict[str, Any]:
    with open(os.path.join(entry["path"], "model_index.json"), encoding="utf-8") as handle:
        index = json.load(handle)
    return {key: value for key, value in index.items()
            if not key.startswith("_") and isinstance(value, list) and len(value) == 2 and value[0] is not None}


class InTurns:
    """A build too large for this machine whole, loaded in turns (D235): its image model is held;
    for each picture it is set aside, the text encoders are loaded, the prompt encoded and the
    encoders freed, and the image model is loaded again to draw. Its highest point is the larger
    of the two halves, never their sum."""

    def __init__(self, entry: dict[str, Any], runtime: Any, load: Callable[..., Any] = load_pipeline) -> None:
        if entry["pipeline"] not in ENCODERS:
            raise ModelFault(f"the pipeline class {entry['pipeline']} is not one this server loads in turns")
        self.entry, self.runtime, self.load = entry, runtime, load
        index = _index(entry)
        self.encoders = frozenset(entry["turns"])
        if not self.encoders or not self.encoders <= set(index):
            raise ModelFault("the plan names text encoders the build does not have")
        self.text, self.drawing = self._halves(index)
        #: The most the process held at any point of the last turn, and whether that turn is one to
        #: measure: it began with the image half held and ran to its end. The server takes both once
        #: (`taken`), so a later request that never ran a turn is not measured by this one's.
        self.reached = 0
        self.whole_turn = False
        self.image: Any = self.load(entry, runtime, leave_out=self.text)
        #: Whether its image half's decoder decodes in tiles, as its load found (D377).
        self.decodes_in_tiles = getattr(self.image, "decodes_in_tiles", None) is True
        #: The steps the pipeline draws in when a request names none: its own call's default.
        steps = inspect.signature(type(self.image).__call__).parameters.get("num_inference_steps")
        self.default_steps: Optional[int] = steps.default if steps is not None and isinstance(steps.default, int) else None

    def _halves(self, index: dict[str, Any]) -> tuple[frozenset[str], frozenset[str]]:
        """The text half's components, and the drawing half's that hold weights. The tokenizers
        go with the encoders; the image model's half has no use for them. The models that draw are
        set aside while the encoders run; a scheduler holds no weights."""
        text = self.encoders | {key for key, value in index.items() if value[0] == "transformers"}
        drawing = frozenset(key for key, value in index.items()
                            if value[0] == "diffusers" and not str(value[1]).endswith("Scheduler"))
        return frozenset(text), drawing

    def taken(self) -> Optional[int]:
        """The last turn's highest point, once — None where it is not one to measure."""
        reached, whole = self.reached, self.whole_turn
        self.reached, self.whole_turn = 0, False
        return reached if whole else None

    def _held(self) -> int:
        return int(self.runtime.allocated() or 0) if self.runtime is not None else 0

    def __call__(self, prompt: str, num_inference_steps: Optional[int] = None, width: Optional[int] = None,
                 height: Optional[int] = None, guidance_scale: Optional[float] = None, generator: Any = None,
                 callback_on_step_end: Any = None) -> Any:
        """A picture drawn by the image half from the encoded prompt — what the request did not say
        left to the pipeline's own defaults, as it would draw whole (D237)."""
        asked = {"num_inference_steps": num_inference_steps, "width": width, "height": height,
                 "guidance_scale": guidance_scale, "generator": generator,
                 "callback_on_step_end": callback_on_step_end}
        return self._turn(lambda encoders: ENCODERS[self.entry["pipeline"]](encoders, prompt), asked)

    def _turn(self, encode: Callable[[Any], dict[str, Any]], asked: dict[str, Any],
              drawer: Callable[[Any], Any] = lambda image: image) -> Any:
        """One turn: the image half set aside, the prompt encoded by the text half alone (`encode`),
        the text half freed, and the image half loaded again to draw from the embeddings with what
        was `asked` — what is None left to the pipeline's own defaults — by what `drawer` makes of it
        (the image half itself, or a pipeline built from it, D282)."""
        began_held = self.image is not None
        self.reached, self.whole_turn = self._held(), False
        self.image = None
        gc.collect()
        self.runtime.release()
        encoders = self.load(self.entry, self.runtime, leave_out=self.drawing)
        try:
            # Without autograd: an encoding that keeps its graph keeps the encoders' weights alive
            # through the drawing, and the two halves would be held at once.
            inference = getattr(self.runtime, "inference", None)
            with inference() if inference is not None else contextlib.nullcontext():
                embeds = encode(encoders)
            self.reached = max(self.reached, self._held())
        finally:
            del encoders
            gc.collect()
            self.runtime.release()
        try:
            self.image = self.load(self.entry, self.runtime, leave_out=self.text)
            answer = drawer(self.image)(**embeds, **{name: value for name, value in asked.items() if value is not None})
        finally:
            del embeds
        self.reached = max(self.reached, self._held())
        self.whole_turn = began_held
        return answer


class ClipInTurns(InTurns):
    """A clip's build, loaded in turns wherever both halves fit (D262): its text encoder is used
    once for a run of minutes or hours, and its memory is the frames'. As a picture's in turns
    (D235), but it takes a negative prompt (encoded with the prompt) and a picture to start from,
    and the image half keeps any other component the libraries' transformers make (an image
    processor), which the text half has no use for."""

    def _halves(self, index: dict[str, Any]) -> tuple[frozenset[str], frozenset[str]]:
        text = self.encoders | {key for key, value in index.items()
                                if value[0] == "transformers" and key.startswith("tokenizer")}
        drawing = frozenset(key for key, value in index.items()
                            if key not in text and not str(value[1]).endswith("Scheduler"))
        return frozenset(text), drawing

    def __call__(self, prompt: str, negative_prompt: Optional[str] = None, num_inference_steps: Optional[int] = None,
                 width: Optional[int] = None, height: Optional[int] = None, num_frames: Optional[int] = None,
                 guidance_scale: Optional[float] = None, generator: Any = None, image: Any = None,
                 callback_on_step_end: Any = None, output_type: Optional[str] = None,
                 reference_images: Any = None, frame_rate: Optional[float] = None,
                 sample_audio: Optional[bool] = None) -> Any:
        """A clip drawn by the image half from the encoded prompts. Guided unless the request says
        a guidance of 1 or less, as the pipeline itself is. Sent a picture, a build whose plan names a
        pipeline built from it to start from one draws with that pipeline, made from the image half
        just loaded (D282); its prompts are encoded as they always are. Reference pictures go to the
        image half with the rest (D284), and so does the frame rate of a build that makes sound (D297),
        and whether it makes it (`sample_audio`, D376)."""
        guided = guidance_scale is None or guidance_scale > 1
        encoding = ENCODERS[self.entry["pipeline"]]
        asked = {"num_inference_steps": num_inference_steps, "width": width, "height": height,
                 "num_frames": num_frames, "guidance_scale": guidance_scale, "generator": generator, "image": image,
                 "callback_on_step_end": callback_on_step_end, "output_type": output_type,
                 "reference_images": reference_images, "frame_rate": frame_rate, "sample_audio": sample_audio}
        built = self.entry.get("picture_pipeline") if image is not None else None
        return self._turn(lambda encoders: encoding(encoders, prompt, negative_prompt=negative_prompt, guided=guided),
                          asked, (lambda drawing: picture_pipeline_of(drawing, built)) if built else (lambda d: d))


class ClipFromPicture:
    """A clip from a picture on a clip's build loaded whole (D282), called as a pipeline is: its
    prompts encoded by the build's own pipeline, as in turns, and drawn from the embeddings by the
    pipeline built from it. Never by the picture pipeline's own encoding: diffusers 0.43.0's cleans
    the prompt with `ftfy`, unchecked, which the engine's set does not carry (found in review)."""

    def __init__(self, loaded: Any, entry: dict[str, Any], runtime: Any) -> None:
        if entry["pipeline"] not in ENCODERS:
            raise ModelFault(f"the pipeline class {entry['pipeline']} has no encoding of its own here")
        self.loaded, self.entry, self.runtime = loaded, entry, runtime
        steps = inspect.signature(type(loaded).__call__).parameters.get("num_inference_steps")
        #: The steps it draws in when a request names none: the build's own pipeline's default.
        self.default_steps: Optional[int] = steps.default if steps is not None and isinstance(steps.default, int) else None

    def __call__(self, prompt: str, negative_prompt: Optional[str] = None, num_inference_steps: Optional[int] = None,
                 width: Optional[int] = None, height: Optional[int] = None, num_frames: Optional[int] = None,
                 guidance_scale: Optional[float] = None, generator: Any = None, image: Any = None,
                 callback_on_step_end: Any = None, output_type: Optional[str] = None) -> Any:
        guided = guidance_scale is None or guidance_scale > 1
        inference = getattr(self.runtime, "inference", None)
        # Without autograd, as in turns: an encoding that kept its graph would keep it through the drawing.
        with inference() if inference is not None else contextlib.nullcontext():
            embeds = ENCODERS[self.entry["pipeline"]](self.loaded, prompt, negative_prompt=negative_prompt,
                                                       guided=guided)
        asked = {"num_inference_steps": num_inference_steps, "width": width, "height": height,
                 "num_frames": num_frames, "guidance_scale": guidance_scale, "generator": generator, "image": image,
                 "callback_on_step_end": callback_on_step_end, "output_type": output_type}
        drawing = picture_pipeline_of(self.loaded, self.entry["picture_pipeline"])
        return drawing(**embeds, **{name: value for name, value in asked.items() if value is not None})


#: The components a pipeline's model that denoises is held under, where it has no scheduler to
#: check its steps at (D310).
DENOISERS = ("transformer", "unet")


@contextlib.contextmanager
def _checked_steps(pipeline: Any, check: Optional[Callable[[int, Any], None]], scheduler_name: str = "scheduler",
                   denoisers: tuple[str, ...] = DENOISERS, said_if_none: bool = True) -> Iterator[None]:
    """For one call of a pipeline whose call takes no step callback (D310,
    D312): `check(index, timestep)` run once a step, so what it raises stops the
    run there. It is put on the pipeline's scheduler (`scheduler_name`), whose `step` the library's
    denoising loops call once a step by the pipeline's own component — before the step's latents are
    moved, after its pass of the model that denoises (twice a step for a scheduler of the second
    order). Where the pipeline holds no such scheduler, it runs before each pass of that model (a
    hook on the first of `denoisers` it holds), its index then counting passes. Either is set on this
    pipeline's own component alone and taken off however the call ends, so nothing of the request
    is left on it. The wrapped `step` is bound to its scheduler, so a deep copy the pipeline makes of
    it during the call (a second scheduler for its sound, as the library's do) steps itself, checked
    too. Unless `said_if_none` is false, a call that ends with no step checked — a pipeline with
    neither, or one whose loop steps another scheduler — is said in the log: its requests are stopped
    only at their end. What `check` raises leaves the pipeline as it was raised."""
    if check is None:
        yield
        return
    counted = itertools.count()
    checked = [0]

    def each(timestep: Any) -> None:
        checked[0] += 1
        check(next(counted), timestep)

    scheduler = getattr(pipeline, scheduler_name, None)
    if callable(getattr(scheduler, "step", None)) and hasattr(scheduler, "__dict__"):
        own = vars(scheduler).get("step")
        had = "step" in vars(scheduler)

        def step(this: Any, *args: Any, **kwargs: Any) -> Any:
            each(kwargs.get("timestep", args[1] if len(args) > 1 else None))
            return own(*args, **kwargs) if had else type(this).step(this, *args, **kwargs)

        # Its signature is the step's own: the library reads it to decide what to hand it — the
        # request's generator, `eta` — and would hand a `(*args, **kwargs)` neither, drawing a
        # seeded picture's noise from the process's own generator.
        wrapped = getattr(own, "__func__", None) if had else type(scheduler).step
        if wrapped is not None:
            step.__wrapped__ = wrapped  # type: ignore[attr-defined]
        scheduler.step = types.MethodType(step, scheduler)
        try:
            yield
        finally:
            if had:
                scheduler.step = own
            else:
                del scheduler.step
    else:
        denoiser = next((model for model in (getattr(pipeline, name, None) for name in denoisers)
                         if callable(getattr(model, "register_forward_pre_hook", None))), None)
        hook = denoiser.register_forward_pre_hook(lambda module, args: each(None)) if denoiser is not None else None
        try:
            yield
        finally:
            if hook is not None:
                hook.remove()
    if not checked[0] and said_if_none:
        log.warning("a call of %s ended with no step its server could check: a request to it is stopped only at "
                    "its end (D312)", type(pipeline).__name__)


def step_checked(pipeline: Any, accepts: Collection[str], kwargs: dict[str, Any],
                 on_step: Callable[[Optional[int]], None],
                 finish_queued: Callable[[], None] = lambda: None) -> contextlib.ExitStack:
    """The request's step check put on every stage of one call of `pipeline` (D312),
    by what its call takes — a rule, not a list of pipelines: its step callback
    (`callback_on_step_end`), else the library's older one (`callback`, asked every step), else at its
    scheduler's step (`_checked_steps`); and the first stage of a pipeline of two — its prior — by
    that stage's own callback (`prior_callback_on_step_end`), else at its `prior_scheduler`'s step where
    it holds one. `on_step(index)` is told each step of the main stage by its index where a callback
    gives it, and `on_step(None)` each step whose index is not known — the prior's, or one checked at
    a scheduler's step. Each is told once the step's work queued on the device is done
    (`finish_queued`, D311), so the step checked is the one the device is at. Its own callbacks go in
    `kwargs`; what it sets on the pipeline is undone when the stack it hands back is closed — the call
    is made inside it, entered at once — and at once where setting it fails part way."""
    def checked(index: Optional[int]) -> None:
        finish_queued()  # the step's work queued on the device: waited for, then checked (D311)
        on_step(index)

    with contextlib.ExitStack() as stack:
        _put_step_checks(stack, pipeline, accepts, kwargs, checked)
        return stack.pop_all()


def _put_step_checks(stack: contextlib.ExitStack, pipeline: Any, accepts: Collection[str], kwargs: dict[str, Any],
                     on_step: Callable[[Optional[int]], None]) -> None:
    if "callback_on_step_end" in accepts:
        def each_step(pipe: Any, index: int, timestep: Any, tensors: dict[str, Any]) -> dict[str, Any]:
            on_step(index)
            return tensors

        kwargs["callback_on_step_end"] = each_step
    elif "callback" in accepts:
        def each_older(index: int, timestep: Any, latents: Any) -> None:
            on_step(index)

        kwargs["callback"] = each_older
        if "callback_steps" in accepts:
            kwargs["callback_steps"] = 1
    else:
        # A scheduler steps twice a step where it is of the second order, and a copy the pipeline
        # makes of it steps too: its calls are no count of the steps, so none is told.
        stack.enter_context(_checked_steps(pipeline, lambda index, timestep: on_step(None)))
    if "prior_callback_on_step_end" in accepts:
        def each_prior(pipe: Any, index: int, timestep: Any, tensors: dict[str, Any]) -> dict[str, Any]:
            on_step(None)
            return tensors

        kwargs["prior_callback_on_step_end"] = each_prior
    elif getattr(pipeline, "prior_scheduler", None) is not None:
        # A prior its call did not run is no gap: its main stage is checked by its own rule.
        stack.enter_context(_checked_steps(pipeline, lambda index, timestep: on_step(None), "prior_scheduler", (),
                                           said_if_none=False))


class ModularDrawing:
    """A modular pipeline built for one build (D239), called as a pipeline is: what a request asks
    goes to the blocks by the name they take it by, and anything they do not take is refused. Its
    blocks call back after no step, so `callback_on_step_end` is called — as a pipeline's is, with
    no tensors to change — once a step by the pipeline's own scheduler, or before each pass of its
    model that denoises where it holds none (D310)."""

    def __init__(self, pipeline: Any, inputs: dict[str, Any], components: Optional[dict[str, Any]] = None) -> None:
        self.pipeline = pipeline
        #: The inputs its blocks take, each with its default.
        self.inputs = inputs
        #: The components loaded for it, by the names its plan gives them: one of them may also
        #: answer in words (D243).
        self.components: dict[str, Any] = components or {}
        steps = inputs.get("num_inference_steps")
        #: The steps it draws in when a request names none: its blocks' own default.
        self.default_steps: Optional[int] = steps if isinstance(steps, int) else None

    def __call__(self, prompt: str, num_inference_steps: Optional[int] = None, width: Optional[int] = None,
                 height: Optional[int] = None, guidance_scale: Optional[float] = None,
                 negative_prompt: Optional[str] = None, generator: Any = None, image: Any = None,
                 callback_on_step_end: Any = None) -> Any:
        asked = {"num_inference_steps": num_inference_steps, "width": width, "height": height,
                 "guidance_scale": guidance_scale, "negative_prompt": negative_prompt, "generator": generator,
                 "image": image}
        given = {name: value for name, value in asked.items() if value is not None}
        for name in given:
            if name not in self.inputs:
                raise BadInput(f"this build takes no {'reference pictures' if name == 'image' else name}")
        check = None if callback_on_step_end is None else (
            lambda index, timestep: callback_on_step_end(self.pipeline, index, timestep, {}))
        with _checked_steps(self.pipeline, check):
            images = self.pipeline(prompt=prompt, output="images", **given)
        return types.SimpleNamespace(images=list(images) if isinstance(images, (list, tuple)) else [images])


def load_modular(entry: dict[str, Any], runtime: Any) -> ModularDrawing:
    """A modular pipeline (D239): built from the blocks its plan names — the library's own for its
    pipeline class — without the steps that need another repository's components, and given its
    own components, each loaded here from its folder by its own class, from the local directory,
    safetensors only, no code."""
    blocks, pipeline, components = _modular_loaded(entry, runtime)
    inputs = {i.name: getattr(i, "default", None) for i in blocks.inputs if i.name}
    return ModularDrawing(pipeline, inputs, components)


def _modular_loaded(entry: dict[str, Any], runtime: Any) -> tuple[Any, Any, dict[str, Any]]:
    """A modular pipeline's blocks, the pipeline built from them on the device, and its components
    by name (D239) — `load_modular`'s work, shared with a speech-driven clip's (D338)."""
    blocks = _modular_blocks(entry)
    pipeline = blocks.init_pipeline()
    components = _modular_parts(entry, runtime)
    pipeline.update_components(**components)
    pipeline.to(runtime.device)
    return blocks, pipeline, components


def _modular_blocks(entry: dict[str, Any]) -> Any:
    """The blocks a modular build's plan names — the library's own for its pipeline class — without
    the steps the plan leaves out (D239)."""
    import diffusers
    from diffusers.modular_pipelines import ModularPipelineBlocks

    plan, name, allowed = entry["modular"], entry["pipeline"], entry["classes"]
    pipeline_class = getattr(diffusers, name, None)
    if name not in allowed.get("pipelines", ()) or _NEVER.match(name) or not isinstance(pipeline_class, type):
        raise ModelFault(f"the pipeline class {name} is not one this task loads")
    blocks_class = getattr(diffusers, plan["blocks"], None)
    if (not isinstance(blocks_class, type) or not issubclass(blocks_class, ModularPipelineBlocks)
            or getattr(pipeline_class, "default_blocks_name", None) != plan["blocks"]):
        raise ModelFault(f"the blocks {plan['blocks']} are not the ones {name} is built from")
    with open(os.path.join(entry["path"], "modular_model_index.json"), encoding="utf-8") as handle:
        index = json.load(handle)
    if index.get("_class_name") != name or index.get("_blocks_class_name") != plan["blocks"]:
        raise ModelFault("modular_model_index.json names another pipeline than the one checked")
    blocks = blocks_class()
    for step in plan["drop"]:
        if step not in blocks.sub_blocks:
            raise ModelFault(f"the plan leaves out a step the blocks do not have: {step}")
        blocks.sub_blocks.pop(step)
    return blocks


def _modular_parts(entry: dict[str, Any], runtime: Any, leave_out: Collection[str] = ()) -> dict[str, Any]:
    """A modular build's own components by name (D239), but those left out: each loaded from its
    folder by its own class, from the local directory, safetensors only, no code."""
    import diffusers
    import transformers

    allowed = entry["classes"]
    dtype = runtime.dtype(entry["dtype"])
    variant = entry.get("variant")
    components: dict[str, Any] = {}
    for key, (library, class_name, folder) in entry["modular"]["components"].items():
        if key in leave_out:
            continue
        if library not in ("diffusers", "transformers") or class_name not in allowed.get(library, ()) \
                or _NEVER.match(class_name) or not _IDENTIFIER.match(folder):
            raise ModelFault(f"the component class {class_name} is not one this task loads")
        model_class = getattr(diffusers if library == "diffusers" else transformers, class_name, None)
        if not isinstance(model_class, type):
            raise ModelFault(f"the component class {class_name} is not one this task loads")
        where = os.path.join(entry["path"], folder)
        if library == "transformers" and issubclass(model_class, transformers.PreTrainedModel):
            components[key] = model_class.from_pretrained(
                where, dtype=dtype, use_safetensors=True, local_files_only=True, trust_remote_code=False,
                attn_implementation="sdpa", **({"variant": variant} if variant else {}))
        elif library == "diffusers" and issubclass(model_class, diffusers.ModelMixin):
            components[key] = model_class.from_pretrained(
                where, torch_dtype=dtype, use_safetensors=True, local_files_only=True,
                **({"variant": variant} if variant else {}))
        else:  # a tokenizer, processor or scheduler: read from its files, no weights
            components[key] = model_class.from_pretrained(where, local_files_only=True, trust_remote_code=False)
    return components


class SpeechClip:
    """A speech-driven clip's build, loaded (D338): its modular pipeline, called with a
    picture and a speech track — one channel at its `rate` — and drawn `chunk_frames` at a time;
    and the longest track its speech encoder hears.
    Its blocks call back after no step, so a request is checked at its scheduler's step (D310)."""

    def __init__(self, pipeline: Any, inputs: dict[str, Any], components: dict[str, Any],
                 most_seconds: float, rate: int, chunk_frames: int) -> None:
        self.pipeline, self.inputs, self.components = pipeline, inputs, components
        self.most_seconds = most_seconds
        self.rate, self.chunk_frames = rate, chunk_frames
        #: Whether its decoder decodes in tiles, as its load found (D377).
        self.decodes_in_tiles = False
        steps = inputs.get("num_inference_steps")
        #: The steps it draws each chunk in when a request names none: its blocks' own default.
        self.default_steps: Optional[int] = steps if isinstance(steps, int) and not isinstance(steps, bool) else None

    def chunks(self, seconds: float, fps: int) -> int:
        """The chunks a track of `seconds` is drawn in at `fps`, as its pipeline plans them."""
        return max(1, math.ceil(round(seconds * fps / self.chunk_frames, 6)))

    def __call__(self, audio: Any, image: Any, check: Optional[Callable[[int, Any], None]] = None,
                 **asked: Any) -> Any:
        given = {name: value for name, value in asked.items() if value is not None}
        for name in given:
            if name not in self.inputs:
                raise BadInput(f"this build takes no {name}")
        with _checked_steps(self.pipeline, check):
            return self.pipeline(audio=audio, image=image, output="videos", output_type="np", **given)


def speech_limit(entry: dict[str, Any]) -> float:
    """The longest track a speech-driven build's speech encoder hears, in seconds, from its own
    processor's settings (D338): its feature extractor's samples at its rate. A build that
    does not say is the build's fault: a longer track would be cut by its encoder, unsaid."""
    folder = (entry["modular"]["components"].get("tokenizer") or [None, None, None])[2]
    try:
        with open(os.path.join(entry["path"], str(folder), SPEECH_LIMIT_FILE), encoding="utf-8") as handle:
            said = json.load(handle).get("feature_extractor") or {}
        samples, rate = said.get("n_samples"), said.get("sampling_rate")
    except (OSError, ValueError, AttributeError, TypeError):
        samples = rate = None
    if type(samples) is not int or type(rate) is not int or samples <= 0 or rate <= 0:
        raise ModelFault(f"the build's processor does not say the longest track it hears ({SPEECH_LIMIT_FILE}'s "
                         "feature_extractor n_samples and sampling_rate)")
    return samples / rate


def load_speech_clip(entry: dict[str, Any], runtime: Any) -> SpeechClip:
    """A speech-driven clip's build (D338): its modular pipeline loaded as a picture's is
    (D239), its decoder in tiles where it says so, and its speech encoder's limit read. Its clip's
    sound is never marked (the owner, 2026-12-11): speech the pool made carries its own mark (D266)."""
    driven = SPEECH_DRIVEN[entry["pipeline"]]
    most_seconds = speech_limit(entry)
    blocks, pipeline, components = _modular_loaded(entry, runtime)
    tiles = decode_in_tiles(entry, components.get("vae"))
    inputs = {i.name: getattr(i, "default", None) for i in blocks.inputs if i.name}
    clip = SpeechClip(pipeline, inputs, components, most_seconds, driven["rate"], driven["chunk_frames"])
    clip.decodes_in_tiles = tiles
    return clip


def drawn_frames(rule: dict[str, Any], frames: int) -> int:
    """The frames a modular clip's pipeline draws for a count asked (D390): the next count of its own
    — a multiple and a rest — and never fewer than its least."""
    counts = rule["frames"]
    return max(counts["min"], frames + (counts["plus"] - frames) % counts["multiple_of"])


def _not_drawn(rule: dict[str, Any], inputs: dict[str, Any]) -> Optional[str]:
    """Why a modular clip's pipeline cannot draw what is asked (D390), in words, or None. Asked before
    the build is loaded: its own refusal would come after its prompt was encoded."""
    counts, fps, sides = rule["frames"], rule["fps"], rule["side_multiple_of"]
    asked = int(inputs.get("fps") or CLIP_FPS)
    if asked != fps:
        return f"this build makes clips at {fps} frames a second only, not {asked}"
    least = counts["min"] - counts["multiple_of"] + 1
    if not least <= inputs["frames"] <= counts["max"]:
        return (f"this build makes clips of {least} to {counts['max']} frames ({least / fps:.1f} to "
                f"{counts['max'] / fps:.1f} s at {fps} a second), not {inputs['frames']}")
    if inputs["width"] % sides or inputs["height"] % sides:
        return f"this build's clips have sides a multiple of {sides}, not {inputs['width']}x{inputs['height']}"
    if inputs.get("steps") is not None and inputs["steps"] < rule["least_steps"]:
        return f"this build draws in no fewer than {rule['least_steps']} steps"
    return None


class ModularClipHalf:
    """One half of a modular clip's build, loaded (D390): the components of its text steps, or of the
    rest. Each request's pipeline is made of the library's own blocks for its workflow, the steps of
    this half alone, and these components: nothing is loaded for it."""

    def __init__(self, blocks: Any, components: dict[str, Any]) -> None:
        self.blocks, self.components = blocks, components
        #: Whether its decoder decodes in tiles, as its load found (D377).
        self.decodes_in_tiles = False
        #: The rate of the last clip's sound, as its pipeline handed it back.
        self.sampling_rate: Optional[int] = None

    def run(self, workflow: str, steps: Callable[[str], bool], output: Any = None, state: Any = None,
            check: Optional[Callable[[int, Any], None]] = None, **given: Any) -> Any:
        """The steps of a workflow that `steps` names, run from the state an earlier half left:
        what is given goes to the blocks that take it; one no block takes is refused, never dropped."""
        blocks = self.blocks.get_workflow(workflow)
        for name in list(blocks.sub_blocks):
            if not steps(name):
                blocks.sub_blocks.pop(name)
        if not blocks.sub_blocks:
            raise ModelFault(f"the library's workflow {workflow} has no step of this half")
        takes = {i.name for i in blocks.inputs if i.name}
        for name in given:
            if name not in takes:
                raise BadInput(f"this build takes no {name}")
        pipeline = blocks.init_pipeline()
        needs = {c.name for c in blocks.expected_components}
        pipeline.update_components(**{name: part for name, part in self.components.items() if name in needs})
        if hasattr(pipeline, "set_progress_bar_config"):
            pipeline.set_progress_bar_config(disable=True)
        with _checked_steps(pipeline, check):
            return pipeline(state=state, output=output, **given)


def load_modular_half(entry: dict[str, Any], runtime: Any, leave_out: Collection[str] = ()) -> ModularClipHalf:
    """A modular clip's components but those left out (D390), each put on the device as it is loaded,
    so the machine's own memory never holds the half whole."""
    half = ModularClipHalf(_modular_blocks(entry), {})
    kept = entry["modular"]["components"]
    for name in kept:
        if name in leave_out:
            continue
        part = _modular_parts(entry, runtime, leave_out=set(kept) - {name})[name]
        half.components[name] = part.to(runtime.device) if hasattr(part, "to") else part
    if "vae" in half.components:
        half.decodes_in_tiles = decode_in_tiles(entry, half.components["vae"])
    return half


class ModularClipInTurns(InTurns):
    """A modular pipeline that makes a clip and its sound together (D390), always in turns: its text
    steps' components are loaded for the prompt and freed, and the rest loaded again to draw — its
    highest point the larger half. What the text steps leave (the prompt encoded, the picture put on
    the clip's canvas) is the blocks' own state, handed to the steps after them. A count of frames
    its pipeline does not draw is drawn at the next it does, and cut to the frames asked."""

    def __init__(self, entry: dict[str, Any], runtime: Any, load: Callable[..., Any] = load_modular_half) -> None:
        self.entry, self.runtime, self.load = entry, runtime, load
        self.rule = MODULAR_CLIPS[entry["pipeline"]]
        parts = entry["modular"]["components"]
        self.encoders = frozenset(entry["turns"])
        self.text = frozenset(name for name, part in parts.items() if part[2] in self.encoders)
        self.drawing = frozenset(parts) - self.text
        if {parts[name][2] for name in self.text} != self.encoders or not self.drawing:
            raise ModelFault("the plan names text encoders the build does not have")
        self.reached = 0
        self.whole_turn = False
        self.image: Any = self.load(entry, runtime, leave_out=self.text)
        self.decodes_in_tiles = getattr(self.image, "decodes_in_tiles", None) is True
        steps = next((getattr(i, "default", None) for i in self.image.blocks.inputs
                      if i.name == "num_inference_steps"), None)
        self.default_steps: Optional[int] = steps if isinstance(steps, int) else None

    def evaluations(self, steps: int) -> int:
        """The passes of its model that `steps` are, which its progress counts."""
        return max(1, steps - self.rule["evaluations_less"])

    def __call__(self, prompt: str, num_inference_steps: Optional[int] = None, width: Optional[int] = None,
                 height: Optional[int] = None, num_frames: Optional[int] = None,
                 guidance_scale: Optional[float] = None, generator: Any = None, image: Any = None,
                 callback_on_step_end: Any = None, output_type: Optional[str] = None,
                 frame_rate: Optional[float] = None, sample_audio: Optional[bool] = None) -> Any:
        """A clip drawn from words, or from words and a picture. Its rate is its pipeline's own, held
        with the rest of what it can draw before it is loaded (`_not_drawn`), and it has no
        guidance to be given."""
        rule = self.rule
        workflow = rule["workflows"]["picture" if image is not None else "text"]
        silent = sample_audio is False
        canvas = {"image": image, "width": width, "height": height} if image is not None else {}
        check = None if callback_on_step_end is None else (
            lambda index, timestep: callback_on_step_end(self, index, timestep, {}))

        def text(step: str) -> bool:
            return step.split(".", 1)[0] in rule["text_steps"]

        def draws(step: str) -> bool:
            return not text(step) and not (silent and step in rule["sound_steps"])

        def drawer(half: Any) -> Callable[..., Any]:
            def draw(**given: Any) -> Any:
                output = ["videos"] if silent else ["videos", "audio", "sampling_rate"]
                made = half.run(workflow, draws, output=output, check=check, **given)
                half.sampling_rate = made.get("sampling_rate")
                frames = made["videos"][0]
                return types.SimpleNamespace(frames=[frames if num_frames is None else frames[:num_frames]],
                                             audio=made.get("audio"))
            return draw

        return self._turn(
            lambda half: {"state": half.run(workflow, text, prompt=prompt, **canvas)},
            {"num_inference_steps": num_inference_steps, "width": width, "height": height,
             "num_frames": None if num_frames is None else drawn_frames(rule, num_frames),
             "generator": generator, "output_type": output_type}, drawer)


def load_build(entry: dict[str, Any], runtime: Any) -> Any:
    """A build as its plan says: a modular pipeline (D239) — a speech-driven clip's among them
    (D338) — in turns where the agent planned it so (D235), else whole. torchsde's empty increments are
    mended first, for any build whose scheduler draws its noise from it (D356)."""
    mend_brownian_interval()
    if entry.get("task") == SPEECH_TASK:
        return load_speech(entry, runtime)
    if entry.get("task") == ENHANCE_TASK:
        return load_enhancer(entry, runtime)
    if entry.get("task") == CUTOUT_TASK:
        return load_cutter(entry, runtime)
    if entry.get("speech_driven"):
        return load_speech_clip(entry, runtime)
    if entry.get("modular") and entry.get("turns"):
        return ModularClipInTurns(entry, runtime)
    if entry.get("modular"):
        return load_modular(entry, runtime)
    if entry.get("turns"):
        return ClipInTurns(entry, runtime) if entry["task"] == TEXT_TO_VIDEO else InTurns(entry, runtime)
    return load_pipeline(entry, runtime)


def _device_waiter(runtime: Any) -> Callable[[], None]:
    """What a runner calls at a step's end, before the request's check: its runtime's wait for the work
    queued on the device (D311) — so the step checked is the step the device is at — or nothing where
    the runtime has none. Only there: a check that follows no work on the device (a clip's frame
    encoded from memory, a voice's stage) does not wait, for the wait is the whole device's, other
    builds' steps included."""
    wait = getattr(runtime, "finish_queued", None)
    return wait if callable(wait) else (lambda: None)


def text_to_image(pipeline: Any, inputs: dict[str, Any], runtime: Any, step: Callable[[], None]) -> dict[str, Any]:
    """One picture, as the task's shape says (D216 (4)): `step` is called after every step, and
    raises `Cancelled` to stop the run there."""
    accepts = inspect.signature(pipeline.__call__).parameters
    seed = inputs["seed"] if "seed" in inputs else random.randrange(2**31)
    kwargs: dict[str, Any] = {"prompt": inputs["prompt"], "generator": runtime.generator(seed)}
    for said, name in (("steps", "num_inference_steps"), ("width", "width"), ("height", "height"),
                       ("guidance", "guidance_scale"), ("negative_prompt", "negative_prompt")):
        if said in inputs:
            if name not in accepts:
                raise BadInput(f"this build takes no {said}")
            kwargs[name] = inputs[said]
    if inputs.get("images"):
        # Reference pictures (D242), under the one name the library's pipelines take them by.
        if "image" not in accepts:
            raise BadInput("this build takes no reference pictures")
        kwargs["image"] = list(inputs["images"])
    steps = kwargs.get("num_inference_steps")
    if steps is None and "num_inference_steps" in accepts:
        default = accepts["num_inference_steps"].default
        steps = default if isinstance(default, int) else getattr(pipeline, "default_steps", None)
    started = time.monotonic()
    with step_checked(pipeline, accepts, kwargs, lambda index: step(), _device_waiter(runtime)):
        image = pipeline(**kwargs).images[0]
    seconds = time.monotonic() - started
    out = io.BytesIO()
    image.save(out, format="PNG")
    return {"image": base64.b64encode(out.getvalue()).decode("ascii"), "seed": seed, "width": image.width,
            "height": image.height, "steps": steps, "seconds": round(seconds, 3)}


def answer_in_words(drawing: Any, entry: dict[str, Any], inputs: dict[str, Any], runtime: Any,
                    step: Callable[[], None]) -> dict[str, Any]:
    """An answer in words from the component of a loaded build that gives one (D243): the
    conversation put through its processor's own chat template, the pictures beside the words they
    came with, and generated from without sampling — the same answer to the same question. `step`
    is called after every token, and raises `Cancelled` to stop there."""
    spec = entry["answers"]
    components = getattr(drawing, "components", None) or {}
    model, processor = components.get(spec["model"]), components.get(spec["processor"])
    if model is None or processor is None:
        raise ModelFault("the build's answering component is not loaded")
    # A clip (D334): its frames as the processor's own sampling picks them, decoded by the
    # clip's reader, handed to its video processor with the times it writes them at; its sound
    # unread, and said to be.
    started = time.monotonic()
    clip_rule = clip_rule_of(entry) or {}
    videos, metadata, dropped = {}, [], []
    for at, m in enumerate(inputs["messages"]):
        if "video" in m:
            videos[at], read = clip_for_reader(processor, m["video"], clip_rule, step)
            metadata.append(read)
            if (m["video"].facts or {}).get("sound"):
                dropped.append("audio")
    messages = [{"role": m["role"], "content": [{"type": "image", "image": picture} for picture in m["images"]]
                 + ([{"type": "video", "video": videos[at]}] if at in videos else [])
                 + [{"type": "text", "text": m["content"]}]} for at, m in enumerate(inputs["messages"])]
    reading = {"processor_kwargs": {"video_metadata": metadata, "do_sample_frames": False}} if metadata else {}
    limit = int(inputs.get("max_tokens") or ANSWER_TOKENS)
    stopped: list[Cancelled] = []

    def after_each_token(*_: Any, **__: Any) -> bool:
        # No wait for the device's queue here (D311, D312): the library's generation
        # reads each token's stop flag back on the host — on a Mac one token late, so the host never
        # waits on the GPU — so the host is at most a token ahead, and a wait per token would undo
        # that overlap to stop one token sooner.
        try:
            step()
        except Cancelled as cancelled:
            stopped.append(cancelled)
            return True
        return False

    inference = getattr(runtime, "inference", None)
    with inference() if inference is not None else contextlib.nullcontext():
        try:
            encoded = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt", **reading)
        except Exception as exc:  # noqa: BLE001 — a conversation its template does not take is the caller's
            raise BadInput(f"this build's chat template does not take the conversation: {str(exc)[:200]}") from None
        asked = encoded["input_ids"].shape[1]
        if asked > ANSWER_PROMPT_TOKENS:
            raise BadInput(f"the conversation is {asked} tokens; this build answers one of {ANSWER_PROMPT_TOKENS} at most")
        encoded = encoded.to(model.device) if hasattr(encoded, "to") else encoded
        generated = model.generate(**encoded, max_new_tokens=limit, do_sample=False,
                                   stopping_criteria=_stopping(after_each_token))
    if stopped:
        raise stopped[0]
    new = generated[0][asked:]
    ends = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ends = set(ends if isinstance(ends, (list, tuple)) else [ends]) - {None}
    ended = len(new) > 0 and int(new[-1]) in ends  # it said it was done, on the limit or before it
    return {"text": processor.decode(new, skip_special_tokens=True).strip(), "prompt_tokens": int(asked),
            "completion_tokens": len(new), "stopped": "length" if len(new) >= limit and not ended else "stop",
            "seconds": round(time.monotonic() - started, 3), **({"dropped": dropped} if dropped else {})}


def _stopping(after_each_token: Callable[..., bool]) -> Any:
    """`after_each_token` as the library's own stopping criterion — or as it is, where the library
    is not there to make one (a stand-in for it)."""
    try:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
    except ImportError:
        return [after_each_token]

    class Each(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            return torch.full((input_ids.shape[0],), after_each_token(), dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([Each()])


def encoder_missing() -> Optional[str]:
    """Why this environment cannot encode a clip — PyAV not installed in it — or None. Found,
    never imported (D264)."""
    import importlib.util

    try:
        return None if importlib.util.find_spec("av") is not None else (
            "this engine's environment holds no video encoder (PyAV): a text-to-video build needs a PyTorch set "
            "that holds it (D264)")
    except (ImportError, ValueError):
        return "this engine's environment holds no video encoder (PyAV) that can be found (D264)"


def _frame_pixels(frame: Any, numpy: Any) -> Any:
    """One frame as the pipeline handed it back — a picture, or an array of height × width ×
    colours, floats from 0 to 1 or bytes — as an array of bytes, three colours."""
    if hasattr(frame, "convert"):
        return numpy.asarray(frame.convert("RGB"), dtype=numpy.uint8)
    array = numpy.asarray(frame)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise OutputFault("the pipeline's frames are not pictures of height × width × colours")
    if array.dtype == numpy.uint8:
        return numpy.ascontiguousarray(array[:, :, :3])
    return (numpy.clip(array[:, :, :3], 0.0, 1.0) * 255.0 + 0.5).astype(numpy.uint8)


def clip_sound(made: Any, rate: Any) -> tuple[Any, int]:
    """The sound a pipeline made with its clip (D297) — its output's `audio`, the first clip's: one
    waveform, or one or two channels of it — as float32 channels × samples within [-1, 1], and its
    rate, said by the loaded pipeline. Sound that is missing, of another shape, not all numbers, or at
    a rate past `CLIP_AUDIO_RATES` is the build's fault, never put in a clip."""
    import numpy

    audio = getattr(made, "audio", None)
    if audio is None or len(audio) < 1:
        raise OutputFault("the pipeline made no sound with its clip")
    first = audio[0]
    if hasattr(first, "detach"):  # a tensor: off the GPU, at 32 bits
        first = first.detach().float().cpu().numpy()
    samples = numpy.asarray(first, dtype=numpy.float32)
    if samples.ndim == 1:
        samples = samples[None, :]
    if samples.ndim != 2 or samples.shape[0] not in (1, 2) or samples.shape[1] < 1:
        raise OutputFault("the pipeline's sound is not one or two channels of samples")
    if not numpy.isfinite(samples).all():
        raise OutputFault("the pipeline's sound holds values that are not numbers")
    low, high = CLIP_AUDIO_RATES
    if isinstance(rate, bool) or not isinstance(rate, numbers.Integral) or not low <= int(rate) <= high:
        raise OutputFault(f"the pipeline says its sound's rate is not a whole number of samples a second from {low} "
                          f"to {high}")
    return numpy.ascontiguousarray(numpy.clip(samples, -1.0, 1.0)), int(rate)


def sound_rate(codec: str, rate: int) -> int:
    """The rate a clip's sound is encoded at by the sound encoder `codec`: its own where the encoder
    takes it, else the least rate above it the encoder takes (Opus: 48 kHz), else the encoder's most."""
    import av

    rates = sorted(av.Codec(codec, "w").audio_rates or ())
    if rates and rate not in rates:
        return next((r for r in rates if r > rate), rates[-1])
    return rate


def _sound_stream(container: Any, codec: str, rate: int, channels: int) -> Any:
    """The stream a clip's sound is encoded to, at `sound_rate`."""
    stream = container.add_stream(codec, rate=sound_rate(codec, rate))
    stream.layout = "mono" if channels == 1 else "stereo"
    stream.bit_rate = CLIP_AUDIO_BIT_RATE * channels
    return stream


def _feed_sound(container: Any, stream: Any, sound: tuple[Any, int], fed: int, until: int) -> int:
    """A clip's sound from sample `fed` to `until` into its stream, stamped at its own place from the
    clip's start; the encoder resamples it to its stream's rate and cuts it into its own frames.
    Fed after each frame, as far as the frames so far last, so the file holds sound and frames
    side by side however long the clip. The sample it got to."""
    from fractions import Fraction

    import av
    import numpy

    samples, rate = sound
    if until <= fed:
        return fed
    frame = av.AudioFrame.from_ndarray(numpy.ascontiguousarray(samples[:, fed:until]), format="fltp",
                                       layout="mono" if samples.shape[0] == 1 else "stereo")
    frame.sample_rate, frame.pts, frame.time_base = rate, fed, Fraction(1, rate)
    for packet in stream.encode(frame):
        container.mux(packet)
    return until


def encode_clip(frames: Any, fps: int, step: Callable[[], None], codec: str = CLIP_CODEC,
                sound: Optional[tuple[Any, int]] = None) -> tuple[bytes, str, int, int, int]:
    """A clip's frames encoded with PyAV, in this process (D264): the frames are what the pipeline
    made — no bytes from outside reach the encoder — written to a file of the server's own making
    (an MP4's index is moved to its front, which needs a file) and read back. `step` is called
    before each frame and raises `Cancelled` to stop there. With `sound` — the samples and rate
    `clip_sound` read — the clip carries it in a stream of its own, by its codec's sound encoder
    (D297): cut to its frames' length, never lengthened — a pipeline makes a little more than its
    frames last — and fed a frame's worth after each frame. The clip, its format, and its frames,
    width and height."""
    import av
    import numpy

    spec = CLIP_ENCODERS[codec]
    container_format = spec["format"]
    with tempfile.TemporaryDirectory(prefix="gpm-clip-") as folder:
        path = os.path.join(folder, f"clip.{container_format}")
        container = av.open(path, mode="w", format=container_format,
                            options=dict(CLIP_CONTAINER_OPTIONS.get(container_format, {})))
        count, width, height, finished, fed = 0, 0, 0, False, 0
        try:
            stream = heard = None
            for frame in frames:
                step()
                pixels = _frame_pixels(frame, numpy)
                if stream is None:
                    height, width = int(pixels.shape[0]), int(pixels.shape[1])
                    if width % 2 or height % 2:
                        raise OutputFault(f"the pipeline's frames are {width}x{height}; a clip's sides are even")
                    stream = container.add_stream(codec, rate=int(fps))
                    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
                    stream.options = dict(spec["options"])
                    if sound is not None:
                        # Every stream is added before the first packet, which writes the header.
                        heard = _sound_stream(container, spec["audio"], sound[1], int(sound[0].shape[0]))
                elif (int(pixels.shape[0]), int(pixels.shape[1])) != (height, width):
                    raise OutputFault("the pipeline's frames are not all one size")
                for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                    container.mux(packet)
                count += 1
                if heard is not None and sound is not None:
                    fed = _feed_sound(container, heard, sound, fed,
                                      min(int(sound[0].shape[1]), round(count * sound[1] / int(fps))))
            if stream is None:
                raise OutputFault("the pipeline made no frames")
            for packet in stream.encode():
                container.mux(packet)
            if heard is not None:
                for packet in heard.encode(None):
                    container.mux(packet)
            finished = True
        finally:
            if finished:
                container.close()
            else:
                with contextlib.suppress(Exception):  # a clip broken off: its file goes with the folder
                    container.close()
        size = os.path.getsize(path)
        if size > MOST_CLIP_BYTES:
            raise OutputFault(f"the clip came to {size / 1e6:.0f} MB, more than this server hands back")
        with open(path, "rb") as handle:
            clip = handle.read()
    return clip, container_format, count, width, height


def _drawing(pipeline: Any) -> Any:
    """The loaded pipeline that draws a clip: the build's own, or its image half in turns (D262)."""
    if isinstance(pipeline, InTurns):
        return pipeline.image
    if isinstance(pipeline, ClipFromPicture):
        return pipeline.loaded
    return pipeline


def speech_to_video(clip: SpeechClip, inputs: dict[str, Any], runtime: Any,
                    step: Callable[..., None]) -> dict[str, Any]:
    """A clip whose picture speaks a track (D338): the track held to its build's own limit
    before it is decoded — the longest its speech encoder hears, at the chunks it is drawn in — and
    to the frames asked; then decoded, one channel of it at the model's rate handed to the
    pipeline, and the track itself, at its own rate and channels and never marked, made the clip's
    sound, cut with its frames. `step(done, total)` is told each step of each chunk — its scheduler's
    step — and each frame encoded, and raises `Cancelled` to stop there."""
    import numpy

    track = inputs.get("audio")
    if not isinstance(track, SpeechTrack):
        raise BadInput("this build makes a picture speak: send `audio`, a speech track")
    if inputs.get("image") is None:
        raise BadInput("this build makes a picture speak: send `image`, the picture")
    if inputs.get("sound") is False:
        raise BadInput("this build's clip carries the speech track it follows: send no `sound: false`")
    fps = int(inputs.get("fps") or CLIP_FPS)
    chunks = clip.chunks(track.seconds, fps)
    if chunks * clip.chunk_frames / fps > clip.most_seconds + 1e-6:
        raise BadInput(f"audio is {track.seconds:.1f} s, drawn in {chunks} chunks of {clip.chunk_frames / fps:g} s; "
                       f"this build's speech encoder hears at most {clip.most_seconds:g} s")
    expected = math.ceil(round(track.seconds * fps, 6))
    if abs(int(inputs["frames"]) - expected) > 1:
        raise BadInput(f"frames is the speech track's length at {fps} frames a second: {expected}")
    guidance = inputs.get("guidance")
    if isinstance(guidance, (int, float)) and guidance > 1:
        raise BadInput("this build draws with its own guidance: send none")
    samples, rate = track.decode()
    mono = samples.mean(axis=0)
    heard = numpy.clip(mono if rate == clip.rate else resample(mono, rate, clip.rate), -1.0, 1.0).astype(numpy.float32)
    del mono
    # The clip's sound is the track as sent, never the model's, and never marked here (the owner,
    # 2026-12-11): speech the pool made carries its own mark (D266); an app's recording is its own.
    seed = inputs["seed"] if "seed" in inputs else random.randrange(2**31)
    steps = inputs.get("steps") or clip.default_steps
    total = steps * chunks if isinstance(steps, int) and steps > 0 else None
    asked = {"prompt": inputs.get("prompt"), "negative_prompt": inputs.get("negative_prompt"),
             "num_inference_steps": inputs.get("steps"), "width": inputs.get("width"), "height": inputs.get("height"),
             "fps": fps, "generator": runtime.generator(seed)}
    wait, done = _device_waiter(runtime), [0]

    def check(index: int, timestep: Any) -> None:
        wait()  # the step's work queued on the device: waited for, then checked (D311)
        done[0] += 1
        step(done[0], total)

    step(0, total)
    started = time.monotonic()
    videos = clip(heard, inputs["image"], check=check, **asked)
    del heard
    frames = videos[0]
    del videos
    made, container_format, count, width, height = encode_clip(frames, fps, step, sound=(samples, rate))
    del frames
    answer = {"video": base64.b64encode(made).decode("ascii"), "format": container_format, "frames": count,
              "fps": fps, "width": width, "height": height, "seed": seed, "steps": steps,
              "seconds": round(time.monotonic() - started, 3),
              "audio_rate": sound_rate(CLIP_ENCODERS[CLIP_CODEC]["audio"], rate),
              "audio_channels": int(samples.shape[0])}
    return answer


def text_to_video(pipeline: Any, inputs: dict[str, Any], runtime: Any, step: Callable[..., None],
                  sound: Optional[str] = None) -> dict[str, Any]:
    """One clip, as the task's shape says (D262): `step(done, total)` is called after every step —
    the streamed progress — and before each frame is encoded, and raises `Cancelled` to stop the
    run there. The pipeline's own pass that decodes its frames, after its last step, is not
    stopped. The frames are let go once encoded, before the clip is put in its answer. A build
    that makes sound — `sound` names its pipeline's attribute saying the rate (`CLIP_SOUND`) — is
    given the clip's frame rate, and its sound goes in the clip (D297); any other's `audio` is never
    read. Sent `sound: false` (D376), the clip has no sound stream: a pipeline whose call
    takes `sample_audio` is told false and makes none — its sound latents never drawn, its audio VAE
    and vocoder never run — and any other's sound is made and left out. A speech-driven build's
    clip is `speech_to_video`'s (D338); a speech track sent to any other is refused."""
    if isinstance(pipeline, SpeechClip):
        return speech_to_video(pipeline, inputs, runtime, step)
    if inputs.get("audio") is not None:
        raise BadInput("this build takes no speech track")
    accepts = inspect.signature(pipeline.__call__).parameters
    seed = inputs["seed"] if "seed" in inputs else random.randrange(2**31)
    fps = int(inputs.get("fps") or CLIP_FPS)
    kwargs: dict[str, Any] = {"prompt": inputs["prompt"], "generator": runtime.generator(seed)}
    silent = inputs.get("sound") is False
    if sound is not None:
        if "frame_rate" not in accepts:
            raise ModelFault("this build's pipeline makes sound but takes no frame rate to make it at")
        kwargs["frame_rate"] = float(fps)
        if silent and "sample_audio" in accepts:
            # Its own switch (diffusers 0.43.0's Kandinsky 6): no sound latents drawn beside the
            # frames, no audio VAE or vocoder run. Without one, its sound is made and left out.
            kwargs["sample_audio"] = False
    for said, name in (("steps", "num_inference_steps"), ("width", "width"), ("height", "height"),
                       ("frames", "num_frames"), ("guidance", "guidance_scale"), ("negative_prompt", "negative_prompt")):
        if said in inputs:
            if name not in accepts:
                raise BadInput(f"this build takes no {said}")
            kwargs[name] = inputs[said]
    if inputs.get("image") is not None:
        if "image" not in accepts:
            raise BadInput("this build takes no picture to start from")
        kwargs["image"] = inputs["image"]
    if inputs.get("images"):
        # Reference pictures to draw into the clip (D284), under the name the library's pipeline
        # takes them by — never an empty list, which it cannot read.
        if "reference_images" not in accepts:
            raise BadInput("this build takes no reference pictures")
        kwargs["reference_images"] = list(inputs["images"])
    if "output_type" in accepts:
        kwargs["output_type"] = "np"
    steps = kwargs.get("num_inference_steps")
    if steps is None and "num_inference_steps" in accepts:
        default = accepts["num_inference_steps"].default
        steps = default if isinstance(default, int) else getattr(pipeline, "default_steps", None)
    total = steps if isinstance(steps, int) and not isinstance(steps, bool) and steps > 0 else None
    if total is not None and hasattr(pipeline, "evaluations"):
        total = pipeline.evaluations(total)  # a schedule whose last point is no pass of the model (D390)
    step(0, total)
    started = time.monotonic()
    with step_checked(pipeline, accepts, kwargs, lambda index: step() if index is None else step(index + 1, total),
                      _device_waiter(runtime)):
        made = pipeline(**kwargs)
    frames = made.frames[0]
    heard = clip_sound(made, getattr(_drawing(pipeline), sound, None)) if sound is not None and not silent else None
    del made
    codec = CLIP_CODEC
    clip, container_format, count, width, height = encode_clip(frames, fps, step, codec=codec, sound=heard)
    del frames
    seconds = time.monotonic() - started
    answer = {"video": base64.b64encode(clip).decode("ascii"), "format": container_format, "frames": count, "fps": fps,
              "width": width, "height": height, "seed": seed, "steps": steps, "seconds": round(seconds, 3)}
    if heard is not None:
        answer.update({"audio_rate": sound_rate(CLIP_ENCODERS[codec]["audio"], heard[1]),
                       "audio_channels": int(heard[0].shape[0])})
    return answer


def _requires_picture(entry: dict[str, Any]) -> bool:
    """Whether a build starts every clip from a picture: its own pipeline does (D262). One that
    starts from a picture only by a pipeline built from it (D282), or whose own pipeline starts from
    a picture or none (D297), takes one or none."""
    return (bool(entry.get("start_picture")) and not entry.get("picture_pipeline")
            and entry.get("pipeline") not in PICTURE_OR_NONE and entry.get("pipeline") not in MODULAR_CLIPS)


def clip_options(entry: dict[str, Any]) -> dict[str, Any]:
    """What `text_to_video` is told of a build beside a clip's inputs: the attribute that says the
    rate of its sound, where its pipeline makes one (D297) — for a modular clip's, its half's (D390)."""
    if entry.get("modular") and entry.get("pipeline") in MODULAR_CLIPS:
        return {"sound": "sampling_rate"}
    sound = CLIP_SOUND.get(entry.get("pipeline")) if entry.get("task") == TEXT_TO_VIDEO else None
    return {"sound": sound} if sound is not None else {}


def warm_up_of(entry: dict[str, Any]) -> dict[str, Any]:
    """The made-up input a build is warmed up with: its task's, and for a pipeline that starts
    from a picture — which it requires — a plain one of the warm-up's size (D262). A build that
    takes a picture by a pipeline built from it is warmed up from words, by its own (D282). One that
    draws from reference pictures (D284) is warmed up with one plain reference of the warm-up's size:
    what only references take — each prepared, placed on its canvas and encoded — then runs once at
    load, where a failure says the build failed rather than the first job, for one more encoded frame.
    A build distilled to draw without guidance is warmed up at a guidance of 1, as it always draws (D297)."""
    inputs = WARM_UPS[entry["task"]]
    if _unguided(entry):
        inputs = {**inputs, "guidance": 1.0}
    clip = MODULAR_CLIPS.get(entry.get("pipeline")) if entry.get("modular") else None
    if clip is not None:
        # The least clip such a pipeline draws (D390).
        inputs = {**inputs, "frames": clip["frames"]["min"], "fps": clip["fps"], "steps": clip["least_steps"]}
    if _requires_picture(entry):
        from PIL import Image

        inputs = {**inputs, "image": Image.new("RGB", (inputs["width"], inputs["height"]), (255, 255, 255))}
    if entry.get("reference_pictures") and entry.get("pipeline") in CLIP_REFERENCES:
        from PIL import Image

        inputs = {**inputs, "images": [Image.new("RGB", (inputs["width"], inputs["height"]), (255, 255, 255))]}
    if entry.get("task") == ENHANCE_TASK:
        # An enhancement build (D359): a whole window of silence at 16 kHz, cleaned and
        # encoded — the most a request's window holds, so what the build is measured at loading is
        # the most a request takes.
        import numpy

        silence = SpeechTrack(wav_bytes(numpy.zeros(ENHANCE_WINDOW_SAMPLES, dtype=numpy.float32), 16_000), "audio",
                              "wav", ENHANCE_WINDOW_SAMPLES / 16_000, 16_000, 1)
        inputs = {**inputs, "audio": silence}
    if entry.get("task") == CUTOUT_TASK:
        # A cutout build (D386): a plain picture of the network's own size, its mask made — the
        # network runs at that size whatever a picture's, so what it is measured at loading is what
        # a request takes on the device.
        from PIL import Image

        inputs = {**inputs, "image": Image.new("RGB", (CUTOUT_SIZE, CUTOUT_SIZE), (255, 255, 255))}
    if entry.get("speech_driven"):
        # A speech-driven build (D338): a second of silence, at the model's own rate, as its
        # track — one chunk drawn, its sound encoded, as every clip of it is.
        import numpy

        rate = SPEECH_DRIVEN[entry["pipeline"]]["rate"]
        silence = SpeechTrack(wav_bytes(numpy.zeros(rate, dtype=numpy.float32), rate), "audio", "wav", 1.0, rate, 1)
        inputs = {**inputs, "audio": silence, "frames": inputs["fps"]}
        inputs.pop("prompt", None)  # its pipeline's own
    return inputs


# --- speech from text, by a model package (S24: D265 to D269) ---

#: The task a speech build is of: served on `SPEECH_PATH` alone, never on `/v1/predict` (D268).
SPEECH_TASK = "text-to-speech"
#: Where the pool's router asks a speech build, by its own translation of OpenAI's speech request.
SPEECH_PATH = "/v1/speech"
#: The voice a speech build speaks in where a request names neither a voice nor a sample.
DEFAULT_VOICE = "default"
#: How an answer may be encoded: what the engine's own libraries write — WAV by the standard
#: library, FLAC, MP3 and Ogg Opus by soundfile (libsndfile), and OpenAI's `pcm` — 24 kHz, 16-bit
#: little-endian samples with no header. Never AAC: nothing in the engine writes it (D269).
SPEECH_FORMATS = ("wav", "mp3", "opus", "flac", "pcm")
PCM_RATE = 24_000
#: soundfile's format and subtype for each kind it writes, in the samples' own channels.
_WRITTEN_AS = {"mp3": ("MP3", "MPEG_LAYER_III"), "opus": ("OGG", "OPUS"), "flac": ("FLAC", "PCM_16")}
#: The rate Opus is written at, its own: every Opus answer is at it (D347).
OPUS_RATE = 48_000

#: The most patches of speech VoxCPM2 generates for one request: 1 000 of 160 ms, 160 s — ample for
#: the task's 500 characters (about 40 s spoken), and a bound on a runaway generation, which the
#: package's own cap (six times its text's tokens) leaves at minutes for a long Hebrew text: the whole
#: output is decoded at once, so what a request takes grows with it.
VOXCPM2_MAX_LEN = 1000
#: The longest context a build's config may size its caches for: the package's own. The caches are
#: made from the config before any weight is read, so a larger figure would be memory no file checks.
VOXCPM2_MAX_CONTEXT = 8192

#: The rate AudioSeal's generator marks at (D266): an answer at another rate is marked by its
#: watermark computed at this one and brought back to the answer's rate.
WATERMARK_RATE = 16_000
#: The 16 bits every answer of a speech build carries in its watermark: "GP", the same on every
#: pool — what a detector reads to tell this framework's speech from another's.
WATERMARK_BITS = (0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0)
#: The fields of AudioSeal's generator configuration a watermark's config.json may give, and the
#: bounds that hold what it makes before any weight is read (a config past them is refused).
_SEANET_FIELDS = {"channels": (1, 1), "dimension": (1, 512), "n_filters": (1, 128), "n_residual_layers": (0, 4),
                  "kernel_size": (1, 15), "last_kernel_size": (1, 15), "residual_kernel_size": (1, 15),
                  "dilation_base": (1, 4), "compress": (1, 4), "lstm": (0, 4), "disable_norm_outer_blocks": (0, 8)}
_SEANET_WORDS = {"activation": ("ELU",), "norm": ("none",), "pad_mode": ("constant", "reflect", "replicate"),
                 "causal": (False, True), "true_skip": (False, True)}

#: Hebrew (D267, D275): the letters, and any mark written on them — vowel points, the shin and sin
#: dots, cantillation — but not the block's punctuation (maqaf U+05BE, paseq U+05C0, sof pasuq
#: U+05C3, nun hafukha U+05C6), which unpointed text is written with too. Each Hebrew word an app
#: wrote a mark on is read from its marks; every other word is given its vowels by the step (D279).
#: Either way it is then written in Latin letters (D275), handed to the model with no stress mark (D291).
_HEBREW_LETTER = re.compile("[\u05d0-\u05ea]")
_HEBREW_MARK = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")
#: What one of Phonikud's vowel classes may be: nothing, its word for a letter read as a vowel
#: (`<MAT_LECT>`, written as the letter alone), or up to three marks of the vowel-point block — never
#: its punctuation, so the step's text with its marks taken out is the text it was handed (D279).
_MAT_LECT = "<MAT_LECT>"
_VOWEL_CLASS = re.compile("^[ְ-ׇֽֿׁׂׅׄ]{0,3}$")
_SHIN_DOTS = ("ׁ", "ׂ")
#: The sizes a Hebrew step's model may be made in: Phonikud's own (a 24-layer BERT of 1 024 wide
#: over 2 048 characters). The model is made from its config before any weight is read.
_HEBREW_SIZES = {"vocab_size": 4096, "hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16,
                 "intermediate_size": 4096, "max_position_embeddings": 2048, "type_vocab_size": 2}


#: The marks Hebrew read aloud in Latin letters reads (D275), by their Unicode names.
_SHVA, _DAGESH, _SIN_DOT = "\u05b0", "\u05bc", "\u05c2"
_HOLAM, _HOLAM_FOR_VAV, _PATAH, _KAMATZ, _HATAF_KAMATZ = "\u05b9", "\u05ba", "\u05b7", "\u05b8", "\u05b3"
_SEGOL, _HIRIQ = "\u05b6", "\u05b4"
#: How a text is read aloud, marked as Phonikud's own package marks it (D275): ole (U+05AB) on the
#: letter whose vowel is stressed, meteg (U+05BD) on a letter whose shva is spoken. The Hebrew step
#: writes them from its model; an app that points its own text may write them too.
_STRESS, _SPOKEN_SHVA = "\u05ab", "\u05bd"

#: Hebrew read aloud in Latin letters (D275) — the whole table, in one place. Each vowel point's
#: vowel (qamats is "a", qamats qatan "o"); each letter's sound with no mark that changes it (alef
#: and ayin carry only their vowel; a vav or yud read as a vowel, and a word's last he, are rules of
#: `_word_in_latin`); the sound a dagesh gives (b, k, p — kaf with one, and qof, are both "k") and a
#: geresh (ג׳ ז׳ צ׳; ת׳ is "t").
_LATIN_VOWELS = {"\u05b1": "e", "\u05b2": "a", "\u05b3": "o", "\u05b4": "i", "\u05b5": "e", "\u05b6": "e",
                 "\u05b7": "a", "\u05b8": "a", "\u05b9": "o", "\u05ba": "o", "\u05bb": "u", "\u05c7": "o"}
_LATIN_LETTERS = {"א": "", "ב": "v", "ג": "g", "ד": "d", "ה": "h", "ו": "v", "ז": "z", "ח": "kh", "ט": "t",
                  "י": "y", "כ": "kh", "ך": "kh", "ל": "l", "מ": "m", "ם": "m", "נ": "n", "ן": "n", "ס": "s",
                  "ע": "", "פ": "f", "ף": "f", "צ": "ts", "ץ": "ts", "ק": "k", "ר": "r", "ש": "sh", "ת": "t"}
_LATIN_WITH_DAGESH = {"ב": "b", "כ": "k", "ך": "k", "פ": "p", "ף": "p"}
_LATIN_WITH_GERESH = {"ג": "j", "ז": "zh", "צ": "ch", "ץ": "ch"}
#: Hebrew punctuation between words, in its Latin form: maqaf a hyphen, sof pasuq a full stop, paseq
#: a comma, nun hafukha nothing, a geresh or gershayim no word holds an apostrophe or a quotation mark.
_LATIN_PUNCTUATION = str.maketrans({"\u05be": "-", "\u05c3": ".", "\u05c0": ",", "\u05c6": "", "\u05f3": "'",
                                    "\u05f4": '"'})
_ACUTE = str.maketrans("aeiou", "áéíóú")
#: A Hebrew word as the reading in Latin letters takes it: letters, each with its marks, a geresh
#: after a letter it changes (Hebrew's or an apostrophe; the letter's marks before it or after),
#: and gershayim between two letters.
_MARKS = "[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]*"
_HEBREW_WORD = re.compile(f"(?:(?:[גזצץת]{_MARKS}['\u05f3]{_MARKS}|[\u05d0-\u05ea]{_MARKS}(?:\u05f3{_MARKS})?)"
                          f"(?:[\"\u05f4](?=[\u05d0-\u05ea]))?)+")
_HEBREW_UNIT = re.compile(f"([\u05d0-\u05ea])({_MARKS})(['\u05f3]?)({_MARKS})")
#: Where Phonikud's package says a word's first shva is spoken when nothing marks it: under one of
#: these letters, or before a guttural (its `mark_vocal_shva`).
_SPOKEN_FIRST, _GUTTURAL = "למנרי", "אהע"
#: Each final letter's ordinary form: a shva under a letter before the same letter is spoken, the
#: second of the two written in either form (D286).
_FINAL_FORMS = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}
_BEGADKEFAT = "בגדכפת"
#: The endings after which a segol's yud is silent (D286): -ֶיךָ, -ֶיהָ, -ֶיהֶם, -ֶיהֶן.
_SEGOL_ENDINGS = frozenset({"ך", "ה", "הם", "הן"})
#: Words whose last vav, unmarked after an unmarked alef, is a consonant (D286): לָאו "lav", as in
#: לאו דווקא — where the plural -או of a verb (בָּאו "baú", מָצְאו "matsú") is "u".
_LAST_VAV_SAID = frozenset({"לאו"})


def _word_in_latin(word: str, predicted: bool, *, stress: bool = True) -> str:
    """One pointed Hebrew word read aloud in Latin letters, its stressed vowel with an acute accent
    (D275) — unless `stress` is false: what the speech model is handed carries no mark (D291). A
    shva is spoken where meteg marks it; under the first of two of the same letter, and
    as the second of two after a hiriq written without a yud (D286); and, in a text the step did
    not point (`predicted` false), where Phonikud's package says a word's first one is; any other
    shva is silent. The stress is where ole marks it — on that letter's vowel, else the next vowel, else
    the one before — and else the word's last syllable; a word of one syllable has no mark."""
    units = [(m.group(1), m.group(2) + m.group(4), bool(m.group(3))) for m in _HEBREW_UNIT.finditer(word)]
    n = len(units)
    points = [next((mark for mark in marks if mark in _LATIN_VOWELS), None) for _, marks, _ in units]
    # The pieces of the word, each [text, the letter it is of, kind]: a consonant "c"; a syllable's
    # vowel "v", which may be stressed; "e", a syllable's vowel never stressed (a spoken shva, a
    # patah genuvah's a); and "g", a vowel no syllable of its own (a diphthong's i).
    pieces: list[list[Any]] = []

    def spoken(at: int) -> bool:
        marks = units[at][1]
        if _SHVA not in marks:
            return False
        if _SPOKEN_SHVA in marks:
            return True
        if at < n - 1 and units[at][0] not in "וי" \
                and units[at][0] == _FINAL_FORMS.get(units[at + 1][0], units[at + 1][0]) \
                and not (units[at + 1][0] in _BEGADKEFAT and _DAGESH in units[at + 1][1]):
            # Under the first of two of the same letter (מְעַרְבְּבִים, "mearbevím"; D286) — but not
            # before a בגדכפ״ת with dagesh, which says the shva closes a syllable: one consonant
            # held (מַתְתִּי, "mattí").
            return True
        if 2 <= at < n - 1 and _SHVA in units[at - 1][1] and _SPOKEN_SHVA not in units[at - 1][1] \
                and _HIRIQ in units[at - 2][1]:
            # The second of two shvas inside a word, after a hiriq written without a yud (תִּשְׁמְעִי
            # "tishmeí", סִפְרְךָ "sifrekhá"; D286) — not every second shva: a loanword's cluster is
            # written so too, but a loanword writes its "i" with a yud (פִּינְגְּוִוין "pingvín") and
            # its "a" with patah (אַנְגְּלִית "anglít").
            return True
        return not predicted and at == 0 and (units[0][0] in _SPOKEN_FIRST or (n > 1 and units[1][0] in _GUTTURAL))

    def vowel(at: int) -> None:
        point = points[at]
        if point == _KAMATZ and at + 1 < n and _HATAF_KAMATZ in units[at + 1][1]:
            pieces.append(["o", at, "v"])  # qamats before hataf qamats is read "o"
        elif point is not None:
            pieces.append([_LATIN_VOWELS[point], at, "v"])
        elif spoken(at):
            pieces.append(["e", at, "e"])

    at = 0
    while at < n:
        letter, marks, geresh = units[at]
        point, last, dagesh = points[at], at == n - 1, _DAGESH in marks
        following = units[at + 1] if not last else None
        if letter == "ו":
            if _HOLAM_FOR_VAV in marks or (point == _HOLAM and (at == 0 or points[at - 1] is not None
                                                                 or _SHVA in units[at - 1][1])):
                pieces += [["v", at, "c"], ["o", at, "v"]]  # a vav that is a consonant before holam
            elif point == _HOLAM:
                pieces.append(["o", at, "v"])  # holam male: the vav is the vowel
            elif dagesh and point is None and _SHVA not in marks:
                pieces.append(["u", at, "v"])  # shuruk
            elif point is not None or _SHVA in marks:
                pieces.append(["v", at, "c"])
                if at == 0 and point is None:
                    pieces.append(["e", at, "e"])  # a word's first vav under shva: "and", spoken
                else:
                    vowel(at)
            elif following is not None and following[0] == "ו":
                # Two vavs, the first unmarked: one consonant "v", read with the second's vowel.
                pieces.append(["v", at, "c"])
                second = at + 1
                if points[second] is not None:
                    pieces.append([_LATIN_VOWELS[points[second]], second, "v"])
                elif _DAGESH in following[1] and _SHVA not in following[1]:
                    pieces.append(["u", second, "v"])
                elif spoken(second):
                    pieces.append(["e", second, "e"])
                at += 2
                continue
            elif following is None and at > 0 and points[at - 1] is None and _SHVA not in units[at - 1][1] \
                    and units[at - 1][0] not in "וי" and "".join(unit[0] for unit in units) not in _LAST_VAV_SAID:
                # A word's last vav, unmarked, after a letter with neither vowel nor shva: that
                # letter's "u", a shuruk the step left unmarked (הִתְפַּלְּלו, "hitpalelú"; בָּאו,
                # "baú"; D286) — but for the words listed whose vav is a consonant there (לָאו, "lav").
                pieces.append(["u", at, "v"])
            elif following is None:
                pieces.append(["v", at, "c"])  # a word's last vav, unmarked, after a vowel: a consonant
            # else: an unmarked vav inside a word is a letter read as a vowel the points left out
            at += 1
            continue
        if letter == "י" and point is None and _SHVA not in marks and not dagesh and at > 0:
            before = pieces[-1] if pieces else None
            if following is not None and following[0] == "ו" and (
                    points[at + 1] == _HOLAM or (_DAGESH in following[1] and points[at + 1] is None
                                                 and _SHVA not in following[1])):
                pieces.append(["y", at, "c"])  # before a vav read as a vowel (holam male, shuruk): "y"
            elif following is not None and units[at - 1][0] == "י" and (
                    points[at - 1] is not None or _DAGESH in units[at - 1][1]):
                pass  # the second yud of a pair inside a word, its consonant said by the first: silent
            elif before is None or before[2] in "ce":
                pieces.append(["i", at, "v"])  # a yud read as the vowel the points left out
            elif before[2] == "v" and before[0] != "i" and not (
                    before[0] == "a" and following is not None and following[0] == "ו" and at + 1 == n - 1
                    and not following[1]) and not (
                    points[at - 1] == _SEGOL and "".join(unit[0] for unit in units[at + 1:]) in _SEGOL_ENDINGS):
                pieces.append(["i", at, "g"])  # a diphthong: ei, ai, oi, ui — and a word's last yud
                # after a yud with a vowel (חַיַּי, "khayái")
            # else silent: after "i" (hiriq male), the yud of a word's last "-av" (qamats, yud, vav), or
            # a segol's yud before the endings -ךָ, -הָ, -הֶם (עָלֶיךָ "alékha", עָלֶיהָ "aléha")
            at += 1
            continue
        if letter == "ה" and last and point is None and not dagesh and _SHVA not in marks:
            break  # a word's last he, with no mapiq, is not heard
        if geresh and letter in _LATIN_WITH_GERESH:
            consonant = _LATIN_WITH_GERESH[letter]
        elif dagesh and letter in _LATIN_WITH_DAGESH:
            consonant = _LATIN_WITH_DAGESH[letter]
        elif letter == "ש":
            consonant = "s" if _SIN_DOT in marks else "sh"
        else:
            consonant = _LATIN_LETTERS[letter]
        if last and point == _PATAH and letter in "חעה" and any(piece[2] == "v" for piece in pieces):
            pieces.append(["a", at, "e"])  # patah genuvah: its vowel before its consonant
            if consonant:
                pieces.append([consonant, at, "c"])
            break
        if consonant:
            pieces.append([consonant, at, "c"])
        vowel(at)
        at += 1

    syllables = [piece for piece in pieces if piece[2] in "ve"]
    if stress and len(syllables) > 1:
        vowels = [(index, piece[1]) for index, piece in enumerate(pieces) if piece[2] == "v"]
        stressed = [index for index, (_, marks, _) in enumerate(units) if _STRESS in marks]
        target = None
        if stressed:
            owner = stressed[-1]
            target = next((index for index, of in vowels if of >= owner), None)
            if target is None:
                target = next((index for index, of in reversed(vowels) if of < owner), None)
        if target is None and vowels:
            target = vowels[-1][0]
        if target is not None:
            text = pieces[target][0]
            pieces[target][0] = text[0].translate(_ACUTE) + text[1:]
    return "".join(piece[0] for piece in pieces)


#: A text in pieces as it is read aloud: each Hebrew word with who pointed it — the Hebrew step
#: (True) or the app (False) — and the text between words (None).
Pieces = list[tuple[str, Optional[bool]]]


def _apart(text: str) -> tuple[str, list[str]]:
    """A text with its Hebrew marks taken out, and the marks written after each of its characters:
    `marks[i + 1]` after character `i`, and `marks[0]` any written before the first (which no
    letter carries). The text is the same characters either way, so whatever is told on the text
    without marks — its words — is told the same on any pointing of it."""
    bare: list[str] = []
    marks = [""]
    for character in text:
        if _HEBREW_MARK.match(character):
            marks[-1] += character
        else:
            bare.append(character)
            marks.append("")
    return "".join(bare), marks


def hebrew_words(text: str, vowels: Callable[[str], str]) -> Pieces:
    """The text's Hebrew words, each pointed by whoever pointed it (D279): a word the app wrote any
    mark on, as the app pointed it; every other word, as the step (`vowels`) pointed it. The step is
    run once, on the whole text with the app's marks taken out — so it reads each word in its
    sentence — and only where some word has no mark: a text the app pointed whole is not handed to
    it, and a text with no marks is handed to it as it is. Words are told on the text without marks
    — Hebrew letters with a geresh or gershayim inside them; a maqaf, punctuation, spaces, Latin
    letters and digits between words — so the app's words and the step's are the same, letter for
    letter. What lies between words is kept as the app wrote it."""
    bare, marks = _apart(text)
    words = [match.span() for match in _HEBREW_WORD.finditer(bare)]
    own = [any(marks[start + 1:end + 1]) for start, end in words]
    theirs = marks
    if not all(own):
        again, theirs = _apart(vowels(bare))
        if again != bare:
            raise OutputFault("the Hebrew step changed the text's letters, not only its marks")

    def written(start: int, end: int, source: list[str]) -> str:
        return "".join(bare[at] + source[at + 1] for at in range(start, end))

    pieces: Pieces = []
    at, lead = 0, marks[0]
    for (start, end), app in zip(words, own, strict=True):
        pieces.append((lead + written(at, start, marks), None))
        pieces.append((written(start, end, marks if app else theirs), not app))
        at, lead = end, ""
    pieces.append((lead + written(at, len(bare), marks), None))
    return [piece for piece in pieces if piece[0] or piece[1] is not None]


def hebrew_in_latin(text: str, predicted: bool) -> str:
    """A text pointed one way, whole, read aloud as Latin letters with stress (D275): `predicted`,
    by the Hebrew step, whose meteg says a spoken shva; else by an app. See `read_in_latin`."""
    pieces: Pieces = []
    at = 0
    for match in _HEBREW_WORD.finditer(text):
        pieces += [(text[at:match.start()], None), (match.group(0), predicted)]
        at = match.end()
    pieces.append((text[at:], None))
    return read_in_latin(pieces)


def read_in_latin(pieces: Pieces, *, stress: bool = True) -> str:
    """Hebrew read aloud as Latin letters with stress (D275): each pointed Hebrew word written as it
    is said — its stressed vowel with an acute accent, unless `stress` is false, as in what the
    speech model is handed (D291) — a word that begins a sentence with a capital, Hebrew
    punctuation in its Latin form, and everything else (spaces, punctuation, Latin words, digits)
    as it was: an app's own Latin keeps its accents either way. Each word is read by who pointed
    it: the step, whose meteg says a spoken shva; or the app, whose meteg says one, else Phonikud's
    rule for a word's first shva — and, for both, the two grammar rules of D286
    (`_word_in_latin`). A word of the app's with no marks at all is left as written."""
    text = "".join(piece for piece, _ in pieces)
    out: list[str] = []
    at = 0
    quoted = False  # an apostrophe opened a quotation that no apostrophe has closed yet
    ends = ""  # the last character said that a sentence's start is told by

    def between(gap: str, start: int) -> None:
        nonlocal quoted, ends
        for offset, character in enumerate(gap):
            if character == "'":
                # Opening where it starts the text or follows a space or bracket; else closing.
                where = start + offset
                quoted = where == 0 or text[where - 1].isspace() or text[where - 1] in "([«“‘\""
        said = gap.translate(_LATIN_PUNCTUATION)
        out.append(said)
        kept = said.rstrip(" \"'([«“‘")
        if kept:
            ends = kept[-1]

    for piece, predicted in pieces:
        start, at = at, at + len(piece)
        if predicted is None:
            between(piece, start)
            continue
        word, closing = piece, ""
        if quoted and word.endswith("'"):
            # A word's last apostrophe after ג ז צ ץ ת, inside a quotation an apostrophe opened, closes
            # it ('אֶרֶץ'), and is no geresh.
            word, closing, quoted = word[:-1], "'", False
        if not predicted and not _HEBREW_MARK.search(word):
            latin = word
        else:
            # A word that says nothing (a lone silent letter) is said as nothing, not as Hebrew.
            latin = _word_in_latin(word, predicted, stress=stress)
            if latin and ends in ("", ".", "!", "?", "…"):
                latin = latin[:1].upper() + latin[1:]
        out.append(latin + closing)
        if latin:
            ends = latin[-1]
    return "".join(out)


def _fill(torch: Any, model: Any, files: list[tuple[str, str]], strict: bool, what: str) -> None:
    """A model's own tensors filled from safetensors files, one tensor at a time — never a pickle,
    never a whole second copy: each file's tensors (named in the model by `prefix` and its own name)
    copied into place, refused where one is not the model's shape or any of the model's is left out;
    with `strict`, where a file holds one that is not the model's too."""
    from safetensors import safe_open

    own = model.state_dict()
    seen: set[str] = set()
    unexpected: list[str] = []
    with torch.no_grad():
        for path, prefix in files:
            with safe_open(path, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    target = own.get(prefix + key)
                    if target is None:
                        unexpected.append(prefix + key)
                        continue
                    tensor = handle.get_tensor(key)
                    if tuple(tensor.shape) != tuple(target.shape):
                        raise ModelFault(f"{what}'s weight {(prefix + key)[:100]} is not the shape the model's is")
                    target.copy_(tensor)
                    seen.add(prefix + key)
                    del tensor
    missing = [key for key in own if key not in seen]
    if missing:
        raise ModelFault(f"{what}'s weights leave out {len(missing)} of the model's, {missing[0][:100]} first")
    if unexpected and strict:
        raise ModelFault(f"{what}'s weights hold {len(unexpected)} the model does not have, {unexpected[0][:100]} first")
    if unexpected:
        log.warning("%s: %d weights in its files are not the model's, %s first", what, len(unexpected),
                    unexpected[0][:100])


def _config(path: str, what: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        raise ModelFault(f"{what}'s config.json could not be read") from None
    if not isinstance(config, dict):
        raise ModelFault(f"{what}'s config.json is not an object")
    return config


class VoxCPM2Speech:
    """A VoxCPM2 build, loaded, as the runner calls it: text in, samples and their rate out — in a
    voice from a sample (with its transcript, which helps), or in the model's own."""

    def __init__(self, model: Any, torch: Any) -> None:
        self.model, self.torch = model, torch

    def speak(self, text: str, sample_path: Optional[str], sample_text: Optional[str], seed: int,
              step: Optional[Callable[[], None]] = None) -> tuple[Any, int]:
        """`step` is called before each patch of speech the model generates — before each pass of
        its decoder of patches, which its generation loop runs once a patch and which calls back
        after none — and raises `Cancelled` to stop there (D312). The hook is on
        this build's own decoder for this call alone, taken off however it ends. It waits for no work
        queued on the device (D311): the loop reads each patch's stop flag back on the host, so the
        host is never more than a patch ahead."""
        hook = self.model.feat_decoder.register_forward_pre_hook(lambda module, args: step()) \
            if step is not None else None
        try:
            # The model draws its noise from PyTorch's own generator, seeded here for the request.
            self.torch.manual_seed(int(seed))
            cache = None
            if sample_path is not None:
                # With its transcript, the sample is both the voice and the speech the text continues
                # from — the package's best cloning; without, the voice alone.
                cache = self.model.build_prompt_cache(
                    prompt_text=sample_text, prompt_wav_path=sample_path if sample_text is not None else None,
                    reference_wav_path=sample_path)
            wav, _, _ = self.model.generate_with_prompt_cache(
                target_text=text, prompt_cache=cache, min_len=2, max_len=VOXCPM2_MAX_LEN, inference_timesteps=10,
                cfg_value=2.0, retry_badcase=True, retry_badcase_max_times=3, retry_badcase_ratio_threshold=6.0)
        finally:
            if hook is not None:
                hook.remove()
        return wav.squeeze(0).float().cpu().numpy(), int(self.model.sample_rate)


def load_voxcpm2(entry: dict[str, Any], runtime: Any) -> VoxCPM2Speech:
    """VoxCPM2 from a build's directory, by its own package's classes (D265): its config read as
    data and its context held to the package's own; its tokenizer by the concrete class the package
    names, local files only and no remote code; made on the device in float32; its weights read
    from the two safetensors files one tensor at a time into the model — never a pickle, never a
    download, never a second whole copy — and every weight the model has found in them."""
    path = entry["path"]
    if entry["dtype"] != "float32":
        # The package runs VoxCPM2 in float32 on the Mac's GPU (it says half precision drifts
        # there), and the model is made in float32 before any cast: a half-precision build would
        # need twice what it is counted at while it loads.
        raise ModelFault("a VoxCPM2 build loads in float32 on this release's engine; name dtype: float32")
    for name in ("config.json", "model.safetensors", "audiovae.safetensors"):
        if not os.path.isfile(os.path.join(path, name)):
            raise ModelFault(f"the build's directory has no {name}")
    import torch
    from transformers import LlamaTokenizerFast
    from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig
    from voxcpm.modules.audiovae import AudioVAEV2

    with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
        config = VoxCPMConfig.model_validate_json(handle.read())
    if not isinstance(config.max_length, int) or not 0 < config.max_length <= VOXCPM2_MAX_CONTEXT:
        raise ModelFault(f"the build's config sizes its context past the package's {VOXCPM2_MAX_CONTEXT}")
    config.dtype = "float32"
    tokenizer = LlamaTokenizerFast.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    # Made on the device, not the processor: the package makes it on the processor first and then
    # moves it, a second whole copy the server's figure (Metal's) would never see.
    with torch.device(runtime.device):
        audio_vae = AudioVAEV2(config=config.audio_vae_config) if config.audio_vae_config else AudioVAEV2()
        model = VoxCPM2Model(config, tokenizer, audio_vae, None, device=runtime.device)
    if model.config.dtype != "float32":
        raise ModelFault(f"the package made this build in {model.config.dtype}, not float32")
    _fill(torch, model, [(os.path.join(path, "model.safetensors"), ""),
                         (os.path.join(path, "audiovae.safetensors"), "audio_vae.")], strict=False, what=path)
    return VoxCPM2Speech(model.eval(), torch)


class Watermark:
    """AudioSeal's generator, loaded (D266): marks samples at any rate with `WATERMARK_BITS` — its
    watermark computed at `WATERMARK_RATE` and brought back to the samples' rate, added, and the sum
    held within -1 to 1."""

    def __init__(self, generator: Any, torch: Any, device: str) -> None:
        self.generator, self.torch, self.device = generator, torch, device

    def __call__(self, samples: Any, rate: int) -> Any:
        torch = self.torch
        from torchaudio.functional import resample

        with torch.inference_mode():
            heard = torch.as_tensor(samples, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
            low = heard if rate == WATERMARK_RATE else resample(heard, rate, WATERMARK_RATE)
            message = torch.tensor([WATERMARK_BITS], device=self.device)
            mark = self.generator.get_watermark(low, sample_rate=WATERMARK_RATE, message=message)
            if rate != WATERMARK_RATE:
                mark = resample(mark, WATERMARK_RATE, rate)
            length = heard.shape[-1]
            mark = mark[..., :length]
            if mark.shape[-1] < length:
                mark = torch.nn.functional.pad(mark, (0, length - mark.shape[-1]))
            return (heard + mark).clamp(-1.0, 1.0).reshape(-1).float().cpu().numpy()


def load_watermark(folder: str, runtime: Any) -> Watermark:
    """AudioSeal's watermark generator from a build's `watermark/` folder (D266), by its own
    package's builder: its config read as data, every field one AudioSeal's generator takes and held
    to bounds before anything is made — weight norm already folded into plain weights by the
    conversion, so `norm` is `none` — made on the device in float32, and filled from
    `generator.safetensors`, every weight the model's and every one of the model's there."""
    what = "the build's watermark"
    config = _config(os.path.join(folder, "config.json"), what)
    weights = os.path.join(folder, "generator.safetensors")
    if not os.path.isfile(weights):
        raise ModelFault(f"{what} has no generator.safetensors")
    seanet, decoder = config.get("seanet"), config.get("decoder")
    if config.get("architecture") != "audioseal_wm" or config.get("nbits") != len(WATERMARK_BITS) \
            or not isinstance(seanet, dict) or not isinstance(decoder, dict):
        raise ModelFault(f"{what}'s config is not AudioSeal's {len(WATERMARK_BITS)}-bit generator")
    expected = {*_SEANET_FIELDS, *_SEANET_WORDS, "ratios", "activation_params", "norm_params"}
    if set(seanet) != expected:
        raise ModelFault(f"{what}'s config does not give the generator's fields, and only those")
    for field, (low, high) in _SEANET_FIELDS.items():
        if type(seanet[field]) is not int or not low <= seanet[field] <= high:
            raise ModelFault(f"{what}'s {field} is outside what this server makes")
    for field, allowed in _SEANET_WORDS.items():
        if seanet[field] not in allowed or type(seanet[field]) is not type(allowed[0]):
            raise ModelFault(f"{what}'s {field} is not one this server makes")
    ratios = seanet["ratios"]
    if not isinstance(ratios, list) or not 1 <= len(ratios) <= 8 or not all(type(r) is int and 1 <= r <= 16 for r in ratios):
        raise ModelFault(f"{what}'s ratios are not a short list of small whole numbers")
    if seanet["activation_params"] != {"alpha": 1.0} or seanet["norm_params"] != {}:
        raise ModelFault(f"{what}'s activation and norm settings are not AudioSeal's")
    if decoder != {"final_activation": None, "final_activation_params": None, "trim_right_ratio": 1.0}:
        raise ModelFault(f"{what}'s decoder settings are not AudioSeal's")
    import torch
    from audioseal.builder import AudioSealWMConfig, DecoderConfig, SEANetConfig, create_generator

    with torch.device(runtime.device):
        generator = create_generator(AudioSealWMConfig(nbits=len(WATERMARK_BITS), seanet=SEANetConfig(**seanet),
                                                       decoder=DecoderConfig(**decoder)),
                                     device=torch.device(runtime.device), dtype=torch.float32)
    _fill(torch, generator, [(weights, "")], strict=True, what=what)
    return Watermark(generator.eval(), torch, runtime.device)


class HebrewVowels:
    """Phonikud's model, loaded (D267, D275): a Hebrew text given its vowel points and its shin and
    sin dots, each letter's from the model's own classes, and the two marks of its third head that
    say how the text is read aloud, in the marks Phonikud's own package writes: ole (U+05AB) on a
    letter whose vowel is stressed, and meteg (U+05BD) on a letter whose shva is spoken — only on a
    shva, where Phonikud's writes it wherever its head says so. Nothing else of the text is changed.
    The head's third output (a prefix's end) is not written.

    One text at a time: a request that asks only how its text is read (D280) runs it beside the
    build's speech, which runs it too, and the two take turns here — for the step alone, never for
    the speech."""

    def __init__(self, model: Any, tokenizer: Any, torch: Any, device: str, vowels: list[str]) -> None:
        self.model, self.tokenizer, self.torch, self.device, self.vowels = model, tokenizer, torch, device, vowels
        self.turn = threading.Lock()

    def __call__(self, text: str) -> str:
        torch = self.torch
        with self.turn:
            encoded = self.tokenizer.encode(text)
            offsets = list(encoded.offsets)
            ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                vowel_logits, shin_logits, read_logits = self.model(
                    {"input_ids": ids, "attention_mask": torch.ones_like(ids), "token_type_ids": torch.zeros_like(ids)})
            vowels, dots = vowel_logits.argmax(-1)[0].tolist(), shin_logits.argmax(-1)[0].tolist()
            # Each of the head's outputs is a logit, said where it is above 0 — Phonikud's own reading.
            read = (read_logits[0] > 0).tolist()
        out, at = [], 0
        for index, (start, end) in enumerate(offsets):
            if end - start != 1 or start < at:
                # A special token, or a piece of more than one character: left as written. Nor is a
                # character written twice where the tokenizer's normalizing made it several tokens of
                # the same place ("…" is three dots, each its own token at that one character).
                continue
            out.append(text[at:start])
            at = end
            letter = text[start:end]
            if not _HEBREW_LETTER.match(letter):
                out.append(letter)
                continue
            vowel = self.vowels[vowels[index]]
            vowel = "" if vowel == _MAT_LECT else vowel
            dot = _SHIN_DOTS[dots[index]] if letter == "ש" else ""
            stressed, spoken = read[index][_READ_STRESS], read[index][_READ_SPOKEN_SHVA]
            out.append(letter + dot + vowel + (_STRESS if stressed else "")
                       + (_SPOKEN_SHVA if spoken and _SHVA in vowel else ""))
        out.append(text[at:])
        return "".join(out)


#: Phonikud's third head (`mlp`): three logits a character — its vowel is stressed, its shva is
#: spoken, it ends a prefix — in that order, each said where it is above 0 (Phonikud's own
#: `get_predictions_from_output`).
_READ_STRESS, _READ_SPOKEN_SHVA = 0, 1


def _phonikud_model(torch: Any, transformers: Any, config: Any, vowels: int) -> Any:
    """Phonikud's model by this server's own code (D267) — a BERT encoder, the library's concrete
    class, and three heads, as its weights name them: `menaked.nikud_cls` (each letter's vowel),
    `menaked.shin_cls` (shin or sin) and `mlp` (stress, a spoken shva, a prefix's end: the first two
    read since D275)."""

    class PhonikudModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bert = transformers.BertModel(config, add_pooling_layer=False)
            self.menaked = torch.nn.Module()
            self.menaked.nikud_cls = torch.nn.Linear(config.hidden_size, vowels)
            self.menaked.shin_cls = torch.nn.Linear(config.hidden_size, len(_SHIN_DOTS))
            self.mlp = torch.nn.Sequential(torch.nn.Linear(config.hidden_size, 256), torch.nn.ReLU(),
                                           torch.nn.Linear(256, 3))

        def forward(self, inputs: dict[str, Any]) -> tuple[Any, Any, Any]:
            hidden = self.bert(**inputs).last_hidden_state
            return self.menaked.nikud_cls(hidden), self.menaked.shin_cls(hidden), self.mlp(hidden)

    return PhonikudModel()


def load_hebrew(folder: str, runtime: Any) -> HebrewVowels:
    """Phonikud's model from a build's `hebrew/` folder (D267): its config read as data — a BERT of
    no more than Phonikud's own sizes, its vowel and shin classes marks of the vowel-point block —
    made by this server's own class on the device in float32, filled from `model.safetensors`, every
    weight the model's and every one of the model's there; its tokenizer read from its `tokenizer.json`
    by the `tokenizers` library itself — data, one character a token — never by transformers'
    `BertTokenizerFast`, which builds a tokenizer of whole words from the vocabulary and reads none of
    the file's own splitting (found running it against Phonikud's own files: every word one unknown
    token, and no vowel written)."""
    what = "the build's Hebrew step"
    config = _config(os.path.join(folder, "config.json"), what)
    weights = os.path.join(folder, "model.safetensors")
    for name in ("model.safetensors", "tokenizer.json"):
        if not os.path.isfile(os.path.join(folder, name)):
            raise ModelFault(f"{what} has no {name}")
    if config.get("architectures") != ["PhonikudModel"] or config.get("model_type") != "bert":
        raise ModelFault(f"{what}'s config is not Phonikud's")
    for field, most in _HEBREW_SIZES.items():
        if type(config.get(field)) is not int or not 1 <= config[field] <= most:
            raise ModelFault(f"{what}'s {field} is outside Phonikud's sizes")
    vowels, dots = config.get("nikud_classes"), config.get("shin_classes")
    if not isinstance(vowels, list) or not 1 <= len(vowels) <= 64 or not all(
            isinstance(v, str) and (v == _MAT_LECT or _VOWEL_CLASS.match(v)) for v in vowels):
        raise ModelFault(f"{what}'s vowel classes are not vowel points")
    if dots != list(_SHIN_DOTS):
        raise ModelFault(f"{what}'s shin classes are not the shin and sin dots")
    if config.get("hidden_act", "gelu") != "gelu" or config.get("position_embedding_type", "absolute") != "absolute":
        raise ModelFault(f"{what}'s config is not the BERT Phonikud is")
    import torch
    import transformers

    bert = transformers.BertConfig(**{field: config[field] for field in _HEBREW_SIZES},
                                   layer_norm_eps=float(config.get("layer_norm_eps", 1e-12)),
                                   pad_token_id=int(config.get("pad_token_id", 0)), hidden_act="gelu",
                                   position_embedding_type="absolute")
    with torch.device(runtime.device):
        model = _phonikud_model(torch, transformers, bert, len(vowels))
    _fill(torch, model, [(weights, "")], strict=True, what=what)
    import tokenizers

    try:
        tokenizer = tokenizers.Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
    except Exception:  # noqa: BLE001 — whatever the library says of a file it cannot read
        raise ModelFault(f"{what}'s tokenizer.json could not be read") from None
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=int(config["max_position_embeddings"]))
    return HebrewVowels(model.eval(), tokenizer, torch, runtime.device, vowels)


class Speaking:
    """A speech build, loaded: its model, the watermark every answer carries — never made without
    one (D266) — its Hebrew step where its files hold one (D267), and its built-in voices."""

    def __init__(self, model: Any, watermark: Any, hebrew: Any, voices: dict[str, Any]) -> None:
        if not callable(watermark):
            raise ModelFault("a speech build is never loaded without its watermark (D266)")
        self.model, self.watermark, self.hebrew, self.voices = model, watermark, hebrew, voices


#: The model classes a speech build loads by, each with its loader — each a decision (D265).
SPEECH_LOADERS: dict[str, Callable[[dict[str, Any], Any], Any]] = {"VoxCPM2Model": load_voxcpm2}


def load_speech(entry: dict[str, Any], runtime: Any) -> Speaking:
    """A speech build whole: its model, its watermark from `watermark/` — always — and its Hebrew
    step from `hebrew/` where its plan says its files hold one."""
    name = entry["pipeline"]
    if name not in SPEECH_LOADERS or name not in entry["classes"].get("pipelines", ()):
        raise ModelFault(f"the model class {name} is not one this server loads speech with")
    model = SPEECH_LOADERS[name](entry, runtime)
    watermark = load_watermark(os.path.join(entry["path"], "watermark"), runtime)
    hebrew = load_hebrew(os.path.join(entry["path"], "hebrew"), runtime) if "hebrew" in entry["parts"] else None
    return Speaking(model, watermark, hebrew, entry["voices"])


#: A silence inside a speech longer than this is shortened to it (D285): a full stop's pause, about.
LONGEST_PAUSE_S = 0.35
#: The frames silence is measured in, how far under the speech's loud frames a frame is silent, and
#: the level under which a whole answer counts as silent (and is left as it is).
PAUSE_FRAME_S = 0.02
PAUSE_QUIET_DB = -38.0
PAUSE_SILENT_DB = -50.0
#: The fade each side of a cut, so that no cut clicks.
PAUSE_FADE_S = 0.01


def shorten_pauses(samples: Any, rate: int) -> Any:
    """The speech with every silence *inside* it longer than `LONGEST_PAUSE_S` shortened to that
    (D285): its middle cut out, a short fade each side. Silence before the first sound and after the
    last is left as it is, and so is every pause no longer than that. Measured live, a voice reading
    Hebrew in Latin letters paused 0.7–1.5 s in the middle of sentences, where the words have none;
    a pause between sentences longer than 0.35 s (one of 0.48 s measured in English) is shortened too. A frame is silent when it is `PAUSE_QUIET_DB` under
    the speech's loud frames (their 95th percentile); an answer whose loud frames are themselves
    under `PAUSE_SILENT_DB` is silence, and left whole."""
    import numpy

    audio = numpy.asarray(samples, dtype=numpy.float32)
    size = max(1, int(PAUSE_FRAME_S * rate))
    frames = len(audio) // size
    if audio.ndim != 1 or frames < 3:
        return samples
    power = (audio[: frames * size].reshape(frames, size).astype(numpy.float64) ** 2).mean(axis=1)
    level = 10 * numpy.log10(power + 1e-12)
    loud = float(numpy.percentile(level, 95))
    if loud < PAUSE_SILENT_DB:
        return samples
    quiet = level < loud + PAUSE_QUIET_DB
    longest, fade = int(LONGEST_PAUSE_S * rate), max(1, int(PAUSE_FADE_S * rate))
    cuts: list[tuple[int, int]] = []
    start: Optional[int] = None
    for index, silent in enumerate(quiet):
        if silent and start is None:
            start = index
        elif not silent and start is not None:
            if start > 0 and (index - start) * size > longest:  # inside: sound before and after it
                begin, end = start * size, index * size
                cuts.append((begin + longest // 2, end - (longest - longest // 2)))
            start = None
    if not cuts:
        return samples
    audio = audio.copy()  # faded in place: never the caller's samples
    pieces, at = [], 0
    for cut_from, cut_to in cuts:
        audio[cut_from - fade:cut_from] *= numpy.linspace(1.0, 0.0, fade, dtype=numpy.float32)
        audio[cut_to:cut_to + fade] *= numpy.linspace(0.0, 1.0, len(audio[cut_to:cut_to + fade]), dtype=numpy.float32)
        pieces.append(audio[at:cut_from])
        at = cut_to
    pieces.append(audio[at:])
    return numpy.concatenate(pieces)


def stretch(samples: Any, speed: float) -> Any:
    """Speech `speed` times as fast, its pitch kept: librosa's time stretch (the set holds it as
    VoxCPM2's package does), which no model of the task does itself."""
    import librosa

    return librosa.effects.time_stretch(samples, rate=float(speed))


def resample(samples: Any, rate: int, to: int) -> Any:
    """Samples at another rate, by torchaudio's own resampling on the processor, each channel along
    time: samples held `(frames, channels)` are resampled as `(channels, frames)`, which torchaudio
    resamples along its last axis, and handed back as they came (D347)."""
    import numpy
    import torch
    from torchaudio.functional import resample as again

    held = numpy.asarray(samples, dtype=numpy.float32)
    if held.ndim == 2:
        return again(torch.as_tensor(numpy.ascontiguousarray(held.T)), rate, to).numpy().T
    return again(torch.as_tensor(held), rate, to).numpy()


def encode_speech(samples: Any, rate: int, kind: str) -> tuple[bytes, int]:
    """An answer's samples in the format asked, in their own channels — one, or two held `(frames,
    channels)` — and the rate they are at (D269; two channels by D347). Opus is written at
    48 kHz, its own rate: samples at any other are resampled for it, each channel along time. `pcm`
    is speech's alone, one channel."""
    channels_of(samples)
    if kind == "wav":
        return wav_bytes(samples, rate), rate
    if kind == "pcm":
        return pcm16(samples if rate == PCM_RATE else resample(samples, rate, PCM_RATE)), PCM_RATE
    if kind not in _WRITTEN_AS:
        raise BadInput(f"format is one of {', '.join(SPEECH_FORMATS)}")
    if kind == "opus" and rate != OPUS_RATE:
        samples, rate = resample(samples, rate, OPUS_RATE), OPUS_RATE
    import numpy
    import soundfile

    out = io.BytesIO()
    soundfile.write(out, numpy.clip(numpy.asarray(samples, dtype=numpy.float32), -1.0, 1.0), rate,
                    format=_WRITTEN_AS[kind][0], subtype=_WRITTEN_AS[kind][1])
    return out.getvalue(), rate


def speech_text(inputs: dict[str, Any], voices: dict[str, Any]) -> str:
    """The text a speech request asks to be read, its runs of spaces made one, once its voice is
    held to the build's: a built-in voice or a sample's, not both, and a built-in one of its own."""
    text = re.sub(r"\s+", " ", inputs["text"]).strip()
    if not text:
        raise BadInput("text is something to speak, not only spaces")
    voice = inputs.get("voice")
    if voice is not None and inputs.get("voice_sample") is not None:
        raise BadInput("a request speaks in a built-in voice or in a sample's, not both")
    if voice is not None and voice not in voices:
        raise BadInput(f"this build's own voices are {', '.join(sorted(voices))}; any other is a registered voice")
    return text


def read_aloud(text: str, point: Optional[Callable[[str], str]], step: Callable[[], None]) -> tuple[str, bool]:
    """What a speech build hands its model for `text`, and whether its Hebrew step read it — the
    one place that decides, for speech and for a request that asks only how its text is read
    (D280). `point` is the build's Hebrew step, None where its files hold none: a text with Hebrew
    letters is then given its vowels, stress and spoken shvas in every word the app wrote no mark on
    (D267, D279) — the step run only where some word has none — and its Hebrew, each word as the step
    or the app pointed it, written in Latin letters (D275) with no stress mark (D291): the accents
    the reading would write are left out, while Latin the app wrote itself keeps its own. Any other
    text is handed over as it is."""
    hebrew = point is not None and bool(_HEBREW_LETTER.search(text))
    if hebrew:
        def vowels(bare: str) -> str:
            step()
            return point(bare)

        # A text whose Hebrew says nothing aloud (a lone silent letter) is handed over as it was.
        text = read_in_latin(hebrew_words(text, vowels), stress=False).strip() or text
    return text, hebrew


def text_to_speech(speaking: Any, inputs: dict[str, Any], runtime: Any, step: Callable[[], None]) -> dict[str, Any]:
    """Speech from text, as the task's shape says (D268): in a built-in voice, or in the voice of
    `voice_sample` where the router set one — written to a private directory for the package to
    read, and removed after. The text is first read as `read_aloud` says (its Hebrew in Latin
    letters with no stress mark, where the build has its Hebrew step: D267, D275, D291), and so is
    the sample's transcript (D287); then spoken, brought
    to the speed asked, **always marked** with the build's watermark — no input or setting goes
    around it (D266) — and encoded as asked (D269). A request is stopped between the stages, and
    inside the speaking once each patch of speech the model generates, by its loader's own hook
    (D312); the watermark, the speed and the encoding run to their end."""
    watermark = getattr(speaking, "watermark", None)
    if not callable(watermark):
        raise ModelFault("this speech build has no watermark, so it speaks nothing (D266)")
    voices = speaking.voices
    text = speech_text(inputs, voices)
    sample, transcript = inputs.get("voice_sample"), inputs.get("voice_sample_text")
    voice = inputs.get("voice")
    # The same request is the same speech (an answer the pool may keep, D245): a voice's own seed
    # where the request names none — for a sample's voice, the build's default voice's.
    seed = inputs["seed"] if "seed" in inputs else int(voices[voice or DEFAULT_VOICE]["seed"])
    kind = inputs.get("format") or "wav"
    speed = float(inputs.get("speed") or 1.0)
    started = time.monotonic()
    text, hebrew = read_aloud(text, speaking.hebrew, step)
    if transcript is not None:
        # The sample's transcript is read as the text is (D287): the package continues the sample's
        # speech from it into the text, so a Hebrew one goes in the same Latin letters, never in a
        # script the model does not read beside a text it does.
        transcript, _ = read_aloud(transcript.strip(), speaking.hebrew, step)
    step()
    import tempfile

    with tempfile.TemporaryDirectory(prefix="gpm-voice-") as work:
        where = None
        if sample is not None:
            where = os.path.join(work, "sample.wav")
            with open(where, "wb") as handle:
                handle.write(sample.wav)
        samples, rate = speaking.model.speak(text, where, transcript, seed, step=step)
    step()
    # Its long silences in mid-speech shortened (D285), before the speed and the watermark: the mark
    # is always on the samples answered.
    samples = shorten_pauses(samples, rate)
    if speed != 1.0:
        samples = stretch(samples, speed)
    marked = watermark(samples, rate)
    step()
    audio, written_rate = encode_speech(marked, rate, kind)
    return {"audio": base64.b64encode(audio).decode("ascii"), "format": kind, "sample_rate": written_rate,
            "audio_seconds": round(len(marked) / rate, 3), "seed": seed, "hebrew": hebrew, "watermarked": True,
            "seconds": round(time.monotonic() - started, 3)}


# --- sound from words, by a diffusers pipeline (S29: D346, D347) ---

#: The task a sound build is of: served on `SOUND_PATH` alone, never on `/v1/predict`.
SOUND_TASK = "text-to-audio"
#: Where the pool's router asks a sound build, by its own translation of the pool's sound request.
SOUND_PATH = "/v1/sound"
#: How a sound may be encoded: speech's writer, in the sound's own channels; no `pcm`.
SOUND_FORMATS = ("wav", "flac", "mp3", "opus")
#: A sound's length where a request names none. The pool's router always names one
#: (`sounds.default_seconds`); this is what a request sent to the engine directly is made at.
SOUND_SECONDS = 10.0
#: The pipelines a sound build is made with, each a decision — the task's own list, read in the
#: library's own source — and the argument of its call the sound's length is told by. Each is
#: called with words alone: its call's own recording input (`initial_audio_waveforms`) is never
#: given, for no input this server reads is handed to it.
SOUND_PIPELINES = {"StableAudioPipeline": "audio_end_in_s"}


def sound_limit(pipeline: Any) -> Optional[float]:
    """The longest sound a build's model makes, in seconds, by its own configuration — Stable Audio's:
    its transformer's sample size, times its decoder's hop length, over its rate (47.55 s for Stable
    Audio Open 1.0) — or None where the pipeline holds no such figures."""
    try:
        made = float(pipeline.transformer.config.sample_size) * float(pipeline.vae.hop_length)
        return made / float(pipeline.vae.config.sampling_rate)
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return None


def made_rate(pipeline: Any) -> int:
    """The samples a second a sound build's model makes, by its decoder's configuration."""
    rate = getattr(getattr(getattr(pipeline, "vae", None), "config", None), "sampling_rate", None)
    if isinstance(rate, bool) or not isinstance(rate, int) or not 8_000 <= rate <= 192_000:
        raise ModelFault("this sound build's decoder says no rate it makes sound at")
    return rate


def text_to_audio(pipeline: Any, inputs: dict[str, Any], runtime: Any, step: Callable[..., None]) -> dict[str, Any]:
    """A sound from words, as the task's shape says (D347): of `seconds`, held to what its
    model makes (`sound_limit`) and refused by name past it; from a seed — the request's, else one
    drawn and said back, so a sound liked can be asked again; at the steps, guidance and negative
    prompt asked, each refused by name where the build's pipeline takes none. Stopped at each step
    when the caller goes or the deadline passes, by D312's rule (`step_checked`); its samples are
    then encoded in their own channels as asked."""
    length = SOUND_PIPELINES.get(type(pipeline).__name__)
    if length is None:
        raise ModelFault("this build's pipeline is not one this server makes sound with")
    accepts = inspect.signature(pipeline.__call__).parameters
    if length not in accepts:
        raise ModelFault(f"this build's pipeline takes no {length}")
    seconds = float(inputs.get("seconds") or SOUND_SECONDS)
    longest = sound_limit(pipeline)
    if longest is not None and seconds > longest:
        raise BadInput(f"seconds is at most {longest:g} for this build's model")
    rate = made_rate(pipeline)
    kind = inputs.get("format") or "wav"
    if kind not in SOUND_FORMATS:
        raise BadInput(f"format is one of {', '.join(SOUND_FORMATS)}")
    seed = inputs["seed"] if "seed" in inputs else random.randrange(2**31)
    kwargs: dict[str, Any] = {"prompt": inputs["prompt"], length: seconds, "generator": runtime.generator(seed),
                              "output_type": "np"}
    if "num_waveforms_per_prompt" in accepts:
        kwargs["num_waveforms_per_prompt"] = 1
    for said, name in (("steps", "num_inference_steps"), ("guidance", "guidance_scale"),
                       ("negative_prompt", "negative_prompt")):
        if said in inputs:
            if name not in accepts:
                raise BadInput(f"this build takes no {said}")
            kwargs[name] = inputs[said]
    if "negative_prompt" in kwargs and "guidance_scale" in kwargs and kwargs["guidance_scale"] <= 1:
        # Read only with guidance above 1, as a picture's is (D326): refused, never ignored.
        raise BadInput("negative_prompt is read only with guidance above 1")
    steps = kwargs.get("num_inference_steps")
    if steps is None and "num_inference_steps" in accepts:
        default = accepts["num_inference_steps"].default
        steps = default if isinstance(default, int) else None
    started = time.monotonic()
    with step_checked(pipeline, accepts, kwargs, lambda index: step(), _device_waiter(runtime)):
        made = pipeline(**kwargs).audios
    step()
    import numpy

    held = numpy.asarray(made, dtype=numpy.float32)
    # One sound of the batch the pipeline answers, `(channels, frames)`, held as soundfile holds it.
    sound = held[0] if held.ndim == 3 else held
    if sound.ndim != 2 or sound.shape[0] not in (1, 2) or sound.shape[1] < 1:
        raise OutputFault("the pipeline answered no sound of one or two channels")
    samples = sound[0] if sound.shape[0] == 1 else numpy.ascontiguousarray(sound.T)
    audio, written_rate = encode_speech(samples, rate, kind)
    return {"audio": base64.b64encode(audio).decode("ascii"), "format": kind, "sample_rate": written_rate,
            "channels": channels_of(samples), "audio_seconds": round(len(samples) / rate, 3), "seed": seed,
            "steps": steps, "seconds": round(time.monotonic() - started, 3)}


# --- a recording made better, by a network from a package a locked set pins (S29 (c): D359, D360,
# D363) ---

#: The task an enhancement build is of: served on `ENHANCE_PATH` alone, never on `/v1/predict`.
ENHANCE_TASK = "enhance-audio"
#: Where the pool's router asks an enhancement build, by its own translation of the pool's form.
ENHANCE_PATH = "/v1/enhance"
#: How a cleaned recording may be encoded: speech's writer, in one channel; no `pcm`.
ENHANCE_FORMATS = ("wav", "flac", "mp3", "opus")
#: A recording longer than a window is cleaned window by window, by the network's package, in its
#: makers' own long-file way (5 s windows, half a window apart, joined by a Hann window's weighted
#: sum). The engine holds a window to `ENHANCE_WINDOW_SAMPLES` where 5 s holds more: the network's
#: working memory grows with a window's samples (its STFT has as many frames a second at any rate,
#: and bins in proportion to the rate), so a window at 48 kHz holds as many as one at 16 kHz — about
#: 2.4 GB on Apple's GPU, within the working space a build is counted with — rather than three times
#: as many.
ENHANCE_WINDOW_SAMPLES = 80_000
#: The rates an MP3 holds: a cleaned recording at any other is written to MP3 at 48 kHz.
MP3_RATES = (8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000)
#: Each network an enhancement build loads by — each a decision (D359, D360, D363) — with
#: the package that carries its code, as its locked set pins it, and the module it is imported as.
#: GPM carries no network's code: the task's file names the same package for each (`pytorch_tasks.json`).
ENHANCE_NETWORKS: dict[str, tuple[str, str]] = {"SEMamba": ("semamba-torch", "semamba_torch")}


def network_package(name: str) -> Any:
    """The package a network's code comes from (an enhancement's or a cutout's), imported — refused by
    name where this engine's Python does not hold it (a set older than the one that pins it, or an
    owner's own Python)."""
    import importlib
    import importlib.util

    package, module = ENHANCE_NETWORKS[name] if name in ENHANCE_NETWORKS else CUTOUT_NETWORKS[name]
    if importlib.util.find_spec(module) is None:
        raise ModelFault(f"the network {name} comes from the package {package}, which this engine's Python does "
                         f"not hold: install a PyTorch set that pins it")
    return importlib.import_module(module)


def enhance_beside(recording: Any) -> int:
    """What cleaning a recording holds beside its build's own memory: the recording decoded and
    turned channel-first (its speech track's figure, D263), and three float32 copies of its length —
    the mix to one channel, the weighted sum of its windows and the windows' weights."""
    return recording.decoded_bytes + 3 * int(recording.seconds * recording.rate + 2304) * 4


class Enhancer:
    """An enhancement build, loaded: its network on the device, the package that runs it, and —
    where its network re-synthesises the voice rather than only taking out what is not it — the
    watermark its every answer carries (D266, D349's question 15): never loaded without one where it
    does."""

    def __init__(self, network: Any, package: Any, device: str, marks: bool, watermark: Any = None) -> None:
        if marks and not callable(watermark):
            raise ModelFault("a build whose network re-synthesises the voice is never loaded without its watermark "
                             "(D266)")
        self.network, self.package, self.device = network, package, device
        self.marks, self.watermark = marks, watermark
        #: How long a whole window of `ENHANCE_WINDOW_SAMPLES` last took here — first measured by the
        #: warm-up, which cleans one — so a request that could not end by its deadline is refused
        #: before it starts rather than holding the worker until then (`enhance_fits`).
        self.window_s: Optional[float] = None

    def windows(self, frames: int, rate: int) -> list[tuple[int, int]]:
        """Where a recording of `frames` samples at `rate` is cleaned: each window's start and length."""
        return self.package.windows(frames, rate, max_window_samples=ENHANCE_WINDOW_SAMPLES)

    def clean(self, samples: Any, rate: int, step: Callable[[], None]) -> Any:
        """One channel of samples cleaned by the network's package, at their own rate and length,
        window by window where they are longer than one; `step` between the network's blocks, so a
        caller gone or a deadline passed stops it there."""
        cleaned = self.package.enhance(self.network, samples, rate, self.device,
                                       max_window_samples=ENHANCE_WINDOW_SAMPLES, check=step, on_window=self._timed)
        return cleaned.numpy()

    def _timed(self, length: int, seconds: float) -> None:
        if length == ENHANCE_WINDOW_SAMPLES:
            self.window_s = seconds


def enhance_fits(enhancer: Any, recording: Any, left_s: float) -> None:
    """Refuse, before it starts, a recording its build could not clean in the `left_s` its deadline
    leaves: its windows, each counted at what a whole window last took here (`Enhancer.window_s`),
    in proportion to its samples. A build not yet timed is let through."""
    took = getattr(enhancer, "window_s", None)
    if not took:
        return
    windows = enhancer.windows(int(recording.seconds * recording.rate), recording.rate)
    needed = sum(took * length / ENHANCE_WINDOW_SAMPLES for _, length in windows)
    if needed > left_s:
        raise BadInput(f"cleaning this recording takes about {needed:.0f} s on this machine, past the "
                       f"{max(left_s, 0):.0f} s its deadline leaves: send a shorter one")


def load_semamba(entry: dict[str, Any], runtime: Any) -> Enhancer:
    """RE-USE's network from its build's folder (D360, D363): its `config.json` read as
    data and held by its package to what the package builds, the network made by the package on the
    device in float32, and filled by this server from `model.safetensors` one tensor at a time —
    every weight the network's and every one of the network's there. A network that re-synthesises
    (its plan says `marks`) loads its build's watermark too."""
    what = "the build's network"
    config = _config(os.path.join(entry["path"], "config.json"), what)
    package = network_package("SEMamba")
    try:
        package.read_config(config)
    except package.ConfigError as refused:
        raise ModelFault(f"{what}'s config.json: {refused}") from None
    weights = os.path.join(entry["path"], "model.safetensors")
    if not os.path.isfile(weights):
        raise ModelFault(f"{what} has no model.safetensors")
    import torch

    with torch.device(runtime.device):
        network = package.build_from_config(config)
    _fill(torch, network, [(weights, "")], strict=True, what=what)
    marks = bool(entry.get("marks"))
    watermark = load_watermark(os.path.join(entry["path"], "watermark"), runtime) if marks else None
    return Enhancer(network.eval(), package, runtime.device, marks, watermark)


#: The networks an enhancement build loads by, with its loader: one for each of `ENHANCE_NETWORKS`.
ENHANCE_LOADERS: dict[str, Callable[[dict[str, Any], Any], Any]] = {"SEMamba": load_semamba}


def load_enhancer(entry: dict[str, Any], runtime: Any) -> Any:
    name = entry["pipeline"]
    if name not in ENHANCE_LOADERS or name not in entry["classes"].get("pipelines", ()):
        raise ModelFault(f"the network {name} is not one this server cleans a recording with")
    return ENHANCE_LOADERS[name](entry, runtime)


def enhance_audio(enhancer: Any, inputs: dict[str, Any], runtime: Any, step: Callable[..., None]) -> dict[str, Any]:
    """A recording made better, as the task's shape says (D359): its header already read
    and held to the shape's bounds (`checked_inputs`), decoded here as the kind its header says,
    mixed to one channel — every network admitted cleans one — cleaned at its own rate and length,
    marked where its network re-synthesises the voice (D349's question 15), and encoded as asked in
    one channel. Stopped between the network's blocks when the caller goes or the deadline passes."""
    recording = inputs["audio"]
    kind = inputs.get("format") or "wav"
    if kind not in ENHANCE_FORMATS:
        raise BadInput(f"format is one of {', '.join(ENHANCE_FORMATS)}")
    started = time.monotonic()
    samples, rate = recording.decode()  # (channels, frames)
    mono = samples.mean(axis=0) if samples.shape[0] > 1 else samples[0]
    step()
    cleaned = enhancer.clean(mono, rate, step)
    if enhancer.marks:
        cleaned = enhancer.watermark(cleaned, rate)
    step()
    seconds = round(len(cleaned) / rate, 3)
    if kind == "mp3" and rate not in MP3_RATES:
        cleaned, rate = resample(cleaned, rate, 48_000), 48_000
    audio, written_rate = encode_speech(cleaned, rate, kind)
    return {"audio": base64.b64encode(audio).decode("ascii"), "format": kind, "sample_rate": written_rate,
            "channels": 1, "channels_in": int(samples.shape[0]), "audio_seconds": seconds,
            "watermarked": bool(enhancer.marks), "seconds": round(time.monotonic() - started, 3)}


# --- a picture's foreground cut out, by a network from a package of its own (D386) ---

#: The task a cutout build is of: served on `CUTOUT_PATH` alone, never on `/v1/predict`.
CUTOUT_TASK = "image-matting"
#: Where the pool's router asks a cutout build, by its own translation of the pool's form.
CUTOUT_PATH = "/v1/cutout"
#: What a cutout answers, as a PNG: the picture with its mask as the alpha, or the mask alone.
CUTOUT_OUTPUTS = ("rgba", "mask")
#: The side the networks admitted run at (BiRefNet's weights were trained at it, and its package
#: says so as `INPUT_SIZE`): what a build is warmed up with, so what it is measured at is what any
#: request takes on the device.
CUTOUT_SIZE = 1024
#: Each network a cutout build loads by — each a decision (D386) — with the package that carries its
#: code, as its locked set pins it, and the module it is imported as (D363's rule: GPM carries no
#: network's code). The task's file names the same package for each (`pytorch_tasks.json`).
CUTOUT_NETWORKS: dict[str, tuple[str, str]] = {"BiRefNet": ("birefnet-torch", "birefnet_torch")}


#: What cutting a picture out holds a pixel of the picture's own size, beside its build: the picture
#: decoded and turned (RGB, twice while it is turned), its mask as float32 from the package and
#: scaled to 8 bits on the way (a float32 product and its rounding), the 8-bit mask, the picture with
#: its alpha (RGBA), and the PNG written of them, counted at that size again.
CUTOUT_BYTES_A_PIXEL = 28


def cutout_beside(picture: Any, sent: int = 0) -> int:
    """What cutting a picture out holds beside its build's own memory: `CUTOUT_BYTES_A_PIXEL` a
    pixel of the picture's own size; the request's picture as it came (`sent` characters of base64)
    and decoded from it; and the network's input made on the processor at its own size, as 8 bits
    and as float32."""
    return (picture.width * picture.height * CUTOUT_BYTES_A_PIXEL + sent + sent * 3 // 4
            + CUTOUT_SIZE * CUTOUT_SIZE * 3 * (1 + 4))


class Cutter:
    """A cutout build, loaded: its network on the device, and the package that made it, whose
    `preprocess` and `postprocess` are the network's own recipe — the size and normalisation its
    weights were trained at, and the sigmoid of its logits."""

    def __init__(self, network: Any, package: Any, torch: Any, device: str) -> None:
        self.network, self.package, self.torch, self.device = network, package, torch, device
        self.size = int(package.INPUT_SIZE)

    def mask(self, picture: Any, step: Callable[[], None]) -> Any:
        """The picture's foreground, as one 8-bit channel at the picture's own size: the picture
        resized to the network's square here (Pillow's bilinear, as BiRefNet's own recipe does), made
        the network's input by its package, run once on the device, and its mask made by the package
        at the picture's width and height. `step` before and after the network's one pass."""
        import numpy
        from PIL import Image

        torch = self.torch
        square = numpy.asarray(picture.resize((self.size, self.size), Image.Resampling.BILINEAR))
        batch = self.package.preprocess(torch.from_numpy(square.copy()).permute(2, 0, 1), self.size)
        step()
        with torch.inference_mode():
            logits = self.network(batch.to(self.device)).float().cpu()
        step()
        found = self.package.postprocess(logits, (picture.height, picture.width))[0, 0].numpy()
        return Image.fromarray(numpy.clip(numpy.rint(found * 255.0), 0, 255).astype(numpy.uint8), "L")


def load_birefnet(entry: dict[str, Any], runtime: Any) -> Cutter:
    """BiRefNet from its build's folder (D386): the network built by its package with no weights in
    it (on the meta device), made on the device in float32, and filled by this server from
    `model.safetensors` one tensor at a time — every weight the network's and every one of the
    network's there (D363: the package builds the network, GPM fills it). Nothing of the build's
    repository but that file was fetched."""
    what = "the build's network"
    weights = os.path.join(entry["path"], "model.safetensors")
    if not os.path.isfile(weights):
        raise ModelFault(f"{what} has no model.safetensors")
    package = network_package("BiRefNet")
    import torch

    network = package.build(device="meta").to_empty(device=runtime.device)
    _fill(torch, network, [(weights, "")], strict=True, what=what)
    return Cutter(network.eval(), package, torch, runtime.device)


#: The networks a cutout build loads by, with its loader: one for each of `CUTOUT_NETWORKS`.
CUTOUT_LOADERS: dict[str, Callable[[dict[str, Any], Any], Any]] = {"BiRefNet": load_birefnet}


def load_cutter(entry: dict[str, Any], runtime: Any) -> Any:
    name = entry["pipeline"]
    if name not in CUTOUT_LOADERS or name not in entry["classes"].get("pipelines", ()):
        raise ModelFault(f"the network {name} is not one this server cuts a picture out with")
    return CUTOUT_LOADERS[name](entry, runtime)


def cut_out(cutter: Any, inputs: dict[str, Any], runtime: Any, step: Callable[..., None]) -> dict[str, Any]:
    """A picture's foreground cut out, as the task's shape says (D386): the picture already read at
    its own size (`checked_inputs`), its mask made by the build's network, and answered as a PNG —
    the picture with the mask as its alpha (`rgba`, the default), or the mask alone in one 8-bit
    channel (`mask`) — at the picture's own width and height."""
    picture = inputs["image"]
    output = inputs.get("output") or "rgba"
    if output not in CUTOUT_OUTPUTS:
        raise BadInput(f"output is one of {', '.join(CUTOUT_OUTPUTS)}")
    started = time.monotonic()
    step()
    mask = cutter.mask(picture, step)
    if mask.size != picture.size or mask.mode != "L":
        raise ModelFault("the network's mask is not one channel at the picture's size")
    if output == "mask":
        made = mask
    else:
        made = picture.convert("RGBA")
        made.putalpha(mask)
    out = io.BytesIO()
    made.save(out, format="PNG")
    return {"image": base64.b64encode(out.getvalue()).decode("ascii"), "format": "png", "output": output,
            "width": picture.width, "height": picture.height, "seconds": round(time.monotonic() - started, 3)}


#: Each task's runner. Each further task is a decision (D216 (4)); `text-to-speech` is D268's,
#: `text-to-audio` D347's, `enhance-audio` D359's, `image-matting` D386's.
RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {"text-to-image": text_to_image, TEXT_TO_VIDEO: text_to_video,
                                                    SPEECH_TASK: text_to_speech, SOUND_TASK: text_to_audio,
                                                    ENHANCE_TASK: enhance_audio, CUTOUT_TASK: cut_out}

#: What a build of each task is loaded for when no request asked: the least work there is. A
#: speech build's says a Hebrew word too, so its Hebrew step is loaded and measured with it.
WARM_UPS: dict[str, dict[str, Any]] = {"text-to-image": WARM_UP, TEXT_TO_VIDEO: CLIP_WARM_UP,
                                       SPEECH_TASK: {"text": "Hello, שלום.", "format": "wav"},
                                       SOUND_TASK: {"prompt": "a test", "seconds": 1.0, "steps": 1, "seed": 0,
                                                    "format": "wav"},
                                       ENHANCE_TASK: {"format": "wav"}, CUTOUT_TASK: {"output": "mask"}}


def _size(inputs: dict[str, Any]) -> Optional[tuple[int, int]]:
    """The picture's width and height a request asks for — None where it names not both (the
    pipeline's own size, which the server does not know)."""
    width, height = inputs.get("width"), inputs.get("height")
    if type(width) is int and type(height) is int and width > 0 and height > 0:
        return width, height
    return None


def _guided(inputs: dict[str, Any]) -> bool:
    """Whether a request runs with guidance — the pipeline's own unless it says 1 or less, which
    for most pipelines halves the work of every step, and so what it takes (D233)."""
    guidance = inputs.get("guidance")
    return not isinstance(guidance, (int, float)) or isinstance(guidance, bool) or guidance > 1


# --- the builds ---


class Build:
    """One planned build: loaded or not, what it holds, whether a request is in it."""

    def __init__(self, tag: str, entry: dict[str, Any], *, fault: Optional[str] = None) -> None:
        self.tag, self.entry = tag, entry
        #: Why the plan's entry for it is not one this server loads, if it is not.
        self.fault = fault
        self.pipeline: Any = None
        #: What it holds idle, between requests: measured after its load, warm-up and the cache's
        #: release — else the plan's figure.
        self.held = 0
        #: Whether `held` was measured, not taken from the plan's figure.
        self.measured = False
        #: The most it was seen to need in this process: its load and warm-up, or any request's peak
        #: (D220) — 0 until measured. Kept across an unload: it is what the build takes, not one load.
        self.peak = 0
        #: For each picture size asked (width × height, in pixels): the most a request of that size
        #: took beyond what the build holds — one that answered, ran alone and with guidance (D233).
        #: Kept across an unload, as `peak` is, and across a restart in the server's sizes file.
        self.by_pixels: dict[int, int] = {}
        #: What a request with reference pictures took, by the pixels of its picture and its
        #: references together (D242) — kept apart from `by_pixels`, which is a picture's alone, and
        #: across a restart in the server's sizes file, as `by_pixels` is (D252).
        self.by_total: dict[int, int] = {}
        #: The same requests by the pixels of their picture and of their references apart (D261):
        #: what references take beyond the picture alone, past the largest size seen.
        self.by_split: dict[tuple[int, int], int] = {}
        #: For each clip asked (its pixels a frame, and its frames): the most a clip of that size
        #: took on the GPU beyond what the build holds — one that answered, ran alone and with
        #: guidance (D263) — kept as `by_pixels` is.
        self.by_clip: dict[tuple[int, int], int] = {}
        #: The same, of clips its decoder decoded in tiles (D377): kept apart from
        #: `by_clip`, which holds only clips decoded whole — a whole decode takes more, so a tiled
        #: figure must never admit one. Kept across a restart under a field of its own, which a server
        #: before it never reads.
        self.by_clip_tiled: dict[tuple[int, int], int] = {}
        #: What it held idle, and what its load and warm-up took at their peak, in its last measured
        #: load — kept across a restart, as `by_pixels` is: what a load for a known size needs (D234).
        self.known_held = 0
        self.known_load = 0
        #: Whether a request is running in its pipeline now (past its worker and its memory check).
        self.running = False
        #: What the clip running in it now takes in the server's own memory beside the GPU's — its
        #: frames (D263) — counted for the other builds' requests and loads while it runs.
        self.extra = 0
        #: Until when a request to it is checked once, not waited for: a request just waited the
        #: whole settling time and was refused (D222).
        self.short_until = 0.0
        self.error: Optional[str] = fault
        self.busy = 0
        self.last_used = 0.0
        self.leaving = False
        #: One worker per build (D216 (1)): one request in its pipeline at a time.
        self.worker = threading.Lock()

    @property
    def pinned(self) -> bool:
        return bool(self.entry.get("pinned"))

    @property
    def loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def need(self) -> int:
        return int(self.entry.get("memory_bytes") or 0)

    @property
    def figure(self) -> int:
        """What it is counted at while loaded (D220): the most it was seen to need, or the plan's
        figure where that is more — never what it holds idle, since a request may start at once."""
        return max(self.need, self.peak) if self.loaded else 0

    @property
    def working(self) -> int:
        """What a request may take beyond what it holds idle: its figure less that."""
        return max(self.figure - self.held, 0) if self.loaded else 0

    def working_with(self, pixels: Optional[int], references: int) -> int:
        """`working_for`, for a request that sends reference pictures of `references` pixels (D242)."""
        if not self.loaded:
            return 0
        return _sized_with(self.by_pixels, self.working, pixels, references, self.by_total, self.by_split)

    def working_for(self, pixels: Optional[int]) -> int:
        """What a request for a picture of `pixels` may take beyond what the build holds (D233):
        what that size took where it was seen; else, below a larger size that was seen, the nearest
        such size's figure scaled down by pixels — a picture's memory grows at least as fast as its
        pixels, so never less than it takes. Never below what a smaller size was seen to take. A
        size larger than any seen, or a request that names none, is counted at the whole figure."""
        return _sized(self.by_pixels, self.working, pixels) if self.loaded else 0

    @property
    def clips(self) -> dict[tuple[int, int], int]:
        """The clips measured the way it decodes now — in tiles or whole (D377)."""
        return self.by_clip_tiled if decodes_in_tiles(self) else self.by_clip

    def clip_working(self, pixels: int, frames: int) -> Optional[int]:
        """What a clip of `frames` frames of `pixels` each may take on the GPU beyond what the build
        holds (D263), from the clips measured — None where no clip of at least its pixels and at
        least its frames was: a size never measured here, which runs alone."""
        if not self.loaded:
            return 0
        # Never more than the build's working memory — or what a clip was measured to take, which
        # after a restart may be more than the figure the plan gives (its peak is not kept).
        clips = self.clips
        return _sized_clip(clips, max(self.working, max(clips.values(), default=0)), pixels, frames)

    def load_need(self, pixels: Optional[int]) -> int:
        """What loading it for a picture of `pixels` needs of the machine's available memory (D234):
        the larger of its load's own peak and what it holds plus what that picture takes — where
        both were measured in an earlier load and the size is known; else its whole figure."""
        whole = max(self.need, self.peak, self.known_load)
        if pixels is None or self.known_held <= 0 or self.known_load <= 0:
            return whole
        took = _sized(self.by_pixels, max(whole - self.known_held, 0), pixels)
        return min(whole, max(self.known_load, self.known_held + took))


def _checked_entry(tag: str, entry: Any) -> dict[str, Any]:
    """One build of the agent's plan, of the shape the agent writes — the agent checked the build's
    files before writing it; this is the server's own refusal of a class it never loads."""
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or entry.get("task") not in RUNNERS:
        raise ModelFault(f"{tag}: not a build of a task this server runs")
    name = entry.get("pipeline")
    classes = entry.get("classes")
    if not isinstance(name, str) or not _IDENTIFIER.match(name) or _NEVER.match(name) or not isinstance(classes, dict):
        raise ModelFault(f"{tag}: not a pipeline class this server loads")
    if not isinstance(entry.get("memory_bytes"), int) or entry["memory_bytes"] <= 0:
        raise ModelFault(f"{tag}: the plan says no memory it needs")
    if entry["task"] == SPEECH_TASK:
        _checked_speech(tag, entry, name)
    elif "speech" in entry or "parts" in entry or "voices" in entry:
        raise ModelFault(f"{tag}: only a speech build names a speech shape, parts or voices")
    if entry["task"] == SOUND_TASK:
        # A sound build (D347): a pipeline this server makes sound with, loaded whole; a
        # sound shape and no predict shape, so `/v1/predict` has nothing to take.
        if name not in SOUND_PIPELINES or any(entry.get(k) for k in (
                "modular", "turns", "answers", "reference_pictures", "quantized", "start_picture")):
            raise ModelFault(f"{tag}: not a pipeline this server makes sound with")
        if "inputs" in entry or not isinstance(entry.get("sounds"), dict) or not entry["sounds"]:
            raise ModelFault(f"{tag}: a sound build has a sound shape and no predict shape")
    elif "sounds" in entry:
        raise ModelFault(f"{tag}: only a sound build names a sound shape")
    if entry["task"] == ENHANCE_TASK:
        # An enhancement build (D359): a network from a package its set pins (D363), loaded
        # whole in float32; an enhancement shape and no predict shape.
        classes = entry.get("classes")
        if name not in ENHANCE_LOADERS or not isinstance(classes, dict) or classes.get("pipelines") != [name] \
                or entry.get("dtype") != "float32" or any(entry.get(k) for k in (
                    "modular", "turns", "answers", "reference_pictures", "quantized", "start_picture", "variant")):
            raise ModelFault(f"{tag}: not a network this server cleans a recording with")
        if "inputs" in entry or not isinstance(entry.get("enhancements"), dict) or not entry["enhancements"]:
            raise ModelFault(f"{tag}: an enhancement build has an enhancement shape and no predict shape")
        if not isinstance(entry.get("marks", False), bool):
            raise ModelFault(f"{tag}: the plan says whether its network re-synthesises by something other than "
                             "true or false")
    elif "enhancements" in entry or "marks" in entry:
        raise ModelFault(f"{tag}: only an enhancement build names an enhancement shape or a mark")
    if entry["task"] == CUTOUT_TASK:
        # A cutout build (D386): a network whose code comes from its package, loaded whole in
        # float32; a cutout shape and no predict shape.
        classes = entry.get("classes")
        if name not in CUTOUT_LOADERS or not isinstance(classes, dict) or classes.get("pipelines") != [name] \
                or entry.get("dtype") != "float32" or any(entry.get(k) for k in (
                    "modular", "turns", "answers", "reference_pictures", "quantized", "start_picture", "variant")):
            raise ModelFault(f"{tag}: not a network this server cuts a picture out with")
        if "inputs" in entry or not isinstance(entry.get("cutouts"), dict) or not entry["cutouts"]:
            raise ModelFault(f"{tag}: a cutout build has a cutout shape and no predict shape")
    elif "cutouts" in entry:
        raise ModelFault(f"{tag}: only a cutout build names a cutout shape")
    modular = entry.get("modular")
    if modular is not None:
        components = modular.get("components") if isinstance(modular, dict) else None
        if (not isinstance(modular, dict) or not isinstance(modular.get("blocks"), str)
                or not _IDENTIFIER.match(modular["blocks"]) or not isinstance(modular.get("drop"), list)
                or not all(isinstance(k, str) and _IDENTIFIER.match(k) for k in modular["drop"])
                or not isinstance(components, dict)
                or not all(isinstance(k, str) and _IDENTIFIER.match(k) and isinstance(v, list) and len(v) == 3
                           and all(isinstance(x, str) and _IDENTIFIER.match(x) for x in v)
                           for k, v in components.items())):
            raise ModelFault(f"{tag}: the plan names a modular pipeline by something other than plain names")
    answers = entry.get("answers")
    if answers is not None and (not isinstance(answers, dict) or not isinstance(answers.get("inputs"), dict)
                                or not all(isinstance(answers.get(k), str) and _IDENTIFIER.match(answers[k])
                                           for k in ("model", "processor"))):
        raise ModelFault(f"{tag}: the plan names its answering component by something other than plain names")
    clip_rule = clip_rule_of(entry)
    if clip_rule is not None and (not isinstance(clip_rule, dict) or set(clip_rule) != set(CLIP_RULE_FIELDS)
                                  or not all(isinstance(clip_rule[k], int) and not isinstance(clip_rule[k], bool)
                                             and 0 < clip_rule[k] <= most for k, most in CLIP_RULE_FIELDS.items())):
        raise ModelFault(f"{tag}: the plan bounds a clip by something other than its bytes, seconds, frames and pixels")
    turns = entry.get("turns")
    if turns is not None and (not isinstance(turns, list) or not turns
                              or not all(isinstance(k, str) and _IDENTIFIER.match(k) for k in turns)):
        raise ModelFault(f"{tag}: the plan names its text encoders by something other than component names")
    deadline = entry.get("deadline_s")
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                                 or not 0 < deadline <= MOST_DEADLINE_S):
        raise ModelFault(f"{tag}: the plan's deadline is not a number of seconds up to {MOST_DEADLINE_S:.0f}")
    if not isinstance(entry.get("start_picture", False), bool):
        raise ModelFault(f"{tag}: the plan says whether it starts from a picture by something other than true or false")
    built = entry.get("picture_pipeline")
    if built is not None and (entry["task"] != TEXT_TO_VIDEO or entry.get("start_picture") is not True
                              or built != PICTURE_PIPELINES.get(name)):
        # Only the pipeline this server builds from the build's own, for a clip's build that takes a
        # picture (D282): never a class the plan chose.
        raise ModelFault(f"{tag}: not a pipeline this server builds from {name} to start a clip from a picture")
    if not isinstance(entry.get("reference_pictures", False), bool):
        raise ModelFault(f"{tag}: the plan says whether it draws from reference pictures by something other than "
                         "true or false")
    if entry["task"] == TEXT_TO_VIDEO and entry.get("reference_pictures") and name not in CLIP_REFERENCES:
        # Only a pipeline this server counts and hands reference pictures to for a clip (D284).
        raise ModelFault(f"{tag}: not a pipeline this server hands reference pictures to for a clip")
    if "unguided" in entry and (entry["unguided"] is not True or entry["task"] != TEXT_TO_VIDEO):
        # Said only of a clip's build distilled to draw without guidance (D297), and only as true.
        raise ModelFault(f"{tag}: only a clip's build says it draws without guidance, and only as true")
    quantized = entry.get("quantized")
    if quantized is not None and (quantized not in QUANTIZED_FORMS or entry["task"] == SPEECH_TASK
                                  or entry.get("modular") is not None):
        # GPM's own 8-bit layers (D292): a pipeline's diffusers models, loaded by this server's own code.
        raise ModelFault(f"{tag}: not a build this server loads 8-bit (quantized: int8, a pipeline of model_index.json)")
    if name in ENCODED_BY and not entry.get("turns"):
        # Loaded whole, its own pipeline would encode its prompts, which needs a library the engine's
        # set does not carry (D284): every prompt of such a build goes through its text half.
        raise ModelFault(f"{tag}: a build of {name} is served in turns only — its own prompt encoding needs a "
                         "library the engine's set does not carry")
    driven = entry.get("speech_driven")
    if driven is not None and (driven is not True or entry["task"] != TEXT_TO_VIDEO or name not in SPEECH_DRIVEN
                               or not entry.get("modular") or entry.get("turns")):
        # Said only of a clip's build of a speech-driven modular pipeline this server knows, loaded
        # whole, and only as true (D338).
        raise ModelFault(f"{tag}: not a speech-driven pipeline this server makes a picture speak with")
    if entry["task"] == TEXT_TO_VIDEO and not driven and (entry.get("modular") or name in MODULAR_CLIPS):
        if name not in MODULAR_CLIPS or not entry.get("modular"):
            raise ModelFault(f"{tag}: the only modular pipelines this server makes clips with are speech-driven, "
                             "or make a clip with its sound")
        if not turns or entry.get("unguided") is not True:
            # Its halves are too large to be held together for nothing, and its blocks take no guidance.
            raise ModelFault(f"{tag}: a build of {name} is served in turns, and without guidance, only")
    elif turns and entry.get("modular"):
        raise ModelFault(f"{tag}: only a modular clip's build is loaded in turns by its blocks")
    if "decode_in_tiles" in entry and (not isinstance(entry["decode_in_tiles"], bool) or entry["task"] != TEXT_TO_VIDEO):
        raise ModelFault(f"{tag}: only a clip's build says how its decoder decodes, as true or false")
    if entry["task"] == TEXT_TO_VIDEO:
        missing = encoder_missing()
        if missing:
            raise ModelFault(f"{tag}: {missing}")
    return entry


def _checked_speech(tag: str, entry: dict[str, Any], name: str) -> None:
    """A speech build's plan entry (D268): a model class this server speaks with; no way of loading
    a picture's; a speech shape and no predict shape — so `/v1/predict` has nothing to take — its
    parts by name, the watermark among them, and its voices, each by a seed."""
    if name not in SPEECH_LOADERS or any(entry.get(k) for k in ("modular", "turns", "answers", "reference_pictures",
                                                                 "variant")):
        raise ModelFault(f"{tag}: not a speech model this server loads")
    if "inputs" in entry or not isinstance(entry.get("speech"), dict) or not entry["speech"]:
        raise ModelFault(f"{tag}: a speech build has a speech shape and no predict shape")
    parts = entry.get("parts")
    if not isinstance(parts, list) or "watermark" not in parts or not set(parts) <= {"watermark", "hebrew"}:
        raise ModelFault(f"{tag}: a speech build's parts are its watermark and, where it has one, its Hebrew step")
    voices = entry.get("voices")
    if not isinstance(voices, dict) or DEFAULT_VOICE not in voices or not all(
            isinstance(k, str) and _IDENTIFIER.match(k) and isinstance(v, dict) and type(v.get("seed")) is int
            for k, v in voices.items()):
        raise ModelFault(f"{tag}: a speech build's voices are names, each with its seed, `{DEFAULT_VOICE}` among them")
    deadline = entry.get("deadline_s")
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                                 or not 1 <= deadline <= 3600):
        raise ModelFault(f"{tag}: a deadline is 1 to 3600 seconds")


def _stack() -> str:
    """The libraries a build runs on, by their installed versions — read without importing them. A
    figure measured on one stack is not trusted on another (D233): an upgrade may change what a
    picture takes."""
    import importlib.metadata
    import platform

    found = []
    # torchvision too (D240): where it is installed, transformers' image processors are its.
    for name in ("torch", "diffusers", "transformers", "torchvision"):
        try:
            found.append(f"{name}={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            found.append(f"{name}=absent")
    return " ".join([f"python={platform.python_version()}", *found])


#: The model packages each task's builds run on beside the libraries `_stack` names (D265, D266): a
#: figure a speech build measured is kept under their versions too, and only a speech build's — so
#: a set that gains a package keeps every picture build's figures.
TASK_PACKAGES = {SPEECH_TASK: ("voxcpm", "audioseal")}


def _packages(task: Any) -> str:
    """The installed versions of the packages a task's builds run on (`TASK_PACKAGES`); empty for a
    task of none."""
    import importlib.metadata

    found = []
    for name in TASK_PACKAGES.get(task, ()):
        try:
            found.append(f"{name}={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            found.append(f"{name}=absent")
    return " ".join(found)


def _kept_by_size(kept: Any) -> dict[int, int]:
    """Figures by picture size as the sizes file keeps them — pixels as decimal text, bytes as a
    whole number — any entry not of that shape left out."""
    known: dict[int, int] = {}
    if isinstance(kept, dict):
        for size, took in kept.items():
            if isinstance(size, str) and size.isascii() and size.isdecimal() and int(size) > 0 \
                    and type(took) is int and took >= 0:
                known[int(size)] = took
    return known


#: How far past the reference pixels a request with references was measured with its rate of
#: references is used (D261): twice as many.
SPLIT_REACH = 2


def _kept_by_split(kept: Any) -> dict[tuple[int, int], int]:
    """Figures by the pixels of a picture and of its references, as the sizes file keeps them —
    `"<picture>+<references>"`, bytes as a whole number — any entry not of that shape left out."""
    known: dict[tuple[int, int], int] = {}
    if isinstance(kept, dict):
        for key, took in kept.items():
            picture, plus, references = key.partition("+") if isinstance(key, str) else ("", "", "")
            if plus and all(p.isascii() and p.isdecimal() and int(p) > 0 for p in (picture, references)) \
                    and type(took) is int and took >= 0:
                known[(int(picture), int(references))] = took
    return known


def _kept_by_clip(kept: Any) -> dict[tuple[int, int], int]:
    """Figures by clip size as the sizes file keeps them — `pixels:frames` as decimal text, bytes
    as a whole number — any entry not of that shape left out."""
    known: dict[tuple[int, int], int] = {}
    if isinstance(kept, dict):
        for size, took in kept.items():
            pixels, _, frames = size.partition(":") if isinstance(size, str) else ("", "", "")
            if all(part.isascii() and part.isdecimal() and int(part) > 0 for part in (pixels, frames)) \
                    and type(took) is int and took >= 0:
                known[(int(pixels), int(frames))] = took
    return known


def _kept_clips(record: dict[str, Any]) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """A build's clip figures as the sizes file keeps them, whole and in tiles (D377). A
    record that has `by_clip_tiled`, even empty, was written by a server that keeps the two apart, so
    its `by_clip` holds only clips decoded whole. One without it was written before: its `by_clip` may
    hold clips a build saying `decode_in_tiles: true` decoded in tiles, so they are read as tiled
    figures alone — an over-count where they were whole, never an under-count — and whole clips are
    measured again."""
    if "by_clip_tiled" in record:
        return _kept_by_clip(record.get("by_clip")), _kept_by_clip(record.get("by_clip_tiled"))
    return {}, _kept_by_clip(record.get("by_clip"))


def _sized_clip(by_clip: dict[tuple[int, int], int], whole: int, pixels: int, frames: int) -> Optional[int]:
    """What a clip takes on the GPU beyond what its build holds, from the clips measured (D263):
    a size measured, at what it took; else, below a clip measured with at least its pixels and at
    least its frames, the nearest such clip's figure scaled down by pixels alone — not by frames:
    a pipeline's decoder may take much the same for few frames as for many — and never below what
    a clip of no more pixels and no more frames took; never more than `whole`. None where no clip
    at or above it was measured."""
    smaller = max((took for (p, f), took in by_clip.items() if p <= pixels and f <= frames), default=0)
    if (pixels, frames) in by_clip:
        return min(whole, max(by_clip[(pixels, frames)], smaller))
    larger = [(p, f) for p, f in by_clip if p >= pixels and f >= frames]
    if not larger:
        return None
    nearest = min(larger)  # the fewest pixels at or above its own, then the fewest frames
    scaled = -(-by_clip[nearest] * pixels // nearest[0])
    return min(whole, max(scaled, smaller))


def clip_frames_bytes(pixels: int, frames: int) -> int:
    """What a clip of `frames` asked takes in the server's own memory for the frames its pipeline
    hands back, beyond the GPU's (D263): counted at one frame more than asked, the most it hands back
    — each pipeline on the task's list rounds the count to one more than a multiple of its VAE's
    temporal factor from below (`frames // t * t + 1`: 80 asked, 81 made; 81 asked, 81 made). The
    GPU's figures are kept by the count asked, each measured from what that count drew."""
    return pixels * (frames + 1) * CLIP_BYTES_A_PIXEL


def _sized(by_pixels: dict[int, int], whole: int, pixels: Optional[int]) -> int:
    """What a picture of `pixels` takes beyond what its build holds, from what sizes were seen to
    take (D233), never more than `whole`."""
    if pixels is None or pixels <= 0:
        return whole
    smaller = max((took for size, took in by_pixels.items() if size < pixels), default=0)
    if pixels in by_pixels:
        return min(whole, max(by_pixels[pixels], smaller))
    larger = [size for size in by_pixels if size > pixels]
    if not larger:
        return whole
    nearest = min(larger)
    scaled = -(-by_pixels[nearest] * pixels // nearest)
    return min(whole, max(scaled, smaller))


def _sized_with(by_pixels: dict[int, int], whole: int, pixels: Optional[int], references: int,
                by_total: Optional[dict[int, int]] = None,
                by_split: Optional[dict[tuple[int, int], int]] = None) -> int:
    """What a request may take beyond what its build holds where it sends reference pictures of
    `references` pixels in all (D242), from what pictures alone took (`by_pixels`) and what
    requests with references took by the pixels of both (`by_total`) and of each apart
    (`by_split`). The references are read by the same model beside the picture it draws, so within
    the sizes seen the request is counted as one picture of both together.

    Past the largest seen, the picture alone at what its size takes, and its references beside it
    at the most per pixel references were seen to take beyond their picture alone — where a request
    with references was measured with its picture's pixels apart (D261) — and never below what a
    smaller picture, or a smaller request with references, took. Before any was measured so (D252): references at the most
    a whole request with references was seen to take per pixel — before any was, at the most a
    picture alone took per pixel — never below the request's pixels at that rate; and where nothing
    was measured, the whole figure taken as a picture of `REFERENCE_PIXELS`'s, scaled by pixels,
    never below it. It may be more than the whole figure."""
    by_total = by_total or {}
    # A picture of as many pixels takes at least what a picture and its references of that many
    # together do: the same to attend over, and more to decode. So both are what was seen.
    seen = dict(by_pixels)
    for size, took in by_total.items():
        seen[size] = max(took, seen.get(size, 0))
    alone = _sized(by_pixels, whole, pixels)
    if references <= 0:
        return max(_sized(seen, whole, pixels), alone)
    largest = max(seen, default=0)
    if pixels is not None and pixels > 0 and pixels + references <= largest:
        return max(_sized(seen, whole, pixels + references), alone)
    drawn = pixels if pixels is not None and pixels > 0 else largest or REFERENCE_PIXELS
    if not seen:
        # Nothing measured: the whole figure is the picture's alone already — taken as a megapixel's.
        return max(whole, -(-whole * (drawn + references) // REFERENCE_PIXELS))
    # D252's count: references at the most a whole request with references was seen to take per
    # pixel (before any was, a picture alone's), never below all its pixels at that rate, nor below
    # what any smaller picture or request with references took — every size seen is smaller here.
    per_size, per_took = max((by_total or by_pixels).items(), key=lambda item: item[1] / item[0])
    beside = -(-per_took * references // per_size)
    cautious = max(_sized(by_pixels, whole, drawn) + beside, -(-per_took * (drawn + references) // per_size),
                   max(seen.values()))
    # Only a split whose picture's size alone is known from what was measured says what its
    # references took beyond it — past every picture seen, `_sized` gives the whole figure, and the
    # difference would be nothing measured (D261).
    covered = max(by_pixels, default=0)
    splits = [(p, r, took) for (p, r), took in (by_split or {}).items() if 0 < p <= covered and r > 0]
    if not splits:
        return cautious
    # What a reference pixel took beyond its picture alone, at the most any such request did: a
    # request measured mostly of references counts them at their own rate, never at nothing.
    rate_p, rate_r = max(((max(took - _sized(by_pixels, whole, p), 0), r) for p, r, took in splits),
                         key=lambda item: item[0] / item[1])
    measured = max(_sized(by_pixels, whole, drawn) + -(-rate_p * references // rate_r), max(seen.values()))
    # Used for up to twice the reference pixels it was measured with; further, a light measurement
    # says too little, and the count is the higher of the two — never lower for one pixel more.
    return measured if references <= SPLIT_REACH * max(r for _, r, _ in splits) else max(measured, cautious)


#: What makes a build the one it is, loaded the way it is: the fields of its plan entry a figure
#: measured of it depends on. A field the plan gains later — what a request may ask of the build —
#: is no part of it, so a new ability never makes a machine forget what it measured (D243).
_IDENTITY_FIELDS = ("path", "task", "dtype", "variant", "pipeline", "classes", "modular", "turns", "quantized")


def _identity(entry: dict[str, Any]) -> str:
    """A digest of what makes a build the one it is, loaded the way it is (`_IDENTITY_FIELDS`)."""
    kept = {k: entry[k] for k in _IDENTITY_FIELDS if k in entry}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()


def _identity_before(entry: dict[str, Any]) -> str:
    """The digest a server before D242 kept a build's figures under: its `inputs` counted in, as
    they then were. Read so that an upgrade does not forget what a machine measured — a machine
    that fits a build only by those figures could not load it again to measure them."""
    kept = {k: entry[k] for k in (*_IDENTITY_FIELDS, "inputs") if k in entry}
    if isinstance(kept.get("inputs"), dict):
        kept["inputs"] = {k: v for k, v in kept["inputs"].items() if k != "images"}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()


def _same_build(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Whether two entries are the same build, loaded the same way: all but whether it is pinned
    and the memory it is said to need, which change without a reload."""
    ignored = ("pinned", "memory_bytes")
    return {k: v for k, v in before.items() if k not in ignored} == {k: v for k, v in after.items() if k not in ignored}


class Server:
    """The builds the plan names, their loads and their requests, and the memory they take."""

    def __init__(self, plan_path: Optional[str], *, runtime: Any = None, loader: Callable[..., Any] = load_build,
                 available: Optional[Callable[[], Optional[int]]] = None,
                 total: Optional[Callable[[], Optional[int]]] = None,
                 host_available: Optional[Callable[[], Optional[int]]] = None,
                 host_total: Callable[[], Optional[int]] = total_memory,
                 clock: Callable[[], float] = time.monotonic, deadline_s: float = DEADLINE_S,
                 sleep: Callable[[float], None] = time.sleep, settle_s: float = SETTLE_S) -> None:
        self.plan_path = plan_path
        self.runtime = runtime
        self.loader = loader
        #: What the build loading now was let in at: in memory before it counts as loaded (D251).
        self._loading_need = 0
        #: Whether the device's memory is its own, apart from the machine's — a card's (D295).
        self.own_memory = bool(getattr(runtime, "own_memory", False))
        #: What the device has available: on a card its free memory, which leaves out what this
        #: process holds there already; on shared memory what the machine has beyond what this
        #: server's builds hold (D251). And the device's whole memory: the card's, or the machine's.
        #: `_reading` says beside it whether what this server's builds hold was taken off it — only
        #: from the kernel's level, which may already count it used (D305).
        read = available or (runtime.available if self.own_memory else None)
        self._reading: Callable[[], tuple[Optional[int], bool]] = (
            (lambda: (read(), False)) if read is not None else (lambda: read_available(self._in_memory)))
        self.available: Callable[[], Optional[int]] = lambda: self._reading()[0]
        self.total = total or (runtime.total if self.own_memory else total_memory)
        #: On a card, the machine's own memory, which what the server holds on the processor's side
        #: — a clip's frames (D263) — is counted against apart from the card (D295): `MemAvailable`
        #: on Linux, and its total, of which a margin is kept for the system.
        self.host_available = host_available or available_memory
        self.host_total = host_total
        self.clock, self.deadline_s = clock, deadline_s
        self.sleep, self.settle_s = sleep, settle_s
        self.builds: dict[str, Build] = {}
        #: Builds the plan no longer names, with a request still in them.
        self._retiring: list[Build] = []
        self.reserve = 0
        #: The plan's attempt number: a pinned build that failed is tried again only when it changes —
        #: the agent's hold, at its own backoff (D219 (1)).
        self.attempt: Any = None
        #: The digest of the plan read last, once its pinned builds' loads have their outcome.
        self.applied: Optional[str] = None
        self._seen: Optional[tuple[int, int]] = None
        #: Short: the table of builds. Long: one load at a time, its fit check and evictions inside.
        self._state = threading.Lock()
        self._loading = threading.Lock()
        #: Loads and requests running now, and how many have begun (or builds been unloaded) in all:
        #: a measurement is taken only from one that ran with nothing else in the process, since
        #: Metal's figure is the whole process's (D220).
        self._active = 0
        self._starts = 0
        #: The build whose clip, of a size never measured here, runs alone — or waits for what runs
        #: now to end so that it may (D263). While it is set no other load or request begins.
        self._alone: Optional[Build] = None
        #: Builds unloaded in all, and when the last was — by a load, a request, a clip, the pool or
        #: a plan (D361): a reading taken before an unload is read again, and on memory the
        #: machine shares no other build is unloaded for room, nor a request refused for want of
        #: one, until what the last gave back may show.
        self._unloads = 0
        self._unloaded_at: Optional[float] = None
        self.why_not: Optional[str] = runtime.unavailable() if runtime is not None else "PyTorch is not loaded"
        #: The libraries' versions the sizes' figures are kept for (D233).
        self.stack = _stack()
        #: One save of the sizes' figures at a time, its snapshot and its rename together.
        self._saving = threading.Lock()

    # --- the plan ---

    def watch(self) -> None:
        while True:
            try:
                self.read_plan_if_changed()
            except Exception:  # noqa: BLE001 — a bad look never ends the watching
                log.exception("the plan could not be read")
            time.sleep(PLAN_POLL_S)

    def read_plan_if_changed(self) -> bool:
        if not self.plan_path:
            return False
        try:
            status = os.stat(self.plan_path)
        except OSError:
            return False
        seen = (status.st_mtime_ns, status.st_size)
        if seen == self._seen:
            return False
        with open(self.plan_path, "rb") as handle:
            raw = handle.read()
        self._seen = seen
        self.apply_plan(raw)
        return True

    def apply_plan(self, raw: bytes) -> None:
        """Take a plan: builds it no longer names unloaded (once no request is in them), the rest
        updated, and every pinned build loaded where it fits — then say the plan is read."""
        digest = hashlib.sha256(raw).hexdigest()
        plan = json.loads(raw)
        if not isinstance(plan, dict):
            raise ValueError("the plan is not an object")
        reserve, before = plan.get("reserve_bytes"), self.reserve
        self.reserve = int(reserve) if isinstance(reserve, int) and reserve >= 0 else 0
        if self.own_memory and self.reserve != before and self.why_not is None:
            # PyTorch's own limit on a card is the card less the reserve (D295): set again as it moves.
            self.runtime.hold_to_budget(self.reserve)
        asked_again = plan.get("attempt") != self.attempt
        self.attempt = plan.get("attempt")
        planned = plan.get("builds") if isinstance(plan.get("builds"), dict) else {}
        kept = self._read_sizes()
        with self._state:
            for tag in [t for t in self.builds if t not in planned]:
                self._retire(self.builds.pop(tag))
            for tag, entry in planned.items():
                current = self.builds.get(tag)
                try:
                    entry, fault = _checked_entry(tag, entry), None
                except ModelFault as no:
                    entry, fault = {}, str(no)
                if fault is None and self.why_not is None and self.runtime is not None:
                    # What the device itself cannot run — bfloat16 on a card below 8.0 (D295) — is the
                    # build's fault, said before anything of it loads.
                    refusal = getattr(self.runtime, "refusal", None)
                    said = refusal(entry) if refusal is not None else None
                    fault = f"{tag}: {said}" if said else None
                if current is not None and fault is None and current.fault is None and _same_build(current.entry, entry):
                    current.entry = entry  # pinned or not, and the memory it needs, may change
                    continue
                if current is not None:
                    self._retire(current)  # another build under the same name: loaded afresh
                self.builds[tag] = Build(tag, entry, fault=fault)
                if fault is None:
                    made = self.builds[tag]
                    made.by_pixels, made.known_held, made.known_load = self._known_sizes(kept, tag, entry)
                    made.by_total = self._known_totals(kept, tag, entry)
                    made.by_split = self._known_splits(kept, tag, entry)
                    record = self._kept_record(kept, tag, entry)
                    made.by_clip, made.by_clip_tiled = ({}, {}) if record is None else _kept_clips(record)
            self._drop_retired()
        for build in [b for b in list(self.builds.values())
                      if b.pinned and not b.loaded and b.fault is None and (b.error is None or asked_again)]:
            try:
                self.ensure_loaded(build)
            except (DoesNotFit, ModelFault):
                pass  # said in the build's error
        self.applied = digest

    # --- what each picture size takes, kept across a restart (D233, D252) ---

    @property
    def sizes_path(self) -> Optional[str]:
        return f"{self.plan_path}.sizes.json" if self.plan_path else None

    def _read_sizes(self) -> dict[str, Any]:
        """The sizes file, if it is one this server wrote for these libraries — else nothing known."""
        if not self.sizes_path:
            return {}
        try:
            with open(self.sizes_path, encoding="utf-8") as handle:
                kept = json.load(handle)
        except Exception:  # noqa: BLE001 — a file that cannot be read costs the figures, never the plan
            return {}
        if not isinstance(kept, dict) or kept.get("stack") != self.stack or not isinstance(kept.get("builds"), dict):
            return {}
        return kept["builds"]

    @staticmethod
    def _known_sizes(kept: dict[str, Any], tag: str, entry: dict[str, Any]) -> tuple[dict[int, int], int, int]:
        """What a build's picture sizes took in an earlier run of this server, and what it held and
        its load took (D234) — only where the build is the same one, loaded the same way."""
        record = Server._kept_record(kept, tag, entry)
        if record is None:
            return {}, 0, 0
        known = _kept_by_size(record.get("by_pixels"))
        held, load = record.get("held"), record.get("load")
        if not (type(held) is int and type(load) is int and 0 < held <= load):
            held, load = 0, 0
        return known, held, load

    @staticmethod
    def _known_totals(kept: dict[str, Any], tag: str, entry: dict[str, Any]) -> dict[int, int]:
        """What requests with reference pictures took in an earlier run of this server, by the
        pixels of the picture and its references together (D252) — only for the same build."""
        record = Server._kept_record(kept, tag, entry)
        return {} if record is None else _kept_by_size(record.get("by_total"))

    @staticmethod
    def _known_splits(kept: dict[str, Any], tag: str, entry: dict[str, Any]) -> dict[tuple[int, int], int]:
        """What requests with reference pictures took in an earlier run, by the pixels of their
        picture and of their references apart (D261) — only for the same build."""
        record = Server._kept_record(kept, tag, entry)
        return {} if record is None else _kept_by_split(record.get("by_split"))

    @staticmethod
    def _kept_record(kept: dict[str, Any], tag: str, entry: dict[str, Any]) -> Optional[dict[str, Any]]:
        record = kept.get(tag)
        if not isinstance(record, dict) or record.get("build") not in (_identity(entry), _identity_before(entry)):
            return None
        if record.get("packages", "") != _packages(entry.get("task")):
            return None  # measured on another version of a package the build runs on (D265)
        return record

    def _save_sizes(self) -> None:
        """Written whole, by a rename, one save at a time: a reader never sees half of it, and an
        older snapshot never lands after a newer one. A file that cannot be written costs only the
        figures, never the request."""
        if not self.sizes_path:
            return
        with self._saving:
            with self._state:
                builds = {tag: {"build": _identity(b.entry), "held": b.known_held, "load": b.known_load,
                                "by_pixels": {str(s): v for s, v in sorted(b.by_pixels.items())},
                                "by_total": {str(s): v for s, v in sorted(b.by_total.items())},
                                "by_split": {f"{p}+{r}": v for (p, r), v in sorted(b.by_split.items())},
                                # Whole clips under `by_clip`, the only field a server before
                                # D377 reads; tiled ones apart, which it ignores.
                                **({"by_clip": {f"{p}:{f}": v for (p, f), v in sorted(b.by_clip.items())},
                                    "by_clip_tiled": {f"{p}:{f}": v for (p, f), v in sorted(b.by_clip_tiled.items())}}
                                   if b.by_clip or b.by_clip_tiled else {}),
                                **({"packages": _packages(b.entry["task"])} if b.entry["task"] in TASK_PACKAGES
                                   else {})}
                          for tag, b in self.builds.items()
                          if (b.by_pixels or b.by_total or b.by_clip or b.by_clip_tiled or b.known_held)
                          and b.fault is None}
            try:
                partial = f"{self.sizes_path}.partial"
                with open(partial, "w", encoding="utf-8") as handle:
                    json.dump({"stack": self.stack, "builds": builds}, handle, indent=1, sort_keys=True)
                os.replace(partial, self.sizes_path)
            except Exception:  # noqa: BLE001 — figures not kept are measured again, never a request lost
                log.warning("the picture sizes' figures could not be kept in %s", self.sizes_path)

    def _retire(self, build: Build) -> None:
        """A build the plan no longer names: unloaded now, or once the requests in it end — and
        counted in what this server holds until then."""
        build.leaving = True
        self._retiring.append(build)

    def _drop_retired(self) -> None:
        for build in [b for b in self._retiring if b.busy == 0]:
            self._unload(build)
            self._retiring.remove(build)

    def unload_idle(self, tag: str) -> dict[str, Any]:
        """Unload one build its plan holds on demand and no request is in, for another engine on
        the machine (D274): the pool asks, through the agent. It stays planned, and loads again on
        its next request; a pinned one or one in use is refused (`BuildPinned`, `BuildBusy`)."""
        with self._state:
            build = self.builds.get(tag)
            if build is None:
                raise LookupError(f"{str(tag)[:200]} is not served here")
            if build.pinned:
                raise BuildPinned(f"{tag} is held pinned; only a build held on demand is unloaded")
            if build.busy or build.running or self._alone is build:
                raise BuildBusy(f"{tag} has a request in it")
            if not build.loaded:
                return {"unloaded": False, "freed_bytes": 0}
            freed = build.held
            log.info("unloading %s for room another engine on this machine needs (the pool asked)", tag)
            self._unload(build)
        return {"unloaded": True, "freed_bytes": int(freed)}

    # --- loading, within the machine's memory ---

    def budget(self) -> tuple[Optional[int], str]:
        read = self.runtime.budget() if self.runtime is not None else None
        if read:
            return read, getattr(self.runtime, "budget_from", "metal")
        total = self.total()
        return (int(total * UNREAD_BUDGET_SHARE), "three quarters of memory") if total else (None, "unknown")

    def _loaded(self) -> list[Build]:
        return [b for b in [*self.builds.values(), *self._retiring] if b.loaded]

    def held(self) -> int:
        """What the loaded builds hold idle."""
        return sum(b.held for b in self._loaded())

    def _in_memory(self) -> int:
        """What this server's builds hold, and what the one loading now was let in at (D251)."""
        return self.held() + self._loading_need

    def counted(self) -> int:
        """What the loaded builds are counted at in the fit check: each at its figure (D220)."""
        return sum(b.figure for b in self._loaded())

    def working(self) -> int:
        """What the loaded builds' requests may take beyond what they hold idle — and a running
        clip's frames (D263), on memory the machine shares."""
        return sum(self._kept(b) for b in self._loaded())

    def _kept(self, build: Build) -> int:
        """What a loaded build's request may take of the device beyond what it holds idle: its working
        memory, and a running clip's frames where the device's memory is the machine's (D263) — on a
        card they are the machine's memory, not the card's, counted apart (D295)."""
        return build.working + (0 if self.own_memory else build.extra)

    def _where(self) -> str:
        """What the fit check's available memory is, as its refusals say it."""
        return "the card" if self.own_memory else "the machine"

    def host_margin(self) -> int:
        """What of the machine's own memory is kept for the system on a card (D295): a fifth of it,
        and at least 4 GB."""
        total = self.host_total()
        return max(int((total or 0) * HOST_MARGIN_SHARE), LEAST_HOST_MARGIN)

    def memory(self) -> dict[str, Any]:
        budget, source = self.budget()
        return {"budget_bytes": budget, "budget_from": source, "reserve_bytes": self.reserve,
                "available_bytes": self.available(), "held_bytes": self.held(), "counted_bytes": self.counted(),
                "total_bytes": self.total()}

    def _begin(self) -> tuple[bool, int]:
        """A load or a request begins: whether nothing else was running, and its mark. Under `_state`."""
        alone = self._active == 0
        self._active += 1
        self._starts += 1
        return alone, self._starts

    def _end(self, began: tuple[bool, int]) -> bool:
        """It ends: whether it ran alone — nothing else began, ran or was unloaded meanwhile."""
        with self._state:
            self._active -= 1
            return began[0] and self._starts == began[1]

    def _allocated(self) -> Optional[int]:
        return self.runtime.allocated() if self.runtime is not None else None

    def _from_here(self, began: tuple[bool, int]) -> None:
        """A load or a request begins: where it began alone — the only runs whose figures are kept —
        and the runtime keeps a peak of its own (a card's), that peak starts again now (D295 (2))."""
        reset, forget = getattr(self.runtime, "reset_peak", None), getattr(self.runtime, "forget_peak", None)
        if began[0] and reset is not None:
            reset()
        elif not began[0] and forget is not None:
            forget()

    def _peak(self) -> Optional[int]:
        """The most the run held: the runtime's own peak since the run began, where it keeps one (a
        card's), else what the process holds now, read before the cache is emptied (Metal's, D220)."""
        peak = getattr(self.runtime, "peak", None)
        return peak() if peak is not None else self._allocated()

    def _reached(self, pipeline: Any) -> Optional[int]:
        """The most the run held (`_peak`) — or, for a build in turns, the most it held at any point of
        its last turn, where that is more (D235): an encoder freed mid-request no longer shows."""
        now = self._peak()
        if not isinstance(pipeline, InTurns):
            return now
        reached = pipeline.taken()
        # A turn that did not begin with its image half held, or did not end, is not measured.
        return max(now, reached) if now is not None and reached is not None else None

    def _release(self) -> None:
        if self.runtime is not None:
            self.runtime.release()

    def _acquire(self, lock: Any, until: Optional[float], gone: Callable[[], bool], waiting: str) -> None:
        """`lock`, waited for until `until` (by the server's clock; for ever where None), looking each
        second whether the caller went: a request may wait hours for a clip's worker (D262), and
        one whose caller left must not hold its thread that long. `Cancelled` either way."""
        if until is None:
            lock.acquire()
            return
        while True:
            left = until - self.clock()
            if lock.acquire(timeout=max(0.0, min(1.0, left))):
                return
            if gone():
                raise Cancelled("the caller went")
            if self.clock() >= until:
                raise DeadlinePassed(f"the request's deadline passed while {waiting}")

    def ensure_loaded(self, build: Build, *, wait_s: Optional[float] = None, pixels: Optional[int] = None,
                      gone: Callable[[], bool] = lambda: False) -> None:
        """Load `build` where it fits, unloading the least recently used builds that may yield
        first; `DoesNotFit` or `ModelFault` otherwise, said in the build's error too. A build
        already loaded is served at once, never behind another's load; `wait_s` bounds the wait
        for another load to end (`Cancelled` past it, or when the caller goes), and for the
        machine's figure to show what an unload gave back (D305)."""
        if build.loaded:
            return
        until = None if wait_s is None else self.clock() + wait_s
        self._acquire(self._loading, until, gone, "another build was loading")
        try:
            if build.loaded:
                return
            alone = self._alone
            if alone is not None and alone is not build:
                raise RunningAlone(f"does_not_fit: a clip of {alone.tag} of a size not yet measured here is running "
                                 "alone on this machine (D263); nothing else is loaded until it ends")
            if build.leaving:
                raise ModelFault(f"{build.tag} is no longer planned here")
            if build.fault is not None:
                raise ModelFault(build.fault)
            if self.why_not:
                build.error = self.why_not
                raise ModelFault(self.why_not)
            pipeline = None
            began: Optional[tuple[bool, int]] = None
            try:
                self._make_room(build, pixels, gone, until)
                self._loading_need = build.load_need(pixels)
                with self._state:
                    alone = self._alone
                    if alone is not None and alone is not build:
                        raise RunningAlone(f"does_not_fit: a clip of {alone.tag} of a size not yet measured here is "
                                         "running alone on this machine (D263); nothing else is loaded until it ends")
                    began = self._begin()
                before = self._allocated()
                self._from_here(began)
                pipeline = self.loader(build.entry, self.runtime)
                # Loaded means answered: one made-up input before it is served (D179's rule).
                RUNNERS[build.entry["task"]](pipeline, warm_up_of(build.entry), self.runtime, lambda *_: None,
                                             **clip_options(build.entry))
                # The peak of its load and warm-up — Metal's driver-allocated memory, its cache
                # included — then the cache given back, and what it holds idle (D220).
                peak = self._reached(pipeline)
                self._release()
                idle = self._allocated()
                alone, began = self._end(began), None
                build.measured = (alone and before is not None and peak is not None and idle is not None
                                  and idle > before)
                if build.measured:
                    build.held = idle - before
                    build.peak = max(build.peak, peak - before, build.held)
                    build.known_held, build.known_load = build.held, max(peak - before, build.held)
                else:
                    # Not measured: what an earlier load was measured to hold, else the whole figure —
                    # never more than measured, so its requests are still checked for what they take
                    # beyond it, a load admitted for a smaller picture included (D234).
                    build.held = build.known_held or build.need
                build.error = None
                build.last_used = self.clock()
                build.pipeline = pipeline
                log.info("%s loaded, holding %s", build.tag, gb(build.held))
            except DoesNotFit as no:
                build.error = str(no)
                log.warning("%s: %s", build.tag, no)
                raise
            except Exception as exc:  # noqa: BLE001 — one build that will not load is that build's failure
                if began is None and isinstance(exc, Cancelled):
                    raise  # the caller went while an unload's room was awaited (D305): nothing of it loaded
                if began is not None:
                    self._end(began)
                del pipeline
                build.pipeline, build.held, build.measured = None, 0, False
                self.runtime.release()
                build.error = f"{exc.__class__.__name__}: {str(exc)[:500]}"
                log.error("%s did not load: %s", build.tag, build.error)
                raise ModelFault(build.error) from exc
        finally:
            self._loading_need = 0
            self._loading.release()
        if build.loaded and build.measured:
            self._save_sizes()

    def _make_room(self, build: Build, pixels: Optional[int] = None, gone: Callable[[], bool] = lambda: False,
                   until: Optional[float] = None) -> None:
        """Room for `build`: where it does not fit, this server's builds that may yield are unloaded
        first, least recently used first, until it does — else `DoesNotFit`, with the numbers (D215
        (3), D220 (3)). Where what is available is the kernel's level less what this server's builds
        hold (D251), an unload gives back from nothing to all a build holds beyond the level as read:
        the level counts a build just loaded largely free, and one macOS has compressed as used
        (D305). So builds are unloaded where the build would fit were all of what they hold given
        back, and after each the figure is read again each second, for up to `settle_s`, until it
        fits — never past `until`, after which nothing more is unloaded and it is refused, nor once
        the caller goes (`Cancelled`)."""
        # The most it was seen to need in this process counts too, before the agent's plan says it;
        # against what is available, what this load needs for its picture (D234).
        need, base, freed = max(build.need, build.peak), None, 0
        need_now = build.load_need(pixels)
        unloaded = 0
        while True:
            seen = self._unloads
            budget, _ = self.budget()
            read, held_taken_off = self._reading()
            if held_taken_off:
                # The level less what this server's builds hold: an unload shows at once in what is
                # taken off, and what the level gives back beyond it is read, never assumed (D305) —
                # a figure kept from before a wait would hide memory something else took meanwhile.
                available = read
            else:
                base = read if base is None else base
                # What the system says is available may lag what an unload here just gave back.
                available = None if read is None else max(read, base + freed) if base is not None else read
            with self._state:
                # Each loaded build at its figure, and its requests' share of what is available (D220).
                counted, working = self.counted(), self.working()
                problem = fit_problem(need, budget, counted, available, self.reserve, working, need_now,
                                      self._where())
                if problem is None:
                    return
                # Past the request's deadline nothing more is unloaded: it is refused as it stands.
                late = until is not None and self.clock() >= until
                if self._unloads != seen and not late:
                    continue  # a build was unloaded since the reading: read again (D361)
                # After any unload — this load's, a request's — what it gave back is read, not
                # assumed: nothing more is unloaded, nor the load refused, until it may show (D305).
                if late or self.clock() >= self._room_shows_at():
                    yielding = self._yielding(build)
                    figures, holds = sum(b.figure for b in yielding), sum(b.held for b in yielding)
                    # Each one gone gives back its figure to the budget, its requests' share of what is
                    # available, and what it holds to the machine — twice that where the level may count
                    # it used (D305). Nothing is unloaded for a build that would not fit even so.
                    gives = holds * 2 if held_taken_off else holds
                    if not yielding or late or fit_problem(
                            need, budget, counted - figures, None if available is None else available + gives,
                            self.reserve, working - sum(b.working for b in yielding), need_now) is not None:
                        raise DoesNotFit(problem + self._yield_words(len(yielding), figures, holds, held_taken_off,
                                                                     unloaded, late),
                                         self._refused_figures(need, need_now, budget, counted, figures, available,
                                                               working))
                    log.info("unloading %s, the least recently used, to make room for %s", yielding[0].tag, build.tag)
                    freed += yielding[0].held
                    self._unload(yielding[0])
                    unloaded += 1
                    continue
            if gone():
                raise Cancelled("the caller went")
            self.sleep(SETTLE_POLL_S)

    def _yielding(self, build: Build) -> list[Build]:
        """The builds that may yield for `build`, least recently used first (D215 (3), D361):
        loaded, not `build`, not pinned by the pool (D272), and no request in them — none waiting for
        its worker or its load, running, or running alone (D263). Under `_state`."""
        return sorted((b for b in self.builds.values()
                       if b.loaded and b is not build and not b.pinned and b.busy == 0 and not b.running
                       and self._alone is not b),
                      key=lambda b: b.last_used)

    def _room_shows_at(self) -> float:
        """When what the last unload gave back may show in the reading (D361): `settle_s` after
        it on memory the machine shares, whose count lags (D222, D305); at once on a card, whose
        free memory shows it once the cache is emptied (D295). Under `_state`."""
        if self.own_memory or self._unloaded_at is None:
            return -math.inf
        return self._unloaded_at + self.settle_s

    def _yield_for_request(self, build: Build, short: int, held_taken_off: bool) -> bool:
        """Where a request to `build` is `short` bytes short of what is available beyond the reserve
        and what running requests keep, the least recently used build that may yield is unloaded
        (D361) — only where unloading every such build would cover it: each gives back what it
        holds to what is available, up to twice that where the reading is the kernel's level less
        what the builds hold and the level may count it used (D305); a request's check keeps no idle
        build's working memory (D220 (4)), so that gives nothing more. Whether one was. Under `_state`."""
        yielding = self._yielding(build)
        holds = sum(b.held for b in yielding)
        if not yielding or short > (holds * 2 if held_taken_off else holds):
            return False
        log.info("unloading %s, the least recently used, to make room for a request to %s", yielding[0].tag,
                 build.tag)
        self._unload(yielding[0])
        return True

    def _request_yield_words(self, build: Build, short: int, held_taken_off: bool, unloaded: int,
                             late: bool) -> tuple[str, int]:
        """A request's refusal, `short` bytes short (D361): how many idle builds were unloaded for
        it first, whether its deadline came before more that would have made room could be, and what
        unloading those still loaded that may yield would give back to what is available — with what
        they hold, `yielding_bytes`, which the pool nets out of its shortfall (D273, D305 (4)). Under
        `_state`."""
        yielding = self._yielding(build)
        holds = sum(b.held for b in yielding)
        would = bool(yielding) and short <= (holds * 2 if held_taken_off else holds)
        words = self._unloaded_words(unloaded, late and would)
        if yielding:
            builds, hold = ("build", "it holds") if len(yielding) == 1 else (f"{len(yielding)} builds", "they hold")
            words += (f"; unloading the idle {builds} that may yield would give back {gb(holds)} to what "
                      f"{self._where()} has beyond its reserve")
            if held_taken_off:
                words += f", up to {gb(holds * 2)} where the kernel counts the {gb(holds)} {hold} as used"
        return words, holds

    @staticmethod
    def _unloaded_words(unloaded: int, late: bool) -> str:
        words = f"; {unloaded} idle build{'s' if unloaded != 1 else ''} unloaded for it first" if unloaded else ""
        if late:
            words += "; the request's deadline came before more could be unloaded"
        return words

    def _yield_words(self, count: int, figures: int, holds: int, held_taken_off: bool, unloaded: int,
                     late: bool = False) -> str:
        """What unloading this server's idle builds would give back, by the reading the fit check
        used, as a refusal says it (D305) — and how many were unloaded for it before it was refused,
        and whether the request's deadline came first."""
        words = self._unloaded_words(unloaded, late)
        if not count:
            return words
        builds, hold = ("build", "it holds") if count == 1 else (f"{count} builds", "they hold")
        gives = f"{gb(figures)} to what {self._where()} has beyond its reserve"
        if held_taken_off:
            gives += f", up to {gb(figures + holds)} where the kernel counts the {gb(holds)} {hold} as used"
        return (f"{words}; unloading the idle {builds} that may yield would give back {gb(figures)} to the budget "
                f"and {gives}")

    def _refused_figures(self, need: int, need_now: int, budget: Optional[int], counted: int, figures: int,
                         available: Optional[int], working: int) -> dict[str, Optional[int]]:
        """A load's refusal in numbers (D261): what it needs — the whole figure where the budget would
        not have it even with this server's idle builds gone, else what its picture needs (D305) — and
        what of `counted` those idle builds would give back (D273), which the pool nets out."""
        binding = budget is not None and need > budget - self.reserve - (counted - figures)
        return {"need_bytes": need if binding else min(need, need_now), "available_bytes": available,
                "reserve_bytes": self.reserve, "kept_bytes": working, "budget_bytes": budget,
                "counted_bytes": counted, "yielding_bytes": figures}

    def _unload(self, build: Build) -> None:
        if build.pipeline is not None:
            build.pipeline = None
            build.held, build.measured = 0, False
            self._unloads += 1
            self._unloaded_at = self.clock()
            # What the process holds changed under any load or request running now: none of them
            # is measured (D220).
            self._starts += 1
            if self.runtime is not None:
                self.runtime.release()

    # --- requests ---

    def _deadline_s(self, build: Build, asked: Any, run_limit: Optional[float] = None) -> float:
        """How long a request may run (D262): the pool's run limit where its router says one
        (`run_limit`, D314), else its task's own deadline (a clip's), else the server's — never past
        what the request says, which may only shorten it."""
        limit = float(run_limit) if run_limit is not None else float(build.entry.get("deadline_s") or self.deadline_s)
        if asked is None:
            return limit
        if isinstance(asked, bool) or not isinstance(asked, (int, float)) or not asked > 0 or asked != asked:
            raise BadInput("`deadline_s` is a number of seconds above 0")
        return min(limit, float(asked))

    def predict(self, tag: Any, inputs: Any, gone: Callable[[], bool], ask: Any = None,
                progress: Optional[Callable[[int, Optional[int]], None]] = None,
                deadline_s: Any = None, speech: bool = False, run_limit: Optional[float] = None,
                sound: bool = False, enhance: bool = False, cutout: bool = False) -> dict[str, Any]:
        """One request to a build: what its task does, or — with `ask` saying so — an answer in
        words from the component of it that gives one (D243). `progress(done, total)` is told each
        step a clip's run takes (D262); `deadline_s` shortens its deadline, and `run_limit` — the
        pool's own word (D314) — takes its place. `speech` is a request on the speech path, which a
        speech build answers alone: `/v1/predict` is refused for it, so no app names its voice
        sample (D268). `sound` is a request on the sound path, which a sound build answers alone,
        its bounds held on that one path (D347); `enhance` one on the enhancement path, which an
        enhancement build answers alone, the one path that reads a recording to clean
        (D359); `cutout` one on the cutout path, which a cutout build answers alone, the one path
        that reads a picture at its own size (D386)."""
        if ask not in (None, ANSWER):
            raise BadInput(f"`ask` is left out, or \"{ANSWER}\"")
        with self._state:
            build = self.builds.get(tag) if isinstance(tag, str) else None
            if build is None:
                raise LookupError(f"{str(tag)[:200]} is not served here")
            build.busy += 1
        try:
            speaks = build.entry.get("task") == SPEECH_TASK
            sounds = build.entry.get("task") == SOUND_TASK
            enhances = build.entry.get("task") == ENHANCE_TASK
            cuts = build.entry.get("task") == CUTOUT_TASK
            # Each path's own build first, so a build asked on another's path is told whose it is.
            if cutout and (not cuts or ask is not None or speech or sound or enhance):
                raise BadInput(f"this build cuts out no picture: only an {CUTOUT_TASK} build is asked on {CUTOUT_PATH}")
            if cuts and not cutout:
                raise BadInput(f"a cutout build answers the pool's cutout path alone; {PREDICT_PATH} is refused "
                               "for it (D386)")
            if enhance and (not enhances or ask is not None or speech or sound):
                raise BadInput(f"this build cleans no recording: only an {ENHANCE_TASK} build is asked on "
                               f"{ENHANCE_PATH}")
            if enhances and not enhance:
                raise BadInput(f"an enhancement build answers the pool's enhancement path alone; {PREDICT_PATH} "
                               "is refused for it (D359)")
            if sound and (not sounds or ask is not None or speech):
                raise BadInput(f"this build makes no sound: only a {SOUND_TASK} build is asked on {SOUND_PATH}")
            if speech and (not speaks or ask is not None):
                raise BadInput(f"this build speaks nothing: ask it on {SOUND_PATH if sounds else PREDICT_PATH}")
            if speaks and not speech:
                raise BadInput(f"a speech build answers the pool's speech path alone; {PREDICT_PATH} is refused "
                               "for it (D268)")
            if sounds and not sound:
                raise BadInput(f"a sound build answers the pool's sound path alone; {PREDICT_PATH} is refused "
                               "for it (D347)")
            deadline = self.clock() + self._deadline_s(build, deadline_s, run_limit)
            answering = ask == ANSWER
            if answering and not build.entry.get("answers"):
                # Said before the build is loaded: a refusal of the request itself (D243).
                raise BadInput("this build answers no questions in words")
            shape = (build.entry["answers"]["inputs"] if answering
                     else build.entry.get("speech" if speech else "sounds" if sound
                                          else "enhancements" if enhance else "cutouts" if cutout else "inputs"))
            checked = checked_inputs(inputs, shape or {}, speaking=speech, enhancing=enhance, cutting=cutout)
            if not answering and build.entry.get("task") == TEXT_TO_VIDEO:
                return self._clip(build, checked, gone, deadline, progress)
            size = None if answering else _size(checked)
            pixels = size[0] * size[1] if size else None
            references = 0 if answering else reference_pixels(checked.get("images"))
            if answering:
                # Counted as a picture of the pixels it is shown, drawn: reading them takes less
                # than drawing as many, so never less than it takes.
                # Its words too, a token a character and every token it may generate, at a picture
                # token's pixels: a long conversation is as many tokens as a large picture.
                shown = [picture for message in checked["messages"] for picture in message["images"]]
                words = sum(len(message["content"]) for message in checked["messages"]) \
                    + int(checked.get("max_tokens") or ANSWER_TOKENS)
                # A clip, its header read by its reader before the build is loaded — a clip it
                # cannot read, or past the shape's bounds, refused here — is counted as the
                # pictures it is handed as, at most (D334).
                clip_rule = clip_rule_of(build.entry) or {}
                clips = [message["video"] for message in checked["messages"] if "video" in message]
                if clips and clip_reader_missing():
                    raise ModelFault("this engine's environment holds no PyAV to read a clip by: a build that reads "
                                     "a clip needs a PyTorch set that holds it (D264)")
                if clips and clip_fences_missing():
                    raise ModelFault(f"this engine reads no clip: {clip_fences_missing()} (D334)")
                read = [probe_clip(clip, clip_rule, self._stepper(deadline, gone)) for clip in clips]
                seen = reference_pixels(shown) + sum(clip_counted(facts, clip_rule) for facts in read)
                pixels, named = max(seen + words * ANSWER_PIXELS_A_TOKEN, ANSWER_PIXELS_LEAST), True
            elif references and not build.entry.get("reference_pictures"):
                # Said before the build is loaded or its memory counted: a refusal of the request
                # itself, never a "not now" (D242).
                raise BadInput("this build takes no reference pictures")
            elif references and pixels is None:
                # No size named: counted as the largest picture seen, or a megapixel where that is
                # less — what a pipeline draws when it is told none, or its reference's own size.
                pixels = max(max(build.by_pixels, default=0), REFERENCE_PIXELS)
                named = False
            elif not answering:
                named = True
            # Loaded for the picture and its references together: a size not named, or the two past
            # every size seen, is the whole figure there (D234).
            self.ensure_loaded(build, wait_s=deadline - self.clock(),
                               pixels=pixels + references if pixels is not None and named else None, gone=gone)
            self._acquire(build.worker, deadline, gone, "the build's worker was busy")
            try:
                build.last_used = self.clock()
                step = self._stepper(deadline, gone)

                # A clip's reader decodes its frames inside the request, beside the build: its most counted too.
                reader = CLIP_READER_BYTES if answering and any("video" in m for m in checked["messages"]) else 0
                if enhance:
                    # A recording to clean is decoded inside the request, beside the build (D359);
                    # one its build could not clean by its deadline is refused before it starts.
                    enhance_fits(build.pipeline, checked["audio"], deadline - self.clock())
                    reader = enhance_beside(checked["audio"])
                if cutout:
                    # A picture cut out is decoded, given its alpha and written inside the request,
                    # beside the build, at its own size (D386).
                    sent = inputs.get("image") if isinstance(inputs, dict) else None
                    reader = cutout_beside(checked["image"], len(sent) if isinstance(sent, str) else 0)
                began, before, answered = self._start_request(build, gone, deadline, size, references,
                                                              pixels if references or answering else None,
                                                              beside=reader), None, False
                try:
                    if isinstance(build.pipeline, InTurns):
                        build.pipeline.taken()  # a turn's reading is this request's only if it runs one
                    before = self._allocated()
                    self._from_here(began)
                    if answering:
                        answer = answer_in_words(build.pipeline, build.entry, checked, self.runtime, step)
                    else:
                        answer = RUNNERS[build.entry["task"]](build.pipeline, checked, self.runtime, step)
                    answered = True
                    return answer
                finally:
                    # Only a whole picture, drawn with guidance and from words alone, says what its
                    # size takes (D233): one drawn beside reference pictures took more than its size.
                    # An answer in words says nothing of what a picture takes, and raises no figure.
                    whole = answered and not answering and _guided(checked)
                    self._end_request(build, began, before, pixels if whole and not references else None,
                                      pixels + references if whole and references else None,
                                      counts=not answering and (whole or not references),
                                      split=(pixels, references) if whole and references and pixels and named
                                      else None)
            finally:
                build.last_used = self.clock()
                build.worker.release()
        finally:
            with self._state:
                build.busy -= 1
                self._drop_retired()

    def read_as(self, tag: Any, inputs: Any, gone: Callable[[], bool], deadline_s: Any = None,
                run_limit: Optional[float] = None) -> dict[str, Any]:
        """How a speech build would read `inputs` aloud (D280): the text it would hand its model —
        for Hebrew, the Latin letters from its Hebrew step, with no stress mark (D291) — and whether that
        step read it, decided by `read_aloud` as speech is. Its speech model is never run: no audio,
        nothing marked. The inputs are held to the speech shape and the voice to the build's, as
        for speech.

        **It waits on no generation**: not on the build's worker, which a speech request holds for
        the whole of its speech, nor on any request's memory check. It runs the Hebrew step alone,
        which takes turns only with a speech request's own pass through that step; the step's model
        is part of what the build is counted at, and one pass over at most the task's text is not
        counted beside it. The build is loaded — waiting on another load, as any request does — only
        where the text needs the step's model: a Hebrew word without marks (D279), on a build that has the step.
        Any other text is read without it, loaded or not, and touches no device.

        A pass of the step counts as a request for what the server measures (D220, D233): it
        begins and ends as one — so a load or a request running beside it keeps no figure, as
        beside any other — and gives the cache back after it. While a clip of a size not yet
        measured runs alone (D263) it is refused, `does_not_fit`, as every other request is."""
        with self._state:
            build = self.builds.get(tag) if isinstance(tag, str) else None
            if build is None:
                raise LookupError(f"{str(tag)[:200]} is not served here")
            build.busy += 1
        try:
            if build.entry.get("task") != SPEECH_TASK:
                raise BadInput("only a speech build says how it reads a text aloud")
            if not build.loaded:
                # Read without loading it, but never for a build that could not speak.
                why = (f"{build.tag} is no longer planned here" if build.leaving
                       else build.fault if build.fault is not None else self.why_not)
                if why:
                    raise ModelFault(why)
            deadline = self.clock() + self._deadline_s(build, deadline_s, run_limit)
            checked = checked_inputs(inputs, build.entry.get("speech") or {}, speaking=True)
            text = speech_text(checked, build.entry.get("voices") or {})
            point: Optional[Callable[[str], str]] = None
            if "hebrew" in (build.entry.get("parts") or ()):
                def point(words: str) -> str:
                    self.ensure_loaded(build, wait_s=deadline - self.clock(), gone=gone)
                    build.last_used = self.clock()
                    with self._state:
                        holder = self._alone
                        if holder is not None and holder is not build:
                            raise DoesNotFit(f"does_not_fit: a clip of {holder.tag} of a size not yet measured here "
                                             "runs alone on this machine (D263); no other request runs until it ends")
                        began = self._begin()
                    try:
                        return build.pipeline.hebrew(words)
                    finally:
                        self._release()
                        self._end(began)
            said, hebrew = read_aloud(text, point, self._stepper(deadline, gone))
            return {"read_as": said, "hebrew": hebrew}
        finally:
            with self._state:
                build.busy -= 1
                self._drop_retired()

    def _stepper(self, deadline: float, gone: Callable[[], bool],
                 progress: Optional[Callable[[int, Optional[int]], None]] = None) -> Callable[..., None]:
        """What a runner calls after each step (and a clip's before each frame it encodes): it
        raises `Cancelled` where the deadline passed or the caller went, and tells `progress` the
        step done, where it is told one. A runner calls it at a step's end once the device has done
        the step's queued work (`finish_queued`, D311)."""
        def step(done: Optional[int] = None, total: Optional[int] = None) -> None:
            if self.clock() > deadline:
                raise DeadlinePassed("the request's deadline passed")
            if gone():
                raise Cancelled("the caller went")
            if progress is not None and done is not None:
                progress(done, total)

        return step

    def _clip(self, build: Build, checked: dict[str, Any], gone: Callable[[], bool], deadline: float,
              progress: Optional[Callable[[int, Optional[int]], None]]) -> dict[str, Any]:
        """One clip (D262, D263): refused before the build is loaded where it sends a picture its
        pipeline does not start from, or reference pictures it does not draw from (D284), or — for a
        build distilled to draw without guidance — guidance or a negative prompt (D297); loaded at
        its whole figure; counted by its pixels and frames — each reference picture, or a picture its
        own pipeline starts from, as the frames its pipeline draws it as — its frames' own memory
        beside the GPU's; run alone where its size was never measured here."""
        if checked.get("image") is not None and not build.entry.get("start_picture"):
            raise BadInput("this build takes no picture to start from")
        if checked.get("image") is None and _requires_picture(build.entry):
            raise BadInput("this build makes a clip from a picture: send `image`")
        references = len(checked.get("images") or ())
        if references and not (build.entry.get("reference_pictures") and build.entry["pipeline"] in CLIP_REFERENCES):
            raise BadInput("this build takes no reference pictures")
        speech = SPEECH_DRIVEN.get(build.entry["pipeline"]) if build.entry.get("speech_driven") else None
        track = checked.get("audio")
        if speech is None and track is not None:
            raise BadInput("this build takes no speech track")
        if speech is not None and track is None:
            raise BadInput("this build makes a picture speak: send `audio`, a speech track")
        unguided = _unguided(build.entry)
        if unguided:
            # Distilled to draw without guidance: drawn at 1, as it always is, never at more (D297).
            if isinstance(checked.get("guidance"), (int, float)) and checked["guidance"] > 1:
                raise BadInput("this build is distilled to draw without guidance: send a guidance of 1 or none")
            if checked.get("negative_prompt") is not None:
                raise BadInput("this build is distilled to draw without guidance, so it takes no negative prompt")
            checked = {**checked, "guidance": 1.0}
        clip = MODULAR_CLIPS.get(build.entry["pipeline"]) if build.entry.get("modular") else None
        refused = _not_drawn(clip, checked) if clip is not None else None
        if refused is not None:
            raise BadInput(refused)
        pixels, frames = int(checked["width"]) * int(checked["height"]), int(checked["frames"])
        if clip is not None:
            frames = drawn_frames(clip, frames)  # all of them drawn and handed back, before the cut (D390)
        # What the GPU draws: the clip's frames and, ahead of them, each reference picture's (D284) —
        # or after them, a picture its own pipeline starts from (D297). The frames handed back, which
        # the server's own memory holds, are the clip's alone.
        drawn = frames + references * CLIP_REFERENCES.get(build.entry["pipeline"], 0)
        if checked.get("image") is not None:
            drawn += clip["picture_frames"] if clip is not None else PICTURE_OR_NONE.get(build.entry["pipeline"], 0)
        beside = 0
        if speech is not None:
            # The frames handed back and the track decoded are the server's own memory beside
            # the card's work, whatever its decoder (D338).
            beside = track.decoded_bytes
        while True:
            # A clip waits — its caller there, up to its deadline — for another build's clip running
            # alone to end, rather than be refused its load meanwhile (D263 (3)).
            self._wait_alone(build, deadline, gone)
            try:
                self.ensure_loaded(build, wait_s=deadline - self.clock(), gone=gone)
                break
            except RunningAlone:
                continue  # refused for another build's clip running alone: wait for it, then again
        if speech is not None and decodes_in_tiles(build):
            # Drawn a chunk at a time, each remembering the last (D338). Its decoder's pass
            # decodes the whole clip's frames at the end, so only a decoder in tiles — in time as in
            # space — keeps the card's work to one chunk's, counted and measured by it; otherwise
            # the clip's whole frames. Read once loaded: a build that says nothing tiles where its
            # decoder can (D377), which its load finds.
            drawn = min(frames, speech["chunk_frames"])
        self._acquire(build.worker, deadline, gone, "the build's worker was busy")
        try:
            build.last_used = self.clock()
            step = self._stepper(deadline, gone, progress)
            began, alone = self._start_clip(build, gone, deadline, pixels, frames, drawn, beside)
            before, answered = None, False
            try:
                if isinstance(build.pipeline, InTurns):
                    build.pipeline.taken()  # a turn's reading is this request's only if it runs one
                before = self._allocated()
                self._from_here(began)
                pipeline, built = build.pipeline, build.entry.get("picture_pipeline")
                if built and checked.get("image") is not None and not isinstance(pipeline, InTurns):
                    # Loaded whole: its prompts encoded by its own pipeline, the clip drawn by the one
                    # built from it (D282). In turns, the build does both itself each turn.
                    pipeline = ClipFromPicture(pipeline, build.entry, self.runtime)
                answer = text_to_video(pipeline, checked, self.runtime, step, **clip_options(build.entry))
                answered = True
                return answer
            finally:
                try:
                    # Only a whole clip drawn with guidance says what its size takes, as a picture's (D233)
                    # — or, of a build that never draws with it, any whole clip (D297).
                    whole = answered and (_guided(checked) or unguided)
                    self._end_request(build, began, before, counts=whole, clip=(pixels, drawn) if whole else None)
                finally:
                    with self._state:
                        build.extra = 0
                        if self._alone is build:
                            self._alone = None
                if alone:
                    log.info("%s: a clip of %d frames of %d pixels ran alone (%s)", build.tag, drawn, pixels,
                             "measured" if (pixels, drawn) in build.clips else "not measured")
        finally:
            build.last_used = self.clock()
            build.worker.release()

    def _wait_alone(self, build: Build, deadline: float, gone: Callable[[], bool]) -> None:
        """Until no other build's clip runs alone; `Cancelled` when the caller goes, `DeadlinePassed`."""
        while True:
            with self._state:
                holder = self._alone
            if holder is None or holder is build:
                return
            if gone():
                raise Cancelled("the caller went")
            if self.clock() >= deadline:
                raise DeadlinePassed(f"the request's deadline passed while a clip of {holder.tag} ran alone")
            self.sleep(SETTLE_POLL_S)

    def _start_clip(self, build: Build, gone: Callable[[], bool], deadline: float, pixels: int,
                    frames: int, drawn: Optional[int] = None, beside: int = 0) -> tuple[tuple[bool, int], bool]:
        """Before a clip runs (D263): what it takes on the GPU — a size measured, or one below a
        size measured — and its frames' own memory must fit what the machine has beyond the reserve
        and other builds' running requests, as a picture's must (D220, D222). A size never measured
        here **runs alone**: it waits — its caller there, its deadline not passed — until no other
        load or request runs in this server, and while it waits and runs no other begins; it is
        counted at the build's whole figure and its frames, against all that is available. Short
        on the device, it unloads this server's idle builds that may yield first, as a picture's
        request does (`_start_request`, D361). Its mark, and whether it runs alone."""
        now = self.clock()
        settle_until = min(now if now < build.short_until else now + self.settle_s, deadline)
        # The GPU's share by the frames drawn — reference pictures' among them (D284); the server's own
        # by the frames handed back.
        drawn = frames if drawn is None else drawn
        # And what the request holds beside its frames: a speech track, decoded (D338).
        cpu = clip_frames_bytes(pixels, frames) + beside
        claimed = waited = False
        unloaded = 0
        try:
            while True:
                if waited:
                    # What ran has just ended: the machine's figure lags what it gave back (D222),
                    # so the wait for it to settle starts now, not when this clip arrived.
                    now, waited = self.clock(), False
                    settle_until = min(now + self.settle_s, deadline)
                seen = self._unloads
                available, held_taken_off = self._reading()
                host = self.host_available() if self.own_memory else None
                with self._state:
                    gpu = build.clip_working(pixels, drawn)
                    alone = gpu is None
                    holder = self._alone
                    if holder is not None and holder is not build:
                        blocked: Optional[str] = f"a clip of {holder.tag} runs alone"
                    elif alone and self._active > 0:
                        # Claimed now, so nothing else begins while what runs ends.
                        self._alone, claimed = build, True
                        blocked = "other requests are running"
                    else:
                        blocked = None
                        # Alone, at the build's whole working memory — or, where its load was not
                        # measured (what it holds was taken as its whole figure), the plan's figure.
                        whole = (build.working if build.measured
                                 else max(build.working, build.need - build.known_held))
                        need = (whole if alone else gpu) + (0 if self.own_memory else cpu)
                        others = 0 if alone else sum(self._kept(b) for b in self._loaded()
                                                     if b is not build and b.running)
                        # On a card the frames are the machine's memory, counted apart (D295): what
                        # the machine has beyond its margin and other clips' frames running now.
                        framed = 0 if alone else sum(b.extra for b in self._loaded() if b is not build and b.running)
                        on_device = available is None or need <= available - self.reserve - others
                        on_host = (not self.own_memory or host is None
                                   or cpu <= host - self.host_margin() - framed)
                        if on_device and on_host:
                            build.running, build.extra = True, cpu
                            # Alone, it holds the server until `_clip` lets it go after the run.
                            self._alone = build if alone else self._alone
                            claimed = False
                            return self._begin(), alone
                        # Short on the device: its idle builds that may yield make room, as for a
                        # picture's request (D361). A card's own memory is not the machine's,
                        # so nothing unloaded there makes room for the frames (D295).
                        if not on_device:
                            if self._unloads != seen:
                                continue  # a build was unloaded since the reading: read again
                            shows = self._room_shows_at()
                            if self.clock() < shows:
                                # An unload — its own or another's — may not show yet: nothing more is
                                # unloaded, nor the clip refused, until it may.
                                settle_until = max(settle_until, min(shows, deadline))
                            elif self.clock() < deadline and self._yield_for_request(
                                    build, need - (available - self.reserve - others), held_taken_off):
                                unloaded += 1
                                continue
                if gone():
                    raise Cancelled("the caller went")
                if blocked is not None:
                    # Waiting for another to end is not a memory refusal: it waits up to its deadline.
                    if self.clock() >= deadline:
                        raise DeadlinePassed(f"the request's deadline passed while {blocked}")
                    self.sleep(SETTLE_POLL_S)
                    waited = True
                    continue
                if self.clock() >= settle_until:
                    if settle_until > now:
                        build.short_until = self.clock() + SETTLED_SHORT_S
                    counted = "the build's whole figure, a size not measured here" if alone else "what its size takes"
                    more = f" (and {drawn - frames} more drawn for its reference pictures)" if drawn > frames else ""
                    clip = f"does_not_fit: a clip of {frames} frames{more} of {pixels / 1e6:.2f} megapixels on {build.tag}"
                    if not on_device:
                        running = f", {gb(others)} kept for requests running in other builds" if others else ""
                        where, frames_said = (("the card has", "") if self.own_memory
                                              else ("the machine has", f", with {gb(cpu)} of it for its frames"))
                        with self._state:
                            yielded, holds = self._request_yield_words(
                                build, need - (available - self.reserve - others), held_taken_off, unloaded,
                                self.clock() >= deadline)
                        raise DoesNotFit(
                            f"{clip} needs {gb(need)} — {counted}{frames_said}; {where} "
                            f"{gb(max(available - self.reserve - others, 0))} available beyond its reserve "
                            f"({gb(available)} available, {gb(self.reserve)} reserved{running}){yielded}",
                            {"need_bytes": need, "available_bytes": available, "reserve_bytes": self.reserve,
                             "kept_bytes": others, **({"yielding_bytes": holds} if holds else {})})
                    margin = self.host_margin()
                    running = f", {gb(framed)} held for other clips' frames" if framed else ""
                    raise DoesNotFit(
                        f"{clip} needs {gb(cpu)} of the machine's own memory for its frames, beside the card; the "
                        f"machine has {gb(max(host - margin - framed, 0))} available beyond the {gb(margin)} kept "
                        f"for the system ({gb(host)} available{running})",
                        {"need_bytes": cpu, "available_bytes": host, "reserve_bytes": margin, "kept_bytes": framed})
                self.sleep(SETTLE_POLL_S)
        finally:
            if claimed:
                with self._state:
                    if self._alone is build:
                        self._alone = None

    def _start_request(self, build: Build, gone: Callable[[], bool] = lambda: False,
                       deadline: Optional[float] = None,
                       size: Optional[tuple[int, int]] = None, references: int = 0,
                       counted: Optional[int] = None, beside: int = 0) -> tuple[bool, int]:
        """Before a request runs: the machine must have available, beyond the reserve and what
        requests running in other builds may take, what this one needs beyond what its build
        holds idle — and `beside` it, what a process it runs takes of the machine's memory where that
        is the device's (a clip's reader, D334) — else `does_not_fit`, with the numbers,
        rather than run it into swap (D220). A
        request running in another build is counted at its whole share, what it has taken already
        included: Metal's figure is the process's, so what each has taken cannot be told apart.
        What this one needs is counted for the size of picture it asks for (D233).

        Where it does not fit, this server's builds that may yield are unloaded, least recently used
        first, one at a time, where unloading all of them would make room (D361, amending D220
        (4) and D222): never the build the request is for, one the pool pinned, or one with a request
        in it. The figure is read again each second for up to `settle_s` (D222) — the machine's count
        of available memory lags what a load, a request or an unload just gave back — and after an
        unload on memory the machine shares the next is unloaded only once that wait ends; on a card,
        whose free memory shows an unload at once, the next is unloaded at once. The caller going,
        or the request's deadline, ends the wait; past the deadline nothing more is unloaded."""
        now = self.clock()
        pixels = counted if counted is not None else size[0] * size[1] if size else None
        # Just refused after a whole wait: the ones queued behind it are not made to wait again.
        until = now if now < build.short_until else now + self.settle_s
        if deadline is not None:
            until = min(until, deadline)
        unloaded = 0
        while True:
            seen = self._unloads
            available, held_taken_off = self._reading()
            with self._state:
                holder = self._alone
                if holder is not None and holder is not build:
                    raise DoesNotFit(f"does_not_fit: a clip of {holder.tag} of a size not yet measured here runs alone "
                                     "on this machine (D263); no other request runs until it ends")
                need = build.working_with(pixels, references) + (0 if self.own_memory else beside)
                others = sum(self._kept(b) for b in self._loaded() if b is not build and b.running)
                if not (need > 0 and available is not None and need > available - self.reserve - others):
                    build.running = True
                    return self._begin()
                if self._unloads != seen:
                    continue  # a build was unloaded since the reading: read again (D361)
                late = deadline is not None and self.clock() >= deadline
                shows = self._room_shows_at()
                if self.clock() < shows:
                    # What an unload gave back — this request's, another's or a load's — is read, not
                    # assumed (D305): nothing more is unloaded, nor the request refused, until it may show.
                    until = max(until, shows if deadline is None else min(shows, deadline))
                elif not late and self._yield_for_request(build, need - (available - self.reserve - others),
                                                          held_taken_off):
                    unloaded += 1
                    continue
            if gone():
                raise Cancelled("the caller went")
            if self.clock() >= until:
                if until > now:
                    build.short_until = self.clock() + SETTLED_SHORT_S
                running = f", {gb(others)} kept for requests running in other builds" if others else ""
                sized = (f" for a {size[0]}x{size[1]} picture" if size and need < build.working else "") + \
                    (f" with its reference pictures ({references / 1e6:.2f} megapixels)" if references else "")
                with self._state:
                    yielded, holds = self._request_yield_words(
                        build, need - (available - self.reserve - others), held_taken_off, unloaded,
                        deadline is not None and self.clock() >= deadline)
                raise DoesNotFit(
                    f"does_not_fit: a request to {build.tag} needs {gb(need)} beyond what the build holds{sized}; "
                    f"{self._where()} has {gb(max(available - self.reserve - others, 0))} available beyond its reserve "
                    f"({gb(available)} available, {gb(self.reserve)} reserved{running}){yielded}",
                    {"need_bytes": need, "available_bytes": available, "reserve_bytes": self.reserve,
                     "kept_bytes": others, **({"yielding_bytes": holds} if holds else {})})
            self.sleep(SETTLE_POLL_S)

    def _end_request(self, build: Build, began: tuple[bool, int], before: Optional[int],
                     pixels: Optional[int] = None, total: Optional[int] = None, counts: bool = True,
                     split: Optional[tuple[int, int]] = None,
                     clip: Optional[tuple[int, int]] = None) -> None:
        """After a request — answered, failed or cancelled: the peak it reached raises its build's
        figure where it is more, and what its picture's size takes (D233), or its clip's (D263); the
        cache goes back to the machine (D220)."""
        after = self._reached(build.pipeline)
        self._release()
        with self._state:
            build.running = False
        alone = self._end(began)
        if alone and build.loaded and build.measured and before is not None and after is not None:
            took = max(after - before, 0)
            if counts:
                # Not a request with reference pictures that failed or ran unguided: what it took is
                # kept nowhere to count the next by, so raising the figure would count the same
                # request higher each time it ran (D242).
                build.peak = max(build.peak, build.held + took)
            if pixels is not None and pixels > 0 and took > build.by_pixels.get(pixels, -1):
                build.by_pixels[pixels] = took
                self._save_sizes()
            saved = False
            if total is not None and took > build.by_total.get(total, -1):
                build.by_total[total] = took  # with reference pictures: by all their pixels (D242)
                saved = True  # kept across a restart (D252)
            if split is not None and took > build.by_split.get(split, -1):
                build.by_split[split] = took  # and by the picture's and the references' apart (D261)
                saved = True
            if saved:
                self._save_sizes()
        if alone and build.loaded and clip is not None and before is not None and after is not None:
            # A clip's figure is what its run grew by from just before it, so it is kept whether or
            # not its build's load was measured — else every clip of a build loaded beside another
            # request would run alone until it was loaded again (D263).
            took = max(after - before, 0)
            clips = build.clips  # whole or in tiles, as it decodes (D377)
            if took > clips.get(clip, -1):
                clips[clip] = took  # by its pixels and frames, kept across a restart
                self._save_sizes()

    def give_back(self) -> None:
        """Once a failed or cancelled request's exception has been handled: what its frames held —
        alive until then through the traceback — went to Metal's cache, and goes back now (D220)."""
        self._release()

    def describe(self) -> dict[str, Any]:
        # Whether a clip's reader here is fenced, found once by a child where a build reads clips —
        # outside the lock: the first finding starts a process.
        reads = any(reads_clips(build.entry) for build in tuple(self.builds.values())) \
            and not clip_reader_missing() and not clip_fences_missing()
        with self._state:
            rows = []
            for tag, build in sorted(self.builds.items()):
                row: dict[str, Any] = {"id": tag, "loaded": build.loaded, "pinned": build.pinned, "busy": build.busy,
                                       "held_bytes": build.held if build.loaded else 0,
                                       # What the fit check counts it at while loaded (D220).
                                       "counted_bytes": build.figure,
                                       # Whether the most it was seen to need was measured here.
                                       "measured": build.peak > 0}
                if build.peak:
                    row["peak_bytes"] = build.peak
                if build.error and not build.loaded:
                    row["error"] = build.error
                if build.fault is None and build.entry.get("task") == TEXT_TO_VIDEO:
                    # What a clip's build takes besides text, from the plan applied (D143, D282): the
                    # pool sends a clip with a picture only to a build that takes one — and with
                    # reference pictures only to one that draws from them (D284).
                    row["inputs"] = ((["image"] if build.entry.get("start_picture") else [])
                                     + (["reference_images"] if build.entry.get("reference_pictures") else [])
                                     # And a speech track its clip follows (D338).
                                     # Or, any other, a clip asked for with no sound track
                                     # (D376): one that makes none hands back what it always
                                     # does.
                                     + (["speech_track"] if build.entry.get("speech_driven") else ["no_sound"]))
                    if _unguided(build.entry):
                        # And that it draws without guidance (D297), so the pool sends it no job asking a
                        # guidance over 1 or a negative prompt, and steers one to a build that takes it
                        # (D326). Said beside `inputs`, of the same plan.
                        row["unguided"] = True
                    if build.loaded:
                        # Whether its decoder decodes in tiles, as its load found (D377).
                        row["decode_in_tiles"] = decodes_in_tiles(build)
                elif build.fault is None and reads_clips(build.entry) and reads:
                    # A build whose reader reads a clip as video (D334), where its reader is
                    # fenced: the pool sends a clip only to a build that says so — and its
                    # pictures, as to any reader (D243).
                    row["inputs"] = ["image", "video"]
                rows.append(row)
            # Every request in the server, a build set aside by a new plan included (D281).
            busy = sum(build.busy for build in [*self.builds.values(), *self._retiring])
        return {"object": "list", "plan": self.applied, "memory": self.memory(), "data": rows, "busy": busy,
                **({"unavailable": self.why_not} if self.why_not else {})}


# --- HTTP ---


def _handler(server: Server) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "gpm-pytorch-server"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # requests are the pool's to log
            return

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, separators=(",", ":")).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if self.close_connection:
                    # Said, so a client keeping the connection for its next request does not
                    # send that one into a connection this server is about to close.
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # the caller went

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
                self._send(200, server.describe())
            else:
                self._send(404, {"error": {"message": "not found"}})

        def _unload(self) -> None:
            """`{"model"}`, from the agent alone (the server listens on loopback): one idle build
            unloaded (D274)."""
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = -1
            if length < 0 or length > 4096:
                self.close_connection = True
                self._send(413, {"error": {"message": "the request is too large"}})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                body = None
            if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                self._send(400, {"error": {"message": "send `model`"}})
                return
            try:
                self._send(200, server.unload_idle(body["model"]))
            except LookupError as no:
                self._send(404, {"error": {"message": str(no), "type": "not_found"}})
            except BuildPinned as no:
                self._send(409, {"error": {"message": str(no), "type": "pinned"}})
            except BuildBusy as no:
                self._send(409, {"error": {"message": str(no), "type": "busy"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path == UNLOAD_PATH:
                self._unload()
                return
            if self.path not in (PREDICT_PATH, SPEECH_PATH, SOUND_PATH, ENHANCE_PATH, CUTOUT_PATH):
                self._send(404, {"error": {"message": "not found"}})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self.close_connection = True  # the body is never read: nothing after it can be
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
            speech, sound, enhance = self.path == SPEECH_PATH, self.path == SOUND_PATH, self.path == ENHANCE_PATH
            cutout = self.path == CUTOUT_PATH
            inputs = body.get("inputs")
            read_as = False
            if speech and isinstance(inputs, dict) and "read_as" in inputs:
                # How a text is read aloud (D280), asked among the inputs: a server before it refuses
                # an input it does not know, so it can never be taken for speech. On `/v1/predict`
                # it is an input no task takes, refused with the rest.
                inputs = {name: value for name, value in inputs.items() if name != "read_as"}
                read_as = body["inputs"]["read_as"]
                if not isinstance(read_as, bool) or (read_as and body.get("ask") is not None):
                    self._send(400, {"error": {"message": "`read_as` is true or false, and asked without `ask`",
                                               "type": "bad_input"}})
                    return
                body = {**body, "inputs": inputs}
            if body.get("progress") is True:
                if speech or sound or enhance or cutout:
                    which = "speech" if speech else "sound" if sound else "enhancement" if enhance else "cutout"
                    self._send(400, {"error": {"message": f"the {which} path answers whole: no `progress`",
                                               "type": "bad_input"}})
                    return
                self._streamed(body)
                return
            said_limit = self.headers.get(RUN_LIMIT_HEADER)
            if read_as:
                status, answer, ran_and_failed = _outcome(
                    body["model"], lambda: server.read_as(body["model"], body.get("inputs"), self.gone,
                                                          deadline_s=body.get("deadline_s"),
                                                          run_limit=run_limit_of(said_limit)))
            else:
                status, answer, ran_and_failed = _outcome(
                    body["model"], lambda: server.predict(body["model"], body.get("inputs"), self.gone,
                                                          body.get("ask"), deadline_s=body.get("deadline_s"),
                                                          speech=speech, run_limit=run_limit_of(said_limit),
                                                          sound=sound, enhance=enhance, cutout=cutout))
            self._send(status, answer)
            del answer
            if ran_and_failed:
                # Outside the handler: the exception, its traceback and the frames it kept are gone.
                server.give_back()

        def _streamed(self, body: dict[str, Any]) -> None:
            """A request asked with `progress` (D262): its steps a line each once it is under way,
            a keep-alive between them, its answer or error last. Refused before its first line, it
            is answered as without `progress`."""
            stream = _Stream(self)
            stream.begin()
            said_limit = self.headers.get(RUN_LIMIT_HEADER)
            try:
                status, answer, ran_and_failed = _outcome(
                    body["model"], lambda: server.predict(body["model"], body.get("inputs"), stream.gone,
                                                          body.get("ask"), progress=stream.step,
                                                          deadline_s=body.get("deadline_s"),
                                                          run_limit=run_limit_of(said_limit)))
            finally:
                stream.stop()
            stream.finish(status, answer)
            del answer
            if ran_and_failed:
                server.give_back()

    return Handler


def _outcome(model: str, run: Callable[[], dict[str, Any]]) -> tuple[int, dict[str, Any], bool]:
    """A request's answer — its status, its body, and whether it ran and failed (what it held is
    given back once the exception is gone) — whatever `run` did."""
    try:
        outputs = run()
    except LookupError as exc:
        return 404, {"error": {"message": str(exc)}}, False
    except BadInput as exc:
        return 400, {"error": {"message": str(exc), "type": "bad_input"}}, False
    except DoesNotFit as exc:
        return 503, {"error": {"message": str(exc), "type": "does_not_fit", "memory": exc.figures}}, False
    except DeadlinePassed as exc:
        return 504, {"error": {"message": str(exc), "type": "deadline"}}, True
    except Cancelled as exc:
        return 504, {"error": {"message": str(exc), "type": "cancelled"}}, True
    except ModelFault as exc:
        return 503, {"error": {"message": str(exc), "type": "not_loaded"}}, False
    except Exception as exc:  # noqa: BLE001 — one request's failure is its own, never the server's
        log.exception("a request to %s failed", model[:200])
        return 500, {"error": {"message": f"the model failed to run: {exc.__class__.__name__}: {str(exc)[:300]}",
                               "type": "model_fault"}}, True
    return 200, {"model": model, "outputs": outputs}, False


class _Stream:
    """A streamed answer (D262), chunked on the held connection: begun at its first line — a step,
    or a keep-alive every `KEEPALIVE_S` — so that what is refused before it is a plain answer.
    Written from the request's thread and the keep-alive's, one line at a time; a write that fails
    says the caller went."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.lock = threading.Lock()
        self.started = self.ended = self.broken = False
        self._stopping = threading.Event()
        self._beat: Optional[threading.Thread] = None

    def begin(self) -> None:
        self._beat = threading.Thread(target=self._keep_alive, name="keep-alive", daemon=True)
        self._beat.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._beat is not None:
            self._beat.join()

    def _keep_alive(self) -> None:
        while not self._stopping.wait(KEEPALIVE_S):
            self.line({})

    def gone(self) -> bool:
        return self.broken or self.handler.gone()

    def step(self, done: int, total: Optional[int]) -> None:
        self.line({"step": done, "steps": total} if total else {})

    def line(self, event: dict[str, Any]) -> None:
        data = json.dumps(event, separators=(",", ":")).encode() + b"\n"
        with self.lock:
            if not self.ended:
                self._write(len(data), [data])

    def _write(self, length: int, parts: Iterable[bytes]) -> None:
        """Under `lock`: the headers first, once; then one chunk of `length` bytes, its `parts`
        written one at a time, so that a clip's line is never put together whole."""
        if self.broken:
            return
        handler = self.handler
        try:
            if not self.started:
                self.started = True
                handler.send_response(200)
                handler.send_header("Content-Type", NDJSON)
                handler.send_header("Transfer-Encoding", "chunked")
                handler.send_header("Connection", "close")
                handler.end_headers()
            handler.wfile.write(b"%x\r\n" % length)
            for part in parts:
                handler.wfile.write(part)
            handler.wfile.write(b"\r\n")
        except OSError:
            self.broken = True  # the caller went

    def finish(self, status: int, answer: dict[str, Any]) -> None:
        """The answer, last: a plain one where nothing was streamed yet; else its line (the
        outputs, or the error) and the stream's end."""
        with self.lock:
            self.ended = True
            if not self.started:
                # Refused before its first line: a plain answer of known length, after which the
                # connection stays open for the caller's next request, as any other answer's does.
                self.started = True
                self.handler._send(status, answer)
                return
            self.handler.close_connection = True
            self._write(*_line_parts(answer))
            if not self.broken:
                try:
                    self.handler.wfile.write(b"0\r\n\r\n")
                except OSError:
                    self.broken = True


#: What a clip's base64 is made of: characters JSON writes as they are.
BASE64 = re.compile(r"[A-Za-z0-9+/]*={0,2}")
#: The size of each piece a clip's base64 is written in.
LINE_PIECE = 1024 * 1024


def _line_parts(answer: dict[str, Any]) -> tuple[int, Iterator[bytes]]:
    """An answer as one JSON line — its length, and its bytes in parts: a clip's base64, all of it
    characters JSON writes as they are, is written in pieces from the string it already is, never
    copied whole into the line (D263 counts the one copy)."""
    outputs = answer.get("outputs")
    video = outputs.get("video") if isinstance(outputs, dict) else None
    if not isinstance(video, str) or not BASE64.fullmatch(video):
        line = json.dumps(answer, separators=(",", ":")).encode() + b"\n"
        return len(line), iter([line])
    framed = json.dumps({**answer, "outputs": {**outputs, "video": ""}}, separators=(",", ":"))
    head, tail = framed.split('"video":""', 1)
    first, last = (head + '"video":"').encode(), ('"' + tail).encode() + b"\n"

    def parts() -> Iterator[bytes]:
        yield first
        for at in range(0, len(video), LINE_PIECE):
            yield video[at:at + LINE_PIECE].encode("ascii")
        yield last

    return len(first) + len(video) + len(last), parts()


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True


def serve(server: Server, port: int) -> ThreadingHTTPServer:
    """The server on loopback only; not yet serving (call `serve_forever`)."""
    return _HTTPServer(("127.0.0.1", port), _handler(server))


def main(argv: Optional[list[str]] = None) -> int:
    if (sys.argv[1:] if argv is None else argv) == [READ_CLIP]:
        return read_clip_main()  # a clip's reader, as the server's child (D334): nothing else of it runs
    parser = argparse.ArgumentParser(prog="gpm-pytorch-server", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--plan", required=True, help="the agent's plan: each build's directory, classes and memory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    harden_environment()
    forbidden = forbidden_present()
    runtime = TorchRuntime()
    if runtime.unavailable() is None:
        runtime.hold_to_budget()
    state = Server(args.plan, runtime=runtime)
    if forbidden:
        # The owner's own Python, holding a library no build may load beside (D218): nothing loads.
        state.why_not = (f"this Python holds {', '.join(forbidden)}, which no environment that runs a pytorch build "
                         "may hold (D218); give the agent one without, or let it install its own set")
    http = serve(state, args.port)
    threading.Thread(target=state.watch, name="plan", daemon=True).start()
    log.info("serving on 127.0.0.1:%d", args.port)
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
