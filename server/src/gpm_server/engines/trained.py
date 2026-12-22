"""Trained models (S15): the engines `onnx` (D179), `container` (D180) and `pytorch` (D216).

A trained model — a classifier, a detector, a forecaster — is asked on one path, `POST
/v1/predict`, with `{"model": ..., "inputs": {...}}`, and answers `{"model": ..., "outputs":
{...}}` (D178). The engines are run by the host's agent, which puts the build on the machine and
starts what serves it on loopback, so — as for whisper.cpp (D148) — the agent says what the
machine holds, and the server answers `GET /health` once it is up.

The router reads a predict request as it reads any JSON body: the model field, once, and nothing
else. What `inputs` holds is the model's, as its build declares it.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from typing import Any, ClassVar, Optional

import httpx

from . import openai_api
from .base import (
    CHAT,
    CUTOUT,
    ENHANCE,
    IMAGE,
    PREDICT,
    SOUND,
    SPEECH,
    VIDEO,
    EngineOption,
    Health,
    Occupancy,
    PullResult,
    RequestFacts,
)

#: The one path a trained model is asked on (D178).
PREDICT_PATH = "/v1/predict"
PREDICT_PATHS = frozenset({PREDICT_PATH})
#: OpenAI's chat path: a `pytorch` build that answers in words takes it by translation (D243).
CHAT_PATH = "/v1/chat/completions"
#: OpenAI's speech path: a `pytorch` text-to-speech build takes it by translation, to its own speech
#: path, and nothing else (D268, D269).
SPEECH_PATH = openai_api.SPEECH_PATH
#: The pool's sound path: a `pytorch` text-to-audio build takes it by translation, to its own sound
#: path, and nothing else (D346, D347).
SOUND_PATH = openai_api.SOUND_PATH
#: The pool's enhancement path: a `pytorch` enhance-audio build takes it by translation, to its own
#: enhancement path, and nothing else (D358, D359).
ENHANCE_PATH = openai_api.ENHANCE_PATH
#: The pool's cutout path: a `pytorch` image-matting build takes it by translation, to its own
#: cutout path, and nothing else (D386).
CUTOUT_PATH = openai_api.CUTOUT_PATH
_COMPLETION_TOKENS = re.compile(rb'"completion_tokens"\s*:\s*(\d{1,9})\b')
#: The fields the pool reads, each held to D141's once-and-in-one-spelling rule.
_READ = frozenset({"model", "inputs"})


def predict_facts(body: bytes) -> RequestFacts:
    found = openai_api.members(body, keep_written=True)
    if found is None:
        return RequestFacts(model=None, kind=PREDICT)
    # `progress`, the job runner's field (D262), outside the app's contract but passed on as it came: an
    # engine that takes it answers line by line, a keep-alive between steps, so its answer is not
    # one that comes back whole — and is never learned as one (D324).
    steps = any(key == "progress" and value is True for key, value, _, _ in found)
    return RequestFacts(model=openai_api.model_of(found, _READ), kind=PREDICT, stream=steps)


class TrainedModelEngine:
    """What the two engines share: the path, the reader, and a server the agent runs."""

    interface_version: ClassVar[str] = "2"
    name: ClassVar[str] = ""
    kinds: ClassVar[frozenset[str]] = frozenset({PREDICT})
    #: One server on the machine holds every build of this engine the machine is told to hold.
    serves_one_model: ClassVar[bool] = False
    models_dir: ClassVar[str] = ""
    image_words: ClassVar[tuple[str, ...]] = ()
    loads_by_restart: ClassVar[bool] = False
    splits_across_cards: ClassVar[bool] = False
    options: ClassVar[dict[str, EngineOption]] = {}
    #: The server cannot be trusted to say what it holds: the agent that started it says.
    residency_from_agent: ClassVar[bool] = True
    max_workers: ClassVar[Optional[int]] = None
    build_tag: ClassVar[re.Pattern[str]]
    #: What a build of this engine is called, said when the configuration names another.
    build_tag_hint: ClassVar[str] = ""

    def default_start_command(
        self, *, port: int, models_dir: str, agent_archive: str, proxy: bool,
        options: tuple[str, ...] = (),
    ) -> Optional[str]:
        return None  # started by the host's agent, never by a start-up script

    # --- request path ---

    def inference_paths(self) -> set[str]:
        return set(PREDICT_PATHS)

    def kind_of(self, path: str) -> Optional[str]:
        return PREDICT if path in PREDICT_PATHS else None

    def request_facts(self, path: str, content_type: str, body: bytes) -> RequestFacts:
        return predict_facts(body)

    def rewrite_model(self, path: str, content_type: str, body: bytes, tag: str) -> tuple[str, bytes]:
        return content_type, openai_api.with_model(body, tag)

    def requested_model(self, path: str, body: bytes) -> Optional[str]:
        return predict_facts(body).model

    def with_model(self, path: str, body: bytes, tag: str) -> bytes:
        return openai_api.with_model(body, tag)

    def wants_schema(self, path: str, body: bytes) -> bool:
        return False

    def is_streaming(self, path: str, body: bytes) -> bool:
        return False

    def usage(self, path: str, tail: bytes) -> tuple[Optional[int], Optional[float]]:
        return None, None  # no tokens: measured as a request and its latency (D145)

    def keepalive_frame(self, path: str) -> Optional[bytes]:
        return None

    # --- supervisor ---

    async def health(self, client: httpx.AsyncClient) -> Health:
        try:
            response = await client.get("/health")
        except httpx.HTTPError as exc:
            return Health(ok=False, detail=f"the {self.name} server is not answering: {exc.__class__.__name__}")
        if response.status_code != 200:
            return Health(ok=False, detail=f"the {self.name} server answered {response.status_code}")
        return Health(ok=True)

    async def serving_from_cpu(self, client: httpx.AsyncClient) -> Optional[frozenset[str]]:
        return None

    async def occupancy(self, client: httpx.AsyncClient) -> Optional[Occupancy]:
        return None

    async def models_resident(self, client: httpx.AsyncClient) -> frozenset[str]:
        return frozenset()  # the agent says (`residency_from_agent`)

    async def models_available(self, client: httpx.AsyncClient) -> frozenset[str]:
        return frozenset()

    async def pull(self, client: httpx.AsyncClient, tag: str) -> PullResult:
        return PullResult(tag=tag, ok=False, detail=f"{self.name} builds are put on the machine by its agent")

    async def load_and_pin(self, client: httpx.AsyncClient, tags: list[str]) -> None:
        return None

    def launch_settings(self, workers: int, context: int, n_models: int, **_: Any) -> dict[str, str]:
        return {}


_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9.-])?"


class OnnxEngine(TrainedModelEngine):
    """An ONNX file, run by the pool's own server on ONNX Runtime (D179)."""

    name: ClassVar[str] = "onnx"
    default_port: ClassVar[int] = 8190
    #: Its server holds the whole set, and its agent starts it again when a build joins (D277).
    adds_model_by_restart: ClassVar[bool] = True
    builds_on_hub: ClassVar[bool] = True
    #: A rented machine starts from a plain Python, and its agent installs ONNX Runtime there from
    #: the locked set for the card it finds — CUDA's libraries come as wheels, so the image needs
    #: only Python 3.11 or later with `venv` (S15, D179). Pinned, as every shipped image is (D147).
    default_image: ClassVar[str] = "python:3.12.16-slim-bookworm"
    image_words: ClassVar[tuple[str, ...]] = ("python", "onnx")
    #: The host's agent installs what runs this engine — on a rented machine too.
    installed_by_agent: ClassVar[bool] = True
    #: The accelerator platforms a rented machine's cards may run (D303): NVIDIA's, whose CUDA set the
    #: agent installs, then AMD's, whose ROCm set — ONNX Runtime with AMD's MIGraphX provider, the
    #: ROCm runtime as wheels too, so the same plain Python image serves (D336) — it installs
    #: instead. Each only where the agent the pool puts there carries a set for it
    #: (`config.engine_accelerators`): on a card it carries none for, it would install the
    #: processor's and serve from the processor at the card's price.
    accelerators: ClassVar[tuple[str, ...]] = ("cuda", "rocm")
    #: A `.onnx` file in a hub repository — at its root or in its folders, up to 8 deep (D205) —
    #: or a file uploaded to the pool (D182).
    build_tag: ClassVar[re.Pattern[str]] = re.compile(
        rf"^(?:(?!.*__)(?!.*\.\.){_NAME}/{_NAME}/(?:[A-Za-z0-9][A-Za-z0-9._-]*/){{0,8}}[A-Za-z0-9][A-Za-z0-9._-]*\.onnx"
        rf"|upload/[0-9a-f]{{64}})$"
    )
    build_tag_hint: ClassVar[str] = (
        "`owner/repo/file.onnx` or `owner/repo/folder/file.onnx` — a hub repository and one `.onnx` file in "
        "it — or an upload, `upload/<sha256>` (D179, D182, D205)"
    )


#: Where a container build's weights (D208) are, inside its container and as its server is told —
#: the agent's names, held equal to these by a test.
WEIGHTS_MOUNT = "/gpm/weights"
WEIGHTS_ENV = "GPM_WEIGHTS"
#: The file the agent writes into a fetched directory once every file has landed.
COMPLETE_MARKER = ".gpm-complete"


def weights_directory(hub: str, include: Optional[list[str]]) -> str:
    """The directory under the agent's models path a build's weights land in (D208) — the agent's
    own rule (`container_engine.weights_directory`), computed here for the start-up script that
    waits for them on a rented machine. Named for what is fetched."""
    said = json.dumps({"hub": hub, "include": sorted(include) if include is not None else None}, sort_keys=True)
    return f"weights-{hashlib.sha256(said.encode()).hexdigest()[:24]}"


def container_start_line(start: list[str], weights_dir: Optional[str] = None) -> str:
    """The line that starts a container build's server on a rented machine that is its image
    (D183): its `start`, in the background. With weights from the hub (D208), it waits first for
    the agent to mark them complete, then starts with `GPM_WEIGHTS` naming them and the hub's
    libraries told to stay offline — the server never fetches, and is never given the token."""
    command = start if weights_dir is None else waiting_for_weights(start, weights_dir)
    return f"nohup {shlex.join(command)} >/var/log/gpm-container.log 2>&1 &"


def waiting_for_weights(start: list[str], weights_dir: str, poll_s: float = 5) -> list[str]:
    """`start`, run once `weights_dir` holds the agent's complete marker (D208): an argument list
    for a plain POSIX `sh`, the directory and the start passed as arguments, never spliced into it."""
    wait = (f'until [ -f "$1/{COMPLETE_MARKER}" ]; do sleep {poll_s:g}; done; '
            f'{WEIGHTS_ENV}="$1"; HF_HUB_OFFLINE=1; export {WEIGHTS_ENV} HF_HUB_OFFLINE; shift; exec "$@"')
    return ["sh", "-c", wait, "gpm-start", weights_dir, *start]


class ContainerEngine(TrainedModelEngine):
    """An operator's container image answering the predict contract (D180)."""

    name: ClassVar[str] = "container"
    #: Its builds serve `predict` (D180) — and a build of `task: video-to-audio` gives a finished
    #: clip sound as a video job, the router's job runner asking its `predict` with the source clip
    #: (D355). Never a video path of its own: the kind is the build's to say.
    kinds: ClassVar[frozenset[str]] = frozenset({PREDICT, VIDEO})
    default_port: ClassVar[int] = 8191
    builds_on_hub: ClassVar[bool] = False
    #: One image per machine, published at the agent's engine port: several images are several
    #: hosts, as for whisper.cpp (D180).
    serves_one_model: ClassVar[bool] = True
    #: The accelerator platforms a rented machine's cards may run (D303). The image is the
    #: operator's own and could be built for either maker's cards; until a build can say which,
    #: it is taken to be for NVIDIA's, as every rented machine was taken to have (D147) — so a
    #: build that requires `rocm` has no rented machine yet, refused when the file loads.
    accelerators: ClassVar[tuple[str, ...]] = ("cuda",)
    #: An image by digest only — a registry path and `@sha256:` — never a tag that can move.
    build_tag: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?!.*\.\.)[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?(?::[0-9]{1,5})?"
        r"(?:/[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?)+@sha256:[0-9a-f]{64}$"
    )
    build_tag_hint: ClassVar[str] = (
        "an image by digest, `registry.example/owner/image@sha256:<64 hex>` — a tag alone can move (D180)"
    )

    async def serves(self, client: httpx.AsyncClient, tag: str, example: Optional[dict[str, Any]]) -> tuple[str, str]:
        """Whether a rented machine's server, answering `/health`, serves (D331): `/v1/models`
        lists a model — one image a machine, so the model it lists is its build's, whatever it names
        it — and, where the build gives an example input, `POST /v1/predict` answers it with outputs.

        (`SERVES`, words) where it does; (`NOT_YET`, words) where it may still — not answering, busy
        loading, nothing listed yet: asked again, within the machine's preparing limit; (`FAILED`,
        words) where the image itself answers what the predict contract (D178, D180) does not, whatever
        the example; (`EXAMPLE_FAILED`, words) where it answers the example with anything but outputs
        or a server error — the image's fault or the example's; (`SUSPECT`, words) where it answers
        the example with a server error, which may be the machine's (its card, its memory)."""
        try:
            listed = await client.get("/v1/models", timeout=MODELS_TIMEOUT_S)
        except httpx.HTTPError as exc:
            return NOT_YET, f"GET /v1/models was not answered ({exc.__class__.__name__})"
        if listed.status_code in (404, 405, 501):
            return FAILED, (f"its server does not serve GET /v1/models (it answered {listed.status_code}), which the "
                            "predict contract asks of a container build (D180)")
        if listed.status_code != 200:
            return NOT_YET, f"GET /v1/models answered {listed.status_code}"
        try:
            data = listed.json().get("data")
        except (ValueError, AttributeError):
            data = None
        if not isinstance(data, list) or not all(isinstance(m, dict) and isinstance(m.get("id"), str) for m in data):
            return FAILED, ('its server answers GET /v1/models with something other than a list of models '
                            '({"data": [{"id": …}]})')
        if not data:
            return NOT_YET, "GET /v1/models lists no model yet"
        listed_as = one_line(data[0]["id"], 80)
        if example is None:
            return SERVES, f"its server lists {listed_as} on /v1/models"
        try:
            answer = await client.post(PREDICT_PATH, json={"model": tag, "inputs": example},
                                       timeout=httpx.Timeout(EXAMPLE_TIMEOUT_S, connect=MODELS_TIMEOUT_S))
        except httpx.HTTPError as exc:
            return NOT_YET, f"its example input was not answered ({exc.__class__.__name__})"
        if answer.status_code in (408, 425, 429, 503):
            return NOT_YET, f"its example input was answered {answer.status_code}: not ready yet"
        said = one_line(answer.text, 200)
        words = f"its server answered {answer.status_code} to the build's example input" + (f": {said}" if said else "")
        if answer.status_code == 501:
            return FAILED, "its server does not serve POST /v1/predict (it answered 501), which the predict contract asks"
        if answer.status_code >= 500:
            return SUSPECT, words
        if answer.status_code != 200:
            return EXAMPLE_FAILED, words
        try:
            outputs = answer.json().get("outputs")
        except (ValueError, AttributeError):
            outputs = None
        if not isinstance(outputs, dict):
            return EXAMPLE_FAILED, ("its server answered the build's example input with no `outputs` object, the "
                                    "predict contract's answer (D178)")
        return SERVES, f"its server lists {listed_as} on /v1/models and answered its example input"


#: What a rented container machine's serving check found (D331): it serves; not yet; its
#: image fails whatever the example; it fails the example (the image's fault or the example's); a
#: server error answering the example (the machine's, or the image's where a second machine says it).
SERVES, NOT_YET, FAILED, EXAMPLE_FAILED, SUSPECT = "serves", "not_yet", "failed", "example_failed", "suspect"
#: How long `/v1/models` may take to answer, and the example input — a model's first answer, which
#: may load what it needs as it is asked.
MODELS_TIMEOUT_S = 10.0
EXAMPLE_TIMEOUT_S = 300.0


def one_line(text: str, most: int) -> str:
    """What a machine's server said, as one line of printable text, cut to `most` characters: it is
    shown in an event, and it is the image's to say."""
    words = " ".join("".join(c if c.isprintable() else " " for c in str(text)).split())
    return words if len(words) <= most else words[:most - 1] + "…"


class PytorchEngine(TrainedModelEngine):
    """Hub models Ollama and vLLM do not serve, run by the agent's own PyTorch server from a closed
    list of tasks (D216): text to image first. A build is a name of the operator's choosing; its
    repositories, pinned to commits, are its `weights`.

    The server runs on an Apple-silicon Mac, or on Linux on one NVIDIA card (D294, D295) or AMD card
    (D335), with its own memory fit check (D215) — on a rented machine too, from a plain
    Python image its agent installs PyTorch's locked set on (D300), sized and searched for by that
    card (D301). It loads a build on its first request where the host is `on_demand` (D39), so such
    a host may be."""

    name: ClassVar[str] = "pytorch"
    #: A text-to-image build's pictures are asked for in OpenAI's format too, and translated to
    #: its predict (S21): the build says which it serves (`Variant.kinds`).
    #: And a build whose pipeline holds a model that answers in words is asked on OpenAI's chat
    #: path, translated to its predict too (D243) — where the build says so.
    #: And a text-to-video build's clips are jobs on OpenAI's video paths, each run as one predict
    #: by the router's job runner (S25, D256).
    #: And a text-to-speech build is asked on OpenAI's speech path, translated to its own speech
    #: path — never predict (S24, D268).
    #: And a text-to-audio build is asked on the pool's own sound path, translated to its own
    #: sound path — never predict (S29, D346).
    #: And an enhance-audio build is asked on the pool's own enhancement path, translated to its own
    #: — never predict (S29 (c), D358).
    #: And an image-matting build is asked on the pool's own cutout path, translated to its own —
    #: never predict (D386).
    kinds: ClassVar[frozenset[str]] = frozenset({PREDICT, IMAGE, CHAT, VIDEO, SPEECH, SOUND, ENHANCE, CUTOUT})
    #: Its server loads a build on its first request, within its own fit check (D216).
    loads_on_request: ClassVar[bool] = True
    #: A speech build speaks in a voice an app registered, its sample handed over by the router's
    #: translation (D269) — the one engine that does: a hosted API is never given one.
    speaks_registered_voices: ClassVar[bool] = True
    default_port: ClassVar[int] = 8192
    builds_on_hub: ClassVar[bool] = False
    installed_by_agent: ClassVar[bool] = True
    #: A rented machine starts from a plain Python, and its agent installs PyTorch's locked CUDA set
    #: from the package index there (D300) — CUDA's libraries come as wheels, so the image needs only
    #: Python 3.11 to 3.14 with `venv`, on a glibc of 2.28 or later. Pinned, as every shipped image is
    #: (D147). Known by "python", as ONNX's is: the same image serves either, and not "pytorch" — a
    #: PyTorch base image is also where another engine's start may install that engine.
    default_image: ClassVar[str] = "python:3.12.16-slim-bookworm"
    image_words: ClassVar[tuple[str, ...]] = ("python",)
    #: Its server runs on one card (D295): a machine is rented with one, sized by its own fit check —
    #: the build's figure and a 1 GB reserve (`sizing.pytorch_needs_for`) — and searched for at the
    #: CUDA its locked sets are built for and the compute capability they run on, the bfloat16 floor
    #: where a build loads in bfloat16 (D301). The agent's own figures (`pytorch_sets/*.json`
    #: `min_capability`, `cuda_runtime`; `pytorch_engine.BFLOAT16_CAPABILITY`), held equal by a test.
    runs_on_one_card: ClassVar[bool] = True
    min_cuda_version: ClassVar[str] = "13.0"
    min_compute_capability: ClassVar[str] = "7.5"
    bfloat16_compute_capability: ClassVar[str] = "8.0"
    #: The accelerator platforms a rented machine's cards may run for its builds (D301, D303): NVIDIA's
    #: CUDA (D294), then AMD's ROCm, whose set holds PyTorch's ROCm build and AMD's runtime as wheels,
    #: so the same plain Python image serves (D335) — each only where the agent the pool puts
    #: there carries a set for it (`config.engine_accelerators`). An AMD machine is searched for with
    #: one whole card, and none of the CUDA floors: its card's target is the agent's to check.
    accelerators: ClassVar[tuple[str, ...]] = ("cuda", "rocm")
    #: On a rented machine its agent fetches builds into the pool's models directory — the disk the
    #: machine was sized for, a provider's kept volume where it has one — not its own default (D301).
    fetches_into_models_dir: ClassVar[bool] = True
    build_tag: ClassVar[re.Pattern[str]] = re.compile(rf"^(?!.*\.\.)(?=.{{1,128}}$){_NAME}(?:/{_NAME})?$")
    build_tag_hint: ClassVar[str] = (
        "a name of your choosing, `my-model` or `owner/my-model`; the repositories are the build's `weights` (D216)"
    )

    # --- a chat request, answered through predict (D243) ---

    def translates(self, path: str) -> bool:
        return path in (CHAT_PATH, SPEECH_PATH, SOUND_PATH, ENHANCE_PATH, CUTOUT_PATH)

    def unsupported(self, path: str, body: bytes) -> list[str]:
        from .. import translate

        if path == SPEECH_PATH:
            return translate.speech_unsupported(body)
        if path == SOUND_PATH:
            return translate.sound_unsupported(body)
        if path in (ENHANCE_PATH, CUTOUT_PATH):
            return []  # every field of its form was held as the request was read (D358, D386)
        return translate.answer_unsupported(body)

    def translation(self, path: str, tag: str, *, lenient: bool, default_max_tokens: int, stream: bool) -> Any:
        from .. import translate

        if path == SPEECH_PATH:
            # Speech, to a speech build's own path: its voice set by the router (S24, D269).
            return translate.SpeechTranslation(lenient=lenient)
        if path == SOUND_PATH:
            # A sound, to a sound build's own path: its length and steps set by the router (D346).
            return translate.SoundTranslation(lenient=lenient)
        if path == ENHANCE_PATH:
            # A recording, to an enhancement build's own path: its form's type set by the router
            # (D358).
            return translate.EnhanceTranslation(lenient=lenient)
        if path == CUTOUT_PATH:
            # A picture, to a cutout build's own path: its form's type set by the router (D386).
            return translate.CutoutTranslation(lenient=lenient)
        if path != CHAT_PATH:
            # A picture path: the pool's own mapping to predict, as before this engine had one (S21).
            return translate.Translation(path, lenient=lenient, default_max_tokens=default_max_tokens)
        return translate.AnswerTranslation(path, tag, lenient=lenient, default_max_tokens=default_max_tokens)

    def kind_of(self, path: str) -> Optional[str]:
        if path == SPEECH_PATH:
            return SPEECH
        if path == SOUND_PATH:
            return SOUND
        if path == ENHANCE_PATH:
            return ENHANCE
        if path == CUTOUT_PATH:
            return CUTOUT
        return CHAT if path == CHAT_PATH else super().kind_of(path)

    def usage(self, path: str, tail: bytes) -> tuple[Optional[int], Optional[float]]:
        """The tokens an answer in words generated, from the build's own count — the last it says,
        read from the end of the answer, which may be all the router kept of it; a picture has none."""
        found = _COMPLETION_TOKENS.findall(tail)
        return (int(found[-1]) if found else None), None
