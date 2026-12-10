"""The Ollama engine adapter — the first implementation of the engine interface."""

from __future__ import annotations

import json
import shlex
from typing import Any, ClassVar, Optional

import httpx

from ..config import cloud_tag
from . import anthropic_api, openai_api
from .base import (
    CHAT,
    EMBED,
    EngineOption,
    Health,
    MediaNotInline,
    Occupancy,
    PullResult,
    RequestFacts,
)

_STREAMING_PATHS = frozenset({"/api/chat", "/api/generate"})
#: Where this engine's own API carries pictures: in `messages` (chat), or in `images` beside the
#: prompt (generate).
_OWN_INPUT_FIELDS = frozenset({"messages", "images"})


def _decode(body: bytes) -> dict[str, Any]:
    # Ollama's own API is JSON with the same top-level fields, so it is read the same way.
    return openai_api.decode(body)


class OllamaEngine:
    interface_version: ClassVar[str] = "2"
    name: ClassVar[str] = "ollama"
    #: Chat and embeddings. Ollama's transcription hands the audio to a chat model, which the
    #: pool does not offer (D142); it has no ranking.
    kinds: ClassVar[frozenset[str]] = frozenset({CHAT, EMBED})
    default_port: ClassVar[int] = 11434
    #: Ollama's own store for the root user, where its images keep it (unverified on every image).
    models_dir: ClassVar[str] = "/root/.ollama/models"
    image_words: ClassVar[tuple[str, ...]] = ("ollama",)
    #: The image a rented host starts from when the configuration names none. Pinned (T10).
    default_image: ClassVar[str] = "ollama/ollama:0.40.15"
    #: The accelerator platforms a rented machine's cards may run (D303, D309): NVIDIA's
    #: first — the image above and the release line the pool follows (D177), on which rented machines
    #: have run (D147) — and AMD's, from Ollama's own ROCm image of the same version. A machine of
    #: AMD's is searched for only where the operator's list names `rocm` and not `cuda`.
    accelerators: ClassVar[tuple[str, ...]] = ("cuda", "rocm")
    #: Its image for AMD's cards: the same release's tag with `-rocm` (`ollama/ollama:0.40.15-rocm`),
    #: which Ollama publishes beside every release, for x86-64 alone — the ROCm runner is in no other.
    image_tag_suffix: ClassVar[dict[str, str]] = {"rocm": "-rocm"}
    loads_by_restart: ClassVar[bool] = False
    #: Ollama's start takes no named options, and its builds are its own library's names.
    options: ClassVar[dict[str, EngineOption]] = {}
    builds_on_hub: ClassVar[bool] = False

    def default_start_command(
        self, *, port: int, models_dir: str, agent_archive: str, proxy: bool,
        options: tuple[str, ...] = (),
    ) -> Optional[str]:
        """`ollama serve`, in the background, on the pool's port (D177). A provider's launch mode
        may skip an image's own start — Vast's SSH mode and RunPod's do — and a pool that relied on
        the image rented machines that never served; started here, any image of the engine works on
        any provider. Where the image started one already, this one finds the port taken and
        exits, and the image's goes on serving. `rented.engine_start` still replaces it.

        **One server per card** (D190, D-AMD-CARDS): on a machine with more than one card —
        `nvidia-smi -L` lists more than one NVIDIA card, or ROCm's compute node `/dev/kfd` is there
        beside more than one render node, AMD's cards as a container is given them — once the
        agent's archive is there (the pool asks for this script again after putting the agent on
        the machine, before any model is pulled), the agent's launcher starts an Ollama on each
        card behind the router (`ollama-start`), or the one server where the models do not fit a
        card (D191) or the cards are not to be split. At boot, on one card, without the archive, or
        where the launcher could start nothing, the one server as before."""
        # The one server forgets any servers per card recorded before — a machine started again by
        # its provider keeps its disk, not its processes (D106) — so nothing dials them.
        single = (f'rm -f "$HOME/.ollama/models.gpm-state/ollama-{int(port)}/copies.json"; '
                  f'OLLAMA_HOST="${{OLLAMA_HOST:-127.0.0.1:{int(port)}}}" '
                  "nohup ollama serve >/var/log/ollama.log 2>&1 &")
        archive = shlex.quote(agent_archive)
        several = ("{ [ \"$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')\" -gt 1 ] || "
                   "{ [ -e /dev/kfd ] && [ \"$(ls /dev/dri 2>/dev/null | grep -c '^renderD')\" -gt 1 ]; }; }")
        return (
            f"if [ -f {archive} ] && {several} "
            f"&& python3 {archive} ollama-start --port {int(port)} --pinned; then :; else {single} fi"
        )

    def inference_paths(self) -> set[str]:
        """Both surfaces: this engine's own API, and the OpenAI-shaped one it also serves.

        The second is what lets a pool of these hosts and a pool of vLLM hosts answer the same
        requests, and it is what the SDK now speaks (D89). The native paths stay: apps written
        against them keep working, and nothing here translates between the two — each is passed
        through to the engine as it arrived.
        """
        # And Anthropic's Messages format, which it serves itself from 0.14.0 (S12) — passed
        # through as it came, as the others are. Not `count_tokens`: it has none.
        return {"/api/chat", "/api/generate", "/api/embed", "/api/embeddings",
                anthropic_api.MESSAGES_PATH} | set(openai_api.INFERENCE_PATHS)

    def kind_of(self, path: str) -> Optional[str]:
        if path == anthropic_api.MESSAGES_PATH:
            return CHAT
        if path in _STREAMING_PATHS:
            return CHAT
        if path in ("/api/embed", "/api/embeddings"):
            return EMBED
        return openai_api.kind_of(path) if path in openai_api.INFERENCE_PATHS else None

    def request_facts(self, path: str, content_type: str, body: bytes) -> RequestFacts:
        if path in openai_api.INFERENCE_PATHS:
            return openai_api.json_facts(path, body)
        if path == anthropic_api.MESSAGES_PATH:
            return anthropic_api.facts(path, content_type, body)
        # Its own API: the same top-level fields, a picture as base64 in `images` — beside a
        # message's text in chat, beside the prompt in generate — and streaming on by default.
        kind = self.kind_of(path) or CHAT
        found = openai_api.members(body, keep_written=True)
        if found is None:
            return RequestFacts(model=None, kind=kind)
        # This engine matches keys ignoring letter case, so the fields that carry pictures are held
        # to the rule `model` is (D141): a second `"Messages"` or a message's `"Images"` would be
        # read by the engine and missed by the pool.
        model = openai_api.model_of(found, openai_api.POOL_FIELDS | _OWN_INPUT_FIELDS)
        fields = {key: value for key, value, _, _ in found}
        inputs: set[str] = set()
        if kind == CHAT:
            messages = fields.get("messages")
            carriers = [fields] + [m for m in (messages if isinstance(messages, list) else ()) if isinstance(m, dict)]
            for carrier in carriers:
                if carrier is not fields:
                    openai_api.written_once(carrier, openai_api.MESSAGE_FIELDS)
                images = carrier.get("images")
                if images:
                    if not isinstance(images, list) or not all(isinstance(i, str) and ":" not in i for i in images):
                        raise MediaNotInline("a picture given by link or path rather than as base64")
                    inputs.add("image")
        return RequestFacts(
            model=model,
            kind=kind,
            inputs=frozenset(inputs),
            stream=path in _STREAMING_PATHS and bool(fields.get("stream", True)),
            wants_schema=isinstance(fields.get("format"), dict),
        )

    def rewrite_model(self, path: str, content_type: str, body: bytes, tag: str) -> tuple[str, bytes]:
        return content_type, openai_api.with_model(body, tag)

    def requested_model(self, path: str, body: bytes) -> Optional[str]:
        # Ollama decodes JSON with Go's matching, which ignores letter case: `requested_model`
        # refuses the bodies where that would let it read another model than the pool checked.
        return openai_api.requested_model(body)

    def with_model(self, path: str, body: bytes, tag: str) -> bytes:
        return openai_api.with_model(body, tag)

    def wants_schema(self, path: str, body: bytes) -> bool:
        if path in openai_api.INFERENCE_PATHS:
            return openai_api.wants_schema(path, body)
        if path == anthropic_api.MESSAGES_PATH:
            return anthropic_api.wants_schema(path, body)
        # A JSON schema object enforces structure; the bare string "json" is loose JSON mode,
        # which guarantees nothing about shape.
        return isinstance(_decode(body).get("format"), dict)

    def is_streaming(self, path: str, body: bytes) -> bool:
        if path == anthropic_api.MESSAGES_PATH:
            return anthropic_api.is_streaming(path, body)
        if path in openai_api.INFERENCE_PATHS:
            # Note the opposite default: whole unless asked to stream, where this engine's own
            # API streams unless asked not to.
            return openai_api.is_streaming(path, body)
        if path not in _STREAMING_PATHS:
            return False
        return bool(_decode(body).get("stream", True))

    def usage(self, path: str, tail: bytes) -> tuple[Optional[int], Optional[float]]:
        """This engine puts its counts in the last frame, streamed or not: `eval_count` is the
        tokens it generated and `eval_duration` the nanoseconds it spent doing so.

        On the OpenAI-shaped surface it reports that protocol's counts instead, which carry no
        duration — the pool measures that itself there.
        """
        if path in openai_api.INFERENCE_PATHS:
            return openai_api.usage(path, tail)
        if path == anthropic_api.MESSAGES_PATH:
            return anthropic_api.usage(path, tail)
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line.startswith(b"{"):
                continue
            try:
                frame = json.loads(line)
            except ValueError:
                continue  # a frame cut in half by where the tail begins
            if not isinstance(frame, dict) or "eval_count" not in frame:
                continue
            count = frame.get("eval_count")
            nanos = frame.get("eval_duration")
            return (
                int(count) if isinstance(count, (int, float)) else None,
                float(nanos) / 1e6 if isinstance(nanos, (int, float)) else None,
            )
        return None, None

    def keepalive_frame(self, path: str) -> Optional[bytes]:
        """None on this engine's own paths: it answers in newline-delimited JSON, where every
        line a client reads is a frame it will try to parse, so there is no harmless one to
        send. On its OpenAI-shaped paths the answer is server-sent events, which do define an
        ignorable frame (D62)."""
        if path in openai_api.INFERENCE_PATHS:
            return openai_api.keepalive_frame(path)
        return anthropic_api.keepalive_frame(path)

    async def health(self, client: httpx.AsyncClient) -> Health:
        try:
            response = await client.get("/api/version")
        except httpx.HTTPError as exc:
            return Health(ok=False, detail=str(exc))
        if response.status_code != 200:
            return Health(ok=False, detail=f"/api/version returned {response.status_code}")
        return Health(ok=True)

    async def pull(self, client: httpx.AsyncClient, tag: str, on_progress=None) -> PullResult:
        """Fetch one tag. The engine keeps the layers it already has, so a pull tried again
        after a cut picks up where it stopped rather than starting over.

        `on_progress(completed, total)` is called as layers arrive, so an operator watching a
        host be prepared can see a 19 GB download move rather than a host sitting at
        "preparing" for minutes with nothing to look at.
        """
        moved = 0
        finished = False
        try:
            async with client.stream(
                "POST", "/api/pull", json={"model": tag, "stream": True}, timeout=None
            ) as response:
                if response.status_code != 200:
                    return PullResult(
                        tag=tag, ok=False, detail=f"pull returned {response.status_code}",
                        # The engine or what is in front of it is struggling; a tag it does not
                        # have, or a request it refuses, will not change by asking again.
                        retryable=response.status_code >= 500 or response.status_code == 429,
                    )
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    frame = json.loads(line)
                    if frame.get("error"):
                        error = str(frame["error"])
                        return PullResult(tag=tag, ok=False, detail=error, retryable=not _permanent(error))
                    moved = max(moved, int(frame.get("total") or 0))
                    finished = finished or frame.get("status") == "success"
                    if on_progress is not None and frame.get("total"):
                        on_progress(int(frame.get("completed") or 0), int(frame["total"]))
        except httpx.TransportError as exc:
            # Seen live: "peer closed connection without sending complete message body" — the
            # download was cut, and what arrived is kept for the next attempt.
            return PullResult(tag=tag, ok=False, detail=str(exc) or type(exc).__name__, retryable=True)
        except (httpx.HTTPError, ValueError) as exc:
            return PullResult(tag=tag, ok=False, detail=str(exc) or type(exc).__name__, retryable=True)
        if not finished:
            # The stream ended without the engine saying it finished. A cut that happens to land
            # between two lines looks exactly like this, and must not pass as a download.
            return PullResult(tag=tag, ok=False, detail="the pull ended before the engine reported success", retryable=True)
        return PullResult(tag=tag, ok=True, bytes_total=moved)

    async def load_and_pin(self, client: httpx.AsyncClient, tags: list[str]) -> None:
        """`keep_alive: -1` is what "loaded, all the time" means to this engine."""
        for tag in tags:
            # An embedding model refuses /api/generate with a 400 (seen live), so it is loaded
            # through the endpoint it does serve. The engine says which kind a tag is.
            shown = await client.post("/api/show", json={"model": tag})
            shown.raise_for_status()
            capabilities = shown.json().get("capabilities") or []
            path = "/api/embed" if "embedding" in capabilities else "/api/generate"
            response = await client.post(path, json={"model": tag, "keep_alive": -1}, timeout=None)
            response.raise_for_status()
        resident = await self.models_resident(client)
        missing = set(tags) - resident
        if missing:
            raise RuntimeError(
                f"{sorted(missing)} would not stay resident together with the rest of the set"
            )

    def launch_settings(
        self, workers: int, context: int, n_models: int, listen: Optional[str] = None
    ) -> dict[str, str]:
        settings = {
            "OLLAMA_NUM_PARALLEL": str(workers),
            "OLLAMA_MAX_LOADED_MODELS": str(n_models),
            "OLLAMA_CONTEXT_LENGTH": str(context),
            # Nothing is loaded on demand and nothing is ever swapped out.
            "OLLAMA_KEEP_ALIVE": "-1",
            # Never Ollama's cloud, which bills an account no budget or lease counts (D168).
            "OLLAMA_NO_CLOUD": "1",
        }
        if listen:
            # Left to itself this engine binds every interface, and a provider whose image
            # publishes the port then puts it on the open internet with no authentication at
            # all — found live: a rented host's model list and its accelerator were answering
            # strangers. The pool dials through a forward into the machine, so loopback costs
            # the pool nothing (D77).
            settings["OLLAMA_HOST"] = listen
        return settings

    async def occupancy(self, client: httpx.AsyncClient) -> Optional[Occupancy]:
        """None: this engine serves one request per worker slot and publishes no queue of its
        own, so the pool's own count of busy workers is already exact for it (D91). Saying
        nothing here means "judge me by the slots", which is what the pool did before."""
        return None

    async def models_resident(self, client: httpx.AsyncClient) -> frozenset[str]:
        response = await client.get("/api/ps")
        response.raise_for_status()
        return _tags_in(response.json().get("models", []))

    async def serving_from_cpu(self, client: httpx.AsyncClient) -> Optional[frozenset[str]]:
        """This engine reports, per loaded model, how much of it is in accelerator memory.
        None of it there means it is being served by the processor (D81)."""
        try:
            response = await client.get("/api/ps")
            response.raise_for_status()
            loaded = response.json().get("models", [])
        except (httpx.HTTPError, ValueError):
            return None
        if not loaded:
            return frozenset()
        on_cpu = {
            model.get("name") or model.get("model")
            for model in loaded
            # Absent means this engine build does not report it — not that it is on the CPU.
            if "size_vram" in model and not model.get("size_vram")
        }
        return frozenset(tag for tag in on_cpu if tag)

    async def models_available(self, client: httpx.AsyncClient) -> frozenset[str]:
        response = await client.get("/api/tags")
        response.raise_for_status()
        return _tags_in(response.json().get("models", []))

    async def observed_inputs(self, client: httpx.AsyncClient, tags: set[str]) -> dict[str, frozenset[str]]:
        """What each build takes besides text, as this Ollama says (D143). It depends on the
        version running it — the same files take pictures under one and not another — so the
        pool asks rather than trusting a library page. A tag it cannot show is left out."""
        found: dict[str, frozenset[str]] = {}
        for tag in sorted(tags):
            try:
                shown = await client.post("/api/show", json={"model": tag})
                shown.raise_for_status()
                capabilities = shown.json().get("capabilities") or []
            except (httpx.HTTPError, ValueError):
                continue
            found[tag] = frozenset(_INPUT_OF.get(c, "") for c in capabilities) - {""}
        return found


#: Error text that means the pull cannot succeed however often it is tried.
_PERMANENT_PULL_ERRORS = ("not found", "does not exist", "manifest unknown", "invalid model", "no space left")


def _permanent(error: str) -> bool:
    lowered = error.lower()
    return any(marker in lowered for marker in _PERMANENT_PULL_ERRORS)


#: Ollama's capability names for what a model takes, in the pool's words.
_INPUT_OF = {"vision": "image", "audio": "audio"}


def _tags_in(entries: list[dict]) -> frozenset[str]:
    """The tags an Ollama lists — never one of Ollama's cloud (D168): an Ollama the pool did not
    start may be signed in, and lists those beside its own; the pool takes none of them as on
    this machine, so no request is ever routed to one."""
    tags: set[str] = set()
    for entry in entries:
        if entry.get("remote_host") or entry.get("remote_model"):
            continue  # Ollama's own mark of a model it serves from its cloud
        for key in ("name", "model"):
            value = entry.get(key)
            if isinstance(value, str) and not cloud_tag(value):
                tags.add(value)
    return frozenset(tags)
