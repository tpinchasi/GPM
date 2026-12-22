"""The engine plug-in interface.

docs/spec/plugin-interfaces.md §2. This is the phase-1 subset: the request-path operations,
which must be cheap and never block, plus the two the readiness probe needs. The
supervisor-side operations (`pull`, `load_and_pin`, `smoke_test`, `launch_settings`,
`looks_corrupt`) arrive with the supervisor in phase 2.

The router passes requests through in the engine's own API and never translates between APIs.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Optional, Protocol, runtime_checkable

import httpx


@dataclasses.dataclass(frozen=True)
class Health:
    ok: bool
    detail: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class PullResult:
    tag: str
    ok: bool
    #: What the pull moved, for the cost the console shows against its estimate.
    bytes_total: int = 0
    detail: Optional[str] = None
    #: Whether a failed pull is worth trying again: a connection cut mid-download is; a tag
    #: the registry does not have is not. Unset means no — an adapter that does not say is
    #: not retried, which is what it did before retries existed.
    retryable: bool = False


@dataclasses.dataclass(frozen=True)
class Occupancy:
    """How full an engine actually is, in its own terms (D91).

    The pool's own measure of "busy" is worker slots occupied, which is exact for an engine
    that serves one request per slot and misleading for one that batches: a batching engine
    admitted at a hundred slots is rarely *all* busy, and queues the overflow internally where
    the pool cannot see it. An engine that can say what it is holding says so here, and the
    pool believes the engine over its own slot count.
    """

    #: Requests the engine is generating for right now.
    running: int
    #: Requests the engine has accepted and is not yet working on — its own queue, the one the
    #: pool would otherwise never learn about.
    waiting: int
    #: How full the key-value cache is, 0.0–1.0. The real ceiling on a batching engine: it
    #: saturates here long before it runs out of slots.
    cache_used: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class EngineOption:
    """A named switch in an engine's own start, offered to the operator as a checkbox (D100).

    The pool writes only the name into a machine's start; the machine turns it into the
    engine's flags for each model, by that model's family. `families` is what the operator is
    shown — which models the option does anything for — and must match the machine's table.
    """

    label: str
    #: `*` alone: every family — an option whose flag means the same for any model.
    families: tuple[str, ...]

    def applies_to(self, family: Optional[str]) -> bool:
        return "*" in self.families or family in self.families


@runtime_checkable
class Engine(Protocol):
    interface_version: ClassVar[str]
    name: ClassVar[str]

    #: Whether one server process serves exactly one model (D89).
    #:
    #: Declared, not inferred: it decides whether this engine can satisfy a pool whose
    #: `models_per_host` is `all`, and the pool refuses that combination at load rather than
    #: renting a machine that could never become ready. An engine that holds several models in
    #: one process leaves this False.
    serves_one_model: ClassVar[bool] = False

    #: Where this engine listens by default, so a pool need not state a port it cannot choose.
    default_port: ClassVar[int] = 0

    #: Where this engine keeps its models on a machine the pool rents — where a volume holding
    #: them is mounted, and what a copy from a sibling fills (D116). Empty: not known, and neither
    #: is tried.
    models_dir: ClassVar[str] = ""

    #: Whether a downloaded model is served by **starting the engine again** rather than by
    #: asking the running engine to load it (D97). Such an engine cannot be told to load
    #: anything; on a host the pool created, the pool restarts it once the models are on disk.
    loads_by_restart: ClassVar[bool] = False

    #: Whether a model joining the set restarts the one server that serves the others — ONNX's
    #: holds its whole set and is started again on a new one. Such a host, like one that loads by
    #: restart, joins routing only on its whole set (D277): a model landing would cut the others off.
    adds_model_by_restart: ClassVar[bool] = False

    #: Whether this engine's start can split one model across a group of cards when told to
    #: (tensor parallelism, D114). Declared: `rented.split_across_cards` is refused at load for
    #: an engine that cannot, rather than searched for half a card per model and started whole.
    splits_across_cards: ClassVar[bool] = False

    #: Named options of this engine's own start, by name (D100). Empty for an engine whose
    #: start takes none; `rented.engine_options` may only name these.
    options: ClassVar[dict[str, EngineOption]] = {}

    #: Whether this engine's builds are repositories on a model hub, so the pool can look them
    #: up for the operator (D100). An engine with its own library of names leaves this False.
    builds_on_hub: ClassVar[bool] = False

    #: The accelerator platforms the cards of a machine **rented** for this engine may run (D301,
    #: D303), in the words an offer says them (`Offer.accelerator`): `cuda` for NVIDIA's, `rocm`
    #: for AMD's — what the image it starts from, or the set its agent installs there, is built
    #: for. The pool searches for a machine of the first of them, the one its builds are chosen
    #: for — of another only where the operator's lists (`rented.capabilities`, the search's
    #: `accelerators`) leave out the ones before it (D309) — and no other: another
    #: maker's card, or one whose maker the provider does not say, is refused before the bid,
    #: whichever image the machine would start from. An engine that says none is taken to run on
    #: `cuda` alone, as every rented machine was taken to before offers said who made their cards
    #: (D147).
    accelerators: ClassVar[tuple[str, ...]] = ("cuda",)

    #: For a platform after the first in `accelerators` whose image the engine publishes apart, what
    #: its image tag adds for a machine of it — the same version built for that platform (Ollama's
    #: `{"rocm": "-rocm"}`, D309). The pool starts such a machine from its own image of the
    #: engine — the release it follows, or the one it ships — with this added, and refuses an image
    #: the operator pins, which is taken for the first platform alone. A platform named here for none
    #: runs the same images as the first, pinned ones included — as D303 took every engine's to.
    image_tag_suffix: ClassVar[dict[str, str]] = {}

    #: For a platform after the first in `accelerators` whose image the engine publishes in a
    #: repository of its own, that repository — the same release, under the same tag, there (vLLM's
    #: `{"rocm": "vllm/vllm-openai-rocm"}`, D332). The pool starts such a machine from it, and
    #: follows its releases as a line of their own, judged by that platform's machines alone (D316),
    #: exactly as for an image named by a suffix. A platform named here is not also given a suffix:
    #: where an engine names both, the repository is taken and the suffix is not read.
    image_repository: ClassVar[dict[str, str]] = {}

    #: The platforms on which a machine rented for this engine is held to one card (`max_gpus` 1)
    #: and its builds are never split across cards: where the start pins a copy to each card on its
    #: first platform's cards alone (vLLM's launcher, by `CUDA_VISIBLE_DEVICES` counted with
    #: `nvidia-smi`), a second card of another maker's would be paid for and never used (D332).
    single_card_platforms: ClassVar[tuple[str, ...]] = ()

    def default_start_command(
        self, *, port: int, models_dir: str, agent_archive: str, proxy: bool,
        options: tuple[str, ...] = (),
    ) -> Optional[str]:
        """How to start this engine on a host the pool creates, when the operator gave no
        `engine_start` — or None to require one. It runs in the pool's own restart script,
        after the settings file is loaded, and must return once the engine is on its way.
        `options` are names from `options`, already checked against it."""
        return None

    #: Words that appear in an image built for this engine. Used only to catch a configuration
    #: that names one engine and an image built for a *different* one — a mistake that is not
    #: found until a machine has been rented, started, and never answered (D92). An image whose
    #: name matches no engine is left alone: a private build may be called anything.
    image_words: ClassVar[tuple[str, ...]] = ()

    # --- request path: cheap, synchronous, no I/O ---

    def inference_paths(self) -> set[str]:
        """Paths that take a worker."""

    def requested_model(self, path: str, body: bytes) -> Optional[str]:
        """The model the request names, or None if the body does not name one.

        Raises `AmbiguousField` when the body names a field the pool reads in a way this
        engine could read differently — twice, or in another letter case (D141).
        """

    def with_model(self, path: str, body: bytes, tag: str) -> bytes:
        """Return the body with the model field changed and nothing else.

        Byte-for-byte otherwise: the router's passthrough fidelity rests on this.
        """

    def wants_schema(self, path: str, body: bytes) -> bool:
        """True when the request asks for schema-enforced structured output."""

    def is_streaming(self, path: str, body: bytes) -> bool:
        """True when the response will be streamed."""

    def usage(self, path: str, tail: bytes) -> tuple[Optional[int], Optional[float]]:
        """Tokens generated and milliseconds spent generating, from the end of a response.

        Latency alone cannot tell a slow machine from a long answer, and that distinction is
        what deciding a host's worker count turns on (D67). Every engine reports this somewhere
        in its final frame; one that does not returns (None, None) and the pool judges hosts by
        what it can measure itself.
        """
        return None, None

    def keepalive_frame(self, path: str) -> Optional[bytes]:
        """A frame that is *harmless* in this engine's stream format, or None (D62).

        While the pool holds a response until it is whole, it sends the client nothing, and an
        intermediary with an idle timeout may cut the connection. An engine whose format has a
        no-op frame — a comment line in server-sent events, say — declares it here and the pool
        sends it meanwhile. An engine whose format has none declares nothing, and the pool
        sends nothing: a frame a client might parse as content is worse than a dropped
        connection. Newline-delimited JSON has no such frame, so the first engine returns None.
        """
        return None

    # --- probe path ---

    async def health(self, client: httpx.AsyncClient) -> Health:
        """Is the engine answering?"""

    async def serving_from_cpu(self, client: httpx.AsyncClient) -> Optional[frozenset[str]]:
        """Resident models the engine is running on the **processor**, not the accelerator.

        None where an engine cannot say. A host that answers, holds its model set and serves
        every request from the CPU looks healthy by every other measure and is worthless at an
        accelerator's price — seen live on an 80GB A100 whose driver the image refused (D81).
        The driver floor refuses that machine before it is rented; this catches whatever else
        puts an engine on the CPU, on a host already paid for.
        """
        return None

    async def occupancy(self, client: httpx.AsyncClient) -> Optional[Occupancy]:
        """What the engine is actually holding, or None where it cannot say (D91).

        Called by the supervisor on its own pass, never on the request path. An engine that
        returns None is judged by the pool's worker slots exactly as before.
        """
        return None

    async def models_resident(self, client: httpx.AsyncClient) -> frozenset[str]:
        """The tags loaded in memory *now* — not merely present on disk."""

    async def models_available(self, client: httpx.AsyncClient) -> frozenset[str]:
        """The tags present on disk, loaded or not. What an `on_demand` host is judged by:
        a tag here can be served without a download; one absent cannot, and never will be
        because a request asked."""

    # --- preparing a host the pool created ---

    async def pull(self, client: httpx.AsyncClient, tag: str) -> PullResult:
        """Fetch one tag. Only ever called for a tag named in configuration, at prepare time —
        never triggered by a request (threat model T10)."""

    async def load_and_pin(self, client: httpx.AsyncClient, tags: list[str]) -> None:
        """Load all the tags and keep them loaded; raise if they cannot all be resident
        together."""

    def launch_settings(
        self, workers: int, context: int, n_models: int, listen: Optional[str] = None
    ) -> dict[str, str]:
        """Environment that makes the engine run `workers` requests in parallel at `context`,
        holding `n_models` models. Used only on hosts the pool creates.

        `listen` is the address the engine binds, and on a host the pool creates it is always
        loopback: the pool reaches the engine through a forward into the machine, so an engine
        listening on every interface is reachable by everyone *else* and by the pool no more
        easily (D77)."""


class EngineNotFound(Exception):
    """The configuration named an engine that is not installed."""


#: What a request asks a model to do — read from the path it arrived on (D142). `predict` is a
#: trained model's own inputs and outputs (D178). `image`, `speech` and `realtime` are what hosted
#: APIs sell besides text (S21): pictures made or edited, text spoken, and a live voice session.
#: `video` is a clip made as a job (S25, D256): asked on its own paths, never on an engine's.
#: `sound` is sound that is not speech, made from words (S29, D346): asked on the pool's
#: own path, `/v1/audio/generations`; `speech` stays text spoken in a voice. `enhance` is a recording
#: made better (S29 (c), D358): asked on the pool's own `/v1/audio/enhancements`. `cutout` is a
#: picture's foreground cut out (D386): asked on the pool's own `/v1/images/cutout`.
CHAT, EMBED, TRANSCRIBE, RERANK, PREDICT = "chat", "embed", "transcribe", "rerank", "predict"
IMAGE, SPEECH, REALTIME, VIDEO, SOUND = "image", "speech", "realtime", "video", "sound"
ENHANCE, CUTOUT = "enhance", "cutout"
KINDS = frozenset({CHAT, EMBED, TRANSCRIBE, RERANK, PREDICT, IMAGE, SPEECH, REALTIME, VIDEO, SOUND, ENHANCE, CUTOUT})
#: What a request may carry besides text (D143): a picture (in a chat, or a clip's to start from),
#: a sound, the reference pictures a clip draws what they show from (D284), and a clip a chat asks
#: about, read as video (D334), and a speech track a clip's frames follow (`SPEECH_TRACK`,
#: D337), and a finished clip a job gives sound to (`SOURCE_VIDEO`, D354), and a job's ask for a
#: clip with no sound track (`NO_SOUND`, D376).
INPUTS = frozenset({"image", "audio", "reference_images", "video", "speech_track", "source_video", "no_sound"})
#: What a video job carries where it sends a speech track for its clip to follow (`input_audio`,
#: D337) — never a chat's `audio`, which is a sound a model is asked about.
SPEECH_TRACK = "speech_track"
#: What a video job carries where it sends pictures whose people and objects its clip draws
#: (D284). A catalog says it with `image`, which for a clip covers these as well as a picture to
#: start from (D388); an engine says it by this name.
REFERENCE_IMAGES = "reference_images"
#: What a video job carries where it asks for a clip with no sound track (`sound: false`,
#: D376): the engine's `sound` input, which only an engine that says it takes it is sent —
#: an older one refuses an input it does not know, and one that took it unread would hand back
#: the sound the app asked to be without.
NO_SOUND = "no_sound"
#: What a build is sent only where its engine itself says it takes it — a speech track (D337),
#: read from the build's own pipeline, and a clip without sound (D376), said by the engine's
#: own version: never stated in a catalog entry, so neither can be claimed of a build that would
#: ignore it.
ENGINE_SAID_INPUTS = frozenset({SPEECH_TRACK, NO_SOUND})
#: What a video job carries where it names a finished clip of its own key's to give sound to
#: (`source_video`, D354): the clip, sent only to a video-to-audio build.
SOURCE_VIDEO = "source_video"
#: What a build is sent only where its catalog entry says it takes it, whatever its engine says —
#: a source clip, taken by a container build of `task: video-to-audio` alone (D355),
#: whose engine says nothing of what it takes.
CATALOG_SAID_INPUTS = frozenset({SOURCE_VIDEO})
#: What a catalogue variant may declare it takes (`inputs`, D143). Reference pictures have no word
#: of their own here: for a clip, `image` covers them as well as a picture to start from (D388),
#: and an engine says each apart (D282, D284).
DECLARED_INPUTS = frozenset({"image", "audio", "video"})
#: What a picture request or a video job carries where it asks a build to draw with guidance
#: (D326): a `guidance` over 1, or a `negative_prompt` — beside its media in its `inputs`. Every
#: build takes it but one said to draw without guidance (`UNGUIDED`).
GUIDANCE = "guidance"
#: The word, among what an engine says a build takes (a host's observed inputs), that the build is
#: distilled to draw without guidance and refuses it (D326) — never an input a request carries.
#: A word an older router ignores: it never asks for it.
UNGUIDED = "unguided"
#: What a build is sent only where its catalogue entry and its engine both say it takes it
#: (D334): a clip is never sent to a build nobody has said reads one, as a picture may be.
SAID_ONLY_INPUTS = frozenset({"video"})


#: What an engine that does not say serves: what every engine served before kinds existed.
VERSION_ONE_KINDS = frozenset({CHAT, EMBED})


@dataclasses.dataclass(frozen=True)
class RequestFacts:
    """Everything the router needs from a request body, read once (D144)."""

    model: Optional[str]
    kind: str = CHAT
    inputs: frozenset[str] = frozenset()
    stream: bool = False
    wants_schema: bool = False
    #: What a request of a kind priced otherwise than by tokens asks for (S21), read with the rest
    #: so its worst case can be held: pictures to make (`n`, 1 where unsaid), pictures sent in,
    #: partial pictures a stream asks for, characters of the prompt or of the text to speak, and
    #: the `speed` it is to be spoken at.
    pictures: int = 0
    pictures_in: int = 0
    partials: int = 0
    characters: int = 0
    speed: float = 1.0
    #: A speech request that asks how its text would be read aloud, not for the speech (`read_as`,
    #: a GPM field, D280): answered in JSON, by a build on the pool's own machines or by the pool.
    read_as: bool = False
    #: A sound's length, as its request asks it (D346): None where it names none — the
    #: pool's `sounds.default_seconds` then. A recording's to clean, as its header says
    #: (D358).
    seconds: Optional[float] = None
    #: A picture's `size` as the request names it (`1024x1024`, `auto`), where it is text: the size
    #: tier a build that prices its sizes apart is held at (D384). None where unsaid.
    size: Optional[str] = None
    #: A picture's to cut out, as its header says (D386): its width times its height.
    pixels: Optional[int] = None


class InvalidField(ValueError):
    """A field the pool reads to hold a request's worst case, set to what no provider takes (S21):
    a count of pictures, a speed. Refused rather than guessed at, since a guess sets the hold."""

    def __init__(self, field: str, expected: str):
        super().__init__(f"{field}: {expected}")
        self.field = field
        self.expected = expected


class MediaNotInline(ValueError):
    """A picture or sound given by link, or a part the pool does not know (D143). The engine host
    would fetch a link from its own network; the pool refuses it before choosing a host."""

    def __init__(self, what: str):
        super().__init__(what)
        self.what = what


def takes_models_by_restart(engine: Any) -> bool:
    """Whether bringing one more model into this engine takes its other models down for a while
    (`loads_by_restart`, `adds_model_by_restart`): a host of it serves only on its whole set (D277)."""
    return bool(getattr(engine, "loads_by_restart", False) or getattr(engine, "adds_model_by_restart", False))


def kinds_of(engine: Any) -> frozenset[str]:
    """The kinds an engine serves. Version 2 declares them; version 1 served chat and embeddings."""
    return frozenset(getattr(engine, "kinds", VERSION_ONE_KINDS))


#: Ollama's own paths, and what each asks for (D142) — for an engine that does not map its paths.
_NATIVE_KINDS = {"/api/chat": CHAT, "/api/generate": CHAT, "/api/embed": EMBED, "/api/embeddings": EMBED}


def kind_of_path(engine: Any, path: str) -> str:
    """What a request on this path asks for. A version-2 engine maps its own paths; for one that
    does not — a version-1 plug-in — the path says it in the shapes the pool knows, OpenAI's and
    Ollama's, and any other path is chat, as every request was before kinds existed. Read from
    the path alone, so even a request refused before its body is understood is logged as what
    it asked for."""
    mapper = getattr(engine, "kind_of", None)
    kind = mapper(path) if mapper is not None else None
    if kind is not None:
        return kind
    from . import openai_api  # here rather than above: that module reads this one's names

    return openai_api.kind_of(path) or _NATIVE_KINDS.get(path, CHAT)


def facts_of(engine: Any, path: str, content_type: str, body: bytes) -> RequestFacts:
    """A request's facts, through the engine's version-2 reader where it has one.

    A version-1 plug-in is read the way it always was — three calls — with its kind taken from
    the path: an embedding is measured as one (D145) whichever version of plug-in serves it. May
    raise `AmbiguousField`, `MediaNotInline` or `multipart.BadUpload`.
    """
    reader = getattr(engine, "request_facts", None)
    if reader is not None:
        return reader(path, content_type, body)
    return RequestFacts(
        model=engine.requested_model(path, body),
        kind=kind_of_path(engine, path),
        stream=engine.is_streaming(path, body),
        wants_schema=engine.wants_schema(path, body),
    )


def rewrite_of(engine: Any, path: str, content_type: str, body: bytes, tag: str) -> tuple[str, bytes]:
    """The body with the model set to `tag`, and the content type to send it with."""
    writer = getattr(engine, "rewrite_model", None)
    if writer is not None:
        return writer(path, content_type, body, tag)
    return content_type, engine.with_model(path, body, tag)


class AmbiguousField(ValueError):
    """A request body names a field the pool reads twice, or in another letter case, so the
    pool and the engine could read different values from it (D141). Refused, never guessed."""

    def __init__(self, field: str):
        super().__init__(field)
        self.field = field


#: The group third-party engines register under — the same one the shipped adapter uses.
ENTRY_POINT_GROUP = "gpm.engines"


def available_engines() -> dict[str, Any]:
    from importlib.metadata import entry_points

    return {point.name: point for point in entry_points(group=ENTRY_POINT_GROUP)}


def get_engine(name: str) -> Engine:
    """Resolve an engine adapter by name. Nothing loads that configuration does not name."""
    found = available_engines()
    if name not in found:
        raise EngineNotFound(f"unknown engine {name!r}; installed: {sorted(found) or 'none'}")
    return found[name].load()()
