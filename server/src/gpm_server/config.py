"""Pool configuration: the one source of truth, loaded and validated before anything listens.

Schema and rules come from docs/spec/hosts-routing-capacity.md (§1.3 transports, §3 model set,
§4.1 catalog) and docs/spec/app-contract.md §5 (the time budget invariant). Loading performs no
network calls: validation here is about the file, readiness is the probe's job.
"""

from __future__ import annotations

import datetime
import ipaddress
import json
import os
import re
from pathlib import Path
from typing import (
    Any,
    ClassVar,
    Iterable,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Union,
    get_args,
    get_origin,
)
from urllib.parse import urlparse

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from . import countries, run_limits
from .hosted_prices import PRICE_LIST_URL
from .languages import DEFAULT as DEFAULT_LANGUAGE
from .languages import is_language
from .workloads import valid_name as valid_workload_name


class ConfigError(Exception):
    """The configuration file is not usable. Raised at load, never mid-request."""


class SecretMissing(ConfigError):
    """A secret the configuration refers to is not present in the environment."""


#: What every build served before kinds existed, and what one that does not say still serves.
_CHAT_AND_EMBEDDINGS = frozenset({"chat", "embed"})

#: A host that lets its agent choose its engine from the machine (D161), and the engines it may
#: choose between: vLLM where the machine runs the builds catalogs carry for it, Ollama anywhere else.
AUTO_ENGINE = "auto"
AUTO_ENGINES = ("vllm", "ollama")


class Price(BaseModel):
    """What a hosted build costs (S11, D164): dollars per million tokens — input, the cached part
    of it where the provider prices it apart, and output — or per minute of audio for
    transcription; or `plan: true`, paid by the provider's plan, with no charge per token (D176):
    the plan's own limit is the cap, and its answers count nothing against a budget. The operator
    confirms them; the console fills them from the provider's API, or a public price list, where
    either has them. A provider with peak and off-peak rates is priced at its peak."""

    model_config = ConfigDict(extra="forbid")

    input: Optional[float] = Field(default=None, ge=0)
    cached_input: Optional[float] = Field(default=None, ge=0)
    #: Input written to the provider's prompt cache, where it charges for that apart (S12): 1.25×
    #: input for Anthropic's 5-minute cache. Absent, a write is charged at `CACHE_WRITE_UNSAID`
    #: times input — the dearest any provider documents — so a budget is never under-charged.
    cache_write: Optional[float] = Field(default=None, ge=0)
    output: Optional[float] = Field(default=None, ge=0)
    per_minute: Optional[float] = Field(default=None, ge=0)
    #: Pictures (S21): dollars for one picture made, **at the dearest size and quality the model
    #: offers** — what a request is held at; and for one picture sent in to be edited, where the
    #: provider charges for that apart.
    per_image: Optional[float] = Field(default=None, ge=0)
    #: Pictures priced by size (D384): dollars for one picture made in each size tier the provider
    #: prices apart, by the picture's longest side — `1K` up to 1024 pixels, `2K` up to 2048, `4K`
    #: longer (`{"1K": 0.135, "2K": 0.202}`) — each the dearest quality at that size. A request whose
    #: `size` falls in a tier listed is held (and, where its answer counts nothing, charged) at that
    #: figure, never under the tier's most image tokens at `image_output`; one naming no size, `auto`,
    #: or a tier not listed at `per_image`, which stays required and the dearest. Set in the file: a
    #: price saved from the console names no sizes, and is held at `per_image`.
    per_image_by_size: Optional[dict[str, float]] = None
    per_image_in: Optional[float] = Field(default=None, ge=0)
    #: Pictures priced by their tokens, dollars per million, where the answer counts them (S21).
    image_input: Optional[float] = Field(default=None, ge=0)
    image_output: Optional[float] = Field(default=None, ge=0)
    #: Speech (S21): dollars per million characters spoken, or per second of audio made.
    per_million_characters: Optional[float] = Field(default=None, ge=0)
    per_second: Optional[float] = Field(default=None, ge=0)
    #: A live voice session (S21): dollars per million audio tokens heard and spoken, and heard
    #: again from the provider's cache (absent: charged as heard fresh).
    audio_input: Optional[float] = Field(default=None, ge=0)
    audio_output: Optional[float] = Field(default=None, ge=0)
    cached_audio_input: Optional[float] = Field(default=None, ge=0)
    #: Clips (S25 §4, D340): dollars for each second of video made, by the shorter side of
    #: the clip's size in pixels (`{720: 0.0696, 1080: 0.1043}`) — what a job is held at for the
    #: seconds it asks, and charged at for them once it is made (what the provider bills). A size whose side it names no
    #: rate for is refused: a clip the pool cannot price it cannot hold to a budget. `input` and
    #: `output` beside it price the prompt and the pictures sent, and the model's thinking.
    video_per_second: Optional[dict[int, float]] = None
    #: Paid by the provider's plan — a subscription with its own limit — not per token (D176).
    plan: bool = False

    #: Every figure a price may name besides `plan` — each one number of dollars; `video_per_second`,
    #: a figure for each size, is apart.
    FIGURES: ClassVar[tuple[str, ...]] = (
        "input", "cached_input", "cache_write", "output", "per_minute", "per_image", "per_image_in", "image_input",
        "image_output", "per_million_characters", "per_second", "audio_input", "audio_output", "cached_audio_input")

    @field_validator("video_per_second")
    @classmethod
    def _a_rate_for_each_size(cls, value: Optional[dict[int, float]]) -> Optional[dict[int, float]]:
        if value is None:
            return None
        if not value:
            raise ValueError("video_per_second names at least one size: `{<shorter side in pixels>: <dollars a second>}`")
        for side, rate in value.items():
            if not 16 <= side <= 8192:
                raise ValueError(f"video_per_second: {side} is no clip's shorter side in pixels (16 to 8192)")
            if not rate >= 0:
                raise ValueError(f"video_per_second: {side}'s rate is dollars a second, not negative")
        return dict(sorted(value.items()))

    @field_validator("per_image_by_size")
    @classmethod
    def _a_figure_for_each_tier(cls, value: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
        from .media import SIZE_TIERS

        if value is None:
            return None
        if not value:
            raise ValueError("per_image_by_size names at least one size tier: `{1K: <dollars>, 2K: …, 4K: …}`")
        for tier, figure in value.items():
            if tier not in SIZE_TIERS:
                raise ValueError(f"per_image_by_size: {tier!r} is no size tier; the tiers are {', '.join(SIZE_TIERS)} "
                                 "(by the picture's longest side: up to 1024 pixels, up to 2048, longer)")
            if isinstance(figure, bool) or not figure > 0:
                raise ValueError(f"per_image_by_size: {tier}'s figure is dollars for one picture, more than 0")
        return {tier: value[tier] for tier in SIZE_TIERS if tier in value}

    @model_validator(mode="after")
    def _says_something(self) -> "Price":
        if self.per_image_by_size is not None:
            if self.plan:
                raise ValueError("a price paid by `plan` names no other price")
            if self.per_image is None:
                raise ValueError("per_image_by_size goes with `per_image`, the dearest picture: what a request "
                                 "naming no size, or a size not listed, is held at")
            dearer = [t for t, figure in self.per_image_by_size.items() if figure > self.per_image]
            if dearer:
                raise ValueError(f"per_image_by_size: {', '.join(dearer)} is dearer than `per_image` "
                                 f"({self.per_image:g}), which is the dearest picture the model makes")
        if self.plan:
            if any(getattr(self, f) is not None for f in (*self.FIGURES, "video_per_second")):
                raise ValueError("a price paid by `plan` names no other price")
            return self
        if not any(self.prices(kind) for kind in ("chat", "transcribe", "image", "speech", "realtime", "video")):
            raise ValueError("a price names `input` and `output` (dollars per million tokens), `per_minute`, "
                             "`per_image`, `per_million_characters`, `per_second` or `video_per_second`, or `plan: true`")
        return self

    def video_rate(self, short_side: int) -> Optional[float]:
        """Dollars a second of a clip whose shorter side is this many pixels: the rate named for it, or
        None where none is (and $0 for a price paid by plan)."""
        if self.plan:
            return 0.0
        return (self.video_per_second or {}).get(short_side)

    def prices(self, kind: str) -> bool:
        """Whether this price says what a request of this kind costs (S21): what a hosted build
        serving the kind must name, or the pool could hold no worst case for it."""
        if self.plan:
            return True
        tokens = self.input is not None and self.output is not None
        if kind == "transcribe":
            return self.per_minute is not None or tokens
        if kind == "image":
            return self.per_image is not None
        if kind == "speech":
            return self.per_million_characters is not None or self.per_second is not None
        if kind == "realtime":
            return tokens and self.audio_input is not None and self.audio_output is not None
        if kind == "video":
            # The clip by the second; its prompt, pictures and the model's thinking by the token.
            return tokens and bool(self.video_per_second)
        # Chat, embeddings and ranking: by tokens — or per minute, as a price could say before
        # kinds were priced apart, and is held so (`_worst_case`).
        return tokens or self.per_minute is not None

    @property
    def write_price(self) -> float:
        return self.cache_write if self.cache_write is not None else CACHE_WRITE_UNSAID * (self.input or 0.0)

    def of(self, prompt: int, cached: int, completion: int, written: int = 0) -> float:
        """Dollars for these counts: `prompt` is the whole input, of which `cached` was read from
        the provider's cache and `written` written to it, each at its own price."""
        if self.plan:
            return 0.0
        fresh = max(0, prompt - cached - written)
        cached_price = self.cached_input if self.cached_input is not None else (self.input or 0.0)
        return (fresh * (self.input or 0.0) + cached * cached_price + written * self.write_price
                + completion * (self.output or 0.0)) / 1e6

    def most_for_input(self, tokens: int) -> float:
        """The most `tokens` of input can cost — every one written to the cache, where that is
        dearer than reading it fresh (D166's worst case)."""
        if self.plan:
            return 0.0
        return tokens * max(self.input or 0.0, self.write_price if self.cache_write is not None else 0.0) / 1e6


#: What an unpriced cache write is charged, times input: OpenAI's 12-hour write, the dearest any
#: provider documents (2026-11-07).
CACHE_WRITE_UNSAID = 2.5


#: The engine of a hosted model API speaking OpenAI's format (S11, D164).
HOSTED_ENGINE = "openai-api"
#: The engine of a hosted model API speaking Anthropic's Messages format (S12).
ANTHROPIC_ENGINE = "anthropic-api"
#: The engine of Google's Gemini API in its own format, which apps reach in OpenAI's (D231).
GEMINI_ENGINE = "gemini-api"
#: Every hosted engine: never pulled, loaded or rented; builds named for it carry a price.
HOSTED_ENGINES = frozenset({HOSTED_ENGINE, ANTHROPIC_ENGINE, GEMINI_ENGINE})
#: The engines of trained models (S15): an ONNX file (D179), a container image (D180) and hub
#: models run by the agent's own PyTorch server (D216). They serve `predict` alone, and take only
#: builds named for them.
ONNX_ENGINE = "onnx"
CONTAINER_ENGINE = "container"
PYTORCH_ENGINE = "pytorch"
#: The pytorch task whose pictures are also served on OpenAI's picture path (S21).
TEXT_TO_IMAGE = "text-to-image"
#: The pytorch task that makes a clip from words or a picture (S25): served as a job on OpenAI's
#: video paths (D256), run by the engine's server as one predict that streams its steps (D262).
TEXT_TO_VIDEO = "text-to-video"
#: The pytorch task that reads text aloud (S24): served on OpenAI's speech path alone, by
#: translation (D268, D269) — never on `predict`, so no app names a voice sample (D268).
TEXT_TO_SPEECH = "text-to-speech"
#: The pytorch task that makes sound that is not speech from words (S29): served on the pool's own
#: sound path alone, by translation (D346) — never on `predict`, so its bounds are held on one
#: path (D347).
TEXT_TO_AUDIO = "text-to-audio"
#: A container build's one task (D355): a finished clip in, the same clip back with
#: sound that fits what it shows — served as a video job naming its source (`source_video`,
#: D354), the clip decoded only inside the operator's image.
VIDEO_TO_AUDIO = "video-to-audio"
#: The pytorch task that makes a recording better (S29 (c)): served on the pool's own enhancement path
#: alone, by translation (D358) — never on `predict`, so its bounds and switch are held on
#: one path (D359).
ENHANCE_AUDIO = "enhance-audio"
#: The pytorch task that cuts a picture's foreground out (D386): served on the pool's own cutout
#: path alone, by translation — never on `predict`, so its bounds and switch are held on one path.
IMAGE_MATTING = "image-matting"
#: The most a container build's `example` input may be, written out (D331): one small input,
#: kept in the pool's file and sent once to each rented machine before it serves.
MOST_EXAMPLE_BYTES = 64 * 1024
TRAINED_ENGINES = frozenset({ONNX_ENGINE, CONTAINER_ENGINE, PYTORCH_ENGINE})
#: The capabilities a machine's hardware decides (hosts §4.2): found on the machine, never an
#: operator's statement about a build. Of those, the accelerator platforms an offer can say its
#: cards run (D303, `Offer.accelerator`): `cuda` for NVIDIA's, `rocm` for AMD's.
PLATFORM_CAPABILITIES = frozenset({"apple-silicon", "cuda", "rocm"})
OFFER_ACCELERATORS = ("cuda", "rocm")
#: What an engine that does not say (`accelerators`) is taken to run on, on a rented machine
#: (D303): NVIDIA's cards — what every rented machine was taken to have before an offer said who
#: made its cards (D147).
DEFAULT_ACCELERATORS = ("cuda",)


def engine_accelerators(engine: Any) -> tuple[str, ...]:
    """The accelerator platforms a machine rented for this engine may run (D303), in the engine's
    own order: its class's `accelerators`, held to the platforms an offer can say; `cuda` for an
    engine that says none. For an engine its agent installs from locked sets, only the platforms the
    agent the pool puts on the machine carries a set for (D335): a machine its agent could
    install nothing on would bill until its preparing failed."""
    found = engine_platforms_said(engine)
    if getattr(engine, "installed_by_agent", False) and isinstance(getattr(engine, "name", None), str):
        from .directory import rented_platform
        from .sizing import agent_carries

        found = tuple(a for a in found if agent_carries(engine.name, rented_platform(a)) is not False)
    return found


def engine_platforms_said(engine: Any) -> tuple[str, ...]:
    """The accelerator platforms an engine's class says (`accelerators`), held to those an offer can
    say, in its own order — `cuda` for one that says none — before `engine_accelerators` holds an
    engine its agent installs to the sets that agent carries."""
    said = getattr(engine, "accelerators", None) or DEFAULT_ACCELERATORS
    return tuple(dict.fromkeys(a for a in said if a in OFFER_ACCELERATORS))


def platforms_without_a_set(engine: Any, platforms: Iterable[str]) -> list[str]:
    """Those of `platforms` the engine says it runs on, but that it is not rented on because the agent
    the pool puts on a rented machine has no locked set of it for them yet (D335)."""
    said, carried = engine_platforms_said(engine), engine_accelerators(engine)
    return [a for a in dict.fromkeys(platforms) if a in said and a not in carried]


def no_set_words(engine: Any, platforms: Sequence[str]) -> str:
    """Why `platforms`, of `platforms_without_a_set`, are not rented on: the agent this release puts
    on rented machines has no locked set of the engine for them yet."""
    return (f"the agent this release puts on rented machines has no locked {getattr(engine, 'name', 'engine')} "
            f"set for {' or '.join(platforms)} cards yet")


def no_set_yet(engine: Any, platforms: Iterable[str]) -> str:
    """`no_set_words` in brackets, for the platforms of `platforms` that have no set yet — so an
    operator's list naming one is not read as a mistake; empty where there are none."""
    waiting = platforms_without_a_set(engine, platforms)
    return f" ({no_set_words(engine, waiting)})" if waiting else ""


def rented_accelerators_of(engine: Any, capabilities: Iterable[str],
                           allowed: Optional[Iterable[str]] = None) -> tuple[str, ...]:
    """The platforms a machine rented for this engine may be (D303, D309): its engine's,
    in the engine's own order, held to those `rented.capabilities` names where it names any, and
    to those the search's own list allows (`allowed`: `offer_policy.accelerators`, or the search
    profile's in force) where there is one — each the operator's word, each narrowing, never
    widening. The first is the one a search is for, and the one the machine's builds are chosen
    for: where both lists leave an engine two, its own order decides (`cuda` before `rocm`)."""
    return platforms_left(engine_accelerators(engine), capabilities, allowed)


def platforms_left(runs_on: Sequence[str], capabilities: Iterable[str],
                   allowed: Optional[Iterable[str]] = None) -> tuple[str, ...]:
    """`rented_accelerators_of`'s rule over the platforms a machine's builds run on (`runs_on`, in
    their own order): held to those `rented.capabilities` names where it names any, and to those
    `allowed` allows where it is given."""
    said = tuple(runs_on)
    held = [c for c in capabilities if c in OFFER_ACCELERATORS]
    left = tuple(a for a in said if a in held) if held else said
    if allowed is None:
        return left
    narrowed = set(allowed)
    return tuple(a for a in left if a in narrowed)


def builds_accelerators(engine: Any, container: Optional["Variant"] = None) -> tuple[str, ...]:
    """The accelerator platforms a machine holding these builds may be (D328): a container
    build's own `accelerators`, where it says them — what its image is built for, in the order
    offers name platforms, never the list's — else its engine's (D303: `cuda` for one that says none,
    a container build that says nothing included)."""
    if container is not None and getattr(container, "accelerators", None):
        return tuple(a for a in OFFER_ACCELERATORS if a in container.accelerators)
    return engine_accelerators(engine)


def rented_platforms(runs_on: Sequence[str], capabilities: Iterable[str],
                     *lists: Optional[Iterable[str]]) -> tuple[str, ...]:
    """Every platform a machine is searched for on, in the order searched (D328): those its
    builds run on (`runs_on`, in their engine's order) that `rented.capabilities` holds rented
    machines to where it names any, and that each list given allows — the search in force's
    `accelerators`, a profile's own — each narrowing, never widening. **Where none of them names a
    platform, the first alone**: the machine is searched for on its engine's first platform, as every
    machine was (D303), and a file that names no platform never rents another maker's cards. Where
    any names one, every platform left: the first is searched first, and each next one only in a
    pass where the one before found no offer that passes."""
    held = [c for c in capabilities if c in OFFER_ACCELERATORS]
    left = platforms_left(runs_on, held)
    named = bool(held)
    for allowed in lists:
        if allowed is None:
            continue
        named = True
        narrowed = set(allowed)
        left = tuple(a for a in left if a in narrowed)
    return left if named else left[:1]


def platform_image_suffix(engine: Any, platform: str) -> Optional[str]:
    """What the engine's image tag adds for a machine of `platform` (D309): nothing for
    its first platform, the one its images are built for; for another, the suffix the engine says
    (`image_tag_suffix`: Ollama's `-rocm`) — nothing where it says none, its images running on every
    platform it names, as D303 took every engine's to; None for a platform it does not run on."""
    runs_on = engine_accelerators(engine)
    if platform not in runs_on:
        return None
    if platform == runs_on[0]:
        return ""
    suffix = (getattr(engine, "image_tag_suffix", None) or {}).get(platform, "")
    return suffix if isinstance(suffix, str) else None


def platform_image_repository(engine: Any, platform: str) -> Optional[str]:
    """The repository the engine publishes its image for `platform` in, where it is one of its own
    (`image_repository`: vLLM's `vllm/vllm-openai-rocm`, D332) — None where the platform's
    image is in the first platform's repository, or the engine does not run on it."""
    runs_on = engine_accelerators(engine)
    if platform not in runs_on[1:]:
        return None
    repository = (getattr(engine, "image_repository", None) or {}).get(platform)
    return repository if isinstance(repository, str) and repository else None


def platform_image_apart(engine: Any, platform: str) -> bool:
    """Whether the engine publishes its image for `platform` apart from its first platform's — the
    same release's tag with a suffix added (Ollama's `-rocm`, D309), or in a repository of its own
    (vLLM's, D332). Such a machine starts only from the engine's own image for it, never one
    the operator pins, and that image's releases are followed as a line of their own (D316)."""
    return bool(platform_image_suffix(engine, platform)) or platform_image_repository(engine, platform) is not None


def engine_platform_image(engine: Any, image: str, platform: str) -> Optional[str]:
    """The engine's image for a machine of `platform`, from `image` — its image for its first
    platform, as it is followed or shipped (D309): the same where the engine names nothing apart
    for the platform; the same version's tag in the platform's own repository where the engine
    names one (D332), and only for an image of the engine's own repository (its
    `default_image`'s), whose tags that one repeats; else the same version's tag with the suffix
    added. None for a platform the engine does not run on, or where `image` carries no tag to add
    to (one named by its digest)."""
    suffix = platform_image_suffix(engine, platform)
    if suffix is None:
        return None
    repository = platform_image_repository(engine, platform)
    if not suffix and repository is None:
        return image
    if "@" in image or ":" not in image.rsplit("/", 1)[-1]:
        return None
    named, tag = image.rsplit(":", 1)
    if repository is not None:
        own = str(getattr(engine, "default_image", "") or "").rsplit(":", 1)[0]
        return f"{repository}:{tag}" if named == own else None
    return f"{image}{suffix}"


def _no_offer_platform(engine: str) -> str:
    """Why no machine could be rented for an engine whose `accelerators` names no platform an
    offer says (D303)."""
    return (f"machines rented for {engine} could be of no platform an offer says: its engine names none of "
            f"{', '.join(OFFER_ACCELERATORS)} (D303)")


def rented_capabilities_of(capabilities: Iterable[str], platform: Optional[str]) -> frozenset[str]:
    """What a rented machine's builds are resolved against (D303): `rented.capabilities`' own
    labels — never a platform among them — and the machine's platform, where one is known."""
    own = frozenset(capabilities) - PLATFORM_CAPABILITIES
    return own | {platform} if platform else own


def cloud_tag(tag: str) -> bool:
    """An Ollama tag served by Ollama's cloud rather than the machine — `glm-4.6:cloud`,
    `gpt-oss:120b-cloud` — billed to the account the machine's Ollama is signed in to, with no
    key the pool sees (D168). A model-hub repository has no tag part, and is never one."""
    if ":" not in tag:
        return False
    part = tag.rsplit(":", 1)[1].strip().lower()
    return part == "cloud" or part.endswith("-cloud")


def _for_engine(variant: "Variant", engine: Optional[str]) -> bool:
    """`catalog.for_engine`'s rule, here for the configuration's own checks: a build naming no
    engine is any machine engine's; a hosted API takes only builds named for it (D164)."""
    if engine in HOSTED_ENGINES or engine in TRAINED_ENGINES:
        return variant.engine == engine
    return variant.engine is None or variant.engine == engine


#: A name an app uses for one of a trained model's inputs or outputs (D179): the keys of `inputs`
#: and `outputs` in a predict request and its answer.
_PREDICT_FIELD = r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$"
#: A tensor's name inside an ONNX file — free text there, held here to printable and short.
_TENSOR_NAME = r"^[^\x00-\x1f\x7f]{1,128}$"
_LABEL = r"^[^\x00-\x1f\x7f]{1,200}$"


class PredictInput(BaseModel):
    """How one input of an ONNX build arrives in a request (D179): numbers as sent, a picture the
    pool decodes and prepares, or named values put in the order the model expects."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    as_: Literal["tensor", "image", "features"] = Field(alias="as")
    #: The model's own input, by its name in the file.
    input: str = Field(pattern=_TENSOR_NAME)
    #: `image`: width and height the picture is resized to.
    size: Optional[tuple[int, int]] = None
    channels: Optional[Literal["rgb", "bgr", "gray"]] = None
    layout: Optional[Literal["nchw", "nhwc"]] = None
    #: `image`: each value divided by this, then less `mean` and over `std`, per channel.
    scale: Optional[float] = Field(default=None, gt=0)
    mean: Optional[list[float]] = None
    std: Optional[list[float]] = None
    #: `features`: the values' names, in the order the model's input takes them.
    names: Optional[list[str]] = Field(default=None, min_length=1, max_length=4096)

    @model_validator(mode="after")
    def _says_what_its_kind_needs(self) -> "PredictInput":
        image_fields = {"size": self.size, "channels": self.channels, "layout": self.layout,
                        "scale": self.scale, "mean": self.mean, "std": self.std}
        if self.as_ != "image" and any(v is not None for v in image_fields.values()):
            raise ValueError(f"{sorted(k for k, v in image_fields.items() if v is not None)} are for `as: image` only")
        if self.as_ != "features" and self.names is not None:
            raise ValueError("`names` is for `as: features` only")
        if self.as_ == "image":
            missing = [k for k in ("size", "channels", "layout") if image_fields[k] is None]
            if missing:
                raise ValueError(f"`as: image` needs {missing}")
            if not all(1 <= side <= 8192 for side in self.size):
                raise ValueError("an image's size is two whole numbers from 1 to 8192: [width, height]")
            count = 1 if self.channels == "gray" else 3
            for name, values in (("mean", self.mean), ("std", self.std)):
                if values is not None and len(values) != count:
                    raise ValueError(f"`{name}` has one value per channel: {count} for {self.channels}")
            if self.std is not None and any(v <= 0 for v in self.std):
                raise ValueError("`std` values must be above zero")
        if self.as_ == "features":
            if self.names is None:
                raise ValueError("`as: features` needs `names`, in the order the model's input takes them")
            if len(set(self.names)) != len(self.names) or not all(re.match(_PREDICT_FIELD, n) for n in self.names):
                raise ValueError("feature names are unique, and letters, digits, `_` and `-`")
        return self


class PredictOutput(BaseModel):
    """What one output of an ONNX build means (D179)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    as_: Literal["tensor", "scores", "vector", "value"] = Field(alias="as")
    output: str = Field(pattern=_TENSOR_NAME)
    #: `scores`: a label per score, in the model's order; softmax applied first or not; the best
    #: `top_k` returned.
    labels: Optional[list[str]] = Field(default=None, min_length=1, max_length=100_000)
    softmax: Optional[bool] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=1000)

    @model_validator(mode="after")
    def _scores_alone_have_labels(self) -> "PredictOutput":
        if self.as_ != "scores" and (self.labels is not None or self.softmax is not None or self.top_k is not None):
            raise ValueError("`labels`, `softmax` and `top_k` are for `as: scores` only")
        if self.labels is not None and not all(re.match(_LABEL, label) for label in self.labels):
            raise ValueError("a label is printable text of at most 200 characters")
        return self


class PredictSpec(BaseModel):
    """An ONNX build's declarations: what each input in a request is, and what each output in the
    answer means. Data the agent is sent with the tag — never a path, a URL or a command (D179)."""

    model_config = ConfigDict(extra="forbid")

    inputs: dict[str, PredictInput] = Field(min_length=1, max_length=64)
    outputs: dict[str, PredictOutput] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _names_an_app_can_write(self) -> "PredictSpec":
        for name in [*self.inputs, *self.outputs]:
            if not re.match(_PREDICT_FIELD, name):
                raise ValueError(f"{name!r}: an input's or output's name is letters, digits, `_` and `-`")
        return self


class BuildNeeds(BaseModel):
    """What a trained model's build needs of a machine (D178)."""

    model_config = ConfigDict(extra="forbid")

    memory_gb: Optional[float] = Field(default=None, gt=0)
    card: bool = False


#: A model hub repository id, `owner/name` — the same rule as the agent's.
HUB_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class BuildWeights(BaseModel):
    """A container build's weights, fetched from the model hub by the host's agent (D208) rather
    than carried in its image: a repository, and the files of it to take."""

    model_config = ConfigDict(extra="forbid")

    #: The repository, `owner/name`. A gated one needs the hub's read-only token saved in the pool.
    hub: str
    #: Shell-style patterns matched against each file's whole path in the repository (`*` crosses
    #: folders), as the hub's own command line reads `--include`. Unset: the agent's usual choice —
    #: everything but documentation, and one weight format where the repository ships two.
    include: Optional[list[str]] = Field(default=None, min_length=1, max_length=64)

    @field_validator("hub")
    @classmethod
    def _a_repository(cls, value: str) -> str:
        if not HUB_REPO.match(value):
            raise ValueError(f"{value!r} is not a hub repository id: expected owner/name")
        return value

    @field_validator("include")
    @classmethod
    def _patterns(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        for pattern in value or []:
            if not pattern or len(pattern) > 512 or any(c in pattern for c in "\x00\n\r"):
                raise ValueError("each of weights.include is one line of text, not empty")
        return value


#: A repository's commit, in full: what a `pytorch` build is pinned to (D216 (2)).
HUB_REVISION = re.compile(r"^[0-9a-f]{40}$")
#: What `memory_in_turns_gb` may say (D290): at least a megabyte, so its bytes are a whole number
#: above 0; at most below the most memory its agent takes from the pool for a build
#: (`pytorch_engine.MOST_MEMORY`, 2**50 bytes), so what the file takes the agent takes.
LEAST_MEMORY_IN_TURNS_GB = 0.001
MOST_MEMORY_IN_TURNS_GB = 1_000_000


class PytorchWeights(BuildWeights):
    """One repository of a `pytorch` build (D216 (2)): pinned to a commit, and named for the part
    it is where the task takes several (`role`). A container build's weights stay `BuildWeights`."""

    #: The repository's commit, all 40 hex digits — required, and checked by the build.
    revision: Optional[str] = None
    #: Which part of the build this repository is, from the task's list; unset is `main`.
    role: Optional[str] = None


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tag: str
    requires: list[str] = Field(default_factory=list)
    #: The engine this build is for, when a pool runs more than one (D93). Weights are named
    #: differently by different engines — the same model is `gemma4:26b` to one and a model-hub
    #: repository to another — so a variant that does not say is usable by any engine, and one
    #: that does is offered only to hosts running it.
    engine: Optional[str] = None
    runtime_class: str = "by-platform"
    #: Three-valued on purpose: True when this build is known to enforce a structured-output
    #: schema, False when it is known to accept one and ignore it, and unset when nobody has
    #: said. A schema-carrying request is never routed to a False.
    enforces_schema: Optional[bool] = None
    #: Optional: the download size, so a plan can say in gigabytes what an agent would fetch.
    #: An engine cannot tell the size of a model it does not have yet.
    size_gb: Optional[float] = Field(default=None, gt=0)
    #: What this build answers (D142). Unset: chat and embeddings — how every build behaved
    #: before kinds existed, so no catalog written then changes meaning.
    #: `image`, `speech` and `realtime` are hosted APIs' (S21) — and `image` a `pytorch`
    #: text-to-image build's too, asked in OpenAI's format and translated to its `predict`. `video`
    #: is a hosted API's (D340): a `pytorch` text-to-video build serves it by its task. `sound` is a
    #: `pytorch` text-to-audio build's alone (D346), served by its task; `enhance` a `pytorch`
    #: enhance-audio build's alone (D358); `cutout` a `pytorch` image-matting build's alone (D386).
    serves: Optional[list[Literal["chat", "embed", "transcribe", "rerank", "predict", "image", "speech",
                                  "realtime", "video", "sound", "enhance", "cutout"]]] = None
    #: What it accepts besides text (D143). Three-valued, like `enforces_schema`: unset states
    #: nothing, and the build may still be sent a picture when none that lists one is free; a
    #: list refuses what it leaves out. A build that transcribes takes audio without saying so.
    #: `video` — a clip a chat asks about, read as video — is never sent to a build that does not
    #: list it, and only a `pytorch` text-to-image build that answers in words may (D334). A
    #: `pytorch` text-to-video build may list `image` alone (D388). For a clip, `image` covers
    #: both a picture to start from and reference pictures to draw from.
    inputs: Optional[list[Literal["image", "audio", "video"]]] = None
    #: The languages its input is written or spoken in, where it takes only some (D351):
    #: ISO 639-1 codes, as `[en]` for a picture model prompted in English alone. Unset says nothing,
    #: and nothing is refused for it: an app reads it from `GET /pool/status` and writes accordingly.
    languages: Optional[list[str]] = None
    #: What a hosted build costs (D164): required for one, meaningless elsewhere. Which provider
    #: serves it is said with `requires`, matched against a hosted host's `capabilities`.
    price: Optional[Price] = None
    #: A trained model's build (S15). `spec`: an ONNX build's inputs and outputs (D179).
    spec: Optional[PredictSpec] = None
    #: An ONNX build: requests that arrive together run as one batch, up to this many.
    max_batch: Optional[int] = Field(default=None, ge=1, le=1024)
    needs: Optional[BuildNeeds] = None
    #: A container build: the port its image serves the predict contract on (D180).
    port: Optional[int] = Field(default=None, ge=1, le=65535)
    #: A container build: the command that starts its server on a **rented** machine (D183) — an
    #: argument list, run after the dead-man timer is armed, since a provider starts a rented
    #: machine with its own command rather than the image's. Machines of the operator's own run the
    #: image's own entrypoint and never use it.
    start: Optional[list[str]] = Field(default=None, min_length=1, max_length=64)
    #: A container build: the accelerator platforms its image is built for, in an offer's words —
    #: `cuda` (NVIDIA's cards), `rocm` (AMD's) — so a **rented** machine for it is searched for on
    #: one of them (D328). Unset: `cuda`, as every container build was taken to be (D303).
    #: Machines of the operator's own run the build where the operator puts it, and never read it.
    accelerators: Optional[list[Literal["cuda", "rocm"]]] = Field(default=None, min_length=1)
    #: A container build: its weights, from the model hub, where the image does not carry them
    #: (D208). The host's agent fetches them, resuming a cut transfer, and the server finds them
    #: where `GPM_WEIGHTS` says, read-only. A `pytorch` build: its repositories, one or a list,
    #: each pinned to a commit (D216 (2)).
    weights: Optional[Union[BuildWeights, PytorchWeights, list[PytorchWeights]]] = Field(
        default=None, union_mode="left_to_right")
    #: A container build: one input its server answers once it is up — `inputs` as an app sends
    #: them on `POST /v1/predict` — sent once on a rented machine before it serves, and a machine
    #: whose server refuses it is given up, its image not rented for again (D331). Unset:
    #: a rented machine serves once its server answers `/health` and lists a model on `/v1/models`.
    example: Optional[dict[str, Any]] = None
    #: A `pytorch` build (D216): its task, from the engine's closed list; the precision it loads
    #: in; and the precision variant of the files fetched (`fp16`: `*.fp16.safetensors` only).
    task: Optional[str] = None
    dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    variant: Optional[Literal["fp16"]] = None
    #: A `pytorch` build of a diffusers pipeline whose files hold some of its models' linear layers
    #: in GPM's own 8-bit format (D292): `int8`, loaded in `bfloat16` or `float16`, of no `variant`.
    #: Its agent refuses a build whose files and this field disagree; unset is a build of no 8-bit
    #: weights, as before.
    quantized: Optional[Literal["int8"]] = None
    #: A `pytorch` build of a task whose builds may be loaded in turns (D235, D262): the memory it
    #: needs loaded so, in GB — the half it holds and what a request takes beside it, its text turn
    #: within it — stated by the operator in place of D207's estimate of that half and its margin
    #: (D290). Sent to its agent in bytes; the agent never counts it below that half's weights as
    #: they load, and raises it to what the machine measured the build to need in turns. Unset:
    #: the estimate, as before. A build loaded whole is not counted by it.
    memory_in_turns_gb: Optional[float] = Field(default=None, ge=LEAST_MEMORY_IN_TURNS_GB, le=MOST_MEMORY_IN_TURNS_GB)
    #: How a `pytorch` text-to-video build's decoder decodes a clip (D338, D377):
    #: unset, in tiles wherever its decoder can — a lower peak for that pass, at the cost of faint
    #: seams — and whole where it cannot, the agent's own default; `true`, in tiles, the build's
    #: load failing where its decoder cannot; `false`, whole. Sent to its agent only where set,
    #: since it changes what the engine does: an agent too old to know it refuses the set's
    #: declarations, as for `quantized` (D292), rather than decode a clip otherwise than said.
    decode_in_tiles: Optional[bool] = None
    #: A `pytorch` text-to-video build: the frames a second its model makes clips at (D296,
    #: proposed) — a job for this model asks `seconds` × this many frames, and its clip is encoded
    #: at it. Every text-to-video build of one model states the same, or none does. Unset: the
    #: pool's `videos.fps`, as before.
    fps: Optional[int] = Field(default=None, ge=1, le=120)
    #: A `pytorch` text-to-image or text-to-video build: the steps a picture or clip it draws is
    #: asked at where the request or job names none (D327) — a distilled build's own, say,
    #: where its pipeline's default is a guided one's. Per build, not per model: a model's builds may
    #: differ. A request's own `steps` wins. Unset: the pipeline's own default, as before.
    steps: Optional[int] = Field(default=None, ge=1, le=100)
    #: A `pytorch` text-to-image or text-to-video build that draws without guidance (D326): the
    #: operator's word, beside the one its agent gives where its engine knows. A request carrying
    #: guidance — a `guidance` over 1, or a `negative_prompt` — is never sent to it. Only `true`;
    #: unset: what its agent says, else that it takes guidance.
    unguided: Optional[bool] = None
    #: Whether a chat request to this build thinks before it answers, when the app does not say
    #: (D187). Unset: the engine's own default, as before. `off` is accepted by Ollama whatever the
    #: build; a hosted model that takes no `reasoning_effort` refuses it, and `on` is refused by a
    #: build that cannot think — set it only where the build is known to take it.
    thinking: Optional[Literal["on", "off"]] = None
    #: Whether the clips a build makes carry sound (D389): a description, said in `GET /pool/status`
    #: as what the model gives back (`video_with_sound`, else `video`), and read by nothing that
    #: routes. Only on a build that makes clips — a `pytorch` text-to-video build, a hosted build
    #: that serves `video` — and on a container video-to-audio build, whose clips always carry
    #: sound, as `true` alone. Unset: `video`, as `false`.
    makes_sound: Optional[bool] = None

    @field_validator("makes_sound", mode="before")
    @classmethod
    def _makes_sound_as_a_yes_or_no(cls, value: Any) -> Any:
        # JSON's `true` or `false` (D389): a quoted `"true"` is a mistake, not a clip's sound.
        if value is not None and not isinstance(value, bool):
            raise ValueError("makes_sound is true or false, written as one")
        return value

    @model_validator(mode="after")
    def _makes_sound_is_a_clip_builds(self) -> "Variant":
        # Said only of a build that makes clips (D389); every other build's output is its kind's.
        if self.makes_sound is None:
            return self
        if self.video_to_audio:
            if self.makes_sound is not True:
                raise ValueError(f"{self.tag!r}: a container build of `task: video-to-audio` gives a clip sound by its "
                                 "task (D355): its clips always carry sound, so `makes_sound` is true or left out (D389)")
            return self
        clips = ((self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_VIDEO)
                 or (self.engine in HOSTED_ENGINES and self.serves is not None and "video" in self.serves))
        if not clips:
            raise ValueError(f"{self.tag!r}: `makes_sound` says whether a build's clips carry sound (D389), and only "
                             "a pytorch text-to-video build, a hosted build that serves `video` or a container "
                             "video-to-audio build makes clips")
        return self

    @field_validator("memory_in_turns_gb", mode="before")
    @classmethod
    def _a_number_of_gb(cls, value: Any) -> Any:
        # A number written as one: `true` (1.0 to the parser) or a quoted string is a mistake, not a
        # figure for the machine's memory to be counted by (D290).
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("memory_in_turns_gb is a number of GB, written as a number")
        return value

    @field_validator("fps", mode="before")
    @classmethod
    def _a_whole_number_of_frames(cls, value: Any) -> Any:
        # A whole number written as one (D296): `true`, `24.5` or a quoted `"24"` is a mistake, not
        # a frame rate a clip is asked and encoded at.
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("fps is a whole number of frames a second, written as a number")
        return value

    @field_validator("steps", mode="before")
    @classmethod
    def _a_whole_number_of_steps(cls, value: Any) -> Any:
        # As `fps` (D327): `true`, `10.5` or a quoted `"10"` is a mistake, not the steps a
        # picture is drawn at.
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("steps is a whole number of steps, written as a number")
        return value

    @field_validator("languages", mode="before")
    @classmethod
    def _languages_by_their_codes(cls, value: Any) -> Optional[list[str]]:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("languages lists ISO 639-1 codes, lower case, as [en, he]")
        if any(isinstance(code, bool) for code in value):
            raise ValueError(f"languages {value} holds a yes/no: YAML reads a bare no (Norwegian) as false, so "
                             "quote it: \"no\"")
        wrong = [code for code in value if not isinstance(code, str) or not is_language(code)]
        if wrong or not value:
            raise ValueError(f"languages lists ISO 639-1 codes, lower case, as [en, he]; not {wrong or value}")
        if len(set(value)) != len(value):
            raise ValueError("languages names a language twice")
        return value

    @field_validator("unguided", mode="before")
    @classmethod
    def _unguided_only_as_true(cls, value: Any) -> Any:
        # Said only as JSON's `true` (D326): `false` would not make a build its engine refuses
        # guidance on take it — an engine's word only narrows the catalog's (D143) — and a quoted
        # `"true"` is a mistake.
        if value is not None and value is not True:
            raise ValueError("unguided is said only as true, of a build that draws without guidance; leave it "
                             "out otherwise")
        return value

    @model_validator(mode="after")
    def _video_is_a_hosted_builds_to_say(self) -> "Variant":
        # A hosted API's clip model says it serves video (D340), and so does a container build
        # that gives a finished clip sound (D355); the pool's own engine makes clips by
        # a `pytorch` build's task, and a build named for no engine could land on any.
        if self.serves is not None and "video" in self.serves and self.engine not in HOSTED_ENGINES and not (
                self.engine == CONTAINER_ENGINE and self.task == VIDEO_TO_AUDIO):
            raise ValueError(f"{self.tag!r}: `serves: [video]` is a hosted API's build (an `engine` of "
                             f"{sorted(HOSTED_ENGINES)}), or a container build's of `task: video-to-audio`; a "
                             "pytorch build makes clips by its task, `text-to-video`")
        return self

    @model_validator(mode="after")
    def _sound_is_a_sound_builds_to_say(self) -> "Variant":
        # Sound from words is a `pytorch` text-to-audio build's alone (D346): no hosted API
        # the pool speaks serves it yet, and a build of no engine could land on any.
        if self.serves is not None and "sound" in self.serves and not (
                self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_AUDIO):
            raise ValueError(f"{self.tag!r}: `serves: [sound]` is a pytorch text-to-audio build's (D346); "
                             "no hosted API the pool speaks makes sound from words yet")
        return self

    @model_validator(mode="after")
    def _enhance_is_an_enhancement_builds_to_say(self) -> "Variant":
        # A recording made better is a `pytorch` enhance-audio build's alone (D358): no hosted
        # API the pool speaks serves it, and a recording is never sent to one by this path.
        if self.serves is not None and "enhance" in self.serves and not (
                self.engine == PYTORCH_ENGINE and self.task == ENHANCE_AUDIO):
            raise ValueError(f"{self.tag!r}: `serves: [enhance]` is a pytorch enhance-audio build's (D358); "
                             "no hosted API the pool speaks cleans a recording")
        return self

    @model_validator(mode="after")
    def _cutout_is_a_cutout_builds_to_say(self) -> "Variant":
        # A picture's foreground cut out is a `pytorch` image-matting build's alone (D386): no
        # hosted API the pool speaks serves it, and a picture is never sent to one by this path.
        if self.serves is not None and "cutout" in self.serves and not (
                self.engine == PYTORCH_ENGINE and self.task == IMAGE_MATTING):
            raise ValueError(f"{self.tag!r}: `serves: [cutout]` is a pytorch image-matting build's (D386); "
                             "no hosted API the pool speaks cuts a picture out")
        return self

    @model_validator(mode="after")
    def _thinking_is_a_chat_builds(self) -> "Variant":
        if self.thinking is not None and "chat" not in self.kinds():
            raise ValueError(f"{self.tag!r}: `thinking` is a chat build's (D187); this one does not serve chat")
        if self.thinking is not None and self.engine == PYTORCH_ENGINE:
            raise ValueError(f"{self.tag!r}: a pytorch build that answers in words takes no `thinking` (D243): "
                             "its answers are generated one way")
        return self

    @model_validator(mode="after")
    def _a_trained_models_fields_are_its_own(self) -> "Variant":
        if self.accelerators is not None and self.engine != CONTAINER_ENGINE:
            raise ValueError(f"{self.tag!r}: `accelerators` says what a container build's own image is built for "
                             f"(D328); a build for {self.engine or 'any engine'} runs on what its engine's "
                             "image is built for")
        trained = self.engine in TRAINED_ENGINES
        if not trained:
            if self.serves is not None and "predict" in self.serves:
                raise ValueError(f"{self.tag!r}: only `engine: onnx`, `container` and `pytorch` builds serve "
                                 "`predict` (D178, D216)")
            given = [k for k in ("spec", "max_batch", "needs", "port", "start", "weights", "task", "dtype", "variant",
                                 "quantized", "memory_in_turns_gb", "fps", "steps", "unguided", "decode_in_tiles",
                                 "example")
                     if getattr(self, k) is not None]
            if given:
                raise ValueError(f"{self.tag!r}: {given} are for a trained model's build (`engine: onnx`, "
                                 "`container` or `pytorch`)")
            if self.inputs is not None and "video" in self.inputs:
                raise ValueError(f"{self.tag!r}: `video` among `inputs` is a pytorch text-to-image build's that answers "
                                 "in words (D334): the pool reads a clip as video on its own engine alone")
            return self
        if self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_SPEECH:
            if self.serves is not None and set(self.serves) != {"speech"}:
                raise ValueError(f"{self.tag!r}: a pytorch text-to-speech build serves `[speech]` alone (D268): "
                                 "never `predict`, which would let an app send any recording as the voice to speak in")
        elif self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_AUDIO:
            if self.serves is not None and set(self.serves) != {"sound"}:
                raise ValueError(f"{self.tag!r}: a pytorch text-to-audio build serves `[sound]` alone (D347): "
                                 "never `predict`, so its bounds are held on its one path")
        elif self.engine == CONTAINER_ENGINE and self.task is not None:
            # A container build's one task (D355): a clip given sound, asked as a video
            # job alone — never `predict`, where an app would send it a clip of any size, unbounded.
            if self.task != VIDEO_TO_AUDIO:
                raise ValueError(f"{self.tag!r}: a container build's `task` is `video-to-audio` alone "
                                 f"(D355); {self.task!r} is a pytorch build's")
            if self.serves is not None and set(self.serves) != {"video"}:
                raise ValueError(f"{self.tag!r}: a container build of `task: video-to-audio` serves `[video]` alone "
                                 "(D355): its clip is a video job's source, never a predict request's")
        elif self.engine == PYTORCH_ENGINE and self.task == ENHANCE_AUDIO:
            if self.serves is not None and set(self.serves) != {"enhance"}:
                raise ValueError(f"{self.tag!r}: a pytorch enhance-audio build serves `[enhance]` alone "
                                 "(D359): never `predict`, so its bounds and its switch are held on its one "
                                 "path")
        elif self.engine == PYTORCH_ENGINE and self.task == IMAGE_MATTING:
            if self.serves is not None and set(self.serves) != {"cutout"}:
                raise ValueError(f"{self.tag!r}: a pytorch image-matting build serves `[cutout]` alone (D386): "
                                 "never `predict`, so its bounds and its switch are held on its one path")
        elif self.serves is not None and set(self.serves) != {"predict"} and not (
                self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_IMAGE
                and set(self.serves) in ({"predict", "image"}, {"predict", "image", "chat"})):
            raise ValueError(f"{self.tag!r}: a {self.engine} build serves `predict` alone (D178); a pytorch "
                             "text-to-image build may serve `[predict, image]` (S21), and `[predict, image, chat]` "
                             "where its pipeline holds a model that answers in words (D243)")
        answers = self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_IMAGE and "chat" in (self.serves or ())
        clips = self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_VIDEO
        if clips and self.inputs is not None and not set(self.inputs) <= {"image", "audio"}:
            # Its pictures (D388): a start picture, and reference pictures where its engine takes
            # them; and `audio` (D389), a speech track it follows, said for the status alone — whether
            # a job's speech track goes to it is still its engine's word (D337). A clip read as video
            # is a chat's (D334).
            raise ValueError(f"{self.tag!r}: a pytorch text-to-video build's `inputs` are of `image` and `audio` "
                             "alone (D388, D389) — a picture to start a clip from and reference pictures, and a "
                             "speech track it follows; a clip without sound is said by its engine (D376)")
        if self.inputs is not None and not clips and not (answers and set(self.inputs) <= {"image", "video"}):
            raise ValueError(f"{self.tag!r}: `inputs` are not a {self.engine} build's, but a pytorch text-to-image "
                             "build's that serves `chat` (D243), of `image` and `video` (D334), and a pytorch "
                             "text-to-video build's, of `image` and `audio` (D388, D389)")
        if self.price is not None or self.enforces_schema is not None:
            raise ValueError(f"{self.tag!r}: `price` and `enforces_schema` are not a {self.engine} build's")
        if self.accelerators is not None:
            if len(set(self.accelerators)) != len(self.accelerators):
                raise ValueError(f"{self.tag!r}: `accelerators` names a platform twice")
            elsewhere = [c for c in self.requires if c in PLATFORM_CAPABILITIES and c not in self.accelerators]
            if elsewhere:
                raise ValueError(f"{self.tag!r}: it requires {elsewhere}, and its `accelerators` says its image is "
                                 f"built for {self.accelerators}: no machine could hold it (D328)")
        if self.engine != CONTAINER_ENGINE and self.example is not None:
            raise ValueError(f"{self.tag!r}: `example` is a container build's (D331): the input a rented "
                             "machine's server is asked before it serves")
        if self.engine == PYTORCH_ENGINE:
            return self._a_pytorch_build()
        given = [k for k in ("task", "dtype", "variant", "quantized", "memory_in_turns_gb", "fps", "steps", "unguided",
                             "decode_in_tiles")
                 if getattr(self, k) is not None and not (k == "task" and self.engine == CONTAINER_ENGINE)]
        if given:
            raise ValueError(f"{self.tag!r}: {given} are a pytorch build's (D216), not a {self.engine} build's")
        if isinstance(self.weights, (PytorchWeights, list)):
            raise ValueError(f"{self.tag!r}: a {self.engine} build's weights are one `{{hub, include}}` (D208); "
                             "`revision`, `role` and a list are a pytorch build's (D216)")
        if self.engine == ONNX_ENGINE:
            if self.needs is not None and self.needs.memory_gb is not None:
                raise ValueError(f"{self.tag!r}: an ONNX build's `needs` is `card` alone; memory is a container's limit")
            if self.spec is None:
                raise ValueError(f"{self.tag!r}: an ONNX build says what its inputs and outputs are, in `spec` (D179)")
            if self.port is not None or self.start is not None:
                raise ValueError(f"{self.tag!r}: `port` and `start` are a container build's; an ONNX build is served "
                                 "by the pool's own server")
            if self.weights is not None:
                raise ValueError(f"{self.tag!r}: `weights` are a container build's (D208); an ONNX build is its "
                                 "one file on the hub, named by its tag")
        else:
            if self.port is None:
                raise ValueError(f"{self.tag!r}: a container build names the port its image answers on, `port` (D180)")
            if self.spec is not None or self.max_batch is not None:
                raise ValueError(f"{self.tag!r}: `spec` and `max_batch` are an ONNX build's; a container prepares its own inputs")
            for word in self.start or []:
                if not word or len(word) > 4096 or any(c in word for c in "\x00\n\r"):
                    raise ValueError(f"{self.tag!r}: each word of `start` is one line of text, not empty (D183)")
            if self.example is not None and len(json.dumps(self.example)) > MOST_EXAMPLE_BYTES:
                raise ValueError(f"{self.tag!r}: `example` is one small input, at most {MOST_EXAMPLE_BYTES // 1024} KB "
                                 "written out (D331) — a picture in it as a small one")
        return self

    def _a_pytorch_build(self) -> "Variant":
        """A `pytorch` build (D216 (2)): a task from the engine's list, a precision, and its
        repositories, each pinned to a full commit, one per role the task takes. The files a
        machine fetches are the task's patterns, which `include` narrows and never widens."""
        from . import pytorch_builds

        tasks = pytorch_builds.tasks()
        if self.task is None or self.task not in tasks:
            raise ValueError(f"{self.tag!r}: a pytorch build names its `task`, one of {sorted(tasks)} (D216)")
        if self.dtype is None:
            raise ValueError(f"{self.tag!r}: a pytorch build names the precision it loads in, `dtype`: float16, "
                             "bfloat16 or float32 (D216)")
        if self.task == TEXT_TO_SPEECH and (self.dtype != "float32" or self.variant is not None):
            raise ValueError(f"{self.tag!r}: a text-to-speech build loads in float32 and takes no `variant` (D265): "
                             "its package's model drifts in half precision on the Mac's GPU")
        if self.task == ENHANCE_AUDIO and (self.dtype != "float32" or self.variant is not None):
            raise ValueError(f"{self.tag!r}: an enhance-audio build loads in float32 and takes no `variant` "
                             "(D360): its network is GPM's own code, made in float32 from its one weights file")
        if self.task == IMAGE_MATTING and (self.dtype != "float32" or self.variant is not None):
            raise ValueError(f"{self.tag!r}: an image-matting build loads in float32 and takes no `variant` "
                             "(D386): its network is built by its package and filled in float32 from its one weights file")
        given = [k for k in ("spec", "max_batch", "port", "start") if getattr(self, k) is not None]
        if given:
            raise ValueError(f"{self.tag!r}: {given} are not a pytorch build's: the agent's own server prepares "
                             "its inputs from the task (D216)")
        if self.quantized is not None:
            # GPM's own 8-bit linear layers (D292): a diffusers pipeline's models, made in half precision.
            if tasks[self.task].get("library") != "diffusers":
                raise ValueError(f"{self.tag!r}: `quantized` is for a diffusers pipeline's build (D292), and a "
                                 f"{self.task} build is not one")
            if self.dtype not in pytorch_builds.QUANTIZED_PRECISIONS:
                raise ValueError(f"{self.tag!r}: a quantized build loads in bfloat16 or float16 (D292): its 8-bit "
                                 "weights become that precision as each layer runs")
            if self.variant is not None:
                raise ValueError(f"{self.tag!r}: a quantized build takes no `variant` (D292): its files are of one "
                                 "precision, the 8-bit weights beside the rest")
        if self.memory_in_turns_gb is not None and not tasks[self.task].get("in_turns"):
            raise ValueError(f"{self.tag!r}: `memory_in_turns_gb` is the memory a build needs loaded in turns (D290), "
                             f"and a {self.task} build never is")
        if self.fps is not None and self.task != TEXT_TO_VIDEO:
            raise ValueError(f"{self.tag!r}: `fps` is the frame rate a clip's model makes (D296), and a {self.task} "
                             "build makes no clip")
        if self.steps is not None and self.task not in (TEXT_TO_IMAGE, TEXT_TO_VIDEO, TEXT_TO_AUDIO):
            raise ValueError(f"{self.tag!r}: `steps` is the steps a picture, clip or sound is made at where a request "
                             f"names none (D327, D346), and a {self.task} build makes none of them")
        if self.task == TEXT_TO_AUDIO and self.quantized is not None:
            raise ValueError(f"{self.tag!r}: a text-to-audio build takes no `quantized` (D347): its engine "
                             "loads a sound build's pipeline whole, in the precision it names")
        if self.decode_in_tiles is not None and self.task != TEXT_TO_VIDEO:
            raise ValueError(f"{self.tag!r}: `decode_in_tiles` says how a clip's decoder decodes (D338), "
                             f"and a {self.task} build makes no clip")
        if self.unguided is not None and self.task not in (TEXT_TO_IMAGE, TEXT_TO_VIDEO):
            raise ValueError(f"{self.tag!r}: `unguided` says a picture's or clip's build draws without guidance "
                             f"(D326), and a {self.task} build draws neither")
        repositories = self.repositories()
        if not repositories:
            raise ValueError(f"{self.tag!r}: a pytorch build names its `weights`: the hub repository, pinned to a "
                             "`revision` (D216)")
        roles = tasks[self.task]["roles"]
        seen: set[str] = set()
        for weights in repositories:
            # One that names neither `revision` nor `role` reads as a container build's weights.
            revision, role = getattr(weights, "revision", None), getattr(weights, "role", None) or "main"
            if revision is None or not HUB_REVISION.match(revision):
                raise ValueError(f"{self.tag!r}: each of a pytorch build's weights names a `revision`: the "
                                 "repository's commit, all 40 hex digits — a branch or a short commit can move (D216)")
            if role not in roles:
                raise ValueError(f"{self.tag!r}: the role {role!r} is not one {self.task} takes: {roles}")
            if role in seen:
                raise ValueError(f"{self.tag!r}: two of its weights are the role {role!r}; each role is one repository")
            seen.add(role)
            for pattern in weights.include or []:
                if pytorch_builds.widens(pattern):
                    raise ValueError(f"{self.tag!r}: the include pattern {pattern!r} names files a pytorch build "
                                     "never fetches (pickles and code); `include` only narrows the task's files (D216)")
        return self

    def memory_in_turns_bytes(self) -> Optional[int]:
        """`memory_in_turns_gb` as a whole number of bytes (a GB is 10**9, as every figure the pool
        sends), or None where the file does not state it (D290)."""
        return None if self.memory_in_turns_gb is None else round(self.memory_in_turns_gb * 1e9)

    def weights_said(self) -> Any:
        """The weights as the agent is told them: a container build's one `{hub, include}`
        unchanged (D208); a `pytorch` build's as a list, each with its revision and role."""
        if self.weights is None:
            return None
        if self.engine == PYTORCH_ENGINE:
            return [{**w.model_dump(), "role": getattr(w, "role", None) or "main"} for w in self.repositories()]
        return self.weights.model_dump()

    def repositories(self) -> list["BuildWeights"]:
        """A build's weights as a list: one repository or several (D216 (2)); none where it names none."""
        if self.weights is None:
            return []
        return list(self.weights) if isinstance(self.weights, list) else [self.weights]

    @property
    def hosted(self) -> bool:
        return self.engine in HOSTED_ENGINES

    def kinds(self) -> frozenset[str]:
        if self.serves is not None:
            return frozenset(self.serves)
        if self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_IMAGE:
            # Its pictures are asked for in OpenAI's format too, translated to its predict (S21).
            return frozenset({"predict", "image"})
        if self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_VIDEO:
            # Its clips are jobs on OpenAI's video paths, each run as one predict (D256).
            return frozenset({"predict", "video"})
        if self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_SPEECH:
            # Asked on OpenAI's speech path alone, translated to the build's own (D268, D269).
            return frozenset({"speech"})
        if self.engine == PYTORCH_ENGINE and self.task == TEXT_TO_AUDIO:
            # Asked on the pool's sound path alone, translated to the build's own (D346).
            return frozenset({"sound"})
        if self.video_to_audio:
            # A clip given sound, asked as a video job naming its source (D355).
            return frozenset({"video"})
        if self.engine == PYTORCH_ENGINE and self.task == ENHANCE_AUDIO:
            # Asked on the pool's enhancement path alone, translated to the build's own (D358).
            return frozenset({"enhance"})
        if self.engine == PYTORCH_ENGINE and self.task == IMAGE_MATTING:
            # Asked on the pool's cutout path alone, translated to the build's own (D386).
            return frozenset({"cutout"})
        if self.engine in TRAINED_ENGINES:
            return frozenset({"predict"})
        # Anthropic's Messages format is chat alone (S12); every other build, chat and embeddings.
        return frozenset({"chat"}) if self.engine == ANTHROPIC_ENGINE else _CHAT_AND_EMBEDDINGS

    @property
    def video_to_audio(self) -> bool:
        """A container build that gives a finished clip sound (D355)."""
        return self.engine == CONTAINER_ENGINE and self.task == VIDEO_TO_AUDIO

    def accepts(self) -> Optional[frozenset[str]]:
        """What it takes besides text, or None where nobody has said. A video-to-audio build takes
        a source clip and nothing else (D354), by its entry's word alone."""
        if self.video_to_audio:
            return frozenset({"source_video"})
        # A build that transcribes, or cleans a recording (D358), takes audio without saying so.
        hears = frozenset({"audio"}) if self.kinds() & {"transcribe", "enhance"} else frozenset()
        if self.inputs is None:
            return hears or None
        return frozenset(self.inputs) | hears

    def status_inputs(self) -> frozenset[str]:
        """What it takes, as `GET /pool/status` says it (D389), in the status's words (`STATUS_INPUTS`):
        what `accepts()` says, a source clip said as `video`; `text` where it takes words; and what
        its kinds take by themselves — a recording to a transcription, an enhancement or a live voice
        session, a picture to a cutout, and to a prediction what its declared inputs say. A
        description only: what a request is routed by stays `accepts()` (D143)."""
        said = {"video" if word == "source_video" else word for word in self.accepts() or ()}
        kinds = self.kinds()
        if kinds & _KINDS_THAT_TAKE_WORDS:
            said.add("text")
        if kinds & {"transcribe", "enhance", "realtime"}:
            said.add("audio")
        if "cutout" in kinds:
            said.add("image")
        if "predict" in kinds:
            said |= self._predict_inputs()
        return frozenset(said) & STATUS_INPUTS

    def _predict_inputs(self) -> frozenset[str]:
        """What a prediction takes, in the status's words, where its build declares it: an ONNX
        build's pictures (`as: image`, D179); a `pytorch` build's words, where its task's predict
        takes text (D216). A container build prepares its own inputs, and says nothing of them."""
        if self.spec is not None:
            return frozenset({"image"}) if any(i.as_ == "image" for i in self.spec.inputs.values()) else frozenset()
        if self.engine == PYTORCH_ENGINE and self.task is not None:
            from . import pytorch_builds

            shape = pytorch_builds.tasks().get(self.task, {}).get("predict") or {}
            fields = shape.get("inputs") or {}
            if any(isinstance(f, dict) and f.get("type") == "text" for f in fields.values()):
                return frozenset({"text"})
        return frozenset()

    def status_outputs(self) -> frozenset[str]:
        """What it gives back, as `GET /pool/status` says it (D389), by the kinds it serves
        (`OUTPUTS_BY_KIND`) — a clip as `video_with_sound` where it carries sound: a container
        build's that gives a clip sound, always (D355), and one whose entry says `makes_sound: true`.
        A description only: nothing routes by it."""
        said: set[str] = set()
        for kind in self.kinds():
            if kind == "video":
                said.add("video_with_sound" if self.video_to_audio or self.makes_sound is True else "video")
            else:
                said |= OUTPUTS_BY_KIND[kind]
        # A build that draws or makes clips serves `predict` as its raw path (S21, D256): what it
        # gives back is its picture or clip, so `prediction` is said only of a build giving nothing else.
        if said - {"prediction"}:
            said.discard("prediction")
        return frozenset(said)


#: The kinds whose requests are words, or carry them (D389): a prompt, a question, a text to read.
_KINDS_THAT_TAKE_WORDS = frozenset({"chat", "embed", "rerank", "image", "speech", "sound", "video", "realtime"})

#: What `GET /pool/status` may say a model takes (D345, D389): the catalog's words (`image`,
#: `audio`, `video`, D143) and `text`. Never a word a job alone carries (`reference_images`,
#: `speech_track`, `source_video`, `no_sound`).
STATUS_INPUTS = frozenset({"text", "image", "audio", "video"})

#: What each kind gives back, as `GET /pool/status` says it (D389). `video` is said by the build:
#: `video`, or `video_with_sound` (`Variant.status_outputs`).
OUTPUTS_BY_KIND: dict[str, frozenset[str]] = {
    "chat": frozenset({"text"}),
    "transcribe": frozenset({"text"}),
    "embed": frozenset({"embedding"}),
    "rerank": frozenset({"ranking"}),
    "image": frozenset({"image"}),
    "cutout": frozenset({"image"}),
    "speech": frozenset({"speech"}),
    "sound": frozenset({"sound"}),
    # A recording of speech, cleaned (D358).
    "enhance": frozenset({"speech"}),
    "predict": frozenset({"prediction"}),
    # A live voice session answers in words and in speech (S21, D227).
    "realtime": frozenset({"text", "speech"}),
    "video": frozenset({"video"}),
}


def _kinds_a_build_may_serve() -> tuple[str, ...]:
    """The kinds a build may say it serves — `Variant.serves`'s own list, read from it so a kind
    added there is a kind a best model may be named for too."""
    for arm in get_args(Variant.model_fields["serves"].annotation):
        if get_origin(arm) is list:
            return tuple(get_args(get_args(arm)[0]))
    raise AssertionError("Variant.serves is a list of kinds")


#: Every kind a request may ask for (D142), as a build says it serves one.
BUILD_KINDS = _kinds_a_build_may_serve()

#: The operator's best model per operation (D350), per language (D351), as an ordered list whose
#: first ready model is the answer (D362) — and, for video, per what a job starts from:
#: `{kind: {input or ANY_INPUT: {language or "default": [model, …]}}}`, as the file's shorthand is read.
BestModels = dict[str, dict[str, dict[str, list[str]]]]

#: The input key of an entry that holds whatever a job starts from — every operation's but a
#: video entry written by input. Never written in the file: a plain value means it.
ANY_INPUT = "any_input"

#: What a video job may start from, as a best model may be named per input (D362), by
#: `video_jobs.carried`'s names: the prompt alone (`text`), a picture brought to life (`image`),
#: reference pictures (`reference_images`), a speech track its clip follows (`speech_track`), a
#: finished clip given sound (`source_video`). A job carrying several is matched by the last of
#: these it carries (a speech track over the picture it starts from).
VIDEO_INPUTS = ("text", "image", "reference_images", "speech_track", "source_video")

#: The operation a best model may be named per input for.
BEST_BY_INPUT_KIND = "video"

#: What a clip starts from, in words, as a refusal says it.
_VIDEO_INPUT_WORDS = {"text": "a prompt alone", "image": "a picture to bring to life",
                      "reference_images": "reference pictures", "speech_track": "a speech track to follow",
                      "source_video": "a finished clip to give sound to"}


def _best_names(value: Any, where: str) -> list[str]:
    """One choice as the file writes it: a model's name, or a list of names in order — the first
    ready one wins (D362). A list is never empty and names a model once."""
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not names:
        raise ValueError(f"{where} is a model's name, or a list of names (the first ready one wins)")
    chosen: list[str] = []
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where} is a model's name, or a list of names (the first ready one wins)")
        if name.strip() in chosen:
            raise ValueError(f"{where} names {name.strip()!r} twice: a list names each model once")
        chosen.append(name.strip())
    return chosen


def _best_by_language(chosen: Any, where: str) -> dict[str, list[str]]:
    """A name or a list — the same for every language — or `{default: …, he: …}`, each value a name
    or a list, its keys ISO 639-1 codes and `default`."""
    if isinstance(chosen, (str, list)):
        return {DEFAULT_LANGUAGE: _best_names(chosen, where)}
    if not isinstance(chosen, dict) or not chosen:
        raise ValueError(f"{where} is a model's name, a list of names (the first ready one wins), or "
                         "{default: …, he: …} by language")
    entry: dict[str, list[str]] = {}
    for language, model in chosen.items():
        if isinstance(language, bool):
            raise ValueError(f"{where} has a yes/no for a language: YAML reads a bare no (Norwegian) "
                             "as false, so quote it: \"no\"")
        if language != DEFAULT_LANGUAGE and not (isinstance(language, str) and is_language(language)):
            raise ValueError(f"{where} names {language!r}: a language is an ISO 639-1 code, lower case "
                             "(en, he, ar, …), or `default` for every language without its own")
        entry[language] = _best_names(model, f"{where}.{language}")
    return entry


def read_best(value: Any, where: str) -> BestModels:
    """A best-model table as the file writes it: each kind of `BUILD_KINDS` to a model's name or an
    ordered list of names — the same for every language — or to `{default: …, he: …}` by language,
    each value a name or a list (D350, D351, D362). `video` may instead map what a job starts
    from (`VIDEO_INPUTS`) to any of those. Refused in words naming `where` and the kind."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{where} maps each operation (chat, image, transcribe, …) to its best model")
    table: BestModels = {}
    for kind, chosen in value.items():
        if kind not in BUILD_KINDS:
            raise ValueError(f"{where} names {kind!r}, which is not an operation: one of {', '.join(BUILD_KINDS)}")
        by_input = isinstance(chosen, dict) and any(key in VIDEO_INPUTS for key in chosen)
        if by_input and kind != BEST_BY_INPUT_KIND:
            raise ValueError(f"{where}.{kind} names what a job starts from: only {BEST_BY_INPUT_KIND} is chosen by "
                             "input; any other operation by language alone")
        if by_input:
            strays = [key for key in chosen if key not in VIDEO_INPUTS]
            if strays:
                raise ValueError(f"{where}.{kind} maps what a clip starts from ({', '.join(VIDEO_INPUTS)}), and "
                                 f"names {strays[0]!r} beside them: put languages under each input")
            table[kind] = {key: _best_by_language(entry, f"{where}.{kind}.{key}") for key, entry in chosen.items()}
        else:
            table[kind] = {ANY_INPUT: _best_by_language(chosen, f"{where}.{kind}")}
    return table


def best_as_written(table: BestModels) -> dict[str, Any]:
    """A best-model table in the file's shortest shape — what `read_best` reads back as `table`: a
    list of one is its name, `{default: x}` is `x`, an entry for any input is its languages."""
    def names(models: list[str]) -> Any:
        return models[0] if len(models) == 1 else list(models)

    def languages(entry: dict[str, list[str]]) -> Any:
        if set(entry) == {DEFAULT_LANGUAGE}:
            return names(entry[DEFAULT_LANGUAGE])
        return {language: names(models) for language, models in entry.items()}

    return {kind: languages(by_input[ANY_INPUT]) if set(by_input) == {ANY_INPUT}
            else {key: languages(entry) for key, entry in by_input.items()}
            for kind, by_input in table.items()}


def best_models_named(table: BestModels) -> list[tuple[str, str, str, str]]:
    """Every model a best-model table names: (kind, input, language, model), in the file's order."""
    return [(kind, key, language, model)
            for kind, by_input in table.items()
            for key, entry in by_input.items()
            for language, models in entry.items()
            for model in models]


class CatalogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variants: list[Variant] = Field(min_length=1)
    #: A model only workloads serve (D115): outside the pool's model set, so the shared hosts
    #: never fetch it and an app key never reaches it; a workload may still be created for it.
    workloads_only: bool = False


class TransportConfig(BaseModel):
    """How the router dials a host. Independent of the host's kind (spec §1.3)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["http", "https", "tunnel"]
    #: `http` / `https` only. A tunnel's URL is derived: the engine is never exposed, so the
    #: router dials a local port the pool itself forwards.
    base_url: Optional[str] = None
    bearer_env: Optional[str] = None
    basic_env: Optional[str] = None
    verify: bool | str = True
    client_cert: Optional[str] = None
    allow_insecure: bool = False

    # --- tunnel ---
    ssh_host: Optional[str] = None
    ssh_port: int = 22
    ssh_user: Optional[str] = None
    ssh_key: Optional[str] = None
    #: Where the engine listens *on the far side*. Not guessed: state it.
    remote_host: str = "127.0.0.1"
    remote_port: Optional[int] = None
    #: A pool-owned known-hosts file. The host's key is recorded on first connection and
    #: checked on every later one.
    known_hosts: str = "~/.config/gpm/known_hosts"
    #: Fixed local port for the forward. Allocated automatically when not set.
    local_port: Optional[int] = None

    @model_validator(mode="after")
    def _check(self) -> "TransportConfig":
        if self.type == "tunnel":
            return self._check_tunnel()
        if not self.base_url:
            raise ValueError(f"transport {self.type!r} needs a base_url")
        scheme = urlparse(self.base_url).scheme
        if scheme != self.type:
            raise ValueError(f"transport type {self.type!r} does not match base_url scheme {scheme!r}")
        if self.type == "http" and not self.allow_insecure:
            if not _is_loopback(self.base_url):
                raise ValueError(
                    "a plain-http host off loopback carries its bearer key in clear text. "
                    "Use https, or set allow_insecure: true on this host to say so deliberately."
                )
        return self

    def _check_tunnel(self) -> "TransportConfig":
        if self.base_url:
            raise ValueError(
                "a tunnel host has no base_url: the pool forwards a local port and dials that. "
                "Give ssh_host, remote_port and the rest instead."
            )
        missing = [
            name for name in ("ssh_host", "remote_port") if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(f"transport 'tunnel' needs {', '.join(missing)}")
        return self

    def auth_headers(self) -> dict[str, str]:
        """Secrets are read from the environment at load, never written in the file."""
        if self.bearer_env:
            value = os.environ.get(self.bearer_env)
            if not value:
                raise SecretMissing(f"environment variable {self.bearer_env} is not set")
            return {"Authorization": f"Bearer {value}"}
        if self.basic_env:
            value = os.environ.get(self.basic_env)
            if not value:
                raise SecretMissing(f"environment variable {self.basic_env} is not set")
            return {"Authorization": f"Basic {value}"}
        return {}


def _is_loopback(base_url: str) -> bool:
    host = urlparse(base_url).hostname or ""
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _listens_on_loopback(host: str) -> bool:
    """Whether a listener bound to `host` is reachable from this machine only. The host itself is
    read, not an address made from it: `::` (every interface) and an empty host (the same) made an
    address with no host in it, which was taken for loopback — a listener on every interface
    with no TLS asked of it (found in D241's review)."""
    bare = host.strip().strip("[]")
    if bare == "localhost":
        return True
    try:
        return ipaddress.ip_address(bare).is_loopback
    except ValueError:
        return False


class AgentConfig(BaseModel):
    """Where this host's agent answers (docs/spec/host-agent.md). The pool dials it, under the
    same rule as the engine: a bearer key never crosses a network in clear text by accident.

    Give `url` for an agent reached over `http` or `https`. On a host reached by SSH tunnel,
    give `remote_port` instead: the agent stays on loopback over there, exposed to nothing, and
    the pool forwards a second local port to it with the host's own SSH settings and pinned key.
    """

    model_config = ConfigDict(extra="forbid")

    url: Optional[str] = None
    #: Tunnel hosts only: the port the agent listens on, on the far side's loopback.
    remote_port: Optional[int] = Field(default=None, ge=1, le=65535)
    #: Names the environment variable holding the agent key. Never the key itself.
    bearer_env: str
    verify: bool | str = True
    allow_insecure: bool = False
    #: With an agent, the host is delegated: the agent pulls what the model set needs and holds
    #: it as `residency` says. False keeps the agent to reporting what the machine is.
    manage_models: bool = True

    @model_validator(mode="after")
    def _check(self) -> "AgentConfig":
        if (self.url is None) == (self.remote_port is None):
            raise ValueError("an agent needs exactly one of `url` (http/https) or `remote_port` (on a tunnel host)")
        if self.url is None:
            return self
        scheme = urlparse(self.url).scheme
        if scheme not in ("http", "https"):
            raise ValueError(f"an agent url must be http or https, not {scheme!r}")
        if scheme == "http" and not self.allow_insecure and not _is_loopback(self.url):
            raise ValueError(
                "a plain-http agent off loopback carries its agent key in clear text. Use https, "
                "or set allow_insecure: true on this agent to say so deliberately."
            )
        return self

    def key(self) -> Optional[str]:
        """Read when the agent is dialled, not at load: a missing agent key must not stop the
        pool from serving. The host works without its agent; the console says it is missing."""
        return os.environ.get(self.bearer_env) or None


_DEFAULT_PRIORITY = {"local": 0, "fixed-remote": 10, "rented-interruptible": 20, "rented-on-demand": 20,
                     # Last: after every machine, and only after a request has waited (D165).
                     "hosted": 30}


#: A version as engines publish them: digits and dots, and an optional pre-release suffix (D151).
ENGINE_VERSION = re.compile(r"^\d+(\.\d+){1,3}(-[0-9A-Za-z.]+)?$")


class HostConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    #: `hosted`: a hosted model API reached with a key (S11, D164) — its transport is the
    #: provider's whole OpenAI base URL with `bearer_env`, its workers are how many requests it
    #: may have in flight, and its engine is `openai-api`.
    kind: Literal["local", "fixed-remote", "hosted"]
    transport: TransportConfig
    workers: int = Field(default=1, ge=1)
    capabilities: list[str] = Field(default_factory=list)
    priority: Optional[int] = None
    disabled: bool = False
    #: For a hosted API whose provider caches a prompt only when asked (Anthropic's Messages API):
    #: the pool asks — its 5-minute cache, renewed free on every use — wherever the request does
    #: not say itself (S12). `false` sends requests as they came.
    cache_prompts: bool = True
    #: `pinned`: each model is routable here only while it is loaded, and one found evicted is
    #: taken out of routing — except, where the engine loads on first use, while the agent loads it
    #: again (D283) — for a machine dedicated to serving. `on_demand`: each is routable
    #: once it is *on disk*; the engine loads a model on first use and may evict it when memory is
    #: wanted elsewhere — for a laptop that is also used for other work. The host is ready while
    #: any of its models can be served (D277). Either way nothing is ever downloaded because a
    #: request asked for it (spec §3).
    #: The engine on this machine, when it is not the pool's (D93). A laptop may run one engine
    #: and rented hosts another: what the machine runs is a fact about the machine, and a pool
    #: that can only hold one engine cannot use both at once.
    engine: Optional[str] = None
    residency: Literal["pinned", "on_demand"] = "pinned"
    #: Which of the pool's models this host holds, when the pool spreads its set across hosts
    #: (`pool.models_per_host: declared`, D89). Absent there means the first model in the set this
    #: host can serve — deterministic, and reported, rather than left to chance. Meaningless
    #: when every host holds everything, and refused there so it cannot read as a restriction
    #: the pool is quietly ignoring.
    #:
    #: An entry is a model's name, or `{name, residency}` where that one model is held otherwise
    #: than the host's `residency` says (D272): one model pinned and another on demand, on one
    #: host. The entries are read into the names here and `model_residency` below.
    models: Optional[list[str]] = None
    #: The models whose `models` entry says their residency, by name (D272) — filled from those
    #: entries; the file says it there. A model not here is held as `residency` says.
    model_residency: dict[str, Literal["pinned", "on_demand"]] = Field(default_factory=dict)
    #: The models whose `models` entry says how long one run of it may take on this host (D321):
    #: `{name, max_run_s}`, seconds or `unlimited` — over the model's own limit (its workload's,
    #: `pool.max_run_s` for the shared one), on this host alone. Filled from those entries; the file
    #: says it there. A number is also how long the router waits for a whole answer of it here.
    model_max_run_s: dict[str, Union[float, str]] = Field(default_factory=dict)
    #: Optional. With an agent the pool learns what the machine is, rather than being told.
    agent: Optional[AgentConfig] = None
    #: The engine version this host's agent installs and runs, where the machine's owner let it
    #: (S9, D153): `latest`, followed with an automatic rollback, or a version to hold.
    engine_version: str = "latest"

    @model_validator(mode="before")
    @classmethod
    def _models_entries_say_their_residency(cls, raw: Any) -> Any:
        """A `models` entry is a name or `{name, residency, max_run_s}` (D272, D321), each but the
        name optional: the names stay `models`, the residencies they say become `model_residency`,
        and the run limits `model_max_run_s`. (Those two are read themselves only beside plain names
        — the pool's own dump of a configuration read back, never two ways.)"""
        if not isinstance(raw, dict):
            return raw
        entries = raw.get("models")
        if not isinstance(entries, list) or not any(isinstance(entry, dict) for entry in entries):
            return raw
        if raw.get("model_residency"):
            raise ValueError(
                f"host {raw.get('id')!r}: say a model's residency on its entry in `models` — "
                "`{name: <model>, residency: on_demand}` — and not in `model_residency` too")
        if raw.get("model_max_run_s"):
            raise ValueError(
                f"host {raw.get('id')!r}: say a model's longest run on its entry in `models` — "
                "`{name: <model>, max_run_s: 900}` — and not in `model_max_run_s` too")
        names: list[Any] = []
        said: dict[str, Any] = {}
        limits: dict[str, Any] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                names.append(entry)
                continue
            unknown = sorted(str(key) for key in set(entry) - {"name", "residency", "max_run_s"})
            name = entry.get("name")
            if unknown or not isinstance(name, str) or not name:
                raise ValueError(
                    f"host {raw.get('id')!r}: a `models` entry is a model's name, or `{{name, residency, max_run_s}}`"
                    + (f"; {', '.join(unknown)} is not one of those" if unknown else ""))
            names.append(name)
            if "residency" in entry:
                if entry["residency"] not in ("pinned", "on_demand"):
                    raise ValueError(f"host {raw.get('id')!r}: {name!r}'s entry in `models` says residency "
                                     f"{str(entry['residency'])[:40]!r}; it is pinned or on_demand")
                if name in said:
                    raise ValueError(f"host {raw.get('id')!r}: {name!r} says its residency twice in `models`")
                said[name] = entry["residency"]
            if "max_run_s" in entry:
                where = f"host {raw.get('id')!r}: {name!r}'s max_run_s"
                setting = run_limits.parse(entry["max_run_s"], where)
                if setting is None:
                    raise ValueError(f"{where} is a number of seconds above 0, at most {run_limits.MOST_S:.0f}, or "
                                     "'unlimited'; leave it out for the model's own limit")
                if name in limits:
                    raise ValueError(f"host {raw.get('id')!r}: {name!r} says its max_run_s twice in `models`")
                limits[name] = setting
        return {**raw, "models": names, "model_residency": said, "model_max_run_s": limits}

    @field_validator("model_max_run_s", mode="before")
    @classmethod
    def _host_run_limits(cls, value: Any) -> Any:
        """As read back from the pool's own dump: each a limit as `run_limits.parse` takes it."""
        if not value:
            return {}
        if not isinstance(value, dict):
            raise ValueError("model_max_run_s maps each model to its longest run here: seconds, or unlimited")
        kept: dict[str, Any] = {}
        for name, limit in value.items():
            setting = run_limits.parse(limit, f"{name!r}'s max_run_s")
            if setting is None:
                raise ValueError(f"{name!r}'s max_run_s is a number of seconds above 0, at most "
                                 f"{run_limits.MOST_S:.0f}, or 'unlimited'")
            kept[str(name)] = setting
        return kept

    def residency_of(self, model: str) -> str:
        """How this host holds one of its models (D272): as the model's `models` entry says, else
        as the host's `residency` says."""
        return self.model_residency.get(model, self.residency)

    def run_limit_of(self, model: str) -> Optional[Union[float, str]]:
        """The longest one run of `model` may take on this host, where its entry in `models` says
        (D321): seconds or `unlimited`; None where it says nothing."""
        return self.model_max_run_s.get(model)

    def models_as_written(self, names: list[str]) -> list[Any]:
        """`models` as the file writes it: each name, or `{name, residency, max_run_s}` for one
        whose entry said either — so a rewrite of the list keeps what each model's entry said."""
        written: list[Any] = []
        for name in names:
            entry: dict[str, Any] = {"name": name}
            if name in self.model_residency:
                entry["residency"] = self.model_residency[name]
            if name in self.model_max_run_s:
                entry["max_run_s"] = self.model_max_run_s[name]
            written.append(entry if len(entry) > 1 else name)
        return written

    @field_validator("engine_version")
    @classmethod
    def _engine_version_is_a_version(cls, value: str) -> str:
        if value != "latest" and (len(value) > 64 or not ENGINE_VERSION.fullmatch(value)):
            raise ValueError(f"engine_version is `latest` or a version such as 0.40.11, not {value!r}")
        return value

    @model_validator(mode="after")
    def _auto_needs_an_agent(self) -> "HostConfig":
        if self.engine == AUTO_ENGINE and self.agent is None:
            raise ValueError(
                f"host {self.id!r}: `engine: auto` is chosen by the host's agent from the machine "
                "(D161), and this host has no `agent`. Give it one set to choose, whose owner allows installs "
                "(`gpm-agent init --engine auto --install-engines`), or name its engine."
            )
        if self.engine == AUTO_ENGINE and self.engine_version != "latest":
            # A version number means nothing until the engine is known, and the same number can
            # be a real version of either engine: a pin would install whichever the agent chose.
            raise ValueError(
                f"host {self.id!r}: `engine: auto` takes `engine_version: latest` only — "
                f"{self.engine_version!r} would be a version of whichever engine its agent chooses. "
                "Name the engine to pin its version."
            )
        return self

    @model_validator(mode="after")
    def _hosted_is_an_api(self) -> "HostConfig":
        """A hosted API is reached over HTTP with a key, runs nothing the pool installs, and is
        the only kind of host that speaks to a provider (D164)."""
        if self.kind != "hosted":
            if self.engine in HOSTED_ENGINES:
                raise ValueError(
                    f"host {self.id!r}: `engine: {self.engine}` is a hosted model API; give the host "
                    "`kind: hosted`, or name the engine its machine runs"
                )
            return self
        if self.engine is None:
            self.engine = HOSTED_ENGINE
        if self.engine not in HOSTED_ENGINES:
            raise ValueError(f"host {self.id!r}: a hosted API's engine is `{HOSTED_ENGINE}` (OpenAI's format), "
                             f"`{ANTHROPIC_ENGINE}` (Anthropic's Messages format) or `{GEMINI_ENGINE}` (Google's "
                             f"Gemini API), not {self.engine!r}")
        if self.agent is not None:
            raise ValueError(f"host {self.id!r}: a hosted API has no machine for an agent to run on; remove `agent`")
        if self.transport.type == "tunnel":
            raise ValueError(f"host {self.id!r}: a hosted API is reached over https, not a tunnel")
        if self.residency != "pinned" or self.model_residency:
            raise ValueError(f"host {self.id!r}: a hosted API loads nothing; remove `residency`")
        return self

    @model_validator(mode="after")
    def _each_model_once(self) -> "HostConfig":
        """A model whose entry says its residency is named once: named twice, it could be read two
        ways, and written back as two entries saying it. (A plain name twice loads, as it always
        did.) A residency is said only of a model the host names."""
        named_twice = sorted({name for name in self.models or () if self.models.count(name) > 1}
                             & set(self.model_residency))
        if named_twice:
            raise ValueError(f"host {self.id!r} names {', '.join(named_twice)} twice in `models`, and says its "
                             "residency: name it once")
        stray = sorted(set(self.model_residency) - set(self.models or ()))
        if stray:
            raise ValueError(f"host {self.id!r}: a residency is said of {', '.join(stray)}, which it does not name "
                             "in `models`; say it on the model's entry there")
        limited_twice = sorted({name for name in self.models or () if self.models.count(name) > 1}
                               & set(self.model_max_run_s))
        if limited_twice:
            raise ValueError(f"host {self.id!r} names {', '.join(limited_twice)} twice in `models`, and says its "
                             "max_run_s: name it once")
        stray = sorted(set(self.model_max_run_s) - set(self.models or ()))
        if stray:
            raise ValueError(f"host {self.id!r}: a max_run_s is said of {', '.join(stray)}, which it does not name "
                             "in `models`; say it on the model's entry there")
        return self

    @model_validator(mode="after")
    def _agent_matches_transport(self) -> "HostConfig":
        if self.agent is not None and self.agent.remote_port is not None and self.transport.type != "tunnel":
            raise ValueError(
                f"host {self.id!r}: an agent `remote_port` is forwarded over the host's SSH tunnel, "
                f"and this host's transport is {self.transport.type!r}. Give the agent a `url` instead."
            )
        return self

    @property
    def routing_priority(self) -> int:
        return self.priority if self.priority is not None else _DEFAULT_PRIORITY[self.kind]


class AuthConfig(BaseModel):
    """Two roles, never interchangeable. Keys live hashed in a file; the literal and
    environment forms exist for development and tests."""

    model_config = ConfigDict(extra="forbid")

    app_keys: list[str] = Field(default_factory=list)
    app_keys_env: Optional[str] = None
    app_keys_file: Optional[str] = None
    admin_keys: list[str] = Field(default_factory=list)
    admin_keys_env: Optional[str] = None
    admin_keys_file: Optional[str] = None

    def _literal(self, keys: list[str], env_name: Optional[str]) -> set[str]:
        found = set(keys)
        if env_name:
            raw = os.environ.get(env_name)
            if not raw:
                raise SecretMissing(f"environment variable {env_name} is not set")
            found |= {k.strip() for k in raw.split(",") if k.strip()}
        return found

    def app_hashes(self) -> set[str]:
        from .keys import KeyStore, fingerprint

        hashes = {fingerprint(k) for k in self._literal(self.app_keys, self.app_keys_env)}
        if self.app_keys_file:
            hashes |= KeyStore(self.app_keys_file).hashes("app")
        if not hashes:
            raise ConfigError(
                "the pool has no app key. The key is required on loopback too — any web page "
                "open in a browser on this machine can post to 127.0.0.1. "
                "Create one with `gpm key create --role app`."
            )
        return hashes

    def admin_hashes(self) -> set[str]:
        from .keys import KeyStore, fingerprint

        hashes = {fingerprint(k) for k in self._literal(self.admin_keys, self.admin_keys_env)}
        if self.admin_keys_file:
            hashes |= KeyStore(self.admin_keys_file).hashes("admin")
        if hashes & self.app_hashes():
            # The two roles are never interchangeable: a key in both would let an app spend (D16).
            raise ConfigError("a key is both an app key and an admin key; give each role its own key")
        return hashes

    def key_files(self) -> list[Path]:
        """The files keys are read from, whose changes a running process follows: a revoked key
        stops working without a restart."""
        return [Path(f).expanduser() for f in (self.app_keys_file, self.admin_keys_file) if f]



class ListenConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = 8080
    tls_certfile: Optional[str] = None
    tls_keyfile: Optional[str] = None
    #: A file holding the key's password, where the key is encrypted — never the password itself,
    #: which in this file would be in its history. Also given at startup (D368).
    tls_keyfile_password_file: Optional[str] = None
    #: The pool's client CA certificate (public), where workloads may be reached with a client
    #: certificate (D117): the listener then asks every client for one, verifies it against this
    #: CA, and the router checks it names the workload. Needs TLS.
    client_ca_certfile: Optional[str] = None

    @model_validator(mode="after")
    def _tls_off_loopback(self) -> "ListenConfig":
        off_loopback = not _listens_on_loopback(self.host)
        if off_loopback and not (self.tls_certfile and self.tls_keyfile):
            raise ValueError(
                "listening off loopback requires TLS: a bearer key over plain HTTP is a "
                "published key. Set listen.tls_certfile and listen.tls_keyfile, or give "
                "--tls-certfile and --tls-keyfile at startup."
            )
        if self.client_ca_certfile and not (self.tls_certfile and self.tls_keyfile):
            raise ValueError("listen.client_ca_certfile needs TLS: a client certificate is asked for in the TLS handshake")
        _password_needs_key("listen", self.tls_keyfile, self.tls_keyfile_password_file)
        return self


class ControlConfig(BaseModel):
    """Where the control API listens. It is served only when an admin key exists — an
    unauthenticated control API would be worse than none."""

    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = 8081
    tls_certfile: Optional[str] = None
    tls_keyfile: Optional[str] = None
    #: As `listen.tls_keyfile_password_file`.
    tls_keyfile_password_file: Optional[str] = None

    @model_validator(mode="after")
    def _tls_off_loopback(self) -> "ControlConfig":
        if not _listens_on_loopback(self.host) and not (self.tls_certfile and self.tls_keyfile):
            raise ValueError(
                "the control API off loopback requires TLS: it carries the admin key, which "
                "can spend money. Set control.tls_certfile and control.tls_keyfile, or give "
                "--tls-certfile and --tls-keyfile at startup."
            )
        _password_needs_key("control", self.tls_keyfile, self.tls_keyfile_password_file)
        return self


def _password_needs_key(section: str, keyfile: Optional[str], password_file: Optional[str]) -> None:
    if password_file and not keyfile:
        raise ValueError(f"{section}.tls_keyfile_password_file is the password of a key: give {section}.tls_keyfile too")


class DeliveryConfig(BaseModel):
    """How a response reaches the app: as it is generated, or once it is whole (D62).

    A host that can be taken away mid-generation hands the app tokens it cannot take back, so
    its responses are held until complete; the pool can then re-run a lost request itself.
    """

    model_config = ConfigDict(extra="forbid")

    rented_interruptible: Literal["buffered", "stream"] = "buffered"
    rented_on_demand: Literal["buffered", "stream"] = "stream"
    local: Literal["buffered", "stream"] = "stream"
    fixed_remote: Literal["buffered", "stream"] = "stream"
    #: May an app ask for tokens as they come, and accept that the stream may break?
    allow_request_override: bool = True
    #: How many further hosts a request lost mid-buffer may be tried on. Each attempt can cost
    #: a whole generation time, so it is not a number to raise lightly.
    max_redispatch: int = Field(default=1, ge=0, le=3)
    #: A response larger than this is flushed and streamed from there on, never failed.
    max_buffer_mb: float = Field(default=16.0, gt=0)
    #: A picture answer is held whole up to this, to be charged by its pictures and to have its
    #: links fetched into it (S21, D226); a larger one is streamed as it came and charged its hold.
    max_picture_mb: float = Field(default=100.0, gt=0, le=1000)

    def for_kind(self, kind: str) -> str:
        return {
            "rented-interruptible": self.rented_interruptible,
            "rented-on-demand": self.rented_on_demand,
            "local": self.local,
            "fixed-remote": self.fixed_remote,
        }.get(kind, "stream")


class Budget(BaseModel):
    """Dollars a burst may spend: per day and/or per month, and optionally per request. A
    limit per request alone bounds nothing over time, so a day's or a month's is required —
    nothing spends without a dollar cap."""

    model_config = ConfigDict(extra="forbid")

    per_request: Optional[float] = Field(default=None, gt=0)
    per_day: Optional[float] = Field(default=None, gt=0)
    per_month: Optional[float] = Field(default=None, gt=0)
    #: A hosted budget's (D375): the share of its day's or month's limit at which the
    #: supervisor records one event, once a period — `ALERT_AT` where it names none; 1 records only
    #: the limit reached, which is recorded whatever this says.
    alert_at: Optional[float] = Field(default=None, gt=0, le=1)

    #: The share of a limit at which an event is recorded where a budget names none.
    ALERT_AT: ClassVar[float] = 0.8

    @property
    def alert_share(self) -> float:
        return self.alert_at if self.alert_at is not None else self.ALERT_AT

    @model_validator(mode="after")
    def _bounds_time(self) -> "Budget":
        if self.per_day is None and self.per_month is None:
            raise ValueError("a budget names per_day or per_month (dollars), or both; per_request alone "
                             "bounds nothing over time")
        return self

    @property
    def most_in_a_day(self) -> float:
        """The most it can spend in one day: its day's limit, or its month's where that is lower."""
        return min(v for v in (self.per_day, self.per_month) if v is not None)

    @property
    def most_in_a_month(self) -> float:
        """The most it can spend in one month: its month's limit, else 31 of its days."""
        return self.per_month if self.per_month is not None else 31 * float(self.per_day or 0)

    def most_over(self, start: float, hours: float) -> float:
        """The most it can spend from `start` for `hours`: every UTC day and month the span
        touches may be spent in full."""
        utc = datetime.timezone.utc
        first = datetime.datetime.fromtimestamp(start, utc)
        last = datetime.datetime.fromtimestamp(start + max(0.0, hours) * 3600, utc)
        days = (last.date() - first.date()).days + 1
        months = (last.year - first.year) * 12 + last.month - first.month + 1
        return min(limit * count for limit, count in ((self.per_day, days), (self.per_month, months))
                   if limit is not None)


class HostedBurst(BaseModel):
    """A burst met by hosted APIs (D165): after a request has waited `after_s` for a machine's
    worker, within `budget`. `reserve_max_tokens` is the output a request that names no
    `max_tokens` is reserved for before it is sent (D166)."""

    model_config = ConfigDict(extra="forbid")

    after_s: float = Field(default=5.0, ge=0)
    budget: Budget
    reserve_max_tokens: int = Field(default=4096, ge=1)


class RentedBurst(BaseModel):
    """A burst met by renting (D165): once a workload's base is serving and its load has stayed
    above it for `after_min` minutes, hosts beyond the base — at most `max_hosts` for each group
    of its hosts — while what they cost stays within `budget`. Paid from the workload's lease,
    the only spending authority: the budget is a limit inside it, never money beside it."""

    model_config = ConfigDict(extra="forbid")

    after_min: float = Field(default=10.0, ge=0, le=24 * 60)
    max_hosts: int = Field(ge=1, le=100)
    budget: Budget

    @model_validator(mode="after")
    def _by_the_hour(self) -> "RentedBurst":
        if self.budget.per_request is not None:
            raise ValueError("budget.per_request limits one hosted answer; a rented machine is paid by the "
                             "hour — name per_day or per_month")
        if self.budget.alert_at is not None:
            raise ValueError("budget.alert_at is a hosted budget's; a rented burst's spending is its lease's")
        return self


class Bursts(BaseModel):
    """The shared workload's bursts. Only `hosted`: its renting is its lease's dynamic
    allocation, as before (D66); a rented burst is a workload's (D165)."""

    model_config = ConfigDict(extra="forbid")

    hosted: Optional[HostedBurst] = None


class MakeRoomConfig(BaseModel):
    """Room made on a machine several hosts share (D273): after an engine refused a request
    `does_not_fit`, the supervisor asks the agents of the machine's other hosts to unload idle
    `on_demand` models, least recently used first, until the request's shortfall is covered."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    #: How often the request log is read for new refusals: a refusal is written only after the
    #: engine's own wait for room (30 s, D222), and the app's retry is seconds behind it.
    look_every_s: float = Field(default=2.0, gt=0, le=60)
    #: After a round on a machine, how long before another may begin there.
    cooldown_s: float = Field(default=60.0, ge=0, le=3600)
    #: A model the supervisor saw loaded for less than this is never unloaded: it was loaded for
    #: someone, and taking it away again would only thrash.
    recently_loaded_s: float = Field(default=120.0, ge=0, le=3600)
    #: A refusal older than this when first read — one from before a supervisor started — is
    #: left alone.
    refusal_max_age_s: float = Field(default=120.0, gt=0, le=3600)
    #: The most models one round unloads.
    max_unloads: int = Field(default=4, ge=1, le=16)


class SlowedCardsConfig(BaseModel):
    """When a card counts as having slowed itself down (D396), from what its machine's agent says of
    it at each pass: busy, far below its highest clock, held there by heat or a hardware slowdown,
    for long enough. It is said once an episode; a rented machine is then not rented again for
    `rented.teardown.avoid_slowed_machine_days`. The machine itself is never given up for it."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    #: A card less busy than this is not judged: an idle one lowers its clock by design.
    busy_percent: float = Field(default=50.0, ge=1, le=100)
    #: Slowed is a core clock below this share of the card's highest.
    clock_below: float = Field(default=0.5, gt=0, le=0.95)
    #: For this many minutes of work more than it was not, over many looks — and as many to be over.
    for_minutes: float = Field(default=5.0, ge=1, le=240)
    #: Where the maker's tool does not say what holds the clock down, a card this hot (°C) is taken
    #: to be held down by heat; below it, it is not.
    hot_c: float = Field(default=85.0, ge=50, le=120)


class AnswerCacheConfig(BaseModel):
    """Answers kept for a session and given again to the same request of it (D245). Off unless
    the operator turns it on: it is the one place the pool keeps what apps send and get."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    #: How long an answer is kept, from when it was kept: given again, it is kept no longer for it.
    ttl_s: float = Field(default=4 * 3600.0, gt=0, le=86400)
    #: The most the kept answers may take on disk; the longest unused go first.
    max_mb: float = Field(default=2048.0, gt=0, le=1_000_000)
    #: The largest one answer kept. A request whose answer may be kept holds up to this of it in
    #: memory as it passes, beyond what the pool counts of requests.
    max_entry_mb: float = Field(default=16.0, gt=0, le=256)
    #: Where they are kept — in a folder of the cache's own inside it; unsaid, `answer-cache/`
    #: beside the pool's database.
    directory: Optional[str] = None


class VoicesConfig(BaseModel):
    """Voices apps register to be spoken in (S24, D253). Off unless the operator turns it on, and
    then for the workloads named: cloning a voice is the one speech feature a stolen key could
    abuse. What is kept is sealed under the key that registered it, in a store of the voices' own
    that never evicts (D254): full, a registration is refused. A sample sent with each speech
    request instead (D319) has a switch of its own, `inline_samples`, independent of `enabled`: a
    pool may take samples per request while it keeps no voices at all. Both reach only the keys
    `shared` and `workloads` name."""

    model_config = ConfigDict(extra="forbid")

    #: Whether apps may register voices, and speak in those they registered (D253).
    enabled: bool = False
    #: Whether the shared workload's keys — the app key and every named app key — may register, or
    #: send samples with speech, each where its own switch is on. Named on its own: turning voices
    #: on for one workload never turns them on for every app key.
    shared: bool = False
    #: The workloads whose keys may, by name — under the same two switches.
    workloads: list[str] = Field(default_factory=list)
    #: The most voices one app keeps at once: a named app key's app, the configured app key, or a
    #: workload's keys.
    max_per_app: int = Field(default=10, ge=1, le=1000)
    #: The most voices one app may register in any 24 hours, deleted ones included: each leaves its
    #: row for good, so registering and deleting in a loop must not grow the database without end.
    max_registrations_per_day: int = Field(default=50, ge=1, le=10_000)
    #: The most one app's voices may take together.
    max_mb_per_app: float = Field(default=64.0, gt=0, le=100_000)
    #: The most all voices may take together; full is `507`, and nothing is ever removed to make room.
    max_mb: float = Field(default=1024.0, gt=0, le=1_000_000)
    #: The largest one sample may be (a request body is also bound by `pool.max_request_mb`).
    # At most the speech task's own bound (16 MB, D268): a voice registered past it could never be
    # spoken by a build on the pool's machines.
    max_sample_mb: float = Field(default=16.0, gt=0, le=16)
    #: Where the sealed samples are kept — in a folder of the store's own inside it; unsaid,
    #: `voices/` beside the pool's database. An absolute path: the router and the supervisor must
    #: find the same files wherever each was started. Changing it leaves the voices kept before
    #: where they were: they can no longer be opened.
    directory: Optional[str] = None
    #: Whether a speech request may carry its voice's sample itself, spoken and kept nowhere (D319),
    #: for the keys `shared` and `workloads` name. Its own switch, either way: an operator who turned
    #: registering on did not thereby agree to a cloning request at every call, and one who keeps no
    #: voices (`enabled` off) may still take samples apps send.
    inline_samples: bool = False
    #: The most speech requests carrying a sample one app may make in a UTC day — the app as
    #: registrations count it (D319). Past it, `429 inline_samples_per_day`.
    max_inline_per_day: int = Field(default=500, ge=1, le=1_000_000)

    @field_validator("directory")
    @classmethod
    def _absolute(cls, value: Optional[str]) -> Optional[str]:
        if value and not Path(value).expanduser().is_absolute():
            raise ValueError("pool.voices.directory is an absolute path (or ~/…): the router and the supervisor "
                             "must find the same files")
        return value or None

    def _names(self, workload: Optional[str]) -> bool:
        """Whether `shared` or `workloads` names this workload's keys (None: the shared one)."""
        return self.shared if workload is None else workload in self.workloads

    def allows(self, workload: Optional[str]) -> bool:
        """Whether a key of this workload (None: the shared one) may register voices and speak in
        those it registered, now."""
        return self.enabled and self._names(workload)

    def allows_inline(self, workload: Optional[str]) -> bool:
        """Whether a key of this workload may send a voice's sample with a speech request (D319):
        `inline_samples` alone turns it on, `enabled` aside."""
        return self.inline_samples and self._names(workload)

    def why_off(self, workload: Optional[str], inline: bool = False) -> str:
        """The setting that keeps a key of this workload from registering (or, with `inline`, from
        sending a sample with speech): said in the refusal, so the operator knows which to change."""
        switch = "pool.voices.inline_samples" if inline else "pool.voices.enabled"
        if not (self.inline_samples if inline else self.enabled):
            return f"{switch} is off"
        named = "pool.voices.shared" if workload is None else "pool.voices.workloads"
        return f"{switch} is on, but {named} does not name this key's workload"


class SpeechDrivenConfig(BaseModel):
    """Clips whose frames follow a speech track the job carries (`input_audio`, S27, D337):
    a picture made to speak. Off unless the operator turns it on, by a switch of its own — turning
    voices on (D253, D319) does not turn this on — and then for the shared workload's keys where
    `shared` names them (a workload's key starts none that carries one, D394). Each job attests
    consent (`consent: true`), and each app makes at most `max_per_day` such jobs a UTC day."""

    model_config = ConfigDict(extra="forbid")

    #: Whether a video job may carry a speech track at all.
    enabled: bool = False
    #: Whether the shared workload's keys — the app key and every named app key — may send one.
    shared: bool = False
    #: The longest a track may be, in seconds: the clip is the track's length. The operator's bound,
    #: with no ceiling of GPM's own (owner, 2026-12-11): a model's own limit still applies on its
    #: engine (Kandinsky S2V hears at most 300 s). It takes the place of `videos.max_seconds` and
    #: `videos.max_frames` for such a clip, which keep bounding every other.
    max_seconds: int = Field(default=20, ge=1)
    #: The largest a track may be, in MB. With a picture it must fit one request
    #: (`pool.max_request_mb`), each as base64 — held when the file is read, never cut silently.
    max_audio_mb: float = Field(default=12.0, gt=0)
    #: The most such jobs one app may start in a UTC day — the app as voices count it (D319). Past
    #: it, `429 video_limit` with `limit: speech_driven_per_day`. A job no engine was ever sent gives its count back.
    max_per_day: int = Field(default=100, ge=1, le=1_000_000)

    def allows(self, workload: Optional[str]) -> bool:
        """Whether a key of this workload (None: the shared one) may start such a job now."""
        return self.enabled and (self.shared if workload is None else False)

    def why_off(self, workload: Optional[str]) -> str:
        if not self.enabled:
            return "videos.speech_driven.enabled is off"
        if workload is None:
            return "videos.speech_driven.enabled is on, but videos.speech_driven.shared does not name the shared keys"
        return "a workload's key starts no speech-driven clip in this release"


class SoundsConfig(BaseModel):
    """Sound that is not speech, made from words (S29, D346): asked on
    `POST /v1/audio/generations` and served by a `pytorch` text-to-audio build. The model's own longest
    sound still holds on its engine, read from its build; a longer request is refused there by name."""

    model_config = ConfigDict(extra="forbid")

    #: The longest sound a request may ask for, in seconds; one longer is refused `invalid_field`.
    max_seconds: float = Field(default=30.0, ge=0.5, le=600)
    #: The length a request that names none is made at.
    default_seconds: float = Field(default=10.0, ge=0.5, le=600)

    @model_validator(mode="after")
    def _default_within_the_most(self) -> "SoundsConfig":
        if self.default_seconds > self.max_seconds:
            raise ValueError("sounds.default_seconds is within sounds.max_seconds")
        return self


class FoleyConfig(BaseModel):
    """A finished clip given sound (S29 (b), D354, D355): a video job
    naming its source, `source_video`, run by a container build of `task: video-to-audio`."""

    model_config = ConfigDict(extra="forbid")

    #: The longest source clip a job may give sound to, in seconds — the length its own job asked;
    #: the model's own bound is held again inside its container.
    max_seconds: int = Field(default=15, ge=1, le=600)
    #: The largest clip the container may hand back, in MB; one larger fails the job
    #: `clip_too_large`. A source clip is at most this too, and at most 16 MB (D334's bound for a
    #: clip read).
    max_mb: float = Field(default=32.0, gt=0, le=2048)


class EnhancementsConfig(BaseModel):
    """A recording made better (S29 (c), D358): asked on `POST /v1/audio/enhancements` and
    served by a `pytorch` enhance-audio build. **Off unless the operator turns it on**, and then for
    the keys `shared` and `workloads` name — the scope voices have (D253): it hands any key's
    recording to the engine's audio decoder, which no other path reaches without a switch (D349).
    Nothing is attested, and nothing of a recording is kept or cached."""

    model_config = ConfigDict(extra="forbid")

    #: Whether a recording may be cleaned at all.
    enabled: bool = False
    #: Whether the shared workload's keys — the app key and every named app key — may.
    shared: bool = False
    #: The workloads whose keys may, by name.
    workloads: list[str] = Field(default_factory=list)
    #: The longest recording a request may send, in seconds; one longer is refused `invalid_field`.
    #: The engine's own bound (600 s) still holds; the body's, `pool.max_request_mb`, is read first.
    max_seconds: float = Field(default=120.0, ge=0.5, le=600)

    def allows(self, workload: Optional[str]) -> bool:
        """Whether a key of this workload (None: the shared one) may clean a recording now."""
        return self.enabled and (self.shared if workload is None else workload in self.workloads)

    def why_off(self, workload: Optional[str]) -> str:
        """The setting that keeps a key of this workload from it: said in the refusal."""
        if not self.enabled:
            return "pool.enhancements.enabled is off"
        named = "pool.enhancements.shared" if workload is None else "pool.enhancements.workloads"
        return f"pool.enhancements.enabled is on, but {named} does not name this key's workload"


class CutoutsConfig(BaseModel):
    """A picture's foreground cut out (D386): asked on `POST /v1/images/cutout` and served by a
    `pytorch` image-matting build. **Off unless the operator turns it on**, and then for the keys
    `shared` and `workloads` name — the scope enhancements have (D358): it hands any key's picture
    to the engine's picture decoder at the picture's own size. Nothing of a picture is kept or cached."""

    model_config = ConfigDict(extra="forbid")

    #: Whether a picture may be cut out at all.
    enabled: bool = False
    #: Whether the shared workload's keys — the app key and every named app key — may.
    shared: bool = False
    #: The workloads whose keys may, by name.
    workloads: list[str] = Field(default_factory=list)
    #: The most pixels a picture may say it has; one larger is refused `invalid_field`. The engine's
    #: own bound (16 megapixels) still holds; the body's, `pool.max_request_mb`, is read first.
    max_pixels: int = Field(default=16_000_000, ge=1, le=16_000_000)

    def allows(self, workload: Optional[str]) -> bool:
        """Whether a key of this workload (None: the shared one) may cut a picture out now."""
        return self.enabled and (self.shared if workload is None else workload in self.workloads)

    def why_off(self, workload: Optional[str]) -> str:
        """The setting that keeps a key of this workload from it: said in the refusal."""
        if not self.enabled:
            return "pool.cutouts.enabled is off"
        named = "pool.cutouts.shared" if workload is None else "pool.cutouts.workloads"
        return f"pool.cutouts.enabled is on, but {named} does not name this key's workload"


class VideoJobsConfig(BaseModel):
    """Video as a job (S25, D256, D257): accepted on `POST /v1/videos`, run off the request
    path by the router's job runner, its clip sealed to the app key that asked (D258) and kept
    in a store of its own (D259). Nothing serves it until a build of the pool's does."""

    model_config = ConfigDict(extra="forbid")

    #: Jobs one key may have queued and running at once; one more is `429`.
    max_jobs_per_key: int = Field(default=4, ge=1, le=1000)
    #: Finished clips one key may have kept; a new job past it is `429` until one is removed.
    max_clips_per_key: int = Field(default=20, ge=1, le=10_000)
    #: The same two for a workload (D394), whichever of its keys asks: jobs queued and running, and
    #: finished clips kept. Apart from a shared key's: a workload is made for work sent all at once.
    max_jobs_per_workload: int = Field(default=50, ge=1, le=1000)
    max_clips_per_workload: int = Field(default=50, ge=1, le=10_000)
    #: The longest clip a job may ask for, and the most frames it may make (`seconds` × `fps`).
    max_seconds: int = Field(default=10, ge=1, le=600)
    max_frames: int = Field(default=241, ge=1, le=100_000)
    #: Frames a second a clip is asked at; the engine rounds the count to what its pipeline makes.
    fps: int = Field(default=24, ge=1, le=120)
    #: What a job that names neither is asked at: OpenAI's own default length, a small picture.
    default_seconds: int = Field(default=4, ge=1, le=600)
    default_size: str = "832x480"
    #: The largest side a clip may be asked at, in pixels (each side a multiple of 16).
    max_side: int = Field(default=1920, ge=64, le=8192)
    #: How many times a job is sent to an engine — run again where its host was lost (a restart, a
    #: rental ended, a drain) — before it fails, naming why.
    max_attempts: int = Field(default=3, ge=1, le=20)
    #: The longest one run of a job may take on its engine; past it the job fails and is not run
    #: again — it would take as long again.
    max_run_s: float = Field(default=4 * 3600.0, gt=0, le=7 * 86400)
    #: The longest an engine may say nothing — no step, no keep-alive — before its host is taken
    #: for lost and the job queued again.
    event_timeout_s: float = Field(default=900.0, gt=0, le=86400)
    #: The longest a job may wait queued for a machine before it fails `no_capacity` — but a
    #: workload's, which waits as long as the workload lives (D394).
    max_queued_s: float = Field(default=6 * 3600.0, gt=0, le=7 * 86400)
    #: How long a finished job and its clip are kept, from when it finished, fetched or not
    #: (owner, 2026-12-04: 24 hours).
    keep_s: float = Field(default=86400.0, gt=0, le=86400.0)
    #: The largest clip one job may hand back; one larger fails the job.
    max_clip_mb: float = Field(default=100.0, gt=0, le=2048)
    #: The most the kept clips may take on disk together. Full, a new job is `507`, and a job that
    #: finishes past it fails `store_full`: nothing kept is evicted to make room.
    store_max_mb: float = Field(default=10_240.0, gt=0, le=10_000_000)
    #: Where clips are kept — in a folder of the store's own inside it; unsaid, `video-clips/`
    #: beside the pool's database.
    directory: Optional[str] = None
    #: Jobs one router runs at once on the pool's machines, each holding one worker while it runs.
    max_running: int = Field(default=8, ge=1, le=1000)
    #: Clips one router has hosted APIs make at once (D340), counted apart from
    #: `max_running`: a provider's operation runs minutes holding no worker, and never takes a
    #: machine's job's place.
    max_hosted_running: int = Field(default=4, ge=1, le=1000)
    #: Requests one router sends a hosted API's clip operations, per host, a minute at most —
    #: starts and reads; a cancel or removal is counted, never made to wait. Below the lowest paid
    #: tier's 8 a minute, so polling alone never meets the provider's rate limit.
    hosted_requests_per_minute: float = Field(default=6.0, gt=0, le=6000)
    #: How often the runner looks for a queued job and says its running ones are alive.
    poll_s: float = Field(default=1.0, ge=0.02, le=60)
    #: Clips that follow a speech track the job carries (D337): off unless turned on.
    speech_driven: SpeechDrivenConfig = Field(default_factory=SpeechDrivenConfig)
    #: A finished clip given sound (D354): its bounds.
    foley: FoleyConfig = Field(default_factory=FoleyConfig)

    @field_validator("default_size")
    @classmethod
    def _a_size(cls, value: str) -> str:
        width, _, height = value.partition("x")
        if not (width.isdigit() and height.isdigit() and int(width) % 16 == 0 and int(height) % 16 == 0
                and int(width) >= 64 and int(height) >= 64):
            raise ValueError("default_size is `WIDTHxHEIGHT`, each a multiple of 16 from 64")
        return value

    @model_validator(mode="after")
    def _within_its_own_limits(self) -> "VideoJobsConfig":
        width, _, height = self.default_size.partition("x")
        if max(int(width), int(height)) > self.max_side:
            raise ValueError(f"default_size {self.default_size} has a side over max_side ({self.max_side})")
        if self.default_seconds > self.max_seconds or self.default_seconds * self.fps > self.max_frames:
            raise ValueError("default_seconds is within max_seconds, and its frames (× fps) within max_frames")
        return self


class PoolSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "default"
    model_set: list[str] = Field(min_length=1)
    #: How the pool's model set is spread over its hosts (D89).
    #:
    #: `all` is the original rule (D23): every host holds the whole set, loaded permanently, so
    #: any ready host can serve any request and nothing is ever swapped. `declared` keeps the second
    #: half of that promise and drops the first — a host holds a single model, permanently, and
    #: the *pool* covers the set rather than each machine. Nothing swaps under either.
    #:
    #: `declared` exists because some engines serve exactly one model per process, and because a
    #: 0.3 GB embedding model does not need to sit on the card that was rented for a 26B one.
    models_per_host: Literal["all", "declared"] = "all"
    queue_timeout_s: float = 30.0
    #: A session an app names (`X-GPM-Session`) is offered the host that last answered it for the
    #: same model, first among the hosts it would be given anyway (D244): the engine there still
    #: holds what it read of the conversation. Never a wait, never across a rule that ranks hosts.
    session_affinity: bool = True
    #: How long a session's host is remembered after its last request.
    session_affinity_idle_s: float = Field(default=1800.0, gt=0, le=86400)
    answer_cache: AnswerCacheConfig = Field(default_factory=AnswerCacheConfig)
    #: Room made across the engines of one machine after a `does_not_fit` refusal (D273).
    make_room: MakeRoomConfig = Field(default_factory=MakeRoomConfig)
    #: A card held far below its clock by heat, noticed and said (D396).
    slowed_cards: SlowedCardsConfig = Field(default_factory=SlowedCardsConfig)
    voices: VoicesConfig = Field(default_factory=VoicesConfig)
    #: Sound from words (S29, D346): how long a sound may be asked, and is where unsaid.
    sounds: SoundsConfig = Field(default_factory=SoundsConfig)
    #: A recording made better (S29 (c), D358): off by default; who may, and how long a recording.
    enhancements: EnhancementsConfig = Field(default_factory=EnhancementsConfig)
    #: A picture's foreground cut out (D386): off by default; who may, and how large a picture.
    cutouts: CutoutsConfig = Field(default_factory=CutoutsConfig)
    #: Video as a job (S25): its limits per key, its runner and the store its clips are kept in.
    videos: VideoJobsConfig = Field(default_factory=VideoJobsConfig)
    #: How long one run of each of the shared workload's models may take on its engine (D314):
    #: seconds, or `unlimited`, by model of `model_set`. A model not named has no limit — and a
    #: clip of it its pool's defaults: `videos.max_run_s`, or its task's own deadline where shorter.
    #: A workload's models carry their own (workloads.md §12).
    max_run_s: dict[str, Union[float, str]] = Field(default_factory=dict)
    #: The shared workload's best model per operation, and optionally per language
    #: (D350, D351): advice an app key reads in `GET /pool/status`, never a
    #: substitution — a request still names its model. `{chat: [big, small], speech: {default: name,
    #: he: name}, video: {text: name, image: [a, b]}}`: a name, or an ordered list whose first ready
    #: model is the answer (D362); video optionally by what a clip starts from. Each a model of
    #: `model_set` whose builds serve that operation.
    best: BestModels = Field(default_factory=dict)

    @field_validator("best", mode="before")
    @classmethod
    def _best_as_written(cls, value: Any) -> Any:
        return read_best(value, "pool.best")

    @field_validator("max_run_s", mode="before")
    @classmethod
    def _run_limits(cls, value: Any) -> Any:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("pool.max_run_s maps each model to its longest run: seconds, or unlimited")
        kept: dict[str, Union[float, str]] = {}
        for name, limit in value.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("pool.max_run_s names each model by its name in pool.model_set")
            setting = run_limits.parse(limit, f"pool.max_run_s[{name!r}]")
            if setting is None:
                raise ValueError(f"pool.max_run_s[{name!r}] is a number of seconds above 0, at most "
                                 f"{run_limits.MOST_S:.0f}, or 'unlimited'; leave the model out for its default")
            kept[name] = setting
        return kept

    @field_validator("session_affinity", mode="before")
    @classmethod
    def _affinity_by_its_names(cls, value: Any) -> Any:
        """`within_tier` and `off`, as the specification names the two; YAML's own `on` and `off`
        are these already. `across_tiers` — a session's host kept over a rule that ranks hosts —
        is not built, and is refused rather than read as something else."""
        if isinstance(value, str):
            said = value.strip().lower()
            if said in ("within_tier", "on", "true", "yes"):
                return True
            if said in ("off", "false", "no"):
                return False
            raise ValueError("session_affinity is `within_tier` (the default) or `off`; `across_tiers` is not built")
        return value
    probe_interval_s: float = 10.0
    #: How often the router re-reads the host table the supervisor publishes.
    host_table_poll_s: float = 2.0
    upstream_connect_timeout_s: float = 5.0
    #: The longest an engine may stay silent: inside a stream already begun, and before a stream's
    #: first byte (D321). For an answer that comes back whole it is the floor of the wait learned for
    #: it — 3× its slowest recent run on its host — never the wait itself.
    upstream_read_timeout_s: float = 300.0
    #: How long the router waits for a whole answer of a build that has answered whole on no host
    #: yet, and has no limit set (D321): an hour, as a first run of a model nobody has timed may
    #: take; never under `upstream_read_timeout_s`.
    first_run_wait_s: float = Field(default=3600.0, gt=0, le=run_limits.MOST_S)
    #: What the SDK allows for time-to-first-byte. Only used to enforce the invariant below.
    client_time_to_first_byte_s: float = 300.0
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)
    #: How the shared workload meets a burst its machines cannot (S11, D165): to hosted APIs,
    #: within a budget. A workload's own policy is its own; this is the shared workload's.
    bursts: "Bursts" = Field(default_factory=lambda: Bursts())
    #: Where the console proposes a hosted model's price from when the provider's own API says
    #: none (D176): a public price list, by default LiteLLM's community-kept one. Only proposed —
    #: nothing is priced until the operator saves it. Empty: never fetched.
    price_list_url: Optional[str] = PRICE_LIST_URL

    @field_validator("price_list_url")
    @classmethod
    def _price_list_over_https(cls, value: Optional[str]) -> Optional[str]:
        if value and (not value.startswith("https://") or len(value) > 500 or not value.isprintable()):
            raise ValueError("pool.price_list_url is an https:// address, or empty to fetch no price list")
        return value or None
    #: The most one request body may be, in megabytes (D144): over it is `413
    #: request_too_large`, refused before the body is read. Under the 25 MB the engines take
    #: for an upload, so nothing is queued only for an engine to refuse it.
    #: At most 64: the router in front of several engines on one machine refuses more (D144).
    max_request_mb: float = Field(default=24.0, gt=0, le=64)
    #: The most request bytes the router holds at once — queued, in flight and kept for a
    #: resend (D144). Full is `503 uploads_full`, waited out like any 503.
    max_held_request_mb: float = Field(default=512.0, gt=0)
    #: An engine its agent installed is switched to a new version only once its host has served
    #: nothing for this long (S9, D153) — or when an operator says *Upgrade now*.
    engine_upgrade_idle_s: float = Field(default=600.0, ge=0)
    #: How long its requests in flight may take to finish before the switch is put off.
    engine_upgrade_drain_s: float = Field(default=300.0, gt=0)
    #: How long the new version has to answer and hold what the host held before; then it is
    #: rolled back.
    engine_upgrade_check_s: float = Field(default=600.0, gt=0)

    @field_validator("model_set")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("model_set contains duplicates")
        return value

    @model_validator(mode="after")
    def _time_budget_invariant(self) -> "PoolSettings":
        # docs/spec/app-contract.md §5: the router must always answer a queued request — with a
        # worker or a 503 — before an SDK client would give up on it.
        if self.queue_timeout_s >= self.client_time_to_first_byte_s:
            raise ValueError(
                f"queue_timeout_s ({self.queue_timeout_s}) must be below "
                f"client_time_to_first_byte_s ({self.client_time_to_first_byte_s})"
            )
        if self.max_held_request_mb < self.max_request_mb:
            # Below one request's limit, a body between the two would wait for room that can
            # never come: `503 uploads_full` on an idle pool, until the caller gives up (D144).
            raise ValueError(
                f"pool.max_held_request_mb ({self.max_held_request_mb:g}) must be at least "
                f"pool.max_request_mb ({self.max_request_mb:g})"
            )
        speech = self.videos.speech_driven
        # A speech track and the picture it animates (at most 4 MiB, video_jobs.MAX_PICTURE_BYTES),
        # each as base64 — a third more — and a little for the rest, must fit one request: a track the
        # operator allows that no request could carry would be refused for its size, not its bound
        # (D337: nothing caps a track below what the operator set without saying so).
        carried_mb = (speech.max_audio_mb + 4 * 2**20 / 1e6) * 4 / 3 + 0.064
        if speech.enabled and carried_mb > self.max_request_mb:
            raise ValueError(
                f"pool.videos.speech_driven.max_audio_mb ({speech.max_audio_mb:g}) and a 4 MiB picture, each as "
                f"base64, are {carried_mb:.1f} MB: over pool.max_request_mb ({self.max_request_mb:g}), so no request "
                "could carry the track the setting allows — lower one, or raise pool.max_request_mb (at most 64)"
            )
        unknown = sorted(set(self.max_run_s) - set(self.model_set))
        if unknown:
            # The shared workload's limits are for its own models: a name it does not serve would
            # limit nothing, and a misspelt one would leave the model meant unlimited unseen (D314).
            raise ValueError(
                f"pool.max_run_s names {', '.join(repr(m) for m in unknown)}, not in pool.model_set: its limits "
                "are the shared workload's, for its own models — a workload's models carry their own"
            )
        return self


class PlanAssistantConfig(BaseModel):
    """The console's plan chat (S19, D204): the model that turns a description into a serving
    plan. A model this pool serves on its own machines — never hosted-only — whose build can be
    held to a schema; asked one request at a time, with these bounds."""

    model_config = ConfigDict(extra="forbid")

    model: str
    max_tokens: int = Field(default=2048, ge=256, le=16384)
    timeout_s: float = Field(default=120.0, gt=0, le=900)


class TryModelsConfig(BaseModel):
    """The console's "Try a model" screen (D241): the operator's browser sends an app's request
    to the router itself, with an app key typed into the page. For that the page must know where
    the router is, and the router must answer a browser that came from the console's address."""

    model_config = ConfigDict(extra="forbid")

    #: The router's address as the operator's browser reaches it.
    router_url: str
    #: The console's address as the browser has it — scheme, host and port, nothing after: the
    #: only origins the router answers a browser from another address for.
    console_origins: list[str] = Field(min_length=1)

    @field_validator("router_url")
    @classmethod
    def _an_address(cls, value: str) -> str:
        return _origin_of(value, "console.try_models.router_url")

    @field_validator("console_origins")
    @classmethod
    def _origins(cls, values: list[str]) -> list[str]:
        return [_origin_of(value, "console.try_models.console_origins") for value in values]


def _bracketed(host: str) -> str:
    """A host as it is written in an address: an IPv6 one in brackets."""
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


_HOST_NAME = re.compile(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?")


def _origin_of(value: str, where: str) -> str:
    """An address as a browser writes an origin — `scheme://host[:port]`, lower-cased, the
    scheme's own port left out (a browser never writes `:443` for https) — or a refusal. Made
    again from its parts, never kept as typed: it is written into a response header and into the
    console's Content-Security-Policy, where a space or a `;` would be another directive."""
    refusal = ValueError(f"{where}: {value!r} is not an address like https://pool.example:8443 — "
                         "http or https, a host, a port where it is not the scheme's own, nothing after")
    try:
        parsed = urlparse(value.strip())
        port = parsed.port
    except ValueError:
        raise refusal from None
    host = (parsed.hostname or "").lower()
    if (parsed.scheme not in ("http", "https") or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment or parsed.params
            or port == 0 or parsed.netloc.endswith(":")):
        raise refusal
    try:
        literal = ipaddress.ip_address(host)
        host = f"[{literal.compressed}]" if literal.version == 6 else literal.compressed
    except ValueError:
        if not _HOST_NAME.fullmatch(host):
            raise refusal from None
    if port is None or port == {"http": 80, "https": 443}[parsed.scheme]:
        return f"{parsed.scheme}://{host}"
    return f"{parsed.scheme}://{host}:{port}"


class ConsoleConfig(BaseModel):
    """The operator console's own settings."""

    model_config = ConfigDict(extra="forbid")

    #: Unset: the chat is hidden, and the console says how to turn it on.
    plan_assistant: Optional[PlanAssistantConfig] = None
    #: "Try a model" (D241). Unset: on where the router and the console both listen on loopback,
    #: at those addresses; off anywhere else until the two addresses are stated. `false`: off.
    try_models: Union[TryModelsConfig, Literal[False], None] = None


class StatsConfig(BaseModel):
    """Stats kept, and how long the raw logs are (D194, D195). The supervisor folds the request
    log and the spend ledger into hourly tables; the raw rows go after `keep_requests_days`, the
    hourly ones after `keep_rollups_days`. `null` keeps them for ever. Whatever lease and budget
    enforcement reads is never pruned, whatever is set here."""

    model_config = ConfigDict(extra="forbid")

    #: The request log, the decision log (but the machine record's events) and superseded spend rows.
    #: At least a week (D195): fewer days would leave an operator no raw rows to trace a recent
    #: fault by.
    keep_requests_days: Optional[int] = Field(default=30, ge=7)
    #: The hourly tables the dashboards read.
    keep_rollups_days: Optional[int] = Field(default=400, ge=1)
    #: How often the supervisor folds what is new, in seconds.
    rollup_interval_s: float = Field(default=60.0, gt=0)

    @model_validator(mode="after")
    def _rollups_outlive_requests(self) -> "StatsConfig":
        if (self.keep_rollups_days is not None and self.keep_requests_days is not None
                and self.keep_rollups_days < self.keep_requests_days):
            raise ValueError(
                "stats.keep_rollups_days is shorter than stats.keep_requests_days: the hourly stats would go "
                "before the rows they are made from — keep them at least as long")
        return self


class ProvisioningConfig(BaseModel):
    """Programs that create their own workloads through the SDK (D117, stories/S6). Off unless
    enabled; then a pool-wide daily cap is required, so the operator's total exposure is a
    number someone set, not the sum of every grant."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    #: Dollars all provisioned workloads together may commit in any 24 hours.
    max_spend_per_day: Optional[float] = Field(default=None, gt=0)
    #: Dollars all provisioned workloads together may commit to hosted APIs in a day (D165): the
    #: sum of their hosted budgets' days. 0, the default: no program's workload reaches one.
    max_hosted_per_day: float = Field(default=0.0, ge=0)
    #: The client CA's certificate and private key, for signing workloads' client certificates.
    #: The key is read by the supervisor only; it is never in the database or the router.
    client_ca_certfile: Optional[str] = None
    client_ca_keyfile: Optional[str] = None
    #: How often the supervisor looks for new requests, between passes.
    request_poll_s: float = Field(default=1.0, gt=0)
    #: A plan asked again within this long is answered from the last one: plans search the
    #: market, and the provider's rate limit is the whole pool's.
    plan_cache_s: float = Field(default=60.0, ge=0)

    @model_validator(mode="after")
    def _bounded(self) -> "ProvisioningConfig":
        if self.enabled and self.max_spend_per_day is None:
            raise ValueError("provisioning.enabled needs provisioning.max_spend_per_day: a pool-wide daily cap")
        if bool(self.client_ca_certfile) != bool(self.client_ca_keyfile):
            raise ValueError("provisioning.client_ca_certfile and client_ca_keyfile go together")
        return self


class WorkloadsConfig(BaseModel):
    """Workloads inside the pool (docs/spec/workloads.md §9, D115, D116)."""

    model_config = ConfigDict(extra="forbid")

    #: How many workloads may run at once. Each rents its own hosts; the pool's caps bound them all.
    max_open: int = Field(default=3, ge=0)
    #: How many models one workload may serve (D118). Each more is one more group to price.
    max_models: int = Field(default=4, ge=1, le=8)
    #: The share of the shared workload's ready workers a workload may borrow while it prepares.
    borrow_share: float = Field(default=0.25, ge=0.0, le=1.0)
    #: The most of the operator's own workers of each kind (local, fixed-remote) all workloads'
    #: serving plans may reserve together (S19, §14.2). While fewer are ready, every reservation
    #: is scaled down pro rata.
    max_reserved_share: float = Field(default=0.5, ge=0.0, le=1.0)
    #: How long a rotated-out key keeps working, so a running app is switched without a gap.
    rotation_grace_minutes: float = Field(default=30.0, ge=0.0)
    #: A workload's hosts are held to at least this reliability score, whatever the search says.
    min_reliability: float = Field(default=0.95, ge=0.0, le=1.0)
    #: Evictions per rented hour assumed for a machine the history knows nothing about.
    eviction_prior_per_hour: float = Field(default=0.10, ge=0.0)
    #: How long an engine takes to load a model once it is on disk, for the time to ready.
    engine_load_s: float = Field(default=180.0, ge=0.0)
    #: Retired (D139): models are kept between hosts by a provider account's `keep_models`, and
    #: only where its volumes reach a data center. Still read, so a file that sets it loads; it
    #: does nothing.
    keep_models_on_machine: Optional[bool] = None
    #: Where a new host of a workload gets its models, tried in order (D116, D139): its model
    #: volume, a ready sibling's copy, the hub. `warm` is read as `volume`.
    model_sources: list[Literal["volume", "warm", "sibling", "hub"]] = Field(
        default_factory=lambda: ["volume", "sibling", "hub"]
    )
    #: How long a copy from a sibling may take. Past it the host is given up and another rented:
    #: a copy the provider may still be running is never raced by a fetch into the same place.
    #: Kept well inside the preparing window, which would otherwise give the host up first.
    copy_timeout_s: float = Field(default=600.0, gt=0)
    #: A workload's own best model per operation (D350), by the workload's name, in
    #: `pool.best`'s shape. An operation it names replaces the pool's whole entry for that operation,
    #: every language with it; one it does not name keeps the pool's, where the workload serves that
    #: model. A workload created under a name whose entry names a model it does not serve is refused.
    best: dict[str, BestModels] = Field(default_factory=dict)

    @field_validator("best", mode="before")
    @classmethod
    def _best_by_workload(cls, value: Any) -> Any:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("workloads.best maps a workload's name to its best model per operation")
        for name in value:
            if not isinstance(name, str) or not valid_workload_name(name):
                raise ValueError(f"workloads.best names {name!r}, which is not a workload's name (lower-case "
                                 "letters, digits and '-', up to 40)")
        return {name: read_best(table, f"workloads.best.{name}") for name, table in value.items()}

    @model_validator(mode="after")
    def _hub_is_last_resort(self) -> "WorkloadsConfig":
        # `warm` is read as `volume`; a file naming both means it once. A source really named
        # twice is still refused below.
        named = list(self.model_sources)
        self.model_sources = ["volume" if s == "warm" else s for s in named]
        if len(set(named)) == len(named):
            self.model_sources = list(dict.fromkeys(self.model_sources))
        if "hub" not in self.model_sources:
            raise ValueError("workloads.model_sources must keep 'hub': it is the source every other falls back to")
        if len(set(self.model_sources)) != len(self.model_sources):
            raise ValueError("workloads.model_sources names a source twice")
        return self


#: The least NVIDIA driver that runs each CUDA major, by NVIDIA's minor-version compatibility: any
#: 12.x on 525.60.13 or later, any 13.x on 580.65.06 or later — the drivers released with 12.0 and
#: 13.0 (D301). The table the lock tools write each set's `driver_floor` from (`tools/vllm-lock`
#: `DRIVER_FLOORS`), held equal to the agent's pytorch sets by a test.
CUDA_DRIVER_FLOORS = {12: "525.60.13", 13: "580.65.06"}


def cuda_major(version: str) -> int:
    """The major of a "major.minor" CUDA version."""
    return int(str(version).split(".", 1)[0])


#: The two ways an offer policy limits the country a machine is in (D392): one or the other.
COUNTRY_LIMITS = ("allowed_countries", "excluded_countries")


class OfferPolicy(BaseModel):
    """Hard filters on the market. Never relaxed unattended (supervisor.md §6.1)."""

    model_config = ConfigDict(extra="forbid")

    min_gpu_memory_gb: float = 0.0
    #: A machine's cards must come in whole groups of this many (D114): at least this many, and
    #: a multiple of it. Raised to what the profile the next host is bought as splits its models
    #: across; a card left over would be paid for and never used.
    gpus_multiple_of: int = Field(default=1, ge=1)
    #: The disk each host is rented with, and the least a machine must offer to be considered —
    #: one number (D108). A machine is priced for exactly this much storage, so the all-in
    #: price the search compares is the price the host is billed. Required where the pool rents.
    min_disk_gb: float = 0.0
    #: The most the pool pays for one host, per hour, **all-in**: its bid (or fixed price) plus
    #: the storage for `min_disk_gb` (D108). A machine above it is not considered; a bid, and
    #: every re-bid after an eviction, stops at it; and `max_rented_hosts ×` it bounds the
    #: pool's hourly spend. Required where the pool rents — nothing bids without a ceiling.
    max_all_in_hourly: Optional[float] = Field(default=None, gt=0)
    #: The same ceiling, per accelerator (D85). A machine-level cap refuses every
    #: multi-GPU offer on its total price, however good its value: a 2-card machine at
    #: $2.80 is cheaper per card than a single at $1.47, and the machine cap cannot see
    #: that. Both may be set; an offer must pass whichever are set.
    max_all_in_per_gpu: Optional[float] = None
    max_download_per_gb: Optional[float] = None
    min_download_mbps: float = 0.0
    min_reliability: float = 0.0
    #: The accelerator driver an engine image needs, as "major" or "major.minor"
    #: (D81). Below it the engine finds the card unusable and runs on the CPU — at the
    #: accelerator's price. Seen live: an A100-80GB on driver 535 under an image wanting
    #: 550, which loaded a 26B model at 100% CPU and was given up 30 minutes later.
    #: **NVIDIA's numbering**: judged on every offer but one whose cards are AMD's (D309),
    #: whose driver an offer says in AMD's own numbers — judged by `min_rocm_driver_version`.
    min_driver_version: Optional[str] = None
    #: The least driver of a machine of AMD's cards (`rocm`), in AMD's own numbering as its offer
    #: says it (`Offer.driver_version`), "major" or "major.minor" (D309): the floor per
    #: maker beside NVIDIA's above, judged on an offer of AMD's cards alone, in the same words, and
    #: a machine that does not say its driver refused where it is set (D81). Unset: none — no
    #: provider seen yet reports an AMD machine's driver, so a floor raised by the pool would rent
    #: no AMD machine at all.
    min_rocm_driver_version: Optional[str] = None
    #: The least CUDA version, "major.minor", the machine's driver must run (D301): a driver the
    #: offer reports is held to the least driver of that CUDA major (`CUDA_DRIVER_FLOORS`); a
    #: machine whose driver is not reported, to the CUDA version its offer says it runs; one that
    #: says neither is refused. Raised to 13.0 for a machine bought for `pytorch` builds, whose
    #: locked sets are built for CUDA 13.
    min_cuda_version: Optional[str] = Field(default=None, pattern=r"^\d{1,2}\.\d{1,2}$")
    #: The least compute capability, "major.minor", of the card (D301): below it the engine's
    #: libraries carry no code for the card, and a card whose offer does not say it is refused, as
    #: an unknown driver is. Raised to the agent's sets' floor for a
    #: machine bought for `pytorch` builds, and to 8.0 where one of them is in bfloat16.
    min_compute_capability: Optional[str] = Field(default=None, pattern=r"^\d{1,2}\.\d$")
    #: The most cards a machine may have (D301). Set to 1 for a machine bought for `pytorch` builds,
    #: whose server runs on one card (D295): another would be paid for and never used.
    max_gpus: Optional[int] = Field(default=None, ge=1)
    #: The least memory of the machine's own, in GB (D301): what a clip's frames need beside the
    #: card's (D262), with the agent's margin. A machine whose offer does not say its memory is
    #: refused where this is set.
    min_ram_gb: float = Field(default=0.0, ge=0)
    #: The accelerator platforms a machine's cards may run (D301), in the agent's facts' words:
    #: `cuda` (NVIDIA's), `rocm` (AMD's). An offer whose provider does not say its cards' maker is
    #: refused wherever a list applies — and one applies to every search the pool makes (D303):
    #: the one platform the machine's engine and builds run on (`PoolConfig.rented_accelerators`,
    #: `Fleet.accelerators_for`) — the first, in the engine's own order, of those its engine runs
    #: on that this list (the search in force's) allows: so `[rocm]` rents AMD's cards for an
    #: engine that runs on both (Ollama, vLLM), `[cuda, rocm]` NVIDIA's, as no list does (D309).
    #: It narrows, never widens. None: no narrowing of the operator's own; an empty list is refused.
    accelerators: Optional[list[Literal["cuda", "rocm"]]] = Field(default=None, min_length=1)
    #: Whole cards only, never a slice of one (NVIDIA's MIG) (D301). Set for a machine bought for
    #: `pytorch` builds: the agent sizes the server by the card's memory as `nvidia-smi` reads it,
    #: and on a slice that reading is not known to be the slice's.
    whole_cards: bool = False
    verified_only: bool = True
    avoid_machines: list[str] = Field(default_factory=list)
    #: Hardware names to refuse by substring, case-insensitive — a mining card passes every
    #: numeric filter and will not run the engine.
    exclude_hardware: list[str] = Field(default_factory=list)
    #: The countries a machine may be in, or those it may not (D392): one list or the other, of
    #: ISO 3166-1 two-letter codes and `EU`, its member states. With either set, a machine whose
    #: provider does not say its country is refused. It says where a machine is, as its provider
    #: reports it — never that a licence or a law is satisfied by it.
    allowed_countries: Optional[list[str]] = Field(default=None, min_length=1)
    excluded_countries: Optional[list[str]] = Field(default=None, min_length=1)
    #: The least CUDA version, "major.minor", a machine is **placed at** where its provider places
    #: machines by CUDA version and says no driver (D339) — set by the pool from the
    #: driver floors of the images the machine may start from, never by a file (`placed_at_cuda`).
    #: Not a hard filter: an offer that reports its driver is judged by it, as before; only the
    #: search asks for it (`OfferQuery.min_cuda_version`), so such a provider's offers say the
    #: CUDA they would be placed at, and the machine is created held to it.
    _placement_cuda: Optional[str] = PrivateAttr(default=None)

    @property
    def placement_cuda_version(self) -> Optional[str]:
        """The CUDA version a machine is placed at by a provider that places by it (D339)."""
        return self._placement_cuda

    def placed_at_cuda(self, version: Optional[str]) -> "OfferPolicy":
        """This policy, with the CUDA a machine is placed at set (D339): a copy."""
        copied = self.model_copy()
        copied._placement_cuda = version
        return copied

    @field_validator(*COUNTRY_LIMITS, mode="before")
    @classmethod
    def _countries_are_codes(cls, value: Any) -> Any:
        return countries.listed(value)

    @property
    def limits_countries(self) -> bool:
        """Does this policy limit the country a machine is in (D392)?"""
        return self.allowed_countries is not None or self.excluded_countries is not None

    def allows_country(self, country: Optional[str]) -> bool:
        """May a machine in this country be rented (D392)? One not said is not, where a limit is set."""
        if not self.limits_countries:
            return True
        if country is None:
            return False
        if self.allowed_countries is not None:
            return country in countries.expanded(self.allowed_countries)
        return country not in countries.expanded(self.excluded_countries or ())

    def with_own(self, own: Mapping[str, Any]) -> "OfferPolicy":
        """This policy with the fields a model profile states for itself (D393) in place of its
        own — but for the countries, where both limits hold: a profile narrows where a machine may
        be, and can never widen it. Raises ValueError where the two leave no country."""
        if not own:
            return self
        allowed, excluded = countries.both_limits(self.allowed_countries, self.excluded_countries,
                                                  own.get("allowed_countries"), own.get("excluded_countries"))
        if allowed == [] or len(countries.expanded(excluded or ())) == len(countries.CODES):
            raise ValueError(f"no country is left: machines may be {self.countries_said}, and this profile's "
                             f"{OfferPolicy(**{field: own.get(field) for field in COUNTRY_LIMITS}).countries_said}; "
                             "a machine must be within both")
        return OfferPolicy(**{**self.model_dump(), **own, "allowed_countries": allowed,
                              "excluded_countries": excluded}).placed_at_cuda(self._placement_cuda)

    @property
    def countries_said(self) -> str:
        """Where this policy lets a machine be, in words (D392)."""
        if self.allowed_countries is not None:
            return f"in {', '.join(self.allowed_countries)} only"
        if self.excluded_countries is not None:
            return f"anywhere but {', '.join(self.excluded_countries)}"
        return "in any country"

    @model_validator(mode="after")
    def _a_machine_can_pass(self) -> "OfferPolicy":
        if self.allowed_countries is not None and self.excluded_countries is not None:
            raise ValueError("allowed_countries and excluded_countries are both set: keep one — the countries a "
                             "machine may be in, or those it may not (D392)")
        if self.max_gpus is not None and self.max_gpus < self.gpus_multiple_of:
            raise ValueError(f"max_gpus ({self.max_gpus}) is below gpus_multiple_of ({self.gpus_multiple_of}): "
                             "no machine could pass both")
        if self.min_cuda_version is not None and cuda_major(self.min_cuda_version) not in CUDA_DRIVER_FLOORS:
            raise ValueError(f"min_cuda_version {self.min_cuda_version!r}: the pool knows the least driver of CUDA "
                             f"{', '.join(str(m) for m in sorted(CUDA_DRIVER_FLOORS))} only")
        return self


class ScaleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scale_up_after_s: float = 120.0
    scale_down_after_s: float = 600.0
    min_useful_hours: float = 1.0
    #: A bad market yields one failed bid, not five. Held per profile where machines are bought
    #: as several (D213): one of each may be on its way at once.
    one_at_a_time: bool = True


class BiddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["floor_plus_premium"] = "floor_plus_premium"
    premium: float = 0.02
    # No ceiling of its own: the bid stops at the search's all-in maximum (D108).
    on_demand_crossover: float = 0.8
    attempts: int = 3


class SpendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Caps are enforced on the higher of estimated and reported spend, less this margin, so a
    #: lease stops *before* its limit. Held back for what is spent on a provider once its plug-in
    #: reports charges and it has reported one; a connection may set its own (D318). Below 1: a
    #: lease's spend is grossed up by it.
    cap_safety_margin: float = Field(default=0.10, ge=0, lt=1)
    drift_alert: float = 0.15
    #: Held back instead for what is spent on a provider that reports no charges, or has not
    #: reported one (D318).
    margin_without_reported_charges: float = Field(default=0.25, ge=0, lt=1)


class TeardownConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: A rented host with nothing routed to it for this long is paused: parked where the
    #: provider can park, left running where it cannot (D58, D64).
    idle_minutes: float = 2.0
    #: …and one still unused this long after its last request is destroyed. Between the two,
    #: measured load brings a parked host straight back (D64).
    #: Unset, it follows the idle window at the shipped ratio — 2 minutes gives 5.
    destroy_idle_minutes: Optional[float] = Field(default=None, gt=0)
    drain_timeout_s: float = 300.0
    deadman_minutes: float = 20.0
    deadman_action: Literal["destroy", "stop"] = "destroy"
    max_park_hours: float = 72.0
    park_when_idle: bool = True
    #: A host that is still not ready after this is destroyed: something is wrong with it,
    #: and it has been billing the whole time. An offer expected to take longer — its models' size
    #: at its download speed, and the engine's load — is not rented at all (D394): raise this for a
    #: model too large to fetch within it.
    max_preparing_minutes: float = 30.0
    #: A host still starting whose provider reports its image download retrying, with no layer
    #: finishing, for this long is given up and its machine avoided (D209): seen live, a machine
    #: retried one 3.8 GB layer for an hour. 0 turns it off.
    max_pull_retrying_minutes: float = Field(default=10.0, ge=0)
    #: The longest lease allowed on a provider with no instance-scoped credential, where
    #: nothing on the host can stop it billing.
    max_hours_without_deadman: float = 1.0

    @model_validator(mode="after")
    def _idle_order(self) -> "TeardownConfig":
        if self.destroy_idle_minutes is not None and self.destroy_idle_minutes < self.idle_minutes:
            raise ValueError(
                f"destroy_idle_minutes ({self.destroy_idle_minutes:g}) must not be below "
                f"idle_minutes ({self.idle_minutes:g}): a host is paused first, destroyed after"
            )
        return self

    @property
    def destroy_after_minutes(self) -> float:
        """When an unused host is destroyed, counted from its last request."""
        if self.destroy_idle_minutes is not None:
            return self.destroy_idle_minutes
        return self.idle_minutes * 2.5
    #: A host whose engine has still never answered after this is given up: the provider is
    #: stuck scheduling or starting it, and it has been billing all the while. Much shorter
    #: than `max_preparing_minutes`, which has to allow for downloading the model set.
    max_starting_minutes: float = Field(default=10.0, gt=0)
    #: A model download slower than this, sustained for `slow_pull_grace_s`, gives the host up
    #: — the offer's advertised speed was not what the machine delivers. 0 switches it off.
    min_pull_mbps: float = Field(default=50.0, ge=0)
    slow_pull_grace_s: float = Field(default=120.0, ge=0)
    #: A machine that failed to start or to download is not bid on again for this long, or the
    #: best-ranked offer — the same machine — is simply rented again.
    avoid_failed_machine_minutes: float = Field(default=60.0, ge=0)
    #: A machine a bid just lost is not bid on again for this long (D124): the listing shows its
    #: least bid, not the bid holding it, so the same bid would lose again.
    avoid_lost_bid_minutes: float = Field(default=30.0, ge=0)
    #: A rented machine whose card slowed itself down (`pool.slowed_cards`, D396) is not rented again
    #: for this many days — long enough for work sent once a day. 0 avoids none, those put aside
    #: before included: how an operator has them back.
    avoid_slowed_machine_days: float = Field(default=7.0, ge=0, le=90)
    #: How many times one model's download is tried before the host is given up. A cut
    #: download resumes from what arrived, so a retry is cheap; a host is not.
    pull_attempts: int = Field(default=4, ge=1, le=10)
    #: The wait before the second attempt; it doubles for each one after, up to two minutes.
    pull_retry_after_s: float = Field(default=10.0, ge=0.0)


class CapacityMatch(BaseModel):
    """What a capacity profile applies to. Every field given must hold; none given matches all."""

    model_config = ConfigDict(extra="forbid")

    #: The hardware as the market lists it, e.g. "1x RTX PRO 6000 Max-Q" — compared whole and
    #: case-insensitively, so "2x …" of the same card is a different profile, as it should be.
    hardware: Optional[str] = None
    #: The **card**, whatever the machine holds of it: "RTX PRO 6000 WS" matches both
    #: "1x RTX PRO 6000 WS" and "2x …" (D88). What a card can run at once is a fact about the
    #: card, and writing it as a whole-string match means one profile per possible count — and
    #: a profile that silently never fires if the count is wrong, which is how a pool ran six
    #: workers on a card its operator had given nine.
    #:
    #: Matched this way, `max_workers` is **per card** and multiplied by how many the machine
    #: has: two cards run twice the work, and paying for the second one to sit idle is the
    #: whole reason a multi-GPU machine was worth renting.
    gpu: Optional[str] = None
    min_gpu_memory_gb: Optional[float] = None
    capability: Optional[str] = None


class DynamicAllocationConfig(BaseModel):
    """Adding hosts from measured load, gradually (D66).

    Not one at a time, which took half an hour to reach six live; and not the whole gap at
    once, which would buy a fleet of downloads for a short spike. One, then a multiple, then a
    multiple again, each round waiting for the last to land.
    """

    model_config = ConfigDict(extra="forbid")

    #: Rent before saturation, not at it: a pool held at exactly full is a pool that queues.
    target_utilisation: float = Field(default=0.75, gt=0, le=1)
    #: How long load must hold before the first round, and the window measurements cover.
    #: Zero acts on the first pass that sees load — honest, and aggressive: a spike shorter
    #: than a model download then costs a host that arrives after it is over.
    window_s: float = Field(default=120.0, ge=0)
    #: Each round asks for this many times the last.
    ramp_factor: float = Field(default=2.0, ge=1)
    #: And waits this long after the previous round has landed before growing.
    ramp_backoff_s: float = Field(default=300.0, ge=0)
    #: The most one round may add, however long the load lasts.
    max_round: int = Field(default=8, ge=1)
    #: A warm floor kept while a lease is open. Zero spends nothing without traffic.
    min_hosts: int = Field(default=0, ge=0)


class MachineHistoryConfig(BaseModel):
    """What a machine's record with this pool does to its offer's score (D69).

    Built and judged on its own before any model advises on it: a bounded, deterministic
    adjustment the advisor has to beat before it is worth its non-determinism.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    #: A machine nobody has tried is not a bad machine. Below this, its record says nothing.
    min_rentals: int = Field(default=2, ge=1)
    #: How often a rental of it must have ended up serving.
    min_reliability: float = Field(default=0.5, ge=0, le=1)
    #: What a good or poor record multiplies the score by.
    bonus: float = Field(default=1.25, ge=1)
    penalty: float = Field(default=0.5, gt=0, le=1)
    #: Measured throughput that counts as good, and as poor. Unset, only reliability is read.
    good_tokens_per_s: Optional[float] = Field(default=None, gt=0)
    poor_tokens_per_s: float = Field(default=0.0, ge=0)


class WorkersAutoConfig(BaseModel):
    """Each rented host finding its own worker count while it serves (D67, D68).

    Off by default. On, a host starts at its capacity profile's number — six where none
    matches — and moves from there on what it measures, never above what its engine was
    launched to run.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    #: How long a host's behaviour is measured before it is judged on it.
    window_s: float = Field(default=120.0, gt=0)
    #: A step up has to have raised throughput by this much to count as having paid.
    min_gain: float = Field(default=0.10, ge=0)
    #: Service time this far over the pool's median for the same model steps a host down.
    slow_host_factor: float = Field(default=2.0, gt=1)
    #: The most any rented host's engine is launched to run at once. Six is where a host
    #: *starts* (D68); this is the ceiling it may climb to, bounded by what memory allows.
    max: int = Field(default=16, ge=1, le=64)
    #: Give up a host that is far worse value than the rest (D75): its cost per unit of work —
    #: hourly all-in over tokens a second — this many times the median of the other hosts serving
    #: the same model, for `replace_after_s`, on at least `replace_min_requests` answers. It is
    #: drained, destroyed and its machine avoided for its lease; the ordinary allocation rents
    #: the replacement. One at a time, never the last ready host, never without a lease whose
    #: budget covers a download.
    replace_bad_value: bool = True
    replace_above_factor: float = Field(default=3.0, gt=1)
    replace_after_s: float = Field(default=600.0, gt=0)
    replace_min_requests: int = Field(default=20, ge=1)


class CapacityProfile(BaseModel):
    """How many workers a class of hardware runs (docs/spec/hosts-routing-capacity.md §2.1).

    On hosts the pool creates, the engine is launched with the same parallelism, so the number
    is real and not just a count of queue slots. First matching profile wins.
    """

    model_config = ConfigDict(extra="forbid")

    match: CapacityMatch
    max_workers: int = Field(ge=1, le=64)
    #: Why this number: the evidence it rests on. Shown beside it wherever it is used.
    note: Optional[str] = None


class LimitsConfig(BaseModel):
    """Pool-wide rate caps. A lease may tighten these, never loosen them."""

    model_config = ConfigDict(extra="forbid")

    max_rented_hosts: int = Field(default=1, ge=0)
    #: Optional, and unset by default (D46): the cap that matters is per host — every offer is
    #: filtered by, and every bid stops at, the search's `max_all_in_hourly` (D108) — so the
    #: pool's hourly spend is already bounded by `max_rented_hosts ×` it, and a second total
    #: would only block the host count the operator asked for. Set it to impose an overall
    #: budget below that bound.
    max_hourly_burn: Optional[float] = Field(default=None, gt=0)


class ForwarderConfig(BaseModel):
    """Where the pool's SSH forwards live (D110).

    Off, the supervisor runs them itself, and a restart of the supervisor ends every forward
    and cuts every answer in flight through it. On, a process of their own keeps them — `gpm
    forwarder` — and the supervisor only says which forwards it wants, in the database both
    share, so restarting the supervisor touches none of them.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    #: What a restart of the forwarder itself does to the forwards it holds.
    #: `reattach`: each `ssh` runs in a session of its own and outlives the forwarder, and the
    #: next forwarder takes it back — nothing in flight is cut. `close`: the forwards end with
    #: the forwarder, and the next one opens them afresh; simpler, and nothing is left running
    #: while no forwarder is.
    on_restart: Literal["reattach", "close"] = "reattach"
    #: The supervisor starts the forwarder when none is running, detached, so it outlives the
    #: supervisor. Off: something else — an operator, a service manager — starts it.
    start_automatically: bool = True


class EngineImage(BaseModel):
    """One build of the engine, and the accelerator driver it needs (D92)."""

    model_config = ConfigDict(extra="forbid")

    #: Pinned, never a floating tag (threat model T10).
    image: str
    #: The driver this build needs, as "major" or "major.minor". Compared part by part, so
    #: "580" admits "580.65" and refuses "550.144".
    min_driver: str
    #: Optional: what this build is for, shown beside the choice the pool made.
    note: Optional[str] = None
    #: What the image carries beyond the engine (D146) — `audio-decoding` for vLLM's audio extra.
    #: A build that `requires` one is placed only on a machine started from an image that has it,
    #: and the host's agent checks the claim before the host serves.
    capabilities: list[str] = Field(default_factory=list)


#: An image named by its digest (threat model T10): `repo:tag@sha256:<64 hex>` or `repo@sha256:<64 hex>`,
#: the repository with its registry (and port) where it names one. A tag alone can be moved; a digest
#: cannot.
IMAGE_BY_DIGEST = re.compile(
    r"^[a-z0-9][a-z0-9._-]*(?::[0-9]{1,5})?(?:/[a-z0-9][a-z0-9._-]*)*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?@sha256:[0-9a-f]{64}$")


class ProfileImage(BaseModel):
    """The image one profile's rented machines start from instead of their engine's (D366):
    for a model the engine's tracked release cannot load yet. Pinned by digest; it says no platform
    (taken for the engine's first) and no driver floor (the search's `min_driver_version` keeps
    unusable machines out); what it carries beyond the engine is said as `rented.images` says it."""

    model_config = ConfigDict(extra="forbid")

    image: str
    #: What the image carries beyond the engine (D146) — `audio-decoding` for vLLM's audio extra.
    #: The host's agent checks the claim before the host serves.
    capabilities: list[str] = Field(default_factory=list)

    @field_validator("image")
    @classmethod
    def _by_digest(cls, image: str) -> str:
        image = (image or "").strip()
        if not IMAGE_BY_DIGEST.match(image):
            raise ValueError(f"{image!r} is not named by its digest: write it as repo:tag@sha256:<64 hex> (or "
                             "repo@sha256:…) — a tag alone can be moved to other bytes (threat model T10)")
        return image


class EngineSetup(BaseModel):
    """How rented machines of one engine start (D211): the image or images, the engine's own
    start replaced or given options, and its port — what `rented.image`, `rented.images`,
    `rented.engine_start`, `rented.engine_options` and `rented.engine_port` say for
    `rented.engine`, said here for another engine a rented profile runs."""

    model_config = ConfigDict(extra="forbid")

    image: Optional[str] = None
    images: list[EngineImage] = Field(default_factory=list)
    engine_start: Optional[str] = None
    engine_options: list[str] = Field(default_factory=list)
    engine_port: Optional[int] = None

    @property
    def tracks_latest(self) -> bool:
        """Its machines start from the engine's newest release (D177): no image named, or `latest`."""
        return not self.images and self.image in (None, "latest")


#: A provider connection's name: what every record of it carries (D129).
CONNECTION_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


def _connection_name_for(plugin: str) -> str:
    """The connection an old single-provider configuration becomes: named after its plug-in, made
    a valid name where the plug-in's is not (`My.Cloud` → `my-cloud`), so a file that loaded
    before still loads (D129)."""
    name = re.sub(r"[^a-z0-9_-]+", "-", plugin.lower()).strip("-_")
    if not name or not name[0].isalpha():
        name = f"p-{name}".rstrip("-")
    return name[:32]


class ProviderConnection(BaseModel):
    """One account at one provider (D129): its plug-in, whether the pool may search and rent
    through it, and the plug-in's own settings."""

    model_config = ConfigDict(extra="forbid")

    #: The installed `gpm.providers` plug-in.
    type: str
    #: Disabled: no new search and no new rental. Its hosts stay until released, and are still
    #: watched, charged and swept.
    enabled: bool = True
    settings: dict[str, Any] = Field(default_factory=dict)
    #: How often an interruptible host here is expected to be taken away, per hour, where the
    #: machine has no history of its own (D131). Unset: `workloads.eviction_prior_per_hour`.
    #: Providers differ — a bid market's hosts are outbid, a spot market's reclaimed.
    interruption_prior_per_hour: Optional[float] = Field(default=None, ge=0)
    #: Take the credential from this variable of the supervisor's environment, always (D130) —
    #: for an operator who keeps secrets out of the pool's machine state. Unset: one typed into
    #: the console, else the plug-in's own variable (`VAST_API_KEY`).
    credential_env: Optional[str] = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    #: Keep models between hosts (D139): each workload renting here gets a model volume in its
    #: first host's data center, which its later hosts copy their models from. Only where the
    #: plug-in's volumes reach a data center; on any other provider it is refused when saved, and
    #: does nothing if set in the file.
    keep_models: bool = False
    #: This provider's own cap margins (D318): the share of a lease's cap held back for what is
    #: spent here — the first once its plug-in reports charges and it has reported one, the second
    #: until then or where it reports none. Unset: `rented.spend`'s.
    cap_safety_margin: Optional[float] = Field(default=None, ge=0, lt=1)
    margin_without_reported_charges: Optional[float] = Field(default=None, ge=0, lt=1)


def _said_by(exc: ValidationError) -> str:
    """What a policy's own rules refuse, in one line: each field and why."""
    return "; ".join(": ".join(filter(None, (".".join(str(part) for part in error["loc"]),
                                             str(error["msg"]).removeprefix("Value error, "))))
                     for error in exc.errors())


class RentedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Whether the machines this pool rents put a router in front of several engine processes
    #: (D96). With it, an engine serving one model per process can still hold a whole set on one
    #: machine: each model gets its own process and the router chooses between them by name, so
    #: the pool still dials one URL. Off by default, because it is the machine's start-up that
    #: has to run it — the pool never sends a command.
    #:
    #: It costs what it sounds like it costs: the accelerator's memory is split between the
    #: processes at launch, so the largest model gets a fraction of the cache it would have had
    #: to itself, and cache is where a batching engine's throughput comes from.
    engine_proxy: bool = False
    #: The engine on hosts the pool rents, when it is not the pool's (D93). This is the one that
    #: matters in practice: the machines worth renting run a different engine from the machine
    #: on the operator's desk.
    engine: Optional[str] = None
    #: Which of the pool's models a rented host holds, when the pool spreads its set across
    #: hosts (`pool.models_per_host: declared`, D89). This is where the money decision lives: a
    #: 0.3 GB embedding model does not need the card that was rented for a 26 B one, so a pool
    #: can rent only for the models that justify the price and serve the rest from machines it
    #: already has. Absent there means rented hosts may hold any model the pool still needs.
    models: Optional[list[str]] = None
    #: Named sets of models, each with the build a rented host fetches for it (D111) — what one
    #: machine holds. A profile of one model is a host per model; a profile of several puts
    #: them all on one machine, each in its own process behind the machine's router where the
    #: engine serves one model per process (D96). The same model may have a different build in
    #: different profiles: a card that computes in FP4 wants one, an older card another.
    #: A profile may also list its models alone (D211), `chat: [gemma4]`, where each has exactly one
    #: build a rented machine can run; the pool's configuration turns that into the mapping on load,
    #: so everything after it reads `{model: build}`.
    model_profiles: dict[str, dict[str, str] | list[str]] = Field(default_factory=dict)
    #: The profiles the pool may rent hosts **as**. Each machine is bought as exactly one of
    #: them — a profile holding a model no host serves first, then the one whose models'
    #: requests are waiting most, then the one with the fewest hosts (D94, D95 over profiles).
    #: Empty means the pool rents the way it did before profiles: `rented.models` and
    #: `pool.models_per_host` decide. Replaces `rented.models`, so naming both is refused.
    rent_profiles: list[str] = Field(default_factory=list)
    #: How many cards each copy of a profile's models is split across, by profile (D114). A
    #: profile not named here runs a copy on every card, as before (D107). With 2, a machine
    #: runs its models once per pair of cards, each card holding half of every model — so a set
    #: too large for one card fits two, and the search asks for half the card and at least two
    #: of them. 1, 2, 4 or 8; only for an engine that can split a model this way.
    split_across_cards: dict[str, int] = Field(default_factory=dict)
    #: The accelerator platforms the shared lease's machines of a profile may be, by profile
    #: (D328): `cuda` (NVIDIA's cards), `rocm` (AMD's). It narrows what the profile's
    #: builds run on, as `offer_policy.accelerators` does for every machine — both apply, and
    #: neither widens the other — so a pool may rent one profile's Ollama machines on AMD's cards
    #: (`{chat: [rocm]}`) while another profile's vLLM machines are NVIDIA's. A profile not named
    #: here is searched for as the pool's lists say. A workload naming a profile takes its builds,
    #: not this.
    profile_accelerators: dict[str, list[Literal["cuda", "rocm"]]] = Field(default_factory=dict)
    #: The image a profile's machines start from instead of their engine's, by profile
    #: (D366): `{image: repo:tag@sha256:…, capabilities: [...]}`, pinned by digest. For a
    #: model whose architecture the engine's tracked release does not load yet; every other profile
    #: keeps its engine's image (the tracked release stays tracked). Not for a container profile
    #: (its build is its image) nor one whose engine runs no image of its own. The shared lease's
    #: machines of the profile; a workload's machines start from its engine's image.
    profile_images: dict[str, ProfileImage] = Field(default_factory=dict)
    #: Named options of the engine's own start for a profile's machines, beside `engine_options`
    #: (D366): from the same closed list the engine declares (D100), held to the same
    #: rules — vLLM's `expert_parallel` for a mixture-of-experts model spread across its cards.
    profile_engine_options: dict[str, list[str]] = Field(default_factory=dict)
    #: The offer-policy fields a profile states for itself, by profile (D393): `{chat:
    #: {max_all_in_hourly: 3.0, min_gpu_memory_gb: 80}}`. Those it names replace the search in
    #: force's for a machine bought as the profile — on the shared lease or for a workload that
    #: names the profile; the rest are the search's. The countries alone are never replaced: a machine
    #: must be within the search's limit and the profile's both. Only the fields stated are kept, so a
    #: value left out is never mistaken for one stated. The pool's caps bound every machine as before.
    profile_offer_policy: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _profiles_are_whole(self) -> "RentedConfig":
        """A profile rented but not defined, or defined with nothing in it, would buy machines
        prepared for nothing — refused here rather than found on a bill."""
        for name, models in self.model_profiles.items():
            if not models:
                raise ValueError(f"rented.model_profiles.{name} holds no model: name at least one, with its build")
            if isinstance(models, list):
                # Names alone (D211): each one's build is found in the catalog once it is read.
                if any(not str(model or "").strip() for model in models):
                    raise ValueError(f"rented.model_profiles.{name} lists an empty model name")
                if len(set(models)) != len(models):
                    raise ValueError(f"rented.model_profiles.{name} lists a model twice")
                continue
            for model, build in models.items():
                if not str(build or "").strip():
                    raise ValueError(f"rented.model_profiles.{name} names {model!r} with no build")
        unknown = [name for name in self.rent_profiles if name not in self.model_profiles]
        if unknown:
            known = ", ".join(sorted(self.model_profiles)) or "none are defined"
            raise ValueError(f"rent_profiles names {unknown}, which are not among the model_profiles ({known})")
        if len(set(self.rent_profiles)) != len(self.rent_profiles):
            raise ValueError("rent_profiles names a profile twice")
        for name, cards in self.split_across_cards.items():
            if name not in self.model_profiles:
                known = ", ".join(sorted(self.model_profiles)) or "none are defined"
                raise ValueError(
                    f"split_across_cards names {name!r}, which is not among the model_profiles ({known})"
                )
            if cards not in (1, 2, 4, 8):
                raise ValueError(
                    f"split_across_cards.{name} is {cards}; a model can be split across 1, 2, 4 or 8 cards"
                )
        for name, platforms in self.profile_accelerators.items():
            if name not in self.model_profiles:
                known = ", ".join(sorted(self.model_profiles)) or "none are defined"
                raise ValueError(
                    f"profile_accelerators names {name!r}, which is not among the model_profiles ({known})"
                )
            if not platforms:
                raise ValueError(f"rented.profile_accelerators.{name} names no platform: name one at least "
                                 "(cuda, rocm), or remove it")
            if len(set(platforms)) != len(platforms):
                raise ValueError(f"rented.profile_accelerators.{name} names a platform twice")
        for field, said in (("profile_images", self.profile_images),
                            ("profile_engine_options", self.profile_engine_options),
                            ("profile_offer_policy", self.profile_offer_policy)):
            for name in said:
                if name not in self.model_profiles:
                    known = ", ".join(sorted(self.model_profiles)) or "none are defined"
                    raise ValueError(f"{field} names {name!r}, which is not among the model_profiles ({known})")
        for name, options in self.profile_engine_options.items():
            if not options:
                raise ValueError(f"rented.profile_engine_options.{name} names no option: name one at least, or "
                                 "remove it")
            if len(set(options)) != len(options):
                raise ValueError(f"rented.profile_engine_options.{name} names an option twice")
        if self.rent_profiles and self.models is not None:
            raise ValueError(
                "rented.models and rented.rent_profiles both say what rented hosts hold; keep "
                "rent_profiles and remove models (D111)"
            )
        return self

    def cards_per_copy(self, profile: Optional[str]) -> int:
        """How many cards each copy of this profile's models spans (D114); one for no profile."""
        return self.split_across_cards.get(profile, 1) if profile else 1

    def profiles_rented(self) -> dict[str, dict[str, str]]:
        """The profiles the pool may rent as, in the operator's order: {name: {model: build}}."""
        return {name: _profile_mapping(self.model_profiles[name]) for name in self.rent_profiles}

    #: Settings that were a second number for something the search already names (D108), and
    #: where each went. Refused by name rather than as an unknown key, so the file says how to
    #: fix it.
    _MERGED: ClassVar[dict[str, str]] = {
        "disk_gb": "the disk a host is rented with is the disk searched for: set "
                   "offer_policy.min_disk_gb (and min_disk_gb in each search profile)",
        "model_set_gb": "the models' size is now worked out from their builds; remove it",
    }

    @model_validator(mode="before")
    @classmethod
    def _merged_settings(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for key, where in cls._MERGED.items():
            if key in data:
                raise ValueError(f"rented.{key} is gone (D108): {where}")
        if "provider" in data or "provider_settings" in data:
            if "providers" in data:
                raise ValueError("rented names both `provider` and `providers`: keep `providers`, the "
                                 "connections by name (D129)")
            data = dict(data)
            kind = data.pop("provider", None)
            settings = data.pop("provider_settings", None) or {}
            if not kind:
                raise ValueError("rented.provider_settings without rented.provider")
            data["providers"] = {_connection_name_for(str(kind)): {"type": kind, "settings": settings}}
        bidding = data.get("bidding")
        if isinstance(bidding, dict) and "bid_ceiling" in bidding:
            raise ValueError(
                "rented.bidding.bid_ceiling is gone (D108): the most the pool pays per host per "
                "hour, bids included, is offer_policy.max_all_in_hourly (and max_all_in_hourly "
                "in each search profile)"
            )
        return data

    @model_validator(mode="after")
    def _one_connection(self) -> "RentedConfig":
        """Named, and at least one enabled: a pool with none could watch its hosts but never
        rent (D129)."""
        if not self.providers:
            raise ValueError("rented needs a provider: `providers: {name: {type: ...}}` (D129)")
        for name in self.providers:
            if not CONNECTION_NAME.match(name):
                raise ValueError(f"provider connection {name!r}: a lower-case name of letters, digits, '-' "
                                 "and '_', starting with a letter, at most 32 characters")
        seen: dict[str, str] = {}
        for name, conn in self.providers.items():
            if conn.type in seen:
                # One account per provider (D133): two connections to one provider could be one
                # account, each sweeping the other's hosts as strays — nothing needs it.
                raise ValueError(f"provider connections {seen[conn.type]!r} and {name!r} are both {conn.type!r}: "
                                 "a pool has at most one connection per provider (D133)")
            seen[conn.type] = name
        if not self.enabled_connections:
            raise ValueError("at least one provider connection must be enabled (D129)")
        return self

    @property
    def enabled_connections(self) -> list[str]:
        """The connections the pool searches and rents through, in the file's order (D129)."""
        return [name for name, conn in self.providers.items() if conn.enabled]

    @property
    def connection_name(self) -> str:
        """The first enabled connection: the one a single-provider pool rents through, and
        what a record from before connections is read as on a new pool."""
        return self.enabled_connections[0]

    @property
    def connection(self) -> ProviderConnection:
        return self.providers[self.connection_name]

    @model_validator(mode="after")
    def _every_search_says_what_it_rents(self) -> "RentedConfig":
        """Every search profile names the disk it rents and the most it pays (D108): a profile
        switched on later is as able to spend as the default one. The default policy may name
        neither yet: a provider account is added before renting is set up, and until both are
        named the pool rents nothing (D172)."""
        policies = {f"search_profiles.{name}": policy for name, policy in self.search_profiles.items()}
        for where, policy in policies.items():
            if policy.min_disk_gb <= 0:
                raise ValueError(
                    f"rented.{where}.min_disk_gb must be set: it is the disk every host is "
                    "rented with (D108)"
                )
            if policy.max_all_in_hourly is None:
                raise ValueError(
                    f"rented.{where}.max_all_in_hourly must be set: it is the most the pool "
                    "pays per host per hour, all-in, and nothing bids without a ceiling (D108)"
                )
        return self

    @model_validator(mode="after")
    def _profiles_own_policies_hold(self) -> "RentedConfig":
        """What a profile states of the offer policy for itself (D393) is held to the policy's own
        rules, alone and over every search that may be in force."""
        searches = {"offer_policy": self.offer_policy,
                    **{f"search_profiles.{name}": policy for name, policy in self.search_profiles.items()}}
        for name, own in list(self.profile_offer_policy.items()):
            where = f"rented.profile_offer_policy.{name}"
            if not own:
                raise ValueError(f"{where} states nothing: name at least one field of the offer policy, or remove it")
            if "accelerators" in own:
                raise ValueError(f"{where}.accelerators: the platforms a profile's machines may be are said in "
                                 f"rented.profile_accelerators.{name} (D328)")
            if "max_all_in_hourly" in own and own["max_all_in_hourly"] is None:
                raise ValueError(f"{where}.max_all_in_hourly must be a price: nothing bids without a ceiling (D108); "
                                 "leave it out for the search's own")
            try:
                alone = OfferPolicy(**own)
            except ValidationError as exc:
                raise ValueError(f"{where}: {_said_by(exc)}") from None
            if "min_disk_gb" in own and alone.min_disk_gb <= 0:
                raise ValueError(f"{where}.min_disk_gb must be above zero: it is the disk a machine is rented with "
                                 "(D108); leave it out for the search's own")
            # Kept as read: a country's one spelling, a number written as text. No list of countries is
            # nothing of its own, never no limit: the search's holds whatever a profile says.
            self.profile_offer_policy[name] = {field: getattr(alone, field) for field in own
                                               if field not in COUNTRY_LIMITS or getattr(alone, field) is not None}
            if not self.profile_offer_policy[name]:
                del self.profile_offer_policy[name]
                continue
            for search, policy in searches.items():
                try:
                    policy.with_own(self.profile_offer_policy[name])
                except ValidationError as exc:
                    raise ValueError(f"{where} over rented.{search}: {_said_by(exc)}") from None
                except ValueError as exc:
                    raise ValueError(f"{where} over rented.{search}: {exc}") from None
        return self

    @model_validator(mode="after")
    def _profile_exists(self) -> "RentedConfig":
        """A named profile that is not there would silently fall back to the default policy —
        and the operator would watch the pool buy from a market they thought they had left."""
        if self.search_profile and self.search_profile not in self.search_profiles:
            known = ", ".join(sorted(self.search_profiles)) or "none are defined"
            raise ValueError(
                f"search_profile {self.search_profile!r} is not among the search_profiles ({known})"
            )
        return self

    @property
    def policy_in_force(self) -> OfferPolicy:
        """The offer policy this pool is actually searching with (D87)."""
        if self.search_profile:
            return self.search_profiles[self.search_profile]
        return self.offer_policy

    def policy_of(self, profile: Optional[str], search: Optional[OfferPolicy] = None) -> OfferPolicy:
        """The offer policy a machine bought as this profile is searched for and held to (D393):
        the search in force's (or the one given), with the fields the profile states for itself — its
        countries within the search's, never in place of them. No
        profile, or one the file no longer names: the search's alone."""
        return (search or self.policy_in_force).with_own(self.profile_offer_policy.get(profile or "") or {})

    @property
    def highest_all_in_hourly(self) -> Optional[float]:
        """The most any one machine may cost an hour (D393): the search in force's ceiling, or a
        profile's own where that is above it. What a worst case is counted with. None while renting
        is not set up."""
        if self.max_all_in_hourly is None:
            return None
        return max(self.max_all_in_hourly,
                   *(own["max_all_in_hourly"] for own in self.profile_offer_policy.values()
                     if own.get("max_all_in_hourly") is not None), 0.0)

    @property
    def disk_gb(self) -> float:
        """The disk every host is rented with: the disk the search in force asks for (D108)."""
        return self.policy_in_force.min_disk_gb

    @property
    def max_all_in_hourly(self) -> Optional[float]:
        """The most the pool pays per host per hour, all-in: the search in force's (D108). None
        while renting is not set up, and then nothing is rented (D172)."""
        return self.policy_in_force.max_all_in_hourly

    @property
    def set_up(self) -> bool:
        """Whether the pool may rent at all: the search in force names both the disk a host is
        rented with and the most one may cost an hour (D108, D172). A provider account can be
        added before; until then no lease opens and nothing is rented."""
        return not self.setup_missing()

    def setup_missing(self) -> list[str]:
        """What renting still needs before anything is rented, in an operator's words."""
        policy = self.policy_in_force
        missing = []
        if policy.min_disk_gb <= 0:
            missing.append("the disk each machine is rented with (offer_policy.min_disk_gb)")
        if policy.max_all_in_hourly is None:
            missing.append("the most one machine may cost an hour (offer_policy.max_all_in_hourly)")
        return missing

    #: The provider connections, by name (D129). The single-provider shape — `provider` and
    #: `provider_settings` — still loads, as one connection named after its type.
    providers: dict[str, ProviderConnection] = Field(default_factory=dict)
    #: How hosts are rented (D52). `interruptible`: bid or spot, can be taken away at any moment.
    #: `on_demand`: pay the listed price, and nobody can take the host away. `cheaper`, the
    #: default (D320): look at both and let ranking decide, which weighs the price against the
    #: download it would waste — so a provider that sells on demand alone is searched too.
    mode: Literal["interruptible", "on_demand", "cheaper"] = "cheaper"
    #: Pinned, never a floating tag (threat model T10). Unset, or `latest`: the newest stable
    #: release of the rented engine's official image, found and checked by the supervisor
    #: (D177, `engine_images.py`) — so changing engine never leaves the other engine's image
    #: behind, and an engine is never years old. Named: held to it.
    image: Optional[str] = None
    #: Builds of the same engine for different accelerator generations, **chosen per machine**
    #: (D92). An engine is commonly published once per CUDA line — a newer one is smaller and
    #: faster but needs a newer driver — and a pool with a single image must either refuse every
    #: older machine or fail on it after paying for it. Given these, the pool takes the **first
    #: whose driver floor the machine meets**, so list them newest first; a machine that meets
    #: none is refused before it is bid on, with the reason.
    #:
    #: This replaces `image` when present. `offer_policy.min_driver_version` still applies and
    #: is the floor below which no machine is wanted at all, whatever image would run on it.
    images: list["EngineImage"] = Field(default_factory=list)

    @property
    def tracks_latest(self) -> bool:
        """Rented hosts start from the engine's newest release, kept current (D177): no image
        named, or `image: latest`. A named image, or `images`, pins."""
        return not self.images and self.image in (None, "latest")

    #: Workers **per card** for a machine no capacity profile matches (D107): two cards run
    #: twice the work, as under a profile that names the card (D88), held at 64 per host.
    workers: int = Field(default=1, ge=1)
    #: What every machine the pool rents is taken to have, beyond its cards' platform — a precision
    #: a card supports, say — matched against a build's `requires` as a configured host's are.
    #: **A machine's platform is its offer's, never this list's** (D303): `cuda` or `rocm` written
    #: here does not make a machine one — it holds the machines rented to that platform, an offer
    #: of another refused — and `apple-silicon`, which no offer says, is refused when the file loads.
    capabilities: list[str] = Field(default_factory=list)
    label_prefix: Optional[str] = None
    #: Where credentials typed into the console are kept (D130): an owner-only directory, one
    #: file per provider. Unset: `provider-credentials` beside the pool's database.
    credentials_dir: Optional[str] = None
    ssh_key: Optional[str] = None
    ssh_user: str = "root"
    known_hosts: str = "~/.config/gpm/known_hosts"
    #: Where the engine listens inside the instance. Unset means the engine's own default —
    #: 11434 for Ollama, 8000 for vLLM — so a pool need not state a port it cannot choose.
    engine_port: Optional[int] = None
    #: Context length the engine is launched with on hosts the pool creates, and every restart of it
    #: carries; held to what an agent takes (256 to 1,048,576 tokens), so none is ever dropped.
    context_length: int = Field(default=8192, ge=256, le=1_048_576)
    #: Runs after the dead-man timer is armed, for images whose entrypoint the provider's
    #: launch mode does not run. Image-specific, so it lives next to `image`.
    engine_start: Optional[str] = None
    #: Named options of the engine's own start (D100) — `tool_calling`, `reasoning` for vLLM —
    #: from the closed list the engine declares. Names, never flags: the machine's launcher turns
    #: each into the engine's flags for each model by its family. Ignored under `engine_start`,
    #: which replaces the engine's own start, so naming both is refused.
    engine_options: list[str] = Field(default_factory=list)
    #: How machines of another engine start, by engine (D211): for a rented profile whose builds run
    #: on an engine other than `rented.engine`. The fields above stay `rented.engine`'s setup, so
    #: naming it here too is refused. An engine with no entry starts as `rented.engine` does with
    #: nothing set: its newest release's image and its own start.
    engine_setup: dict[str, EngineSetup] = Field(default_factory=dict)
    #: Put the pool's own agent on hosts it rents (D63): it reports what the machine is really
    #: doing, and later manages its models and worker count. A host with no interpreter gets no
    #: agent and joins without one, so this is safe to leave on.
    agent_on_rented_hosts: bool = True
    #: Where the pool's demand comes from: the lease's worker count, as it always has, or what
    #: the traffic is actually asking for (D66). A dynamic pool still rents nothing without an
    #: open lease and its dollar cap — the lease stops being the demand and becomes the ceiling.
    allocation: Literal["lease", "dynamic"] = "lease"
    dynamic: DynamicAllocationConfig = Field(default_factory=DynamicAllocationConfig)
    #: How many times the pool tries to put its agent on a host before leaving it without
    #: one. SSH answers before a machine has settled, so a first failure is not the last word;
    #: a machine with no interpreter, though, is not going to grow one.
    agent_attempts: int = Field(default=3, ge=1)
    #: What each machine's record with this pool does to its offer's score (D69).
    history: MachineHistoryConfig = Field(default_factory=MachineHistoryConfig)
    #: Each host finds its own worker count while it serves (D67, D68). Off by default.
    workers_auto: WorkersAutoConfig = Field(default_factory=WorkersAutoConfig)
    offer_policy: OfferPolicy = Field(default_factory=OfferPolicy)
    #: Named alternatives to `offer_policy`, chosen by name (D87). One pool wants a
    #: different market on different days — cheap and slow for an overnight batch, fast
    #: and dear for a demo — and rewriting nine filters by hand each time is how a filter
    #: gets left behind. `search_profile` names the one in force; unset means the
    #: `offer_policy` above, so a pool that never names one behaves exactly as before.
    search_profiles: dict[str, OfferPolicy] = Field(default_factory=dict)
    search_profile: Optional[str] = None
    scale: ScaleConfig = Field(default_factory=ScaleConfig)
    bidding: BiddingConfig = Field(default_factory=BiddingConfig)
    spend: SpendConfig = Field(default_factory=SpendConfig)
    teardown: TeardownConfig = Field(default_factory=TeardownConfig)


class DirectoryConfig(BaseModel):
    """The model directory: what the pool could serve, cached from where models are published
    (D101). Reading it spends nothing and changes nothing; adding a model from it is an edit to
    this file like any other."""

    model_config = ConfigDict(extra="forbid")

    #: How often the supervisor refreshes it on its own. 0: only when the operator asks, from
    #: the console — the pool crawls no one's site unasked.
    refresh_hours: float = Field(default=0.0, ge=0)
    #: Read the published size of each build in the pool's model set whose size this file does
    #: not state (D207): one Ollama tags page or one hub file listing per model, cached, read
    #: again weekly. On by default — the models are the operator's own choice, and a machine
    #: cannot be sized for a model of unknown size. Off: sizes only from this file, a refresh,
    #: or what hosts measured.
    look_up_sizes: bool = True
    #: Read Ollama's library (its pages; there is no listing to ask for).
    ollama_library: bool = True
    #: Whose vLLM builds a refresh looks up on the model hub: the pool's own models, every size
    #: in Ollama's library, or none. Any model can still be looked up on its own, at any time.
    hub_builds: Literal["pool", "all", "none"] = "pool"
    #: The pace of requests to the hub, a refresh's and the operator's together. One model's
    #: lookup is about fifteen: a search per spelling, then each shown build's file listing for
    #: its size. It is someone else's service.
    hub_requests_per_minute: int = Field(default=60, ge=1, le=6000)
    #: How long a model's looked-up builds are served from the cache before being asked again.
    hub_max_age_hours: float = Field(default=168.0, gt=0)


class ModelsConfig(BaseModel):
    """Trained models' files uploaded to the pool (D182)."""

    model_config = ConfigDict(extra="forbid")

    #: The largest file the console takes, in megabytes.
    max_upload_mb: int = Field(default=2048, ge=1, le=65536)


class ContainersConfig(BaseModel):
    """Container builds (D180). A container runs its image's own code on the machine, so none
    runs until this is on; a machine's owner can still refuse in its agent's settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False


class PoolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pool: PoolSettings
    listen: ListenConfig = Field(default_factory=ListenConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    auth: AuthConfig
    engine: str = "ollama"
    catalog: dict[str, CatalogEntry] = Field(default_factory=dict)
    capacity_profiles: list[CapacityProfile] = Field(default_factory=list)
    hosts: list[HostConfig] = Field(default_factory=list)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    #: Absent means the pool cannot rent at all — there is nothing to spend with.
    rented: Optional[RentedConfig] = None
    forwarder: ForwarderConfig = Field(default_factory=ForwarderConfig)
    #: Workloads inside the pool (D115); the pool as configured is the shared workload.
    workloads: WorkloadsConfig = Field(default_factory=WorkloadsConfig)
    #: Programs creating their own workloads (D117).
    provisioning: ProvisioningConfig = Field(default_factory=ProvisioningConfig)
    #: Whether container builds may run at all (D180): off by default.
    containers: ContainersConfig = Field(default_factory=ContainersConfig)
    #: Trained models' uploaded files (D182).
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    #: Stats kept, and how long the raw logs are (D194, D195).
    stats: StatsConfig = Field(default_factory=StatsConfig)
    #: The console's plan chat (D204).
    console: ConsoleConfig = Field(default_factory=ConsoleConfig)
    request_log: str = "gpm.sqlite3"
    directory: DirectoryConfig = Field(default_factory=DirectoryConfig)
    #: What each model does, worked out once a config (model_traits): the status page asks on every
    #: call, and finding the engines' kinds is not free.
    _traits: dict = PrivateAttr(default_factory=dict)
    #: What each model takes and gives back as the status says it (model_io, D389), likewise.
    _io: dict = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _coherent(self) -> "PoolConfig":
        if not self.hosts and self.rented is None:
            raise ValueError(
                "this pool has no hosts and no rented capacity, so it can serve nothing"
            )
        ids = [h.id for h in self.hosts]
        if len(set(ids)) != len(ids):
            raise ValueError("host ids must be unique")
        workloads_only = {name for name, entry in self.catalog.items() if entry.workloads_only}
        unknown = set(self.catalog) - set(self.pool.model_set) - workloads_only
        if unknown:
            raise ValueError(
                f"catalog names not in the pool's model set: {sorted(unknown)} — add them to the set, "
                "or mark them `workloads_only: true` for a model only workloads serve"
            )
        both = sorted(workloads_only & set(self.pool.model_set))
        if both:
            raise ValueError(
                f"{both} are in the pool's model set and marked workloads_only: a model is either the "
                "shared hosts' or workloads' only — remove it from one"
            )
        # A profile listing its models alone is given their builds first (D211): every check
        # after this one reads `{model: build}`.
        self._profiles_name_their_builds()
        self._auto_is_a_hosts_alone()
        self._engine_setup_names_other_engines()
        self._hosted_builds_are_priced()
        self._rented_engine_is_said_where_the_default_moved()
        self._each_profile_runs_one_engine()
        self._rented_engine_is_one_a_rented_host_can_run()
        self._searches_leave_each_engine_a_platform()
        self._a_pinned_image_is_for_the_platform_searched()
        self._rented_container_builds_can_start()
        self._engine_can_hold_what_the_pool_asks()
        self._rented_machines_have_a_platform()
        self._rented_hosts_have_a_build_of_what_they_rent_for()
        self._images_are_built_for_this_engine()
        self._engine_options_are_the_engines()
        self._profile_setups_fit_their_engines()
        self._splits_are_the_engines()
        self._no_split_where_machines_hold_one_card()
        self._copy_fits_the_preparing_window()
        self._builds_serve_what_their_engine_can()
        self._agent_managed_engines_are_well_placed()
        self._containers_only_where_enabled()
        self._one_build_one_declaration()
        self._one_frame_rate_a_model()
        self._clips_from_hosted_apis_or_machines()
        self._clips_given_sound_by_their_own_models()
        self._rented_images_carry_what_builds_need()
        # Declared models first: a host that declares one it cannot hold is refused naming it and
        # the build it lacks, not as a host with no usable build of anything.
        self._declared_models_are_in_the_set()
        self._hosts_can_serve_what_they_are_asked_for()
        self._every_model_is_held_by_somebody()
        self._plan_assistant_runs_here()
        self._best_models_serve_their_operation()
        return self

    def model_traits(self, name: str) -> tuple[frozenset[str], frozenset[str], Optional[frozenset[str]]]:
        """What a model does, from its builds that some host this pool has or rents could hold (D345):
        the kinds they serve, what they take besides text, and the languages their input is in —
        None where a build does not say, since that build then takes any."""
        known = self._traits.get(name)
        if known is not None:
            return known
        builds = self.builds_reachable(name)
        kinds: frozenset[str] = frozenset().union(*(b.kinds() for b in builds))
        inputs: frozenset[str] = frozenset().union(*((b.accepts() or frozenset()) for b in builds))
        said = [b.languages for b in builds]
        languages = (None if not said or any(s is None for s in said)
                     else frozenset(code for codes in said for code in codes or ()))
        self._traits[name] = (kinds, inputs, languages)
        return kinds, inputs, languages

    def model_io(self, name: str) -> tuple[frozenset[str], frozenset[str]]:
        """What a model takes and what it gives back, as `GET /pool/status` says it (D389): over
        its builds that some host this pool has or rents could hold, as `model_traits`, each build's
        `status_inputs()` and `status_outputs()`. Said, never routed by: `model_traits`' inputs,
        and `accepts()`, stay what the best-model checks and every route read (D143)."""
        known = self._io.get(name)
        if known is not None:
            return known
        builds = self.builds_reachable(name)
        said = (frozenset().union(*(b.status_inputs() for b in builds)),
                frozenset().union(*(b.status_outputs() for b in builds)))
        self._io[name] = said
        return said

    def best_for(self, workload: Optional[str], models: Sequence[str]) -> BestModels:
        """The best models per operation, input and language for a key (D350, D362): the shared
        workload's `pool.best`; for a workload, its own entry, an operation at a time, over the
        pool's — each list keeping, in its order, only the models the key holds whose builds serve
        that operation. Which of a list is the answer now is the router's to say, by readiness."""
        table = dict(self.pool.best)
        if workload is not None:
            table.update(self.workloads.best.get(workload, {}))
        held = set(models)
        answer: BestModels = {}
        for kind, by_input in table.items():
            kept_inputs: dict[str, dict[str, list[str]]] = {}
            for key, entry in by_input.items():
                kept = {language: [m for m in chosen if m in held and kind in self.model_traits(m)[0]]
                        for language, chosen in entry.items()}
                kept = {language: chosen for language, chosen in kept.items() if chosen}
                if kept:
                    kept_inputs[key] = kept
            if kept_inputs:
                answer[kind] = kept_inputs
        return answer

    def takes_video_input(self, model: str, start: str) -> bool:
        """Whether some build of the model this pool could hold makes a clip from what a job starts
        from (`VIDEO_INPUTS`, D362), by the catalog's word as the router reads it: a clip given
        sound takes its source alone, and only it does (D354, D355); any other build is refused
        only what its entry's `inputs` leave out (D143) — a start picture, reference pictures and a
        speech track its engine alone may say it takes (D282, D284, D337) are not refused here."""
        from .catalog import takes

        carried = frozenset() if start == "text" else frozenset({start})
        for build in self.builds_reachable(model):
            if BEST_BY_INPUT_KIND not in build.kinds():
                continue
            if build.video_to_audio or start == "source_video":
                if build.video_to_audio and start == "source_video":
                    return True
                continue
            if takes(carried, build.accepts(), build.unguided is True) is not False:
                return True
        return False

    def _best_models_serve_their_operation(self) -> None:
        """Each best model named is one its key may ask for, whose builds serve that operation and,
        for a language, take it where they say which they take (D350, D351) — every model of a list
        (D362), and, for what a clip starts from, one of its builds takes that.
        A workload's is held to the models it serves when it is created; here, to the catalog."""
        catalogued = set(self.pool.model_set) | {n for n, e in self.catalog.items() if e.workloads_only}
        tables: list[tuple[str, Optional[str], BestModels]] = [("pool.best", None, self.pool.best)]
        tables += [(f"workloads.best.{name}", name, table) for name, table in self.workloads.best.items()]
        for where, workload, table in tables:
            allowed = set(self.pool.model_set) if workload is None else catalogued
            whose = "the shared workload" if workload is None else f"workload {workload!r}"
            for kind, key, language, model in best_models_named(table):
                said = (f"{where}.{kind}" + ("" if key == ANY_INPUT else f".{key}")
                        + ("" if language == DEFAULT_LANGUAGE else f".{language}"))
                if model not in allowed:
                    raise ValueError(
                        f"{said} names {model!r} for {kind} in {whose}, which cannot use it: "
                        + ("it is not in pool.model_set" if workload is None
                           else "it is neither in pool.model_set nor a workloads_only catalog entry"))
                kinds, _inputs, languages = self.model_traits(model)
                if kind not in kinds:
                    raise ValueError(
                        f"{said} names {model!r} for {kind} in {whose}, but no build of it this pool could "
                        f"hold serves {kind} (they serve {', '.join(sorted(kinds)) or 'nothing here'})")
                if language != DEFAULT_LANGUAGE and languages is not None and language not in languages:
                    raise ValueError(
                        f"{said} names {model!r} for {kind} in {language} in {whose}, but its builds take "
                        f"{', '.join(sorted(languages))} only (their catalog `languages`)")
                if key != ANY_INPUT and not self.takes_video_input(model, key):
                    raise ValueError(
                        f"{said} names {model!r} for a clip made from {_VIDEO_INPUT_WORDS[key]} in {whose}, but "
                        "no build of it this pool could hold takes that (its catalog entry says what it takes)")

    def _plan_assistant_runs_here(self) -> None:
        """The plan chat's model (D204): one this pool serves on its own machines — a description
        of the operator's plans never leaves the pool — and a chat build that can be held to a
        schema."""
        assistant = self.console.plan_assistant
        if assistant is None:
            return
        name = assistant.model
        if name not in self.pool.model_set:
            raise ValueError(f"console.plan_assistant.model {name!r} is not in the pool's model set")
        if self.hosted_only(name):
            raise ValueError(f"console.plan_assistant.model {name!r} is served by hosted APIs alone; the chat runs on "
                             "the pool's own machines, so the operator's description never leaves the pool")
        entry = self.catalog.get(name)
        if entry is None:
            raise ValueError(f"console.plan_assistant.model {name!r} is not catalogued; the chat needs to know its "
                             "builds can answer chat held to a schema")
        builds = [v for v in entry.variants if not v.hosted]
        # Never a picture build's own reader (D243): it answers in words, held to no schema.
        chat = [v for v in builds if (v.serves is None or "chat" in v.serves) and v.engine != PYTORCH_ENGINE]
        if not chat:
            raise ValueError(f"console.plan_assistant.model {name!r} has no build that answers chat")
        owned = [h for h in self.hosts if h.kind in ("local", "fixed-remote") and not h.disabled]
        if not any(name in self.models_held_by(h) for h in owned):
            raise ValueError(f"console.plan_assistant.model {name!r}: no local or fixed machine of this pool holds it; "
                             "the chat is sent keep_on owned, so it would never be answered")
        if chat and all(v.enforces_schema is False for v in chat):
            raise ValueError(f"console.plan_assistant.model {name!r}: every build of it is known to ignore a schema "
                             "(enforces_schema: false); the chat needs structured output")

    def models_without_a_host_in_service(self) -> list[str]:
        """The models in the set that no host in service holds and no rented host is bought
        for — refused as `no_eligible_host` until a host holding them returns."""
        covered: set[str] = set()
        for host in self.hosts:
            if not host.disabled:
                covered.update(self.models_held_by(host))
        if self.rented is not None and self.rented.set_up:
            covered.update(self._rented_models())
        return [name for name in self.pool.model_set if name not in covered]

    def models_held_by(self, host: "HostConfig") -> list[str]:
        """Which of the pool's models this configured host holds (D89).

        With `all`, the whole set — that is what the setting means. With `declared`, what the host
        declared, or the first model in the set it can serve. "First it can serve" is chosen so
        the answer is stable across restarts and explainable in one sentence; a pool that wants
        a different split says so per host.
        """
        if host.kind == "hosted":
            # A hosted API holds what it has builds of: every such model, unless it says (D164).
            return list(host.models) if host.models else self._servable_by(host)
        if self.pool.models_per_host == "all":
            # A model only a hosted API serves is never asked of a machine (D165).
            return [name for name in self.pool.model_set if not self.hosted_only(name)]
        if host.models:
            return list(host.models)
        servable = self._servable_by(host)
        return servable[:1]

    def models_only_rented(self) -> list[str]:
        """The models of the shared lease's rented set that no machine of the operator's in service
        holds (D315): a request or a clip job for one is met by a machine the shared lease rents
        for it, or not at all. A machine of the operator's that holds it, in whatever state, is
        waited for instead, as `503 no_lease` waits for it; one out of service is not (D99). Empty
        while the pool rents nothing: renting not set up (D172), or no rented host allowed. The
        router and the supervisor both read this, so what one tells an app the other acts on."""
        if self.rented is None or not self.rented.set_up or self.limits.max_rented_hosts <= 0:
            return []
        owned = {name for host in self.hosts if host.kind != "hosted" and not host.disabled
                 for name in self.models_held_by(host)}
        return [name for name in self._rented_models() if name not in owned]

    def rented_machines_for(self, model: str) -> list[tuple[str, tuple[Any, ...]]]:
        """Each machine the shared lease could rent for this model (D315), as (its engine, the
        builds of the model it would hold, in the catalog's order): one per rented profile holding
        the model, in the operator's order, holding that profile's build; without profiles, the
        rented engine's builds. A request is answered `machine_starting`, and a clip job asks for
        a machine, only where every one of them would serve it — so whichever the supervisor
        rents, the request it was rented for is served, and no machine is rented and parked over
        and over for a request it can never take."""
        from .catalog import variants_for_host

        rented = self.rented
        if rented is None or not rented.set_up:
            return []
        if rented.rent_profiles:
            machines = []
            for name, builds in rented.profiles_rented().items():
                if model not in builds:
                    continue
                engine = self.profile_engine(name)
                # As on the profile's machine, of the first platform it is searched for on (D328).
                platform = next(iter(self.profile_platforms(name)), None)
                group = variants_for_host([model], self.catalog, self.rented_capabilities(engine, platform),
                                          engine)[model]
                machines.append((engine, tuple(v for v in group if v.tag == builds[model])))
            return machines
        if model not in self._rented_models():
            return []
        engine = self.rented_engine()
        return [(engine, variants_for_host([model], self.catalog, self.rented_capabilities(engine), engine)[model])]

    def every_rented_machine_does(self, model: str, kind: str, named: Optional[str] = None,
                                  inputs: frozenset[str] = frozenset()) -> bool:
        """Whether every machine the shared lease could rent for this model holds a build of it
        that does this kind — the build a job named by its tag, where it named one (D315) — and
        takes what the job carries (`inputs`), where its catalog entry says (D143, D326): a
        build its entry says refuses it does not count."""
        from .catalog import takes

        machines = self.rented_machines_for(model)
        traits = self.build_traits()

        def does(tag: str) -> bool:
            kinds, accepts, unguided = traits.get(tag, (frozenset(), None, False))
            return kind in kinds and takes(inputs, accepts, unguided) is not False

        return bool(machines) and all(
            any(does(build.tag) for build in builds if named in (None, model) or build.tag == named)
            for _engine, builds in machines
        )

    def models_held_elsewhere(self, host_id: str) -> set[str]:
        """The models something other than this configured host holds or names: another host — a
        hosted API, and one out of service, included (D113) — the rented hosts, a model profile,
        or `rented.models`. A model this host stops holding leaves the pool's set only where
        nothing here names it (D260): every one of these would refuse a set without it, or serve
        it."""
        held: set[str] = set()
        for host in self.hosts:
            if host.id != host_id:
                held.update(self.models_held_by(host))
        if self.rented is not None:
            if self.rented.set_up:
                held.update(self._rented_models())
            for models in self.rented.model_profiles.values():
                held.update(models)
            if self.rented.models is not None:
                held.update(self.rented.models)
        return held

    def build_for_host(self, host: "HostConfig", name: str, engine: str,
                       capabilities: Optional[Iterable[str]] = None) -> Optional["Variant"]:
        """The build of `name` this host would serve on `engine`: the first in the catalog's order
        its platform runs, named for that engine (or for any), of a kind the engine serves — the
        rule `_servable_by` and the resolver read (D93, D142). A model with no entry is its own
        name. None where it has none."""
        caps = set(host.capabilities if capabilities is None else capabilities)
        entry = self.catalog.get(name)
        variants = entry.variants if entry else [Variant(tag=name)]
        kinds = self.engine_kinds(engine)
        return next((v for v in variants
                     if set(v.requires) <= caps and _for_engine(v, engine) and v.kinds() & kinds), None)

    def hosted_only(self, name: str) -> bool:
        """A model whose every build is a hosted API's — Claude, GPT — which no machine can run:
        never placed on, rented for or planned onto a machine (D165)."""
        entry = self.catalog.get(name)
        return entry is not None and all(variant.hosted for variant in entry.variants)

    def image_needs(self, tags: Iterable[str], engine: Optional[str] = None) -> frozenset[str]:
        """What the image a rented host starts from must carry to serve these builds (D146) —
        vLLM decodes speech only with its audio extra, which an image has or lacks. For the
        machine's engine (D211); `rented.engine` where none is said."""
        if self.rented is None:
            return frozenset()
        from .engines import EngineNotFound, get_engine

        try:
            needs = getattr(get_engine(engine or self.rented_engine()), "image_needs", None) or {}
        except EngineNotFound:
            return frozenset()
        traits = self.build_traits()
        return frozenset(
            needs[kind] for tag in tags for kind in traits.get(tag, (frozenset(), None))[0] if kind in needs
        )

    def rented_image(self, engine: Optional[str] = None, profile: Optional[str] = None) -> str:
        """The image rented hosts start from when their setup's `images` names none: its `image`,
        or the engine's shipped default (D147) — which, where the pool tracks its engine's
        releases (D177), is used only until the registry has answered once. For a profile's
        machines, or an engine's (D211); `rented.engine`'s where neither is said."""
        engine = engine or (self.profile_engine(profile) if profile else self.rented_engine())
        setup = self.rented_setup(engine)
        if self.rented is not None and setup.image and setup.image != "latest":
            return setup.image
        container = self.rented_container_build(profile) if profile else (
            self.rented_container_build() if engine == self.rented_engine() else None)
        if container is not None:
            return container.tag  # the build is the image (D183)
        from .engines import EngineNotFound, get_engine

        try:
            return getattr(get_engine(engine), "default_image", None) or "ollama/ollama:0.40.15"
        except EngineNotFound:
            return "ollama/ollama:0.40.15"

    def _servable_by(self, host: "HostConfig") -> list[str]:
        """Models this host could serve: a build its platform can run **and its engine can
        read** (D93). A build named for another engine is not one this host has. A host whose
        agent chooses its engine (`auto`, D161) must be able to serve each on either."""
        return [name for name in self.pool.model_set if not self._engines_without_a_build(host, name)]

    def _engines_without_a_build(self, host: "HostConfig", name: str) -> list[str]:
        """The engines this host may run that have no build of `name` it can serve: one its
        platform runs, for that engine (or for any), of a kind the engine serves."""
        caps = set(host.capabilities)
        entry = self.catalog.get(name)
        variants = entry.variants if entry else [Variant(tag=name)]
        return [
            engine for engine in self.engines_of(host)
            if not any(
                set(v.requires) <= caps and _for_engine(v, engine)
                and v.kinds() & self.engine_kinds(engine)
                for v in variants
            )
        ]

    def _builds_missing(self, host: "HostConfig", names: Iterable[str]) -> str:
        """Which build each model lacks on a host of `auto`, as its refusal says it (D161)."""
        if self.engine_of(host) != AUTO_ENGINE:
            return ""
        said = [f"{name!r} has no build for {' or '.join(lacking)}" for name in sorted(names)
                if (lacking := self._engines_without_a_build(host, name))]
        return f" {'; '.join(said)}." if said else ""

    def _engine_words(self, host: "HostConfig") -> str:
        """Which engine a host runs, as a refusal says it."""
        name = self.engine_of(host)
        if name == AUTO_ENGINE:
            return ("'auto' — vLLM or Ollama, as its agent chooses from the machine (D161), so each "
                    "model it holds needs a build for both")
        return repr(name)

    def _declared_models_are_in_the_set(self) -> None:
        """A declared model the pool does not serve is a typo, and a silent one: the host would
        simply never be eligible for anything, with nothing said about why."""
        known = set(self.pool.model_set)
        spread = self.pool.models_per_host == "declared"
        for host in self.hosts:
            if host.models is None:
                continue
            if not spread:
                raise ValueError(
                    f"host {host.id!r} names the models it holds, but pool.models_per_host is "
                    f"'all', which means every host holds the whole set. Remove the host's "
                    f"`models`, or set pool.models_per_host to 'declared'."
                )
            if not host.models:
                raise ValueError(f"host {host.id!r} declares an empty `models`: it could serve nothing")
            unknown = set(host.models) - known
            if unknown:
                raise ValueError(
                    f"host {host.id!r} names models that are not in the pool's set: {sorted(unknown)}"
                )
            cannot = set(host.models) - set(self._servable_by(host))
            if cannot:
                raise ValueError(
                    f"host {host.id!r} is asked to hold {sorted(cannot)}, but no build of them is one it can "
                    f"serve: it runs {self._engine_words(host)}, which serves "
                    f"{sorted(set().union(*(self.engine_kinds(e) for e in self.engines_of(host))))}, with capabilities "
                    f"{sorted(set(host.capabilities))}."
                    + self._builds_missing(host, cannot)
                    + "".join(self._kind_hint(cannot, e) for e in self.engines_of(host))
                )
        if self.rented is not None:
            for profile, models in self.rented.model_profiles.items():
                unknown = set(models) - known
                if unknown:
                    raise ValueError(
                        f"model profile {profile!r} names models that are not in the pool's set: {sorted(unknown)}"
                    )
        if self.rented is not None and self.rented.models is not None:
            if not spread:
                raise ValueError(
                    "rented.models names the models rented hosts hold, but pool.models_per_host "
                    "is 'all', which means every host holds the whole set"
                )
            unknown = set(self.rented.models) - known
            if unknown:
                raise ValueError(f"rented.models names models not in the pool's set: {sorted(unknown)}")

    def _every_model_is_held_by_somebody(self) -> None:
        """With the set spread across hosts, a model nobody holds can never be served — and the
        only symptom would be a 503 for that model alone, long after the pool looked healthy.

        Renting counts as holding only when the pool may actually rent for that model: a lease
        is what decides whether renting happens at all, but a configuration that could never
        cover a model however many hosts it bought is wrong on its face.

        A host out of service still counts: it is the model's home, taken out for a while and
        back with one click (D99, amended by D113). Taking it out leaves its models with no host
        until it returns — which the plan says — but it is not a configuration that could never
        serve them. Found live: the owner could not take the laptop out of service to send one
        model's traffic to a rented host alone, because the laptop was the only host holding the
        pool's other models.
        """
        profiles = self.rented is not None and bool(self.rented.rent_profiles)
        if self.pool.models_per_host != "declared" and not profiles:
            return
        covered: set[str] = set()
        for host in self.hosts:
            covered.update(self.models_held_by(host))
        if self.rented is not None and self.rented.set_up:
            covered.update(self._rented_models())
        missing = [name for name in self.pool.model_set if name not in covered]
        if missing:
            raise ValueError(
                f"the pool's hosts must between them hold every model in its set, and {missing} "
                f"would be held by none. Name them on a host's `models`, add a host that holds "
                f"them, or put them in a model profile the pool rents."
            )

    def _engine_can_hold_what_the_pool_asks(self) -> None:
        """No host may be asked for more models than its engine can hold at once (D89, D94).

        An engine that serves one model per process holds exactly one. What each host is *asked*
        for depends on the placement: with `all` that is the pool's whole set, with `declared` it
        is what that host declares — and a host declaring two is over the line just as surely.

        Refused here, at load, rather than after a machine has been rented that can never reach
        `ready` and is paid for until the give-up window closes.
        """
        from .engines import EngineNotFound, get_engine

        def holds_one(name: str, *, behind_proxy: bool = False) -> bool:
            if behind_proxy:
                # Several processes behind a router on the machine: one URL, many models (D96).
                return False
            try:
                return bool(getattr(get_engine(name), "serves_one_model", False))
            except EngineNotFound:
                return False  # naming an uninstalled engine is its own error, reported elsewhere

        for host in self.hosts:
            if host.disabled:
                continue
            asked = self.models_held_by(host)
            # Under `auto`, each engine its agent may choose, as that agent runs it: an agent of
            # `auto` always installs and runs its engine itself (D150, D161), and starts vLLM with
            # its router in front of several models (`gpm-agent vllm-start --proxy`, D96, D159) —
            # so neither engine is held to one model there. A host that names its engine is judged
            # by that engine alone: whether its agent runs it is the machine's setting, not one
            # this file can see.
            behind_proxy = self.engine_of(host) == AUTO_ENGINE
            for engine in self.engines_of(host):
                if len(asked) > 1 and holds_one(engine, behind_proxy=behind_proxy):
                    raise ValueError(
                        f"host {host.id!r} runs {engine!r}, which serves one model per process, but "
                        f"is asked to hold {len(asked)}: {asked}. Give it a single model in its "
                        f"`models`, or run an engine that holds several at once."
                    )

        # Rented hosts differ from configured ones: with the set spread across hosts,
        # `rented.models` is the set the pool may rent **for**, and each host it buys is given
        # one of them (D94). Only `all` asks a single rented machine for the lot. A profile of
        # several models always runs the machine's router where the engine needs one (D111).
        if self.rented is not None and self.rented.rent_profiles:
            return
        # What a pool that is not set up to rent would rent is judged when it is (D172).
        if self.rented is not None and self.rented.set_up and self.pool.models_per_host == "all":
            asked = list(self.pool.model_set)
            engine = self.rented_engine()
            if len(asked) > 1 and holds_one(engine, behind_proxy=self.rented.engine_proxy):
                raise ValueError(
                    f"rented hosts run {engine!r}, which serves one model per process, but with "
                    f"pool.models_per_host 'all' every one of them is asked to hold "
                    f"{len(asked)} models ({asked}). Either set pool.models_per_host to "
                    f"'declared', and the pool will buy a host per model; or set "
                    f"rented.engine_proxy and have the machine's own start-up run one engine "
                    f"per model behind the router the agent ships (D96) — which splits the "
                    f"accelerator's memory between them."
                )

    def _rented_hosts_have_a_build_of_what_they_rent_for(self) -> None:
        """Every model the pool may rent a host for needs a build that host's engine can serve.

        Otherwise the host is prepared for nothing and called ready holding nothing — no error,
        no event, just a model that is never served however many machines are bought for it.
        The same model is a plain tag to one engine and a model-hub repository to another, so a
        pool that changes its rented engine has to say what the new one should fetch (D98).
        Judged once renting is set up (D172): an account added first rents nothing.
        """
        if self.rented is None or not self.rented.set_up:
            return
        # A profile names its build outright: it must be one the catalog lists for that model,
        # and one the profile's engine can serve (D211) — only catalogued builds are ever resolved.
        for profile, models in self.rented.model_profiles.items():
            engine = self.profile_engine(profile)
            # As on the machines a search for this profile is for (D303, D328): each platform
            # its machines may be searched for on — its own list's, and one searched where the one
            # before found nothing — never one typed in `rented.capabilities`.
            platforms = self.profile_platforms(profile) or (None,)
            every = [set(self.rented_capabilities(engine, platform)) for platform in platforms]
            caps = every[0]
            for name, build in _profile_mapping(models).items():
                entry = self.catalog.get(name)
                variants = entry.variants if entry else [Variant(tag=name)]
                match = next((v for v in variants if v.tag == build), None)
                if match is None:
                    raise ValueError(
                        f"model profile {profile!r} holds {name!r} as {build!r}, which the catalog "
                        f"does not list for it. Add it as a variant of {name!r}, or choose one listed."
                    )
                if not (any(set(match.requires) <= one for one in every)
                        and (match.engine is None or match.engine == engine)
                        and match.kinds() & self.engine_kinds(engine)):
                    raise ValueError(
                        f"model profile {profile!r} holds {name!r} as {build!r}, which rented hosts "
                        f"cannot serve: they run {engine!r} with capabilities {sorted(caps)}, and "
                        f"that build is for {match.engine or 'any engine'} requiring {sorted(match.requires)}."
                    )
        if self.rented.rent_profiles:
            return
        engine = self.rented_engine()
        caps = set(self.rented_capabilities(engine))
        missing = []
        for name in self._models_rented_hosts_may_hold():
            entry = self.catalog.get(name)
            if entry is None:
                continue  # served under its own name, by any engine
            if not any(
                set(v.requires) <= caps and (v.engine is None or v.engine == engine)
                and v.kinds() & self.engine_kinds(engine)
                for v in entry.variants
            ):
                missing.append(name)
        if missing:
            default = (
                " Rented hosts run vLLM unless `rented.engine` says otherwise (D147): to keep "
                "renting Ollama hosts, set `rented.engine: ollama`."
                if self.rented.engine is None else ""
            )
            hint = self._kind_hint(missing, engine)
            if hint:
                # What they do is the reason: adding a build for this engine could not help.
                raise ValueError(f"rented hosts run {engine!r}, and cannot serve {missing}.{hint}{default}")
            raise ValueError(
                f"rented hosts run {engine!r}, and the catalog has no build of {missing} for it "
                f"(with capabilities {sorted(caps)}). Add a variant with `engine: {engine}` — for "
                f"vLLM, the model's repository on the hub — or stop renting for those models.{default}"
            )

    def models_rentable_with(self, engine: str) -> tuple[list[str], dict[str, str]]:
        """Of the pool's models a machine can run, which a rented host running `engine` has a
        build of, and why each other has none — what setting up renting may offer (D172)."""
        caps = set(self.rented_capabilities(engine))
        kinds = self.engine_kinds(engine)
        can: list[str] = []
        cannot: dict[str, str] = {}
        for name in self.pool.model_set:
            if self.hosted_only(name):
                continue
            entry = self.catalog.get(name)
            variants = entry.variants if entry else [Variant(tag=name)]
            if any(set(v.requires) <= caps and (v.engine is None or v.engine == engine) and v.kinds() & kinds
                   for v in variants):
                can.append(name)
            elif all(not (v.kinds() & kinds) for v in variants):
                cannot[name] = f"{engine} cannot serve what it does ({', '.join(sorted(set().union(*(v.kinds() for v in variants))))})"
            else:
                cannot[name] = f"no build of it for {engine} in the catalog"
        return can, cannot

    def _rented_models(self) -> list[str]:
        """What a rented host is asked to hold: the pool's whole set, or what `rented.models`
        names where the set is spread across hosts."""
        if self.rented is not None and self.rented.rent_profiles:
            return rented_profile_models(self.rented)
        if self.pool.models_per_host == "all" or self.rented is None or self.rented.models is None:
            # Never one only a hosted API serves (D165).
            return [name for name in self.pool.model_set if not self.hosted_only(name)]
        return list(self.rented.models)

    def _engines_and_where(self) -> list[tuple[str, str]]:
        """Each engine this pool runs, with something an operator can go and look at."""
        found = [(self.engine, "this pool")]
        for host in self.hosts:
            if host.engine:
                found.extend((engine, f"host {host.id!r}") for engine in self.engines_of(host))
        if self.rented is not None:
            found.extend((engine, "rented hosts") for engine in self.rented_engines())
        return found

    def engine_of(self, host: "HostConfig") -> str:
        """Which engine this host runs (D93): its own, or the pool's where it says nothing — or
        `auto`, where its agent chooses (D161; the supervisor knows which, from its facts)."""
        return host.engine or self.engine

    def engines_of(self, host: "HostConfig") -> tuple[str, ...]:
        """Every engine this host may run: the one it names or inherits, or under `auto` either
        engine its agent may choose (D161)."""
        name = self.engine_of(host)
        return AUTO_ENGINES if name == AUTO_ENGINE else (name,)

    def try_models(self) -> Optional[TryModelsConfig]:
        """Where the console's "Try a model" screen sends requests and which browser origins the
        router answers for it (D241) — None where it is off. Stated, it is as stated. Unstated,
        it is on only where both listeners are on loopback: the router's own address, and the
        console's under each name a browser has for this machine."""
        stated = self.console.try_models
        if stated is False:
            return None
        if stated is not None:
            return stated
        if not (_listens_on_loopback(self.listen.host) and _listens_on_loopback(self.control.host)):
            return None
        scheme = "https" if self.listen.tls_certfile else "http"
        console = "https" if self.control.tls_certfile else "http"
        names = dict.fromkeys([_bracketed(self.control.host.strip()), "127.0.0.1", "localhost"])
        return TryModelsConfig(
            router_url=f"{scheme}://{_bracketed(self.listen.host.strip())}:{self.listen.port}",
            console_origins=[f"{console}://{name}:{self.control.port}" for name in names],
        )

    def rented_engine(self) -> str:
        """Which engine hosts the pool rents run: `rented.engine`, or vLLM (D147). Rented
        machines are Linux with NVIDIA cards, where vLLM batches and serves speech and ranking;
        the pool's own `engine` describes the machines it does not rent."""
        if self.rented is None:
            return self.engine
        return self.rented.engine or "vllm"

    def profile_engine(self, name: Optional[str]) -> str:
        """The engine a machine rented as this profile runs (D211): the one engine its builds name.
        A build naming no engine is any machine engine's (`_for_engine`), so it goes with the
        others; a profile none of whose builds names one runs `rented.engine`, as does no profile,
        or one not defined. A profile whose builds name two engines is refused when the file loads."""
        if not name or self.rented is None or not self.rented.set_up:
            # While renting is not set up the file is read as before, by `rented.engine` (D172).
            return self.rented_engine()
        return self.builds_engine(_profile_mapping(self.rented.model_profiles.get(name) or {}))

    def builds_engine(self, builds: Mapping[str, str]) -> str:
        """The engine a machine fetching these builds runs (D211): the one engine they name, a build
        naming none going with the others; `rented.engine` where none names one (or, refused at
        load for a profile, where they name two)."""
        engines = self._build_engines(builds)
        return engines[0] if len(engines) == 1 else self.rented_engine()

    def _profile_build_engines(self, name: str) -> list[str]:
        if self.rented is None:
            return []
        return self._build_engines(_profile_mapping(self.rented.model_profiles.get(name) or {}))

    def _build_engines(self, builds: Mapping[str, str]) -> list[str]:
        """Every engine these builds name, in their order. A build naming none is left out — it runs
        on whichever the others name — as is a build the catalog does not list, which is refused by
        its own check."""
        found: list[str] = []
        for model, build in builds.items():
            entry = self.catalog.get(model)
            variants = entry.variants if entry else [Variant(tag=model)]
            match = next((v for v in variants if v.tag == build), None)
            if match is None or match.engine is None:
                continue
            if match.engine not in found:
                found.append(match.engine)
        return found

    def rented_engines(self) -> list[str]:
        """Every engine the pool rents machines of (D211): each rented profile's, in the operator's
        order, or `rented.engine` where the pool rents without profiles. While renting is not set up
        (D172) nothing is rented, and the file is read as before: `rented.engine` alone."""
        if self.rented is None:
            return []
        if self.rented.rent_profiles and self.rented.set_up:
            return list(dict.fromkeys(self.profile_engine(name) for name in self.rented.rent_profiles))
        return [self.rented_engine()]

    def rented_setup(self, engine: Optional[str] = None) -> EngineSetup:
        """How machines of this engine start (D211): `rented.engine`'s from the top-level fields,
        another's from `rented.engine_setup`, or nothing set — its newest release and its own start."""
        engine = engine or self.rented_engine()
        if self.rented is None:
            return EngineSetup()
        if engine == self.rented_engine():
            r = self.rented
            return EngineSetup(image=r.image, images=list(r.images), engine_start=r.engine_start,
                               engine_options=list(r.engine_options), engine_port=r.engine_port)
        return self.rented.engine_setup.get(engine) or EngineSetup()

    def rented_accelerators(self, engine: Optional[str] = None) -> tuple[str, ...]:
        """The accelerator platforms a machine rented for this engine's builds may be (D303), the
        first the one a search is for: what the engine says its rented image runs on
        (`accelerators`; `cuda` for one that says none), held to the platforms
        `rented.capabilities` names where it names any, and to those the search in force allows
        (`offer_policy.accelerators`, or its search profile's, D309). Empty: no machine
        could be rented for it, refused when the file loads. `rented.engine`'s where none is said —
        and where that is `container`, rented without profiles, what its one build's image is built
        for (D328)."""
        if self.rented is None:
            return ()
        return platforms_left(self._runs_on(engine), self.rented.capabilities,
                              self.rented.policy_in_force.accelerators)

    def _runs_on(self, engine: Optional[str] = None) -> tuple[str, ...]:
        """What a machine rented for this engine's builds as no profile runs on (D303,
        D328): the engine's platforms — or, where it is `rented.engine` and that is
        `container`, the one container build's own, where it says them."""
        engine = engine or self.rented_engine()
        container = self.rented_container_build() if self.rented is not None and engine == self.rented_engine() else None
        return builds_accelerators(self._rented_engine_class(engine), container)

    def profile_runs_on(self, name: str) -> tuple[str, ...]:
        """What a machine of this profile runs on (D328): its container build's own
        platforms, where it says them, else its engine's (D303)."""
        return builds_accelerators(self._rented_engine_class(self.profile_engine(name)),
                                   self.rented_container_build(name))

    def profile_platforms(self, name: str, policy: Optional["OfferPolicy"] = None) -> tuple[str, ...]:
        """Every platform the shared lease's machines of this profile are searched for on, in the
        order searched (D328): what its builds run on, held to `rented.capabilities`, the
        search's `accelerators` (`policy`, else the search in force) and the profile's own
        (`rented.profile_accelerators`); the first alone where none of them names a platform. A
        platform one of its builds' `requires` rules out is left out: the profile names its builds."""
        if self.rented is None:
            return ()
        policy = policy or self.rented.policy_in_force
        left = rented_platforms(self.profile_runs_on(name), self.rented.capabilities, policy.accelerators,
                                self.rented.profile_accelerators.get(name))
        required = {c for model, build in _profile_mapping(self.rented.model_profiles.get(name) or {}).items()
                    if (variant := self._profile_variant(model, build)) is not None
                    for c in variant.requires if c in PLATFORM_CAPABILITIES}
        return tuple(p for p in left if required <= {p})

    def _rental_subjects(self) -> list[tuple[Optional[str], str]]:
        """Every kind of machine the pool may rent, as (its profile, its engine) (D303,
        D328): `rented.engine`'s, bought as no profile — the shared pool's without profiles,
        or a workload's on none — and each profile's, rented or not: a workload may rent as one."""
        if self.rented is None:
            return []
        return [(None, self.rented_engine()),
                *((name, self.profile_engine(name)) for name in self.rented.model_profiles)]

    def _subject_container(self, profile: Optional[str], engine: str) -> Optional["Variant"]:
        """The container build a machine of this subject starts from, or None."""
        if profile is not None:
            return self.rented_container_build(profile)
        return self.rented_container_build() if engine == self.rented_engine() else None

    @staticmethod
    def _runs_on_words(engine: str, container: Optional["Variant"]) -> str:
        """What a machine's builds run on, as the start of a sentence's object: the engine's
        platforms, or a container build's own where it says them (D328)."""
        if container is not None and container.accelerators:
            return f"the container build {container.tag} is built only for"
        return f"the {engine} engine runs only on"

    def _rented_engine_class(self, engine: Optional[str] = None) -> Any:
        """The engine a machine is rented for, or None for one not installed — refused by its own check."""
        from .engines import EngineNotFound, get_engine

        try:
            return get_engine(engine or self.rented_engine())
        except EngineNotFound:
            return None

    def rented_capabilities(self, engine: Optional[str] = None, accelerator: Optional[str] = None) -> frozenset[str]:
        """What builds are resolved against on a rented machine (D303): `rented.capabilities`' own
        labels and the machine's platform — its offer's (`accelerator`), or, before there is an
        offer, the first its engine's machines may be. Never a platform from `rented.capabilities`
        itself: that list holds the search to a platform, and no machine is made one by it."""
        if self.rented is None:
            return frozenset()
        platform = accelerator or next(iter(self.rented_accelerators(engine)), None)
        return rented_capabilities_of(self.rented.capabilities, platform)

    def _rented_machines_have_a_platform(self) -> None:
        """A rented machine's platform is its offer's (D303): `rented.capabilities` cannot name one
        no offer says, nor hold the search to one none of an engine's machines run on — either
        would rent nothing, or resolve builds on a machine as what it is not. Judged for every
        kind of machine the pool may rent, a workload's included, as the searches are — each by
        what its builds run on: its engine's platforms, or a container build's own (D328)."""
        if self.rented is None:
            return
        named = [c for c in self.rented.capabilities if c in PLATFORM_CAPABILITIES]
        unsaid = sorted(set(named) - set(OFFER_ACCELERATORS))
        if unsaid:
            raise ValueError(
                f"rented.capabilities names {unsaid}, which no rented machine is: a rented machine's platform is "
                f"what its offer says of its cards ({', '.join(OFFER_ACCELERATORS)}), never typed here (D303). Remove it"
            )
        if not self.rented.set_up:
            return  # judged once renting is set up (D172): an account added first rents nothing
        from .engines import EngineNotFound, get_engine

        for profile, engine in self._rental_subjects():
            try:
                found = get_engine(engine)
            except EngineNotFound:
                continue
            container = self._subject_container(profile, engine)
            runs_on = builds_accelerators(found, container)
            # `rented.capabilities` alone: a search's own list, or a profile's, that leaves a machine
            # none is said in its own words, by the check of the searches (D301).
            if platforms_left(runs_on, self.rented.capabilities):
                continue
            if not runs_on:
                raise ValueError(_no_offer_platform(engine))
            if container is not None and container.accelerators:
                raise ValueError(
                    f"rented.capabilities holds rented machines to {sorted(set(named))}, and the container build "
                    f"{container.tag} is built for {', '.join(runs_on)}: no machine could be rented for it "
                    "(D328). Remove the platform from rented.capabilities — a machine's platform is its "
                    "offer's — or change what the build says it is built for"
                )
            raise ValueError(
                f"rented.capabilities holds rented machines to {sorted(set(named))}, and machines rented for {engine} "
                f"run on {', '.join(runs_on)}{no_set_yet(found, named)}: no machine could be rented for it (D303). Remove the platform from "
                "rented.capabilities — a machine's platform is its offer's — or rent another engine"
            )

    def _why_not_rented(self, engine: Optional[str]) -> Optional[str]:
        """Why no machine the pool rents can run this engine, or None (D148, D161, D164)."""
        if engine is None:
            return None
        if engine == AUTO_ENGINE:
            return "`auto` is chosen by a configured host's own agent, and a rented machine's engine comes with its image"
        if engine in HOSTED_ENGINES:
            return "it is a hosted API, which no machine runs"
        from .engines import EngineNotFound, get_engine

        try:
            found = get_engine(engine)
        except EngineNotFound:
            return None  # naming an uninstalled engine is its own error, reported elsewhere
        if found.name != CONTAINER_ENGINE and getattr(found, "residency_from_agent", False) \
                and found.name not in TRAINED_ENGINES:
            return "its server is started by the agent of a machine its owner set up (D148)"
        return None

    def _searches_leave_each_engine_a_platform(self) -> None:
        """A search's accelerator platforms (D301) share one with each engine a machine may be rented
        for — the shared pool's, and every profile's, a workload's included: narrowed to none, no
        machine bought for its builds could pass, and the pool would search for ever and rent
        nothing. Every engine has platforms to share (D303) — `cuda` for one that says none — and
        the list must leave one of those `rented.capabilities` holds the engine's machines to. What
        it leaves, the first in the engine's order is the platform searched for and the builds are
        chosen for (D309): a list may pick another of an engine's platforms, as
        `rented.capabilities` may, and builds and search move together.

        Judged per kind of machine (D328): `rented.engine`'s, and each profile's by what its
        builds run on — its engine's platforms, or its container build's own — and by the profile's
        own list (`rented.profile_accelerators`), which narrows beside the pool's. A refusal names
        the profile it leaves no platform, so a pool of profiles on different makers' cards is told
        which one a pool-wide list cannot serve."""
        if self.rented is None:
            return
        from .engines import EngineNotFound, get_engine

        policies = self._searches()
        for profile, engine in self._rental_subjects():
            try:
                found = get_engine(engine)
            except EngineNotFound:
                continue
            container = self._subject_container(profile, engine)
            runs_on = builds_accelerators(found, container)
            own = self.rented.profile_accelerators.get(profile) if profile is not None else None
            if not runs_on:
                # Its engine names no platform an offer says, so no list leaves it one: said in
                # those words — as it is, list or no list, once renting is set up.
                if own is not None or any(policy.accelerators is not None for policy in policies.values()):
                    raise ValueError(_no_offer_platform(engine))
                continue
            runs = self._runs_on_words(engine, container)
            held = platforms_left(runs_on, self.rented.capabilities)
            mine = f"rented.profile_accelerators.{profile}"
            if own is not None:
                if not set(own) & set(runs_on):
                    raise ValueError(
                        f"{mine} is {list(own)}, and {runs} {list(runs_on)}{no_set_yet(found, own)}: no machine "
                        "bought for the profile could "
                        f"pass — name {' or '.join(runs_on)} there, or remove it"
                    )
                if held and not set(own) & set(held):
                    raise ValueError(
                        f"{mine} is {list(own)}, and rented.capabilities holds machines for the {engine} engine to "
                        f"{list(held)}: no machine bought for the profile could pass — name {' or '.join(held)} "
                        "there, remove it, or remove the platform from rented.capabilities"
                    )
            for where, policy in policies.items():
                if policy.accelerators is None:
                    continue
                if not set(policy.accelerators) & set(runs_on):
                    if profile is None:
                        raise ValueError(
                            f"rented.{where}.accelerators is {list(policy.accelerators)}, and {runs} "
                            f"{list(runs_on)}{no_set_yet(found, policy.accelerators)}: no machine bought for its "
                            "builds could pass — add "
                            f"{' or '.join(runs_on)} to the list, or remove it"
                        )
                    # Named by its profile: a pool-wide list serves every profile, so the way out
                    # may be a list of the profiles' own instead (D328).
                    whose = (f"rented.model_profiles.{profile} holds it" if container is not None
                             and container.accelerators else f"rented.model_profiles.{profile}'s builds are for it")
                    waiting = platforms_without_a_set(found, policy.accelerators)
                    waiting = f"; {no_set_words(found, waiting)}" if waiting else ""
                    raise ValueError(
                        f"rented.{where}.accelerators is {list(policy.accelerators)}, and {runs} {list(runs_on)} "
                        f"({whose}{waiting}): no machine bought for the profile could pass — add {' or '.join(runs_on)} to "
                        "the list, or remove it and give the profiles that are to rent elsewhere a list of their own "
                        "(rented.profile_accelerators)"
                    )
                if held and not set(policy.accelerators) & set(held):
                    # The list allows a platform of the engine's, but not one `rented.capabilities`
                    # holds its machines to: the two together leave it none.
                    raise ValueError(
                        f"rented.{where}.accelerators is {list(policy.accelerators)}, and rented.capabilities holds "
                        f"machines for the {engine} engine to {list(held)}: no machine bought for its builds could "
                        f"pass — add {' or '.join(held)} to the list, remove it, or remove the platform from "
                        "rented.capabilities"
                    )
                if own is not None and not rented_platforms(runs_on, self.rented.capabilities,
                                                            policy.accelerators, own):
                    # Each list allows one of the profile's platforms, but not the same one.
                    raise ValueError(
                        f"rented.{where}.accelerators is {list(policy.accelerators)}, and {mine} is {list(own)}: "
                        "together they leave the profile's machines no platform its builds run on — make them "
                        "share one, or remove one of them"
                    )
            if profile is not None:
                self._profile_lists_leave_its_builds_a_platform(profile, runs_on, own)

    def _profile_lists_leave_its_builds_a_platform(self, profile: str, runs_on: Sequence[str],
                                                   own: Optional[list[str]]) -> None:
        """A profile's machines are searched for only on a platform its named builds' `requires`
        allow (D328): where the lists leave its engine platforms but none such — a build that
        requires `cuda` in a profile whose own list is `[rocm]` — no machine is ever rented for it,
        so the file is refused naming the lists and the build. Where no list names a platform, the
        check of the builds a rented host can serve says it (`rented hosts cannot serve`)."""
        assert self.rented is not None
        held = [c for c in self.rented.capabilities if c in OFFER_ACCELERATORS]
        for where, policy in self._searches().items():
            if own is None and policy.accelerators is None and not held:
                continue
            left = rented_platforms(runs_on, self.rented.capabilities, policy.accelerators, own)
            if not left or self.profile_platforms(profile, policy):
                continue  # none left is refused above, in the lists' own words
            said = ([f"rented.capabilities holds rented machines to {held}"] if held else []) + (
                [f"rented.{where}.accelerators is {list(policy.accelerators)}"] if policy.accelerators is not None
                else []) + ([f"rented.profile_accelerators.{profile} is {list(own)}"] if own is not None else [])
            for model, build in _profile_mapping(self.rented.model_profiles.get(profile) or {}).items():
                variant = self._profile_variant(model, build)
                required = sorted({c for c in (variant.requires if variant else []) if c in PLATFORM_CAPABILITIES})
                if required and not any(set(required) <= {p} for p in left):
                    raise ValueError(
                        f"{', and '.join(said)}, which leave rented.model_profiles.{profile}'s machines {list(left)}; "
                        f"its build {build!r} of {model!r} requires {required}: no machine bought for the profile "
                        f"could hold it (D328) — name {' or '.join(required)} in the list, or choose a build "
                        "of the platform the list names"
                    )

    def _searches(self) -> dict[str, "OfferPolicy"]:
        """Every search a machine may be rented under, by where it is written: the offer policy and
        each search profile — any may be the one in force."""
        assert self.rented is not None
        return {"offer_policy": self.rented.offer_policy,
                **{f"search_profiles.{name}": p for name, p in self.rented.search_profiles.items()}}

    def _a_pinned_image_is_for_the_platform_searched(self) -> None:
        """An image the operator pins says no platform (D303 (4)): it is taken for its engine's first
        — Ollama's and vLLM's `cuda`. Where a search would rent another of the engine's platforms
        whose image the engine names apart (`image_tag_suffix`, D309; `image_repository`,
        D332), a pinned image would start on cards it was not taken to be built for, so the
        file is refused: the pool starts its own image for that platform only where it chooses the
        image itself (the release it follows, `latest`, or the version it ships). A build that needs
        something of the image (D146: speech on vLLM needs its audio extra, which only a pinned image
        can say it carries) has no image on such a platform, and is refused in those words first. An
        engine that names no image apart for a platform runs the same images there, pinned ones
        included, as D303 took every engine's to.

        Judged by the platform each kind of machine is searched for on first — a profile's own list
        included (D328). A platform searched only where the one before found nothing that
        passes is not refused here: with an image pinned, or a build that needs something of it, it
        is not searched (the market view and the plan say why), and the file that loaded before
        still loads."""
        if self.rented is None:
            return
        for profile, engine, found, where, platform in self._platforms_searched_first():
            first = engine_accelerators(found)[:1]
            if [platform] == first:
                continue
            said = (f"{self._machines_said(profile, engine)} are searched for on {platform} "
                    f"({self._what_moves_the_search(found, where, profile)})")
            if platform_image_suffix(found, platform) is None:
                # A plug-in whose suffix for the platform is not text: its image cannot be named.
                raise ValueError(f"{said}, and the {engine} engine names no image tag for {platform} it can "
                                 "be read by: no machine rented for it could start one (D309)")
            if not platform_image_apart(found, platform):
                continue
            needing = self._builds_needing_of_the_image(profile, engine)
            if needing:
                name, needs = needing[0]
                raise ValueError(
                    f"{said}, and they may hold {name!r}, which {engine} serves only from an image carrying "
                    f"{sorted(needs)} (D146): the engine's own {platform} image is not known to carry it, and "
                    f"an image pinned says no platform — search for {first[0] if first else 'cuda'} machines, or "
                    f"leave {name!r} out of what they hold (D332)"
                )
            own = self.profile_image(profile)
            if own is not None:
                raise ValueError(
                    f"{said}, and rented.profile_images.{profile} pins {own.image}: a pinned image says no platform "
                    f"and is taken for the engine's first, {first[0] if first else 'cuda'} — search for "
                    f"{first[0] if first else 'cuda'} machines for the profile, or remove its image (D366)"
                )
            setup = self.rented_setup(engine)
            if not setup.tracks_latest:
                pinned = ", ".join(i.image for i in setup.images) or setup.image
                raise ValueError(
                    f"{said}, and {self._setup_named(engine)} pins {pinned}: a pinned image says no platform and "
                    f"is taken for the engine's first, {first[0] if first else 'cuda'} — remove it (or write "
                    f"`latest`) so the pool starts the engine's own {platform} image, or search for "
                    f"{first[0] if first else 'cuda'} machines (D309)"
                )

    def rented_image_suffixes(self, engine: Optional[str] = None) -> tuple[str, ...]:
        """What the engine's image tags add for the platforms after its first that any search may
        rent its machines on (`image_tag_suffix`, D309) — the offer policy's or any search
        profile's, since any may be put in force: the pool follows each such platform's image as a
        line of its own (D177, D316), a release taken for it only where its image for it is listed.
        Empty for a pool that never searches for another platform, which follows the engine's
        releases for its first alone. Every platform a machine of the engine may be searched for on
        counts (D328): a profile's own list's, and one searched only where the one before
        found nothing that passes — its machines start from that platform's image too."""
        engine = engine or self.rented_engine()
        found = self._rented_engine_class(engine)
        if found is None:
            return ()
        # A platform whose image is in a repository of its own is followed as that repository's
        # line (D332), never by a suffix.
        return tuple(sorted({s for p in self.rented_platforms_apart(engine)
                             if platform_image_repository(found, p) is None and (s := platform_image_suffix(found, p))}))

    def rented_platforms_apart(self, engine: Optional[str] = None) -> tuple[str, ...]:
        """The platforms after the engine's first that any search may rent its machines on, and
        whose image the engine publishes apart (`platform_image_apart`: a suffix, D309, or a
        repository of its own, D332) — the offer policy's or any search profile's, since any
        may be put in force — for any kind of machine of the engine, by a profile's own list too,
        and one searched only where the one before found nothing that passes (D328). Each such
        platform's image is followed as a line of its own (D316). Empty for a pool that never
        searches for another platform."""
        found = self._rented_engine_class(engine)
        if self.rented is None or found is None:
            return ()
        engine = engine or self.rented_engine()
        owns = [self.rented.profile_accelerators.get(profile) if profile is not None else None
                for profile, runs in self._rental_subjects() if runs == engine]
        platforms = {a for own in owns for policy in self._searches().values()
                     for a in rented_platforms(engine_accelerators(found), self.rented.capabilities,
                                               policy.accelerators, own)}
        return tuple(sorted(p for p in platforms if platform_image_apart(found, p)))

    def _platforms_searched_first(self) -> list[tuple[Optional[str], str, Any, str, str]]:
        """Each kind of machine the pool may rent (`_rental_subjects`: its profile, its engine)
        under each search it may be rented under, with the platform it is searched for on first
        (D303, D328) — a profile's by its own list and by what its builds require — as (profile,
        engine, the engine's plug-in, where the search is written, platform): what the checks of a
        platform's machines read. A container build's machines, and an engine not installed, are
        left out: the first start from the builds' own images, the second is refused by its own
        check."""
        if self.rented is None:
            return []
        from .engines import EngineNotFound, get_engine

        out = []
        for profile, engine in self._rental_subjects():
            if engine == CONTAINER_ENGINE:
                continue
            try:
                found = get_engine(engine)
            except EngineNotFound:
                continue
            for where, policy in self._searches().items():
                searched = (self.profile_platforms(profile, policy) if profile is not None
                            else rented_platforms(engine_accelerators(found), self.rented.capabilities,
                                                  policy.accelerators))[:1]
                if searched:
                    out.append((profile, engine, found, where, searched[0]))
        return out

    @staticmethod
    def _machines_said(profile: Optional[str], engine: str) -> str:
        """A kind of machine, as a refusal names it: a profile's, or the engine's (D328)."""
        return (f"machines for the {engine} engine" if profile is None
                else f"machines of rented.model_profiles.{profile} (the {engine} engine)")

    def _what_moves_the_search(self, engine: Any, where: str, profile: Optional[str] = None) -> str:
        """The settings that move a kind of machine's search off its engine's first platform, as a
        refusal names them: the search's own `accelerators` where it leaves the first out,
        `rented.capabilities` where it holds the machines to another, a profile's own list
        (`rented.profile_accelerators`, D328) — or, where none does, the profile's builds, which
        require the platform."""
        assert self.rented is not None
        first = engine_accelerators(engine)[0]
        policy = self._searches()[where]
        held = [c for c in self.rented.capabilities if c in OFFER_ACCELERATORS]
        own = self.rented.profile_accelerators.get(profile) if profile is not None else None
        by = ([f"rented.{where}.accelerators"] if policy.accelerators and first not in policy.accelerators else []) \
            + (["rented.capabilities"] if held and first not in held else []) \
            + ([f"rented.profile_accelerators.{profile}"] if own and first not in own else [])
        if not by and profile is not None:
            by = [f"rented.model_profiles.{profile}'s builds require it"]  # no list moved it there
        return ", ".join(by)

    def _no_split_where_machines_hold_one_card(self) -> None:
        """On a platform where an engine's machine is held to one card (`single_card_platforms`:
        vLLM on AMD's cards, D332), a profile split across cards, or a search for whole groups
        of cards, would leave no machine to rent — or one paid for a card it never uses. Refused
        where it is written, naming the kind of machine and the search that rents it on such a
        platform first (D328); a platform searched only after the first found nothing that passes
        is not searched for such a machine (the market view and the plan say why)."""
        if self.rented is None:
            return
        for profile, engine, found, where, platform in self._platforms_searched_first():
            if platform not in (getattr(found, "single_card_platforms", ()) or ()):
                continue
            first = engine_accelerators(found)[0]
            said = (f"{self._machines_said(profile, engine)} are searched for on {platform} "
                    f"({self._what_moves_the_search(found, where, profile)}), and there a machine runs one copy "
                    f"of each model, on one card: its start places copies on {first} cards alone (D332)")
            cards = self.rented.cards_per_copy(profile)
            if cards > 1:
                raise ValueError(f"{said} — rented.split_across_cards.{profile} is {cards}; remove the split, or "
                                 f"search for {first} machines")
            multiple = self.rented.policy_of(profile, self._searches()[where]).gpus_multiple_of
            if multiple > 1:
                stated = (f"profile_offer_policy.{profile}"
                          if "gpus_multiple_of" in self.rented.profile_offer_policy.get(profile or "", {}) else where)
                raise ValueError(f"{said} — rented.{stated}.gpus_multiple_of is {multiple}; remove it, or search "
                                 f"for {first} machines")

    def _builds_needing_of_the_image(self, profile: Optional[str], engine: str) -> list[tuple[str, frozenset[str]]]:
        """The models a kind of machine may hold whose builds need something of the image it starts
        from (D146), with what: a profile's by the builds it names; a machine of no profile's by
        every build for the engine of each model a rented host may hold."""
        assert self.rented is not None
        if profile is not None:
            return [(name, needs) for name, build in _profile_mapping(self.rented.model_profiles[profile]).items()
                    if (needs := self.image_needs([build], engine))]
        return [(name, needs) for name in self._models_rented_hosts_may_hold()
                if (needs := self._image_needs_of(name, engine))]

    def _models_held_by_engine(self) -> dict[str, list[str]]:
        """The models a machine rented for each engine may be asked to hold: `rented.engine`'s
        whatever the pool rents for, and another engine's its own profiles' models (D211)."""
        if self.rented is None:
            return {}
        held = {self.rented_engine(): self._models_rented_hosts_may_hold()}
        for profile in self.rented.rent_profiles if self.rented.set_up else ():
            engine = self.profile_engine(profile)
            if engine != self.rented_engine():
                held.setdefault(engine, []).extend(_profile_mapping(self.rented.model_profiles[profile]))
        return {engine: list(dict.fromkeys(names)) for engine, names in held.items()}

    def _image_needs_of(self, name: str, engine: str) -> frozenset[str]:
        """What a model's builds for this engine need of the image it starts from (D146)."""
        entry = self.catalog.get(name)
        return self.image_needs([v.tag for v in (entry.variants if entry else []) if v.engine is None or v.engine == engine],
                                engine)

    def _profile_variant(self, model: str, build: str) -> Optional[Variant]:
        """The catalog's variant a profile names, or None where the catalog does not list it."""
        entry = self.catalog.get(model)
        variants = entry.variants if entry else [Variant(tag=model)]
        return next((v for v in variants if v.tag == build), None)

    def _fetches(self, engine: str, build: str) -> bool:
        """Whether this engine can fetch a build named so: its own tag rule where it states one, a
        hub repository (`owner/name`) where it builds from the hub, any name otherwise."""
        from .engines import EngineNotFound, get_engine

        try:
            found = get_engine(engine)
        except EngineNotFound:
            return True
        pattern = getattr(found, "build_tag", None)
        if pattern is not None:
            return bool(pattern.match(build))
        if getattr(found, "builds_on_hub", False):
            return bool(HUB_REPO.match(build))
        return True

    def _fetch_hint(self, engine: str) -> str:
        from .engines import EngineNotFound, get_engine

        try:
            found = get_engine(engine)
        except EngineNotFound:
            return "a build it fetches"
        return fetch_hint_of(found)

    def _setup_named(self, engine: str) -> str:
        """Where this engine's setup is written: `rented` for `rented.engine`, else its own entry."""
        return "rented" if engine == self.rented_engine() else f"rented.engine_setup.{engine}"

    def _profiles_name_their_builds(self) -> None:
        """A profile that lists its models alone (D211) is given each one's build: the one build a
        rented machine can run — a build naming no engine counts, a hosted API's does not. A model
        with several such builds needs the choice said, and one with none cannot be rented."""
        if self.rented is None:
            return
        for profile, models in list(self.rented.model_profiles.items()):
            if isinstance(models, dict):
                continue
            mapping: dict[str, str] = {}
            for name in models:
                entry = self.catalog.get(name)
                variants = entry.variants if entry else [Variant(tag=name)]
                # A hosted API's build, and one for an engine no rented machine runs (D148), are not
                # builds a machine bought as this profile could fetch.
                tags = list(dict.fromkeys(v.tag for v in variants
                                          if not v.hosted and self._why_not_rented(v.engine) is None))
                if not tags:
                    raise ValueError(
                        f"rented.model_profiles.{profile} lists {name!r}, which has no build a rented machine can run"
                    )
                if len(tags) > 1:
                    raise ValueError(
                        f"rented.model_profiles.{profile} lists {name!r} alone, and it has {len(tags)} builds a rented "
                        f"machine can run ({', '.join(tags)}): say which, as `{name}: <build>` (D211)"
                    )
                mapping[name] = tags[0]
            self.rented.model_profiles[profile] = mapping

    def _engine_setup_names_other_engines(self) -> None:
        """`rented.engine_setup` is for engines other than `rented.engine` that a machine the pool
        rents could run (D211): `rented.engine`'s setup is the top-level fields, said once."""
        if self.rented is None or not self.rented.engine_setup:
            return
        from .engines import available_engines

        installed = set(available_engines())
        for engine in self.rented.engine_setup:
            if engine == self.rented_engine():
                raise ValueError(
                    f"rented.engine_setup.{engine} says how rented.engine's machines start, which rented.image, "
                    "images, engine_start, engine_options and engine_port already say; keep one of them (D211)"
                )
            if engine == AUTO_ENGINE:
                raise ValueError("rented.engine_setup cannot name `auto`: a rented machine's engine comes with its image")
            if engine in HOSTED_ENGINES:
                raise ValueError(f"rented.engine_setup names {engine!r}, a hosted API: the pool rents no machine for it")
            if engine == CONTAINER_ENGINE:
                raise ValueError(
                    "rented container hosts start from the build's image, its `start` and its `port` (D183); "
                    "remove rented.engine_setup.container"
                )
            if engine not in installed:
                raise ValueError(
                    f"rented.engine_setup names {engine!r}, which is not an installed engine; installed: {sorted(installed)}"
                )

    def _each_profile_runs_one_engine(self) -> None:
        """A machine runs one engine, so a profile's builds run on one, and one a rented machine can
        run (D211)."""
        if self.rented is None or not self.rented.set_up:
            return
        for name in self.rented.model_profiles:
            mapping = _profile_mapping(self.rented.model_profiles[name])
            for model, build in mapping.items():
                variant = self._profile_variant(model, build)
                why = self._why_not_rented(variant.engine) if variant is not None else None
                if why is not None:
                    # Splitting would not help: no rented machine runs this build (D211).
                    raise ValueError(
                        f"rented.model_profiles.{name} holds {model!r} as {build!r}, a build for {variant.engine}, which "
                        f"a rented machine cannot run: {why}. Give it a build a rented machine runs, or take it out"
                    )
            engines = self._profile_build_engines(name)
            if len(engines) <= 1:
                # Every build of a profile is one its machines' engine fetches as written: an Ollama
                # tag is not a hub repository (D147). A build naming no engine goes with the one the
                # others name, or `rented.engine` (D211); the owner chose, on 2026-11-29, to hold every
                # profile to this, `rented.engine`'s included, rather than rent machines that are never
                # ready and are replaced until the lease's cap.
                engine = engines[0] if engines else self.rented_engine()
                for model, build in mapping.items():
                    entry = self.catalog.get(model)
                    if model not in self.pool.model_set and not (entry is not None and entry.workloads_only):
                        continue  # a model outside the set is refused by its own check, in its own words
                    variant = self._profile_variant(model, build)
                    if variant is not None and not self._fetches(engine, build):
                        raise ValueError(
                            f"rented.model_profiles.{name} holds {model!r} as {build!r}, which {engine} — the engine its "
                            f"machines run — cannot fetch as written ({self._fetch_hint(engine)}). Name a build of "
                            f"{model!r} for {engine}"
                        )
            if len(engines) > 1:
                raise ValueError(
                    f"rented.model_profiles.{name} holds builds for {' and '.join(engines)}: a machine runs one "
                    "engine — split it into two profiles"
                )
            why = self._why_not_rented(self.profile_engine(name))
            if why is not None:
                raise ValueError(
                    f"rented.model_profiles.{name} holds builds for {self.profile_engine(name)}, which a rented machine "
                    f"cannot run: {why}. Give it builds a rented machine runs"
                )

    def engine_kinds(self, name: str) -> frozenset[str]:
        """What the named engine serves (D142); chat and embeddings for one not installed."""
        from .engines import EngineNotFound, get_engine, kinds_of

        try:
            return kinds_of(get_engine(name))
        except EngineNotFound:
            return _CHAT_AND_EMBEDDINGS

    def build_traits(self) -> dict[str, tuple[frozenset[str], Optional[frozenset[str]], bool]]:
        """Every catalogued build's tag, with what it serves, what it accepts, and whether its entry
        says it draws without guidance — what the router reads requests against, from its own
        configuration (D143, D326)."""
        return {
            variant.tag: (variant.kinds(), variant.accepts(), variant.unguided is True)
            for entry in self.catalog.values()
            for variant in entry.variants
        }

    def builds_reachable(self, name: str) -> list["Variant"]:
        """The builds of a model that some host this pool has or rents could hold: those for an
        engine the pool runs that serves what the build does. A name the catalog does not list
        is its own one build (D143)."""
        entry = self.catalog.get(name)
        variants = entry.variants if entry else [Variant(tag=name)]
        engines = self.engines_in_use() if self.hosts or self.rented is not None else [self.engine]
        reachable = []
        for variant in variants:
            for engine in engines:
                if _for_engine(variant, engine) and variant.kinds() & self.engine_kinds(engine):
                    reachable.append(variant)
                    break
        return reachable

    def uploads_dir(self) -> Path:
        """Where trained models' uploaded files are kept (D182): beside the database, owner-only."""
        return Path(self.request_log).expanduser().resolve().parent / "model-uploads"

    def credentials_dir(self) -> Path:
        """Where typed-in provider credentials are kept (D130): beside the database unless named."""
        named = self.rented.credentials_dir if self.rented is not None else None
        if named:
            return Path(named).expanduser()
        return Path(self.request_log).expanduser().resolve().parent / "provider-credentials"

    def engines_in_use(self) -> list[str]:
        """Every engine this pool runs, the pool's default first.

        The router needs all of them: it must know which paths its hosts serve between them, and
        which host can serve the path a request actually arrived on.
        """
        found = [self.engine]
        for host in self.hosts:
            for engine in self.engines_of(host) if host.engine else ():
                if engine not in found:
                    found.append(engine)
        for rented in self.rented_engines():
            if rented not in found:
                found.append(rented)
        return found

    def engine_port(self, engine: Optional[str] = None, profile: Optional[str] = None) -> int:
        """Where the engine listens on a host the pool creates (D92).

        Stated wins; otherwise the engine's own default. A pool that changed engine and kept the
        previous engine's port would dial a closed door on every host it rented. For a profile's
        machines, or an engine's (D211); `rented.engine`'s where neither is said.
        """
        engine = engine or (self.profile_engine(profile) if profile else self.rented_engine())
        stated = self.rented_setup(engine).engine_port
        if self.rented is not None and stated is not None:
            return stated
        container = self.rented_container_build(profile) if profile else (
            self.rented_container_build() if engine == self.rented_engine() else None)
        if container is not None and container.port is not None:
            return container.port  # where the image answers (D183)
        from .engines import EngineNotFound, get_engine

        try:
            return get_engine(engine).default_port or 11434
        except EngineNotFound:
            return 11434

    def _copy_fits_the_preparing_window(self) -> None:
        """A copy from a sibling must end well before a host is given up for never being ready,
        or the host is destroyed mid-copy and its good machine avoided (D116)."""
        if self.rented is None:
            return
        window = self.rented.teardown.max_preparing_minutes * 60
        if self.workloads.copy_timeout_s > window / 2:
            raise ValueError(
                f"workloads.copy_timeout_s ({self.workloads.copy_timeout_s:g}s) must be at most half of "
                f"rented.teardown.max_preparing_minutes ({window:g}s), so a failed copy leaves time to fetch"
            )

    def _splits_are_the_engines(self) -> None:
        """A profile split across cards needs an engine that splits a model on request, started
        by the pool's own launcher (D114) — an operator's `engine_start` would never hear of it,
        and the machine would be searched for half a card per model and start whole ones."""
        if self.rented is None:
            return
        split_by_engine: dict[str, list[str]] = {}
        for name, cards in sorted(self.rented.split_across_cards.items()):
            if cards > 1:
                # Each profile by the engine its machines run (D211) — once renting is set up; until
                # then the file is read as before, by `rented.engine`.
                engine = self.profile_engine(name) if self.rented.set_up else self.rented_engine()
                split_by_engine.setdefault(engine, []).append(name)
        from .engines import EngineNotFound, get_engine

        for engine, split in split_by_engine.items():
            try:
                splits = bool(getattr(get_engine(engine), "splits_across_cards", False))
            except EngineNotFound:
                continue  # naming an uninstalled engine is its own error, reported elsewhere
            if not splits:
                raise ValueError(
                    f"rented.split_across_cards splits {split} across cards, and rented hosts run "
                    f"{engine!r}, which cannot be told to split a model; remove the split, or rent with an "
                    f"engine that can"
                )
            if self.rented_setup(engine).engine_start:
                raise ValueError(
                    f"rented.split_across_cards splits {split} across cards through the engine's own "
                    f"start, and {self._setup_named(engine)}.engine_start replaces it; remove one of them"
                )

    def _engine_options_are_the_engines(self) -> None:
        """Only names the rented engine's own start offers (D100), and only with that start.

        An unknown name would reach the machine and stop its start; one written beside an
        `engine_start` would be silently ignored, and the operator would believe tool calling
        was on when nothing had asked for it.
        """
        if self.rented is None:
            return
        from .engines import EngineNotFound, get_engine

        # `rented.engine`'s, then each engine's own setup (D211).
        for engine in dict.fromkeys([self.rented_engine(), *self.rented.engine_setup]):
            setup, where = self.rented_setup(engine), self._setup_named(engine)
            if not setup.engine_options:
                continue
            try:
                offered = get_engine(engine).options
            except EngineNotFound:
                continue
            unknown = [o for o in setup.engine_options if o not in offered]
            if unknown:
                raise ValueError(
                    f"{where}.engine_options names {unknown}, which {engine!r} does not "
                    f"offer; it offers {sorted(offered) or 'none'}"
                )
            if setup.engine_start:
                raise ValueError(
                    f"{where}.engine_options apply to the engine's own start, and {where}.engine_start "
                    "replaces it; remove one of them"
                )

    def profile_image(self, profile: Optional[str]) -> Optional["ProfileImage"]:
        """The image a profile's machines start from instead of their engine's (D366), or
        None — for no profile, or one that names none."""
        if not profile or self.rented is None:
            return None
        return self.rented.profile_images.get(profile)

    def profile_engine_options(self, profile: Optional[str]) -> list[str]:
        """The engine options a profile's machines start with besides their engine's (D366)."""
        if not profile or self.rented is None:
            return []
        return list(self.rented.profile_engine_options.get(profile) or [])

    def _profile_setups_fit_their_engines(self) -> None:
        """A profile's own image and engine options (D366) are for an engine that starts
        from an image the pool chooses: not a container profile, whose build is its image (D183), nor
        an engine whose agent installs it on the machine. The options are held to exactly what
        `engine_options` is held to (D100); the image must say it carries what the profile's builds
        need of it (D146), as `rented.images` must."""
        if self.rented is None:
            return
        from .engines import EngineNotFound, get_engine

        for field in ("profile_images", "profile_engine_options"):
            for profile in getattr(self.rented, field):
                where = f"rented.{field}.{profile}"
                engine = self.profile_engine(profile)
                if engine == CONTAINER_ENGINE:
                    raise ValueError(f"{where}: the profile's machines start from its container build, whose image "
                                     "is the build itself (D183); remove it")
                try:
                    found = get_engine(engine)
                except EngineNotFound:
                    continue
                if field == "profile_images" and (getattr(found, "installed_by_agent", False)
                                                  or not getattr(found, "default_image", None)):
                    raise ValueError(f"{where}: the profile's machines run {engine}, which starts from no image of "
                                     "its own on a rented machine — its agent installs it; remove it")
                if field == "profile_engine_options":
                    options = self.rented.profile_engine_options[profile]
                    offered = getattr(found, "options", None) or {}
                    unknown = [o for o in options if o not in offered]
                    if unknown:
                        raise ValueError(f"{where} names {unknown}, which {engine!r} does not offer; it offers "
                                         f"{sorted(offered) or 'none'}")
                    if self.rented_setup(engine).engine_start:
                        raise ValueError(f"{where} apply to the engine's own start, and "
                                         f"{self._setup_named(engine)}.engine_start replaces it; remove one of them")
        for profile, own in self.rented.profile_images.items():
            engine = self.profile_engine(profile)
            for name, needs in self._builds_needing_of_the_image(profile, engine):
                if not needs <= set(own.capabilities):
                    raise ValueError(
                        f"rented.profile_images.{profile} ({own.image}) is the image of machines holding {name!r}, "
                        f"which {engine} serves only from an image carrying {sorted(needs)}, and it does not say it "
                        f"does: write `capabilities: {sorted(needs)}` beside it if it carries it — the host's agent "
                        "checks the claim before it serves (D146)")

    def _images_are_built_for_this_engine(self) -> None:
        """Refuse an image built for a *different* engine than the one configured (D92).

        A pool set to vLLM with an Ollama image rents a machine, starts the wrong server, never
        reaches `ready`, and pays until the give-up window closes — and nothing before this said
        anything was wrong. Only a clash is refused: an image matching no known engine is left
        alone, because a private build may be called anything.
        """
        if self.rented is None:
            return
        # `rented.engine`'s setup, then each other engine a machine is rented with or set up for
        # (D211). Another engine's container profiles start from their builds' own images (D183).
        engines = [self.rented_engine(), *(e for e in [*self.rented.engine_setup, *self.rented_engines()]
                                           if e != CONTAINER_ENGINE)]
        for engine in dict.fromkeys(engines):
            if engine == CONTAINER_ENGINE and self.rented_container_build() is None:
                continue  # its profiles' builds are their images (D183, D211): nothing here names one
            self._images_are_built_for(engine)

    def _images_are_built_for(self, engine: str) -> None:
        from .engines import EngineNotFound, available_engines, get_engine

        try:
            mine = get_engine(engine)
        except EngineNotFound:
            return
        setup, where = self.rented_setup(engine), self._setup_named(engine)
        others = {}
        for name in available_engines():
            if name == engine:
                continue
            try:
                others[name] = get_engine(name).image_words
            except EngineNotFound:
                continue
        # A start command written for another engine is the same mistake by another route: it
        # runs the wrong server inside the right image (D97). A pool that switched its rented
        # hosts to vLLM and kept `nohup ollama serve` would do exactly that.
        start = (setup.engine_start or "").lower()
        if start and not any(word in start for word in mine.image_words):
            for other, words in others.items():
                if any(word in start for word in words):
                    raise ValueError(
                        f"rented hosts run {engine!r}, but {where}.engine_start "
                        f"starts {other!r}. Remove engine_start to use {engine!r}'s "
                        f"own start, or write one for it."
                    )

        # `images` replaces `image`, so only what would actually be used is checked — the
        # unused default must not refuse a configuration that never names it.
        named = [i.image for i in setup.images] or [self.rented_image(engine)]
        for image in named:
            lowered = image.lower()
            if any(word in lowered for word in mine.image_words):
                continue
            for other, words in others.items():
                if any(word in lowered for word in words):
                    raise ValueError(
                        f"rented hosts run {engine!r} but the image {image!r} is built for "
                        f"{other!r}. A host rented from it would start the wrong server, never "
                        f"answer, and be paid for until it was given up. Name an image for "
                        f"{engine!r}, or change the engine."
                    )

    def _hosts_can_serve_what_they_are_asked_for(self) -> None:
        """Every configured host must be able to serve something the pool needs (spec §3).

        With `models_per_host: all` that means a usable variant of *every* model, because the
        host is asked to hold the whole set. With `declared` it means a usable variant of *at least
        one* model — a host that can serve nothing in the set is still a mistake worth
        refusing, but one that can serve only the embedding model is now perfectly good.
        """
        whole_set = self.pool.models_per_host == "all"
        for host in self.hosts:
            caps = set(host.capabilities)
            servable_here = set(self._servable_by(host))
            servable = []
            # What this host is asked to hold: under `all` the set, less what only a hosted API
            # serves on a machine, and only what it has builds of on a hosted API (D164, D165).
            for name in (self.models_held_by(host) if whole_set else self.pool.model_set):
                if name in servable_here:
                    servable.append(name)
                elif whole_set:
                    hint = "".join(self._kind_hint([name], e) for e in self.engines_of(host))
                    if hint:
                        raise ValueError(f"host {host.id!r} cannot serve {name!r}: it runs "
                                         f"{self._engine_words(host)}.{hint}")
                    raise ValueError(
                        f"host {host.id!r} has no usable variant of {name!r}: it runs "
                        f"{self._engine_words(host)} with capabilities {sorted(caps)}, and no "
                        f"variant matches both.{self._builds_missing(host, [name])} Give it the capability, "
                        f"add a variant for that engine, add a fallback with no requirements, or remove the host."
                    )
            if not servable and not whole_set and not host.models and self.engine_of(host) in TRAINED_ENGINES:
                continue  # a trained model's host, waiting for its first model (Add model, S15)
            if not servable:
                raise ValueError(
                    f"host {host.id!r} has no usable variant of any model in the pool's set: it runs "
                    f"{self._engine_words(host)}, and its capabilities {sorted(caps)} meet no variant's "
                    f"requirements for that.{self._builds_missing(host, self.pool.model_set)} Give it the "
                    f"capability, add a variant for its engine or a fallback with no requirements, or remove the host."
                )


    def _kind_hint(self, names: Any, engine: str) -> str:
        """Why an engine has no build of these, where the reason is what they do (D147)."""
        kinds = self.engine_kinds(engine)
        wanted: set[str] = set()
        for name in names:
            entry = self.catalog.get(name)
            for variant in entry.variants if entry else []:
                wanted |= variant.kinds() - kinds
        if not wanted:
            return ""
        return (
            f" {sorted(names)} {'is' if len(list(names)) == 1 else 'are'} for {sorted(wanted)}, which "
            f"{engine} cannot serve: hold {'it' if len(list(names)) == 1 else 'them'} on hosts that run an "
            "engine that can — speech to text on vLLM or whisper-cpp, ranking on vLLM."
        )

    def _builds_serve_what_their_engine_can(self) -> None:
        """A build named for an engine may only claim kinds that engine serves (D147): Ollama
        cannot run a speech model, whatever its catalog entry says."""
        for name, entry in self.catalog.items():
            for variant in entry.variants:
                if variant.engine is None:
                    continue
                kinds = self.engine_kinds(variant.engine)
                beyond = variant.kinds() - kinds
                if beyond:
                    raise ValueError(
                        f"{name!r}'s build {variant.tag!r} is for {variant.engine}, which cannot serve "
                        f"{sorted(beyond)} — it serves {sorted(kinds)}. Speech to text runs on vLLM or "
                        "whisper-cpp, ranking on vLLM."
                    )

    def _models_rented_hosts_may_hold(self) -> list[str]:
        """Every model a rented host may be asked to hold: what the pool rents for, and what a
        workload may rent for — the models only workloads hold (D115) included."""
        workloads_only = [name for name, entry in self.catalog.items()
                          if entry.workloads_only and not self.hosted_only(name)]
        return list(dict.fromkeys([*self._rented_models(), *workloads_only]))

    def _hosted_builds_are_priced(self) -> None:
        """A hosted build is paid for from a budget, so it needs its price; a machine's build has
        none, and one given a price would read as charged (D164, D166)."""
        unpriced, priced = [], []
        for name, entry in self.catalog.items():
            for variant in entry.variants:
                if variant.hosted and variant.price is None:
                    unpriced.append(f"{name} ({variant.tag})")
                elif not variant.hosted and variant.price is not None:
                    priced.append(f"{name} ({variant.tag})")
        if unpriced:
            raise ValueError(
                f"hosted builds without a price: {unpriced}. Give each `price: {{input, output}}` in dollars "
                "per million tokens (or `per_minute` for transcription), as the provider's price page says: "
                "the pool reads no price from a provider, and a build it cannot price it cannot charge to a budget"
            )
        # Every kind a build serves is held at its worst case before it goes (S21): its price names
        # what that worst case is read from — a price per picture alone holds a chat request at $0.
        short = [f"{name} ({variant.tag}): {kind}" for name, entry in self.catalog.items()
                 for variant in entry.variants if variant.hosted and variant.price is not None
                 for kind in sorted(variant.kinds()) if not variant.price.prices(kind)]
        if short:
            raise ValueError(
                f"hosted builds without the price their kind is held at: {short}. Chat, embeddings and "
                "ranking name `input` and `output` (dollars per million tokens); a picture model `per_image` "
                "(dollars for one picture at its dearest size and quality) and `serves: [image]`; a voice "
                "`per_million_characters` or `per_second`; a live session `input`, `output`, `audio_input` and "
                "`audio_output`; a clip model `video_per_second` (dollars a second, by the clip's shorter side), "
                "`input` and `output`, and `serves: [video]`")
        if priced:
            raise ValueError(f"{priced} have a price but are not hosted builds (`engine: {HOSTED_ENGINE}` or "
                             f"`{ANTHROPIC_ENGINE}`); a machine's build costs nothing per token — remove `price`")
        # The pool asks Anthropic's API to cache every prompt by default (S12), so each new prompt
        # is a cache write: unpriced, the budget would be charged the dearest rate on every one.
        unwritten = [f"{name} ({variant.tag})" for name, entry in self.catalog.items() for variant in entry.variants
                     if variant.engine == ANTHROPIC_ENGINE and variant.price is not None
                     and variant.price.per_minute is None and not variant.price.plan and variant.price.cache_write is None]
        if unwritten:
            raise ValueError(
                f"{unwritten} are reached through `{ANTHROPIC_ENGINE}`, whose prompts the pool caches by default: "
                "give each `price.cache_write` (Anthropic charges 1.25× input for its 5-minute cache) and "
                "`price.cached_input` (a cache read)")
        # Ollama's cloud through a machine's Ollama spends money no budget or lease counts (D168):
        # reached only as a hosted API, metered like any other.
        cloud = [f"{name} ({variant.tag})" for name, entry in self.catalog.items() for variant in entry.variants
                 if not variant.hosted and cloud_tag(variant.tag)]
        cloud += [name for name in self.pool.model_set if name not in self.catalog and cloud_tag(name)]
        if cloud:
            raise ValueError(
                f"{cloud} name Ollama's cloud, which a machine's Ollama would bill to the account it is signed in "
                "to, with no budget counting it. Reach Ollama's cloud as a hosted API instead: a host of kind "
                f"`hosted` at https://ollama.com/v1, and a build with `engine: {HOSTED_ENGINE}` and its price")

    def _auto_is_a_hosts_alone(self) -> None:
        """`auto` is chosen by a configured host's own agent, from the machine it runs on (D161):
        the pool's default is for hosts that name nothing, and a rented machine's engine comes with
        its image, so neither has an agent to choose."""
        if self.engine == AUTO_ENGINE:
            raise ValueError(
                "the pool's `engine` cannot be `auto`: `auto` is a host's, chosen by that host's agent "
                "(D161). Name an engine for the pool, and `engine: auto` on the hosts that choose."
            )
        if self.rented is not None and self.rented.engine == AUTO_ENGINE:
            raise ValueError(
                "`rented.engine` cannot be `auto`: a rented machine's engine comes with its image. "
                "Name `vllm` or `ollama`."
            )

    def _rented_engine_is_said_where_the_default_moved(self) -> None:
        """Rented hosts run vLLM unless `rented.engine` says otherwise (D147); before, they ran
        the pool's own engine — Ollama unless named. A pool written then, renting Ollama hosts
        without saying so, would now rent vLLM machines that fetch its Ollama tags from the hub,
        fail, and be replaced until the lease's cap. So where the default moved and nothing
        names a vLLM build, the configuration is refused, saying how to keep what it meant."""
        if self.rented is None or not self.rented.set_up or self.rented.engine is not None or self.engine == "vllm":
            return
        def marked_for_vllm(name: str) -> bool:
            entry = self.catalog.get(name)
            return entry is not None and any(v.engine == "vllm" for v in entry.variants)

        unmarked = [name for name in self._models_rented_hosts_may_hold() if not marked_for_vllm(name)]
        if unmarked:
            raise ValueError(
                f"rented hosts run vLLM unless `rented.engine` says otherwise (D147), and {unmarked} "
                f"{'has' if len(unmarked) == 1 else 'have'} no build marked `engine: vllm`. To keep renting "
                f"Ollama hosts, add `rented.engine: ollama`; to rent vLLM, give each a build with "
                f"`engine: vllm` (the model's hub repository) and say `rented.engine: vllm`"
            )

    def rented_container_build(self, profile: Optional[str] = None) -> Optional[Variant]:
        """The container build rented machines start from, where rented hosts run container builds
        (D183): the one model they may hold's build for the engine — None otherwise. For a
        profile (D211): its one model's container build, where the profile runs containers."""
        if profile is not None:
            if self.rented is None:
                return None
            return self.container_build_of(_profile_mapping(self.rented.model_profiles.get(profile) or {}))
        if self.rented is None or self.rented_engine() != CONTAINER_ENGINE:
            return None
        names = self._models_rented_hosts_may_hold()
        if len(names) != 1 or names[0] not in self.catalog:
            return None
        return next((v for v in self.catalog[names[0]].variants if v.engine == CONTAINER_ENGINE), None)

    def rented_container_tags(self) -> set[str]:
        """Every container build's image a rented machine of this pool may be started from (D183,
        D211): the one rented hosts run where `rented.engine` is `container`, and each container
        profile's — ticked or kept for workloads (D331)."""
        if self.rented is None:
            return set()
        return {build.tag for build in [self.rented_container_build(),
                                        *(self.rented_container_build(name) for name in self.rented.model_profiles)]
                if build is not None}

    def container_build_of(self, builds: Mapping[str, str]) -> Optional[Variant]:
        """The container build a machine fetching these builds starts from (D183, D211): their one
        model's, where they run containers — None otherwise."""
        if len(builds) != 1 or self.builds_engine(builds) != CONTAINER_ENGINE:
            return None
        ((model, build),) = builds.items()
        entry = self.catalog.get(model)
        return next((v for v in (entry.variants if entry else []) if v.tag == build and v.engine == CONTAINER_ENGINE), None)

    def _rented_container_builds_can_start(self) -> None:
        """A rented machine is one image, started by the build's own `start` (D183): one model,
        whose container build says how it starts, and nothing beside it that names another image
        or another start."""
        if self.rented is None:
            return
        if self.rented_engine() != CONTAINER_ENGINE or self.rented.rent_profiles:
            # By profile (D211): each container profile is one image holding one model; several
            # images are several profiles. Where `rented.engine` is `container`, nothing names
            # another image or start beside them.
            self._container_profiles_can_start()
            if self.rented_engine() == CONTAINER_ENGINE:
                self._no_setup_beside_container_builds()
            return
        names = self._models_rented_hosts_may_hold()
        if len(names) != 1:
            raise ValueError(
                f"rented container hosts are one image each, so they hold one model; they may now hold {names}. "
                "Name one in `rented.models`, or give each image a profile of its own (D183, D211)"
            )
        containers = [v for v in self.catalog[names[0]].variants if v.engine == CONTAINER_ENGINE] \
            if names[0] in self.catalog else []
        if len(containers) > 1:
            raise ValueError(
                f"{names[0]!r} has {len(containers)} container builds; a rented container host starts from one image, "
                "so the model rented for has one container build (D183)"
            )
        build = self.rented_container_build()
        if build is None:
            raise ValueError(f"rented hosts run container builds, and {names[0]!r} has none (D183)")
        if not build.start:
            raise ValueError(
                f"{names[0]!r}'s container build ({build.tag}) says no `start`: a provider starts a rented machine "
                "with its own command, not the image's, so the build names the command that starts its server (D183)"
            )
        if build.weights is not None and not self.rented.agent_on_rented_hosts:
            raise ValueError(
                f"{names[0]!r}'s container build names `weights`, which the pool's agent fetches on the machine (D208); "
                "set rented.agent_on_rented_hosts: true, or bake the weights into the image"
            )
        self._no_setup_beside_container_builds()

    def _no_setup_beside_container_builds(self) -> None:
        """A rented container host starts from its build's image, `start` and `port` (D183)."""
        named = [k for k in ("image", "engine_start", "engine_port") if getattr(self.rented, k) not in (None, "latest")]
        if self.rented.images or self.rented.engine_options or named:
            raise ValueError(
                f"rented container hosts start from the build's image, its `start` and its `port`; remove rented."
                f"{', rented.'.join(named + (['images'] if self.rented.images else []) + (['engine_options'] if self.rented.engine_options else []))} (D183)"
            )

    def _container_profiles_can_start(self) -> None:
        """Each profile of container builds (D211): its machines are one image each, so it holds one
        model, whose build says how it starts — whatever `rented.engine` is."""
        if self.rented is None or not self.rented.set_up:
            return
        for profile in self.rented.model_profiles:
            if self.profile_engine(profile) != CONTAINER_ENGINE:
                continue
            models = list(_profile_mapping(self.rented.model_profiles[profile]))
            if len(models) != 1:
                raise ValueError(
                    f"rented container hosts are one image each, so rented.model_profiles.{profile} holds one model; "
                    f"it holds {models} (D183)"
                )
            build = self.rented_container_build(profile)
            if build is None:
                continue  # a build the catalog does not list: refused by its own check
            if not build.start:
                raise ValueError(
                    f"{models[0]!r}'s container build ({build.tag}) says no `start`: a provider starts a rented machine "
                    "with its own command, not the image's, so the build names the command that starts its server (D183)"
                )
            if build.weights is not None and not self.rented.agent_on_rented_hosts:
                raise ValueError(
                    f"{models[0]!r}'s container build names `weights`, which the pool's agent fetches on the machine "
                    "(D208); set rented.agent_on_rented_hosts: true, or bake the weights into the image"
                )

    def _rented_engine_is_one_a_rented_host_can_run(self) -> None:
        """An engine whose server the host's agent starts on a machine its owner set up —
        whisper.cpp (D148) — has no image a rented host could start from."""
        if self.rented is None:
            return
        from .engines import EngineNotFound, get_engine

        # Each engine a machine is rented with or set up for (D211).
        for name in dict.fromkeys([self.rented_engine(), *self.rented_engines(), *self.rented.engine_setup]):
            try:
                engine = get_engine(name)
            except EngineNotFound:
                continue
            if engine.name == CONTAINER_ENGINE:
                continue  # one image, started by the build's own `start` (D183)
            if getattr(engine, "residency_from_agent", False) and engine.name not in TRAINED_ENGINES:
                raise ValueError(
                    f"rented hosts cannot run {engine.name}: its server is started by the agent of a machine "
                    "its owner set up (D148). Rent vLLM for speech to text, and run whisper.cpp on a host of your own"
                )

    def _rented_images_carry_what_builds_need(self) -> None:
        """A model rented hosts hold whose build needs something of the image — speech on vLLM
        needs its audio extra (D146) — needs an image listed as carrying it. Said now, before
        anything is rented, not after a host was paid for and answered every recording 400."""
        if self.rented is None:
            return
        # `rented.engine`'s machines hold whatever the pool rents for; another engine's hold its
        # own profiles' models (D211).
        # A model the shared lease rents only as profiles with their own images is held to those
        # images instead (`_profile_setups_fit_their_engines`, D366); a workload's
        # machine for it is refused before its bid where no image of the engine carries what it needs.
        own_only = self._held_only_by_profiles_with_their_own_images()
        for engine, names in self._models_held_by_engine().items():
            setup, where = self.rented_setup(engine), self._setup_named(engine)
            carried = [frozenset(i.capabilities) for i in setup.images]  # `image:` alone carries nothing said
            for name in names:
                if name in own_only:
                    continue
                needs = self._image_needs_of(name, engine)
                if needs and not any(needs <= image for image in carried):
                    listed = ", ".join(i.image for i in setup.images) or self.rented_image(engine)
                    raise ValueError(
                        f"rented hosts hold {name!r}, which {engine} serves only from an image carrying "
                        f"{sorted(needs)}, and none of theirs says it does ({listed}). List the image under "
                        f"`{where}.images` with `capabilities: {sorted(needs)}` — the host's agent checks the "
                        f"claim before it serves (D146)"
                    )

    def _held_only_by_profiles_with_their_own_images(self) -> set[str]:
        """The models the shared lease rents for only as profiles that name their own image
        (D366), and that no workload alone holds."""
        if self.rented is None or not self.rented.rent_profiles or not self.rented.profile_images:
            return set()
        holders: dict[str, list[str]] = {}
        for profile in self.rented.rent_profiles:
            for model in _profile_mapping(self.rented.model_profiles.get(profile) or {}):
                holders.setdefault(model, []).append(profile)
        return {model for model, profiles in holders.items()
                if all(p in self.rented.profile_images for p in profiles)
                and not (self.catalog.get(model) is not None and self.catalog[model].workloads_only)}

    def _one_build_one_declaration(self) -> None:
        """A trained model's build is declared once: the agent is told one set of declarations per
        file, so two catalog entries naming one file must declare it alike."""
        seen: dict[str, tuple[str, Any]] = {}
        thinks: dict[str, tuple[str, Optional[str]]] = {}
        for name, entry in self.catalog.items():
            for variant in entry.variants:
                # The router finds a build's thinking default by its tag (D187), so one tag under
                # two names says one thing — or a request for one would think as the other says.
                if variant.tag in thinks and thinks[variant.tag][1] != variant.thinking:
                    raise ValueError(
                        f"{thinks[variant.tag][0]!r} and {name!r} name the build {variant.tag!r} with different "
                        "`thinking`; a build has one default — give both the same, or leave it to each request")
                thinks.setdefault(variant.tag, (name, variant.thinking))
                if variant.engine not in TRAINED_ENGINES:
                    continue
                needs = variant.needs or BuildNeeds()
                said = (sorted(variant.kinds()), variant.spec.model_dump(by_alias=True, exclude_none=True) if variant.spec else None,
                        variant.max_batch or 1, variant.port, needs.card, needs.memory_gb, variant.weights_said(),
                        variant.task, variant.dtype, variant.variant, variant.quantized, variant.memory_in_turns_gb,
                        variant.fps, variant.steps, variant.unguided, variant.decode_in_tiles)
                if variant.tag in seen and seen[variant.tag][1] != said:
                    raise ValueError(
                        f"{seen[variant.tag][0]!r} and {name!r} name the build {variant.tag!r} and declare it "
                        "differently; a file is served one way — give both the same declarations, or one of them its own file"
                    )
                seen.setdefault(variant.tag, (name, said))

    def _one_frame_rate_a_model(self) -> None:
        """A model's clips are asked at one frame rate (D296): a job's frames are counted from its
        seconds when it is accepted, before any build is chosen, so every text-to-video build of a
        model states the same `fps`, or none does — and the pool's default length at it is within
        `videos.max_frames`, as the pool's own `fps` is held."""
        videos = self.pool.videos
        for name, entry in self.catalog.items():
            stated = {v.fps for v in entry.variants if v.engine == PYTORCH_ENGINE and v.task == TEXT_TO_VIDEO}
            if len(stated) > 1:
                said = ", ".join("unset" if fps is None else str(fps) for fps in sorted(stated, key=lambda f: f or 0))
                raise ValueError(
                    f"{name!r}'s text-to-video builds state different `fps` ({said}); a job's frames are counted "
                    "before a build is chosen — give every one the same, or none (the pool's videos.fps)")
            fps = next(iter(stated), None)
            if fps is not None and videos.default_seconds * fps > videos.max_frames:
                raise ValueError(
                    f"{name!r} makes clips at {fps} fps: videos.default_seconds ({videos.default_seconds}) at it is "
                    f"{videos.default_seconds * fps} frames, past videos.max_frames ({videos.max_frames})")

    def _clips_from_hosted_apis_or_machines(self) -> None:
        """A model's clips are made by hosted APIs alone or by the pool's own machines alone
        (D340): a job is read and held to its bounds when it is accepted, before any build is
        chosen, and a hosted API's sizes, lengths and frame rate are its own — a job good for one may
        not be for the other, and a hosted API is never a machine's overflow for clips."""
        for name, entry in self.catalog.items():
            clips = [v for v in entry.variants if "video" in v.kinds()]
            if any(v.hosted for v in clips) and not all(v.hosted for v in clips):
                raise ValueError(
                    f"{name!r} has clip builds on hosted APIs and on the pool's own machines; a model's clips "
                    "come from one or the other — give the hosted one a name of its own")
            hosted = sorted({v.engine for v in clips if v.hosted and v.engine is not None})
            if len(hosted) > 1:
                raise ValueError(f"{name!r} has clip builds on {hosted}: a model's clips are asked of one hosted API's "
                                 "kind, whose sizes and lengths its jobs are read against")

    def _clips_given_sound_by_their_own_models(self) -> None:
        """A model that gives a finished clip sound has no other build (D354): a job
        names its source when it is accepted, before any build is chosen, so every build of the
        model it names takes a source clip, or none does — never one the source would be sent to
        that draws a clip from words instead, nor the reverse."""
        for name, entry in self.catalog.items():
            given = [v.video_to_audio for v in entry.variants]
            if any(given) and not all(given):
                raise ValueError(
                    f"{name!r} has a container build of `task: video-to-audio` beside builds that are not: a model "
                    "that gives a finished clip sound has no other build — give the other a name of its own")

    def makes_only_clips(self, model: str, tag: Optional[str] = None) -> bool:
        """Whether a model — by the build `tag` of it, else every build it has — makes clips and serves
        nothing else (D394): its machines run one job at a time, and a latency target says nothing of it."""
        entry = self.catalog.get(model)
        builds = [v for v in entry.variants if tag is None or v.tag == tag] if entry is not None else []
        return bool(builds) and all(
            "video" in v.kinds() and v.kinds() <= {"video", "predict"} for v in builds)

    def video_to_audio(self, name: str) -> bool:
        """Whether a job naming `name` gives a finished clip sound (D354): its builds
        are video-to-audio builds — found as `video_fps` finds a name's builds, a catalogued name's
        own, else the one build a tag names."""
        entry = self.catalog.get(name)
        if entry is not None:
            return bool(entry.variants) and all(v.video_to_audio for v in entry.variants)
        return any(v.video_to_audio for e in self.catalog.values() for v in e.variants if v.tag == name)

    def video_fps(self, name: str) -> int:
        """The frames a second a clip asked of `name` is asked and encoded at (D296): what the
        text-to-video builds a request naming it is served by state, else the pool's `videos.fps`.
        Those builds are found in the order dispatch resolves a name (`Dispatcher.variant_for`):
        a catalogued name's own builds; else the one build a tag names — each build of one tag
        declared alike under every name (`_one_build_one_declaration`), so any copy says it."""
        entry = self.catalog.get(name)
        if entry is not None:
            builds: Iterable[Any] = entry.variants
        else:
            builds = next(([v] for e in self.catalog.values() for v in e.variants if v.tag == name), [])
        for variant in builds:
            if variant.engine == PYTORCH_ENGINE and variant.task == TEXT_TO_VIDEO and variant.fps is not None:
                return variant.fps
        return self.pool.videos.fps

    def _containers_only_where_enabled(self) -> None:
        """A container build runs its image's code on a machine: none is catalogued while
        `containers.enabled` is off (D180), so turning it off cannot leave one running."""
        if self.containers.enabled:
            return
        found = sorted(name for name, entry in self.catalog.items()
                       if any(v.engine == CONTAINER_ENGINE for v in entry.variants))
        if found:
            raise ValueError(
                f"{found} have container builds, and containers are off: set `containers: {{enabled: true}}` "
                "— a container runs its image's own code on the machines that hold it (D180)"
            )

    def trained_build_specs(self, tags: list[str]) -> dict[str, dict[str, Any]]:
        """What the agent is told of each trained model's build it holds (D179, D180): the
        declarations as data, by tag. Empty for every other build, so nothing else changes."""
        found: dict[str, dict[str, Any]] = {}
        wanted = set(tags)
        for entry in self.catalog.values():
            for variant in entry.variants:
                if variant.tag not in wanted or variant.engine not in TRAINED_ENGINES:
                    continue
                said: dict[str, Any] = {"engine": variant.engine}
                if variant.spec is not None:
                    said["spec"] = variant.spec.model_dump(by_alias=True, exclude_none=True)
                if variant.max_batch is not None:
                    said["max_batch"] = variant.max_batch
                if variant.port is not None:
                    said["port"] = variant.port
                if variant.needs is not None:
                    said["needs"] = variant.needs.model_dump(exclude_none=True)
                if variant.weights is not None:
                    said["weights"] = variant.weights_said()
                # A pytorch build's (D216, D292, D338): each sent only where set, so an older
                # agent is sent nothing new for a build that does not use it.
                for key in ("task", "dtype", "variant", "quantized", "decode_in_tiles"):
                    if getattr(variant, key) is not None and variant.engine == PYTORCH_ENGINE:
                        said[key] = getattr(variant, key)
                if variant.memory_in_turns_gb is not None:
                    # What it needs loaded in turns, as the file states it (D290), in bytes as the
                    # pool's own figure is sent; only ever set on a build whose task may be.
                    said["memory_in_turns_bytes"] = variant.memory_in_turns_bytes()
                found[variant.tag] = said
        return found

    def _agent_managed_engines_are_well_placed(self) -> None:
        """An engine whose server the host's agent runs — whisper.cpp (D148) — needs that agent,
        must not be reached in clear text off the machine (its server has no authentication),
        and takes no more workers than it can serve at once."""
        from .engines import EngineNotFound, get_engine

        for host in self.hosts:
            try:
                engine = get_engine(self.engine_of(host))
            except EngineNotFound:
                continue
            if not getattr(engine, "residency_from_agent", False):
                continue
            if host.agent is None:
                raise ValueError(
                    f"host {host.id!r} runs {engine.name}, whose server its agent starts and reports on; "
                    "give the host an `agent` (D148)"
                )
            if not host.agent.manage_models:
                raise ValueError(
                    f"host {host.id!r} runs {engine.name}, whose model only its agent fetches and starts; "
                    "remove `manage_models: false` from its agent (D148)"
                )
            on_demand = sorted(name for name, said in host.model_residency.items() if said == "on_demand")
            if (host.residency != "pinned" or on_demand) and not getattr(engine, "loads_on_request", False):
                raise ValueError(
                    f"host {host.id!r} runs {engine.name}, which serves the one model it was started with "
                    "and cannot load another on first use; remove `residency: on_demand`"
                    + " from " + " and ".join(
                        (["the host"] if host.residency != "pinned" else [])
                        + ([f"{', '.join(on_demand)}'s entry"] if on_demand else [])) + " (D148)"
                )
            transport = host.transport
            if transport.type != "tunnel" and not _is_loopback(transport.base_url or ""):
                raise ValueError(
                    f"host {host.id!r} runs {engine.name}, whose server has no authentication: reach it on "
                    "loopback, or through a `tunnel` from another machine (D148)"
                )
            limit = getattr(engine, "max_workers", None)
            if limit is not None and host.workers > limit:
                raise ValueError(
                    f"host {host.id!r} runs {engine.name}, which serves {limit} request at a time; set `workers: {limit}`"
                )
            # Its builds are its own: a file named for this engine, never a build written for
            # any engine — an engine-less Whisper for vLLM is a repository, not a file.
            for name in self.models_held_by(host):
                entry = self.catalog.get(name)
                variants = entry.variants if entry else [Variant(tag=name)]
                own = [v for v in variants if v.engine == engine.name and set(v.requires) <= set(host.capabilities)]
                if not own:
                    hint = getattr(engine, "build_tag_hint", "") or "a file in a hub repository (`owner/repo/file.bin`) (D148)"
                    raise ValueError(
                        f"host {host.id!r} runs {engine.name} and holds {name!r}, which has no build marked "
                        f"`engine: {engine.name}`: give it one, {hint}"
                    )
        for name, entry in self.catalog.items():
            for variant in entry.variants:
                if variant.engine is None:
                    continue
                try:
                    pattern = getattr(get_engine(variant.engine), "build_tag", None)
                except EngineNotFound:
                    continue
                if pattern is not None and not pattern.match(variant.tag):
                    hint = getattr(get_engine(variant.engine), "build_tag_hint", "") or (
                        "`owner/repo/file.bin` — a hub repository and one `.bin` file at its root (D148)")
                    raise ValueError(
                        f"{name!r}'s build {variant.tag!r} is not one {variant.engine} can fetch: expected {hint}"
                    )


def fetch_hint_of(engine: Any) -> str:
    """What a build of this engine must look like, in words (D211) — said alike by the file's
    refusals and the console: its own hint; else a hub repository where it builds from the hub and
    states no rule of its own; else any build its rule takes."""
    hint = getattr(engine, "build_tag_hint", None)
    if hint:
        return hint
    if getattr(engine, "build_tag", None) is not None:
        return "a build its own rule takes"
    return "a hub repository, owner/name" if getattr(engine, "builds_on_hub", False) else "a build it fetches"


def _profile_mapping(models: "dict[str, str] | list[str]") -> dict[str, str]:
    """A profile as `{model: build}`. A list of names is turned into that mapping when the pool's
    configuration is read (D211); one met before then has no builds yet, so it reads as none."""
    return dict(models) if isinstance(models, dict) else {}


def rented_profile_models(rented: "RentedConfig") -> list[str]:
    """Every model some profile the pool rents holds, in the operator's order, each once."""
    return list(dict.fromkeys(model for models in rented.profiles_rented().values() for model in models))


def load_config(path: str | Path) -> PoolConfig:
    """Read, parse and validate. Raises ConfigError with a message meant for an operator."""
    path = Path(path)
    try:
        raw: Any = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"no configuration file at {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    from . import tls

    # A certificate given when the process started is laid over the file's each time it is read,
    # so the same rules hold for it (D368).
    raw = tls.startup().apply(raw)
    try:
        return PoolConfig.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError, or a ValueError from a validator
        problems = "\n".join(f"  - {line}" for line in operator_lines(exc))
        raise ConfigError(f"{path} is not a usable pool configuration:\n{problems}") from exc


def operator_lines(exc: Exception) -> list[str]:
    """Each problem as one sentence an operator can act on, and where in the file it is.

    Pydantic's own text is written for the programmer: an error count, a type code, the whole
    offending input echoed back, and a link to its documentation — with the one sentence that
    matters somewhere in the middle. Seen in the console, where a refused engine switch showed
    exactly that.
    """
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return [str(exc)]
    lines = []
    for error in errors():
        message = str(error.get("msg", "")).removeprefix("Value error, ")
        where = ".".join(str(part) for part in error.get("loc", ()) if part != "__root__")
        lines.append(f"{where}: {message}" if where else message)
    return lines or [str(exc)]
