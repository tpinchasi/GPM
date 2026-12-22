"""PoolClient / AsyncPoolClient — the "a script calls the pool directly" convenience path.

The primary integration path is `pool_transport()` injected into whatever client library an
app already uses (see `transport.py`). These classes are for scripts and batch drivers that
just want `reply.content` (docs/spec/app-contract.md §4).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import dataclasses
import hashlib
import inspect
import io
import logging
import mimetypes
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Iterable, Optional, Union

import httpx

from .config import env_api_key, env_url, pool_root, tls_context
from .errors import (
    PoolError,
    PoolOptionNotHonoured,
    PoolRequestError,
    PoolUnavailable,
    VideoWaitTimedOut,
)
from .localcache import LocalAnswers
from .retry import RetryPolicy
from .transport import (
    FINAL_503,
    LOCAL,
    ONCE,
    UNSENT_ONLY,
    WITHIN,
    AsyncCachedTransport,
    CachedTransport,
    async_pool_transport,
    pool_transport,
)
from .video_jobs import (
    MAX_POLL_S,
    POLL_S,
    VIDEOS_PATH,
    Pace,
    VideoClip,
    VideoJob,
    clip_from_response,
    job_from_response,
    job_path,
    jobs_from_response,
    made,
    retry_after_s,
    video_id_of,
)

if TYPE_CHECKING:
    from .video import VideoAnswer


def _float_or_none(value: Optional[str]) -> Optional[float]:
    return float(value) if value not in (None, "") else None


@dataclasses.dataclass
class Reply:
    content: str
    served_model: Optional[str]
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    #: What a hosted API's answer cost the app's budget, in dollars (`X-GPM-Cost-USD`); None
    #: for an answer from a machine, which is paid for by the hour.
    cost_usd: Optional[float] = None
    #: Which role of the workload's serving plan, and which source, answered (`X-GPM-Route`):
    #: `steady/rented`, `until_ready/shared`, `when_full/hosted`, ...; None from an older pool.
    route: Optional[str] = None
    #: The model asked for, where the workload's plan let a substitute answer (`X-GPM-Substituted-For`,
    #: D202); None where the model asked for answered.
    substituted_for: Optional[str] = None
    #: Whether the pool gave an answer it had kept for this session rather than asking a host
    #: (`X-GPM-Cache: hit`, D245). False from a pool that keeps none, or where none was kept.
    cached: bool = False
    #: Whether that kept answer was the SDK's own, from this machine's files (`cache_dir=`, D247):
    #: the pool was not asked at all.
    cached_locally: bool = False
    #: Whether the session's own machine answered (`X-GPM-Affinity`, D244): `kept`, `moved` or `new`;
    #: None where the call named no session, or a hosted API answered.
    affinity: Optional[str] = None
    raw: dict = dataclasses.field(default_factory=dict, repr=False)


@dataclasses.dataclass
class Transcript:
    text: str
    segments: Optional[list[dict]] = None  # when the build returns them, as verbose_json does
    language: Optional[str] = None
    served_model: Optional[str] = None
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    cost_usd: Optional[float] = None
    route: Optional[str] = None
    substituted_for: Optional[str] = None
    #: Whether the pool gave an answer it had kept for this session rather than asking a host
    #: (`X-GPM-Cache: hit`, D245). False from a pool that keeps none, or where none was kept.
    cached: bool = False
    #: Whether that kept answer was the SDK's own, from this machine's files (`cache_dir=`, D247):
    #: the pool was not asked at all.
    cached_locally: bool = False
    #: Whether the session's own machine answered (`X-GPM-Affinity`, D244): `kept`, `moved` or `new`;
    #: None where the call named no session, or a hosted API answered.
    affinity: Optional[str] = None
    raw: Union[dict, str] = dataclasses.field(default_factory=dict, repr=False)


@dataclasses.dataclass
class Ranked:
    index: int  # into the documents the call was given
    score: float
    document: Optional[str] = None


class Ranking(list):
    """What `rerank()` returns: the `Ranked` documents, best first, and the facts of the call
    as a `Reply` carries them — the build that ran, where, and how long the request queued.

    It is a list, so code that iterates, indexes or compares it as one works unchanged.
    """

    def __init__(
        self,
        ranked: Iterable[Ranked] = (),
        *,
        served_model: Optional[str] = None,
        host: Optional[str] = None,
        runtime_class: Optional[str] = None,
        wait_s: Optional[float] = None,
        cost_usd: Optional[float] = None,
        route: Optional[str] = None,
        substituted_for: Optional[str] = None,
        cached: bool = False,
        cached_locally: bool = False,
        affinity: Optional[str] = None,
        raw: Optional[dict] = None,
    ):
        super().__init__(ranked)
        self.served_model = served_model
        self.host = host
        self.runtime_class = runtime_class
        self.wait_s = wait_s
        self.cost_usd = cost_usd
        self.route = route
        self.substituted_for = substituted_for
        self.cached = cached
        self.cached_locally = cached_locally
        self.affinity = affinity
        self.raw = raw if raw is not None else {}


@dataclasses.dataclass
class Prediction:
    """What `predict()` returns: a trained model's outputs, as its build declares them (D178), and
    the facts of the call as a `Reply` carries them."""

    outputs: dict
    served_model: Optional[str] = None
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    cost_usd: Optional[float] = None
    #: Which role of the workload's serving plan, and which source, answered (`X-GPM-Route`):
    #: `steady/rented`, `until_ready/shared`, `when_full/hosted`, ...; None from an older pool.
    route: Optional[str] = None
    substituted_for: Optional[str] = None
    #: Whether the pool gave an answer it had kept for this session rather than asking a host
    #: (`X-GPM-Cache: hit`, D245). False from a pool that keeps none, or where none was kept.
    cached: bool = False
    #: Whether that kept answer was the SDK's own, from this machine's files (`cache_dir=`, D247):
    #: the pool was not asked at all.
    cached_locally: bool = False
    #: Whether the session's own machine answered (`X-GPM-Affinity`, D244): `kept`, `moved` or `new`;
    #: None where the call named no session, or a hosted API answered.
    affinity: Optional[str] = None
    raw: dict = dataclasses.field(default_factory=dict, repr=False)

    def __getitem__(self, name: str) -> Any:
        return self.outputs[name]


@dataclasses.dataclass
class Pictures:
    """What `images()` and `edit_image()` return (S21): each picture's bytes, and the facts of the
    call. `links_left` says why any picture is still a link (`raw` holds it), where the pool could
    not fetch it into the answer."""

    pictures: list
    served_model: Optional[str] = None
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    cost_usd: Optional[float] = None
    route: Optional[str] = None
    substituted_for: Optional[str] = None
    #: Whether the pool gave an answer it had kept for this session rather than asking a host
    #: (`X-GPM-Cache: hit`, D245). False from a pool that keeps none, or where none was kept.
    cached: bool = False
    #: Whether that kept answer was the SDK's own, from this machine's files (`cache_dir=`, D247):
    #: the pool was not asked at all.
    cached_locally: bool = False
    #: Whether the session's own machine answered (`X-GPM-Affinity`, D244): `kept`, `moved` or `new`;
    #: None where the call named no session, or a hosted API answered.
    affinity: Optional[str] = None
    links_left: Optional[str] = None
    raw: dict = dataclasses.field(default_factory=dict, repr=False)


@dataclasses.dataclass
class Speech:
    """What `speech()` returns (S21): the audio as the provider made it, and its type."""

    audio: bytes
    content_type: Optional[str] = None
    served_model: Optional[str] = None
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    cost_usd: Optional[float] = None
    route: Optional[str] = None
    substituted_for: Optional[str] = None
    #: Whether the pool gave an answer it had kept for this session rather than asking a host
    #: (`X-GPM-Cache: hit`, D245). False from a pool that keeps none, or where none was kept.
    cached: bool = False
    #: Whether that kept answer was the SDK's own, from this machine's files (`cache_dir=`, D247):
    #: the pool was not asked at all.
    cached_locally: bool = False
    #: Whether the session's own machine answered (`X-GPM-Affinity`, D244): `kept`, `moved` or `new`;
    #: None where the call named no session, or a hosted API answered.
    affinity: Optional[str] = None


@dataclasses.dataclass
class Sound:
    """What `sound()` returns (S29, D346): a sound made from words — its bytes and type — and
    what the pool said of it: its length, rate and channels, and the seed it was drawn from where
    the call named none, so a sound liked can be asked again."""

    audio: bytes
    content_type: Optional[str] = None
    #: The sound's length, in seconds (`X-GPM-Seconds`).
    seconds: Optional[float] = None
    #: The samples a second it is at (`X-GPM-Sample-Rate`).
    sample_rate: Optional[int] = None
    #: One or two (`X-GPM-Channels`).
    channels: Optional[int] = None
    #: The seed it was drawn from, where the call named none (`X-GPM-Seed`); else the one named.
    seed: Optional[int] = None
    served_model: Optional[str] = None
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    cost_usd: Optional[float] = None
    route: Optional[str] = None
    substituted_for: Optional[str] = None
    cached: bool = False
    cached_locally: bool = False
    affinity: Optional[str] = None


@dataclasses.dataclass
class Enhanced:
    """What `enhance()` returns (S29): a recording made cleaner — its bytes and type, the same
    length as the one sent, in one channel — and what the pool said of it. Kept nowhere: neither
    the pool nor this client's cache holds it."""

    audio: bytes
    content_type: Optional[str] = None
    #: Its length, in seconds (`X-GPM-Seconds`).
    seconds: Optional[float] = None
    #: The samples a second it is at (`X-GPM-Sample-Rate`).
    sample_rate: Optional[int] = None
    #: Always one (`X-GPM-Channels`): a two-channel recording is mixed to one first.
    channels: Optional[int] = None
    served_model: Optional[str] = None
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    cost_usd: Optional[float] = None
    route: Optional[str] = None
    substituted_for: Optional[str] = None
    cached: bool = False
    cached_locally: bool = False
    affinity: Optional[str] = None


@dataclasses.dataclass
class ReadAs:
    """What `read_as()` returns (D280): how the pool's speech reads a text aloud — `text`, what the
    speech model is handed (Hebrew in Latin letters with no stress mark, where the build has its
    Hebrew step: D291; any other text as sent) — and whether the Hebrew step read it. No speech is made."""

    text: str
    hebrew: bool
    #: The text as sent.
    input: str
    served_model: Optional[str] = None
    host: Optional[str] = None
    runtime_class: Optional[str] = None
    wait_s: Optional[float] = None
    cost_usd: Optional[float] = None
    route: Optional[str] = None
    substituted_for: Optional[str] = None
    cached: bool = False
    cached_locally: bool = False
    affinity: Optional[str] = None


#: The two request shapes a pool can speak, and where each keeps its paths and its answer.
#:
#: `openai` is what both shipped engines serve, so it is what these convenience methods use by
#: default: the same call reaches a pool of Ollama hosts and a pool of vLLM hosts unchanged
#: (D89). `ollama` is that engine's own API, kept for callers written against it — the pool
#: still passes those paths through untouched.
DIALECTS = {
    "openai": {"chat": "/v1/chat/completions", "embed": "/v1/embeddings"},
    "ollama": {"chat": "/api/chat", "embed": "/api/embed"},
}

#: Transcription and ranking have one path each, OpenAI's, whichever shape the client was made
#: for: Ollama serves neither, and the engines that do answer only there (D142).
_TRANSCRIBE_PATH = "/v1/audio/transcriptions"
_RERANK_PATH = "/v1/rerank"
#: A trained model's one path (D178).
_PREDICT_PATH = "/v1/predict"
#: Pictures made and edited, text spoken, and a live voice session (S21).
_IMAGES_PATH = "/v1/images/generations"
_EDIT_PATH = "/v1/images/edits"
_SPEECH_PATH = "/v1/audio/speech"
#: Sound that is not speech, made from words (S29): the pool's own path.
_SOUND_PATH = "/v1/audio/generations"
#: A recording made cleaner (S29): the pool's own path, a form as transcription's.
_ENHANCE_PATH = "/v1/audio/enhancements"
_CUTOUT_PATH = "/v1/images/cutout"
#: What a cutout may answer: the picture with its mask as the alpha, or the mask alone.
_CUTOUT_OUTPUTS = ("rgba", "mask")
_REALTIME_PATH = "/v1/realtime"

#: Transcription formats answered as plain text rather than JSON.
_TEXT_FORMATS = frozenset({"text", "srt", "vtt"})

#: A path, bytes, or a file object opened in binary mode.
Source = Union[str, os.PathLike, bytes, BinaryIO]


def _content_of(data: dict) -> str:
    """The generated text, in whichever shape answered.

    Read rather than translated: the SDK understands both replies, and the pool never rewrites
    one into the other — that is the passthrough rule the contract rests on.
    """
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
            if isinstance(first.get("text"), str):
                return first["text"]
    message = data.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    return data.get("response", "") if isinstance(data.get("response"), str) else ""


def _embeddings_of(data: dict) -> list[list[float]]:
    if isinstance(data.get("embeddings"), list):
        return data["embeddings"]
    rows = data.get("data")
    if isinstance(rows, list):
        return [row["embedding"] for row in rows if isinstance(row, dict) and "embedding" in row]
    return []


def _schema_field(api: str) -> str:
    """What a structured-output request is called in each dialect.

    Only the *field name* differs; the schema itself is passed through as the caller wrote it.
    Naming it here keeps the two dialects in one place rather than scattering an `if` through
    every call.
    """
    return "response_format" if api == "openai" else "format"


def _facts(response: httpx.Response, model: Optional[str] = None) -> dict[str, Any]:
    """What the pool's headers say about a call: the build that ran, where, and how long the
    request waited for a worker — so queue time is never mistaken for generation time."""
    return {
        "served_model": response.headers.get("X-GPM-Served-Model", model),
        "host": response.headers.get("X-GPM-Host"),
        "runtime_class": response.headers.get("X-GPM-Runtime-Class"),
        "wait_s": _float_or_none(response.headers.get("X-GPM-Wait-S")),
        "cost_usd": _float_or_none(response.headers.get("X-GPM-Cost-USD")),
        "route": response.headers.get("X-GPM-Route"),
        "substituted_for": response.headers.get("X-GPM-Substituted-For"),
        "cached": response.headers.get("X-GPM-Cache") in ("hit", LOCAL),
        "cached_locally": response.headers.get("X-GPM-Cache") == LOCAL,
        "affinity": response.headers.get("X-GPM-Affinity"),
    }


def _reply_from_response(response: httpx.Response) -> Reply:
    data = response.json()
    return Reply(content=_content_of(data), raw=data, **_facts(response, data.get("model")))


def _read_source(source: Source) -> tuple[Optional[str], bytes]:
    """The bytes of a path, bytes or a binary file object, and its file name when it has one.

    Read whole into memory: the pool takes media only inside the request, and the transport
    resends the same bytes when it retries.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        return None, bytes(source)
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        return path.name, path.read_bytes()
    data = source.read()
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("a file object must be opened in binary mode ('rb')")
    name = getattr(source, "name", None)
    return (os.path.basename(name) if isinstance(name, str) and name else None), bytes(data)


_PICTURE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def _sniff_picture(data: bytes) -> Optional[str]:
    """The picture type a file's first bytes announce, for the formats engines commonly read."""
    for signature, mime in _PICTURE_SIGNATURES:
        if data.startswith(signature):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def image_part(source: Source, mime: Optional[str] = None) -> dict:
    """A chat content part carrying a picture inline, as a `data:` URL.

    The pool takes a picture only inside the request — a link is refused `400 media_not_inline`
    rather than have a GPU host fetch it — and this is the way not to get that wrong. The type
    is `mime` when given, else guessed from the file name, else read from the picture's first
    bytes; a picture whose type none of those tells is refused here, not sent.
    """
    name, data = _read_source(source)
    if mime is None and name:
        guessed = mimetypes.guess_type(name)[0]
        mime = guessed if guessed and guessed.startswith("image/") else None
    mime = mime or _sniff_picture(data)
    if mime is None:
        what = repr(name) if name else "the given bytes"
        raise ValueError(
            f"cannot tell what kind of picture {what} is: name its type, "
            "e.g. image_part(..., mime='image/png')"
        )
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _upload_name(name: str) -> str:
    """A file name the pool can read: `\\`, `"` and control characters become `_`.

    The pool reads an upload's quoted file name with no escapes and refuses a backslash, since
    form parsers disagree on what one means (D144) — and httpx writes `\\` as `\\\\` and `"` as
    `%22`. The name is only a label; the recording's bytes are sent as they are.
    """
    return "".join(
        "_" if c in ('\\', '"') or unicodedata.category(c) == "Cc" else c for c in name
    )


def _transcription_upload(model: str, file: Source, **options: Any) -> dict[str, Any]:
    """The form a transcription is posted as: `model` and each option given as fields, and the
    recording as a file — held in memory, so a retry sends it again intact."""
    name, data = _read_source(file)
    fields = {"model": model}
    fields.update({key: value for key, value in options.items() if value is not None})
    return {"data": fields, "files": {"file": (_upload_name(name) if name else "audio", data)}}


#: How long, at least, `transcribe()` waits for a recording's text once it is sent (D144), where the
#: pool says nothing of how long it waits for the model's whole answer (a pool before D321). The
#: SDK's clock also runs while the request queues in the pool, so it has to be well above the
#: pool's, or the SDK gives up first and never hears the pool's answer.
_TRANSCRIBE_READ_TIMEOUT_S = 900.0


def _transcribe_timeout(current: httpx.Timeout, read_timeout_s: Optional[float]) -> httpx.Timeout:
    """The client's timeouts for one transcription: the read time `read_timeout_s` where given;
    else the longer of the client's own and `_TRANSCRIBE_READ_TIMEOUT_S` — never shortened, so
    a client widened to the pool's published budget keeps it."""
    if read_timeout_s is not None:
        read: Optional[float] = read_timeout_s
    elif current.read is None:
        read = None  # the client was told to wait indefinitely
    else:
        read = max(current.read, _TRANSCRIBE_READ_TIMEOUT_S)
    return httpx.Timeout(connect=current.connect, read=read, write=current.write, pool=current.pool)


def _transcript_from_response(
    response: httpx.Response, response_format: Optional[str]
) -> Transcript:
    if response_format in _TEXT_FORMATS:
        return Transcript(text=response.text, raw=response.text, **_facts(response))
    data = response.json()
    text, segments, language = data.get("text"), data.get("segments"), data.get("language")
    return Transcript(
        text=text if isinstance(text, str) else "",
        segments=segments if isinstance(segments, list) else None,
        language=language if isinstance(language, str) else None,
        raw=data,
        **_facts(response),
    )


def _rerank_body(
    model: str, query: str, documents: list[str], top_n: Optional[int]
) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "query": query, "documents": list(documents)}
    if top_n is not None:
        body["top_n"] = top_n
    return body


def _ranking_from_response(response: httpx.Response) -> Ranking:
    data = response.json()
    return Ranking(_ranked_of(data), raw=data, **_facts(response, data.get("model")))


def _predict_body(model: str, inputs: dict) -> dict:
    """Bytes — a picture — travel as base64 text, as the pool reads them (D178); a link never does."""
    if not isinstance(inputs, dict):
        raise TypeError("inputs is a dict of the model's input names to their values")
    sent = {name: base64.b64encode(bytes(value)).decode("ascii") if isinstance(value, (bytes, bytearray)) else value
            for name, value in inputs.items()}
    return {"model": model, "inputs": sent}


def _prediction_from_response(response: httpx.Response) -> Prediction:
    data = response.json()
    return Prediction(outputs=dict(data.get("outputs") or {}), raw=data, **_facts(response, data.get("model")))


#: What an app says of the pool's answer cache on one call (`X-GPM-Cache`, D245).
CACHE_USE, CACHE_OFF = "use", "off"


def _checked(waiting: Any, retry_policy: Any, verify: Any, kind: Any) -> Any:
    """The waiting transport, over a connection that checks the pool's certificate against a CA of
    the caller's (`verify`, or `GPM_CA_FILE`) where one is given — else over httpx's own."""
    context = tls_context(verify)
    return waiting(retry_policy) if context is None else waiting(retry_policy, kind(verify=context))


def _over(transport: Any, cache_dir: Any, ttl_s: float, max_mb: float, cached: Any) -> Any:
    """A transport the caller gave, with answers kept on this machine over it where a directory is named."""
    return transport if cache_dir is None else cached(transport, LocalAnswers(cache_dir, ttl_s=ttl_s, max_mb=max_mb))


def _cache_header(cache: Optional[str]) -> dict[str, str]:
    """`cache="use"`: keep this call's answer for its session though its kind is not kept by
    itself — a chat answer the app knows to be the same each time. `cache="off"`: keep nothing of
    this call, and give it nothing kept. None: as the pool keeps by itself."""
    if cache is None:
        return {}
    if cache not in (CACHE_USE, CACHE_OFF):
        raise ValueError(f'cache is "{CACHE_USE}", "{CACHE_OFF}" or left out, not {cache!r}')
    return {"X-GPM-Cache": cache}


#: What `X-GPM-Tag` may carry (D370): checked here as the pool checks it, so a bad tag
#: fails before anything is sent.
_TAG = re.compile(r"[A-Za-z0-9._:=@-]{1,64}")


def _tag_header(tag: Optional[str]) -> dict[str, str]:
    """`tag="tenant=42"`: what the app attributes this call to — one of its own customers, say
    (D370). The pool keeps it on the call's log row, a video job's charges included, and
    groups stats and spending by it; it never changes where the call is served, what is kept
    for it or what it may spend. 1 to 64 characters of letters, digits and `. _ : = @ -`."""
    if tag is None:
        return {}
    if not isinstance(tag, str) or not _TAG.fullmatch(tag):
        raise ValueError(f"tag is 1 to 64 characters of letters, digits and . _ : = @ -, not {tag!r}")
    return {"X-GPM-Tag": tag}


def _client_ref(client_ref: Optional[str]) -> Optional[str]:
    """A video job's `client_ref` (D387), held to the tag's rule here, as the pool holds it, so a
    bad one fails before anything is sent."""
    if client_ref is not None and (not isinstance(client_ref, str) or not _TAG.fullmatch(client_ref)):
        raise ValueError(f"client_ref is 1 to 64 characters of letters, digits and . _ : = @ -, not {client_ref!r}")
    return client_ref


def _list_params(client_ref: Optional[str]) -> dict[str, Any]:
    """What `list_videos()` asks: with `client_ref`, only the job carrying it (D387)."""
    return {} if _client_ref(client_ref) is None else {"params": {"client_ref": client_ref}}


def _carrying(jobs: list[VideoJob], client_ref: Optional[str]) -> list[VideoJob]:
    """`list_videos(client_ref=)`'s jobs, kept to those carrying it here as well: a pool older than
    gpm-server 0.163.0 reads no filter and would list every job of the key."""
    return jobs if client_ref is None else [job for job in jobs if job.client_ref == client_ref]


def _one_or_many(images: Any) -> list:
    """`images` as a list of pictures: one picture given alone — bytes of any kind, a path, an
    open file — is a list of one, never read as a list of its own bytes or characters."""
    if isinstance(images, (bytes, bytearray, memoryview, str, Path)) or hasattr(images, "read"):
        return [images]
    return list(images)


def _bytes_of(picture: Any) -> bytes:
    """A picture's bytes: a path's file, an open file's content, or the bytes. An open file that
    can be put back where it was, is — so that reading it here does not leave it at its end for
    whoever reads it next."""
    if isinstance(picture, (str, Path)):
        return Path(picture).read_bytes()
    if hasattr(picture, "read"):
        seekable = hasattr(picture, "seek") and hasattr(picture, "tell")
        at = picture.tell() if seekable else None
        data = picture.read()
        if at is not None:
            picture.seek(at)
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("a picture's file must be opened in binary mode ('rb')")
        return bytes(data)
    if isinstance(picture, (bytes, bytearray, memoryview)):
        return bytes(picture)
    raise TypeError(f"a picture is bytes, a path or an open binary file, not {type(picture).__name__}")


def picture_seed(prompt: str, images: Iterable[Any] = (), variation: int = 0) -> int:
    """The seed a repeatable picture is drawn from: a number worked out from what is asked — the
    words, the pictures it is drawn from, and which variation of it — and from nothing else. The
    same request therefore has the same seed wherever and whenever it is made, with nothing to
    remember; another variation number is another picture of the same request, as repeatable."""
    if isinstance(variation, bool) or not isinstance(variation, int) or not 0 <= variation < 2**32:
        raise ValueError("variation is a whole number, 0 or more")
    digest = hashlib.sha256(b"gpm repeatable picture v1\0")
    said = prompt.encode("utf-8", "surrogateescape")
    digest.update(len(said).to_bytes(8, "big") + said + variation.to_bytes(8, "big"))
    for picture in _one_or_many(images):
        digest.update(hashlib.sha256(_bytes_of(picture)).digest())
    return int.from_bytes(digest.digest()[:8], "big") & (2**63 - 1)


def _repeatable(extra: dict, prompt: str, images: Iterable[Any], repeatable: bool, variation: int) -> tuple[dict, list]:
    """`extra` with the seed of a repeatable picture, and the pictures as they are sent: an open
    file as its bytes — read once, here — and a path still a path, so that it is sent under the
    type its name says. A seed of the caller's own is the caller's: the two are not both said."""
    pictures = [_bytes_of(picture) if hasattr(picture, "read") or isinstance(picture, memoryview) else picture
                for picture in _one_or_many(images)]
    for picture in pictures:
        if not isinstance(picture, (bytes, bytearray, str, Path)):
            raise TypeError(f"a picture is bytes, a path or an open binary file, not {type(picture).__name__}")
    if not repeatable:
        if variation:
            raise ValueError("variation is of a repeatable picture: say repeatable=True")
        return extra, pictures
    if "seed" in extra:
        raise ValueError("repeatable=True works the seed out from the request; give `seed` or `repeatable`, not both")
    return {**extra, "seed": picture_seed(prompt, pictures, variation)}, pictures


def _images_body(model: str, prompt: str, n: int, size: Optional[str], extra: dict) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "prompt": prompt, "n": n, **extra}
    if size is not None:
        body["size"] = size
    return body


def _data_url(picture: Union[bytes, bytearray, str, Path]) -> str:
    """A picture sent inside the request, as the pool takes it (S21): never a link."""
    if isinstance(picture, (str, Path)):
        kind = mimetypes.guess_type(str(picture))[0] or "image/png"
        picture = Path(picture).read_bytes()
    elif hasattr(picture, "read"):
        return _data_url(picture.read())
    else:
        head = bytes(picture[:12])
        kind = ("image/jpeg" if head.startswith(b"\xff\xd8") else
                "image/webp" if head[:4] == b"RIFF" and head[8:12] == b"WEBP" else "image/png")
    return f"data:{kind};base64," + base64.b64encode(bytes(picture)).decode("ascii")


def _edit_body(model: str, prompt: str, images: Iterable[Any], mask: Any, n: int, size: Optional[str],
               extra: dict) -> dict[str, Any]:
    body = _images_body(model, prompt, n, size, extra)
    if isinstance(images, (bytes, bytearray, str, Path)) or hasattr(images, "read"):
        images = [images]  # one picture, not a list of its bytes or lines
    body["images"] = [{"image_url": _data_url(picture)} for picture in images]
    if mask is not None:
        body["mask"] = {"image_url": _data_url(mask)}
    return body


def _pictures_from_response(response: httpx.Response) -> Pictures:
    response.raise_for_status()
    data = response.json()
    pictures = [base64.b64decode(item["b64_json"]) for item in data.get("data") or []
                if isinstance(item, dict) and isinstance(item.get("b64_json"), str)]
    return Pictures(pictures=pictures, links_left=response.headers.get("X-GPM-Picture-Links"), raw=data,
                    **_facts(response, data.get("model")))


def _speech_from_response(response: httpx.Response) -> Speech:
    response.raise_for_status()
    return Speech(audio=response.content, content_type=response.headers.get("content-type"), **_facts(response))


def _said(response: httpx.Response, name: str, kind: type) -> Any:
    value = response.headers.get(name)
    try:
        return kind(value) if value is not None else None
    except ValueError:
        return None


def _sound_from_response(response: httpx.Response, seed: Optional[int]) -> Sound:
    response.raise_for_status()
    said_seed = _said(response, "X-GPM-Seed", int)
    return Sound(audio=response.content, content_type=response.headers.get("content-type"),
                 seconds=_said(response, "X-GPM-Seconds", float), sample_rate=_said(response, "X-GPM-Sample-Rate", int),
                 channels=_said(response, "X-GPM-Channels", int), seed=seed if seed is not None else said_seed,
                 **_facts(response))


def _enhanced_from_response(response: httpx.Response) -> Enhanced:
    response.raise_for_status()
    return Enhanced(audio=response.content, content_type=response.headers.get("content-type"),
                    seconds=_said(response, "X-GPM-Seconds", float),
                    sample_rate=_said(response, "X-GPM-Sample-Rate", int),
                    channels=_said(response, "X-GPM-Channels", int), **_facts(response))


def _cutout_upload(model: str, image: bytes, output: str) -> dict[str, Any]:
    """The form a cutout is posted as: `model` and `output` as fields, and the picture as a file —
    held in memory, so a retry sends it again intact."""
    if not isinstance(image, (bytes, bytearray)):
        raise TypeError("cutout() takes the picture's own bytes (PNG, JPEG or WebP)")
    if output not in _CUTOUT_OUTPUTS:
        raise ValueError(f"output is one of {', '.join(_CUTOUT_OUTPUTS)}")
    return {"data": {"model": model, "output": output}, "files": {"image": ("picture", bytes(image))}}


def _cutout_from_response(response: httpx.Response) -> bytes:
    response.raise_for_status()
    return response.content


def _named(data: bytes, name: Optional[str]) -> BinaryIO:
    """Bytes as a file object called `name`, so an upload made from them keeps its label."""
    held = io.BytesIO(data)
    if name:
        held.name = name
    return held


def _cleaned_name(name: Optional[str]) -> str:
    """The file name a cleaned recording is sent on to transcription under: the one it was sent
    as, ending in `.wav`, which is what the chain asks the cleaning for."""
    stem = os.path.splitext(os.path.basename(name))[0] if name else ""
    return f"{stem or 'audio'}.wav"


def _sound_body(model: str, prompt: str, seconds: Optional[float], format: Optional[str], seed: Optional[int],
                negative_prompt: Optional[str], steps: Optional[int], guidance: Optional[float],
                extra: dict) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "prompt": prompt, **extra}
    for name, value in (("seconds", seconds), ("response_format", format), ("seed", seed),
                        ("negative_prompt", negative_prompt), ("steps", steps), ("guidance", guidance)):
        if value is not None:
            body[name] = value
    return body


def _read_as_from_response(response: httpx.Response) -> ReadAs:
    response.raise_for_status()
    data = response.json()
    return ReadAs(text=data["read_as"], hebrew=bool(data.get("hebrew")), input=data.get("input", ""),
                  **_facts(response))


def _read_as_body(model: str, text: str, voice: Optional[str], extra: dict) -> dict[str, Any]:
    return {"model": model, "input": text, **({"voice": voice} if voice is not None else {}), **extra,
            "read_as": True}


def _speech_body(model: str, text: str, voice: str, format: str, speed: Optional[float], extra: dict) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "input": text, "voice": voice, "response_format": format, **extra}
    if speed is not None:
        body["speed"] = speed
    return body


def _realtime(base_url: str, api_key: Optional[str], model: str) -> tuple[str, dict[str, str]]:
    from urllib.parse import urlencode

    url = str(base_url).rstrip("/")
    url = "wss://" + url[len("https://"):] if url.startswith("https://") else "ws://" + url[len("http://"):]
    return f"{url}{_REALTIME_PATH}?{urlencode({'model': model})}", (
        {"Authorization": f"Bearer {api_key}"} if api_key else {})


#: The picture formats a video job takes, by their first bytes (D256, D284).
_JOB_PICTURES = frozenset({"image/png", "image/jpeg", "image/webp"})

#: A video job, or its id.
VideoRef = Union[str, VideoJob]


def _data_address(address: str, field: str) -> bytes:
    """The bytes a `data:` address carries, base64 as a picture's always is."""
    head, comma, payload = address.partition(",")
    if not comma or not head.lower().endswith(";base64"):
        raise ValueError(f"{field}: a picture's data: address is base64 (data:image/png;base64,...)")
    try:
        return base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"{field}: its data: address is not base64") from None


def _job_picture(picture: Any, field: str) -> str:
    """A picture a clip is made from, as the `data:` address the pool takes it in: read here — a
    path, bytes, an open binary file, or a `data:` address already — and named by its own first
    bytes, as the pool reads it, whatever an address named it. A picture of another kind is refused
    here, before anything is sent."""
    if isinstance(picture, str) and picture[:5].lower() == "data:":
        data = _data_address(picture, field)
    else:
        data = _bytes_of(picture)
    kind = _sniff_picture(data)
    if kind not in _JOB_PICTURES:
        raise ValueError(f"{field} is a PNG, JPEG or WebP picture")
    return f"data:{kind};base64," + base64.b64encode(data).decode("ascii")


def _video_body(model: str, prompt: Optional[str], *, seconds: Optional[int], size: Optional[str],
                input_reference: Any, reference_images: Any, seed: Optional[int], negative_prompt: Optional[str],
                steps: Optional[int], guidance: Optional[float], source_video: Any = None,
                sound: Optional[bool] = None, client_ref: Optional[str] = None) -> dict[str, Any]:
    """A job's request as JSON (D256): what is not given is left out — the pool's own default, or
    the build's — and every picture goes inside it, never as a link. A finished clip to give sound
    is named by its job (`source_video`, D354), never sent: the pool holds it. `sound`
    (D376) is sent only where it is given, as JSON's true or false; `client_ref` (D387) only where
    it is given, held to its rule first."""
    if prompt is None and source_video is None:
        raise TypeError("create_video needs a prompt, unless it names a finished clip to give sound (source_video)")
    if sound is not None and not isinstance(sound, bool):
        raise TypeError("sound is True, False or None")
    body: dict[str, Any] = {"model": model}
    if prompt is not None:
        body["prompt"] = prompt
    if source_video is not None:
        body["source_video"] = video_id_of(source_video)
    if sound is not None:
        body["sound"] = sound
    if _client_ref(client_ref) is not None:
        body["client_ref"] = client_ref
    for name, value in (("seconds", seconds), ("size", size), ("seed", seed), ("negative_prompt", negative_prompt),
                        ("steps", steps), ("guidance", guidance)):
        if value is not None:
            body[name] = value
    if input_reference is not None:
        body["input_reference"] = _job_picture(input_reference, "input_reference")
    if reference_images is not None:
        pictures = _one_or_many(reference_images)
        if pictures:
            body["reference_images"] = [_job_picture(picture, f"reference_images[{at}]")
                                        for at, picture in enumerate(pictures)]
    return body


def _job_options_honoured(options: dict[str, str]) -> None:
    """A video job runs where the pool's job runner puts it, and the runner reads no request option
    in this release: a client made to keep its requests off hosted APIs or rented machines
    (`keep_on`) starts none, rather than have one travel as if it had not asked."""
    if options.get("keep_on") not in (None, "any"):
        raise PoolOptionNotHonoured(
            f"this client was made with keep_on={options['keep_on']!r}, and a video job runs where the pool's job "
            "runner puts it, which reads no request option in this release; the job was not started. Use a "
            "client made without keep_on to start one")


def _look_bounds(pace: Pace) -> dict[str, Any]:
    """What a look at a job is sent with: under a deadline, the whole look — the transport's waits
    and retries, each attempt's own time — bounded to the time left (`WITHIN`)."""
    left = pace.left()
    return {} if left is None else {"extensions": {WITHIN: left}}


def _ran_out(error: PoolError, pace: Pace) -> bool:
    """Whether a look that failed failed for the deadline: the pool did not answer it, or could not
    be reached, before the deadline came. One it refused for good is its own error."""
    if not pace.passed():
        return False
    if isinstance(error, PoolUnavailable):
        return not error.final and error.reason not in FINAL_503
    return isinstance(error, PoolRequestError) and error.reason == "read_timeout"


def _ranked_of(data: dict) -> list[Ranked]:
    """The ranking, best first, whatever order the engine listed it in."""
    ranked = []
    for row in data.get("results") or []:
        document = row.get("document")
        if isinstance(document, dict):
            document = document.get("text")
        ranked.append(
            Ranked(
                index=int(row["index"]),
                score=float(row["relevance_score"]),
                document=document if isinstance(document, str) else None,
            )
        )
    ranked.sort(key=lambda r: r.score, reverse=True)
    return ranked


# Time-to-first-byte default from docs/spec/app-contract.md §5. Non-streaming calls use this
# to bound the whole response, since "first byte" is the whole body for them.
_DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=300.0, write=300.0, pool=300.0)


def _budget_from_status(data: dict, current: httpx.Timeout) -> Optional[httpx.Timeout]:
    """The pool's published time-to-first-byte, when it asks for more than we allow.

    A pool that holds responses from hosts that can be taken away (D62) turns "time to first
    byte" into the whole generation, so a budget sized for a streamed first token is too short
    there. The pool publishes what it expects; this adopts it, and never shortens anything.
    """
    published = (data.get("limits") or {}).get("client_time_to_first_byte_s")
    if not isinstance(published, (int, float)):
        return None
    if current.read is not None and current.read >= published:
        return None
    return httpx.Timeout(
        connect=current.connect, read=float(published), write=current.write, pool=current.pool
    )


#: Added to a model's wait as the pool publishes it (D321), besides the pool's queue limit — this
#: client's clock runs while a request queues — so the pool's own answer, `504` included, arrives
#: before this client gives up.
_WAIT_MARGIN_S = 30.0
#: How long what the pool said of its waits is used before it is read again: it learns them as
#: models answer, and an app's client may live for days.
_WAITS_FRESH_S = 600.0
#: The look at the pool's status before an answer: short, and never waited out or retried (`ONCE`).
_STATUS_LOOK = httpx.Timeout(10.0)


def _whole_answer_waits(data: Any) -> Optional[dict[str, float]]:
    """What the pool says it waits for each model's whole answer (D321), as this client's read time
    for it: the pool's wait, its queue limit and `_WAIT_MARGIN_S`. None from a pool that says
    nothing of it — one before D321 — whose calls keep the client's own timeouts."""
    limits = data.get("limits") if isinstance(data, dict) else None
    waits = limits.get("whole_answer_wait_s") if isinstance(limits, dict) else None
    if not isinstance(waits, dict):
        return None

    def seconds(value: Any) -> Optional[float]:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None

    queue = seconds(limits.get("queue_timeout_s")) or 0.0
    return {model: wait + queue + _WAIT_MARGIN_S for model, wait in
            ((model, seconds(value)) for model, value in waits.items()) if isinstance(model, str) and wait}


def _wider_for(current: httpx.Timeout, waits: Optional[dict[str, float]], model: str) -> Optional[httpx.Timeout]:
    """The client's timeouts for one whole answer of `model`: the longer of its read time — the
    first-byte wait it has — and what the pool waits for that model (D321); never shorter. A model
    the pool names no wait for takes the longest it names: it may be one of their builds, named by
    its tag. None where nothing changes — a pool that says nothing, a client that waits for ever."""
    if not waits or current.read is None:
        return None
    wait = waits.get(model, max(waits.values()))
    if current.read >= wait:
        return None
    return httpx.Timeout(connect=current.connect, read=wait, write=current.write, pool=current.pool)


def _status_of(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _status_body(response: httpx.Response) -> dict[str, Any]:
    """The pool's status, as `status()` returns it: one JSON object, or `PoolRequestError` saying
    what came instead — an answer from something that is not a pool, say."""
    data = _status_of(response)
    if not isinstance(data, dict):
        raise PoolRequestError(response.status_code, reason="not_a_status",
                               detail="GET /pool/status did not answer with one JSON object")
    return data


#: A request's options and their values (S19, D201; app contract §2): what a call may send.
OPTIONS = {"priority": ("interactive", "batch"), "keep_on": ("no_hosted", "owned", "any")}
_OPTION_HEADERS = {"priority": "X-GPM-Priority", "keep_on": "X-GPM-Keep-On", "substitute": "X-GPM-Substitute"}


class _SubstitutionNotice:
    """Says once per client, in its log, that a substitute model answered (D202): an app reading
    neither `X-GPM-Substituted-For` nor `reply.substituted_for` still has a trace of it."""

    def __init__(self) -> None:
        self.said = False

    def seen(self, response: httpx.Response) -> None:
        asked = response.headers.get("X-GPM-Substituted-For")
        if asked and not self.said:
            self.said = True
            logging.getLogger("gpm_client").warning(
                "a substitute model answered a request for %r (%s): the workload's serving plan allows it; "
                "send substitute=False on a call to refuse it", asked, response.headers.get("X-GPM-Served-Model"))

    async def seen_async(self, response: httpx.Response) -> None:
        self.seen(response)


def _options(priority: Optional[str], keep_on: Optional[str], substitute: Optional[bool] = None) -> dict[str, str]:
    """The options given, checked here so a misspelt one fails before anything is sent.
    `substitute=False` refuses the substitute model a workload's plan may name (D202)."""
    given = {}
    if substitute is not None:
        if not isinstance(substitute, bool):
            raise ValueError(f"substitute is True or False, not {substitute!r}")
        if not substitute:
            given["substitute"] = "never"
    for option, value in (("priority", priority), ("keep_on", keep_on)):
        if value is None:
            continue
        if value not in OPTIONS[option]:
            raise ValueError(f"{option} is {', '.join(OPTIONS[option][:-1])} or {OPTIONS[option][-1]}, not {value!r}")
        given[option] = value
    return given


def _honoured_by(response: httpx.Response) -> dict:
    """The options a pool lists in its status; none from a pool older than them."""
    try:
        data = response.json()
    except ValueError:
        return {}
    options = data.get("options") if isinstance(data, dict) else None
    return options if isinstance(options, dict) else {}


def _option_headers(options: dict[str, str], honoured: dict) -> dict[str, str]:
    """The headers for `options`, refusing one the pool does not list: an older pool would
    ignore it, and a request meant to stay off hosted APIs must not travel as if it had not
    asked."""
    headers = {}
    for option, value in options.items():
        if value not in (honoured.get(option) or ()):
            raise PoolOptionNotHonoured(f"this pool does not honour {_OPTION_HEADERS[option]}: {value}; it lists no "
                                        "such option in its status, so the request was not sent")
        headers[_OPTION_HEADERS[option]] = value
    return headers


class PoolClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        retry_policy: Optional[RetryPolicy] = None,
        transport: Optional[httpx.BaseTransport] = None,
        timeout: httpx.Timeout = _DEFAULT_TIMEOUT,
        api: str = "openai",
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None,
        cache_dir: Union[str, os.PathLike, None] = None,
        cache_ttl_s: float = 4 * 3600.0,
        cache_max_mb: float = 512.0,
        verify: Any = None,
    ):
        if api not in DIALECTS:
            raise ValueError(f"api must be one of {sorted(DIALECTS)}, not {api!r}")
        if transport is not None and verify is not None:
            raise ValueError("verify is for the client's own connection: a transport given checks the "
                             "pool's certificate itself (an httpx transport made with verify=...)")
        #: The request options every call sends unless it says otherwise (S19, D201).
        self._options = _options(priority, keep_on, substitute)
        #: The options the pool says it honours, read from its status the first time one is sent.
        self._honoured: Optional[dict] = None
        self.base_url = pool_root(base_url or env_url())
        self.api_key = api_key or env_api_key()
        self._paths = DIALECTS[api]
        self._api = api
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._substitution = _SubstitutionNotice()
        #: What the pool waits for each model's whole answer, as this client's read time for it, and
        #: when that was read (D321); None until read, or from a pool that says nothing of it.
        self._waits: Optional[dict[str, float]] = None
        self._waits_read_at: Optional[float] = None
        #: Calls that find the waits stale while one look is out wait for it rather than go unwidened.
        self._waits_lock = threading.Lock()
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            # Where a directory is named, answers are kept on this machine over the transport —
            # the pool's waiting one, or the caller's own — and given again without asking (D247).
            transport=_over(transport or _checked(pool_transport, retry_policy, verify, httpx.HTTPTransport),
                            cache_dir, cache_ttl_s, cache_max_mb, CachedTransport),
            timeout=timeout,
            event_hooks={"response": [self._substitution.seen]},
        )

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        format: Any = None,
        session_id: Optional[str] = None, tag: Optional[str] = None,
        tools: Optional[list[dict]] = None,
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None, cache: Optional[str] = None,
        **kwargs: Any,
    ) -> Reply:
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if format is not None:
            body[_schema_field(self._api)] = format
        if tools is not None:
            body["tools"] = tools
        body.update(kwargs)
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = self._client.post(self._paths["chat"], json=body, headers=headers, timeout=self._whole(model))
        return _reply_from_response(response)

    def embed(self, model: str, texts: list[str], *, session_id: Optional[str] = None, tag: Optional[str] = None,
                    priority: Optional[str] = None, keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None) -> list[list[float]]:
        body = {"model": model, "input": texts}
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = self._client.post(self._paths["embed"], json=body, headers=headers, timeout=self._whole(model))
        return _embeddings_of(response.json())

    def transcribe(
        self,
        model: str,
        file: Source,
        *,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: Optional[str] = None,
        temperature: Optional[float] = None,
        session_id: Optional[str] = None, tag: Optional[str] = None,
        read_timeout_s: Optional[float] = None,
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None, cache: Optional[str] = None,
    ) -> Transcript:
        """A recording turned into text. `file` is a path, bytes or a binary file object.

        `read_timeout_s` is how long to wait for the text once the recording is sent. Unset, it
        is 900 s, or the client's own read timeout where that is longer: well past the pool's
        read time (300 s by default), so a recording too long for the pool is answered `504
        generation_timeout` rather than given up on here first.
        """
        upload = _transcription_upload(
            model, file, language=language, prompt=prompt,
            response_format=response_format, temperature=temperature,
        )
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        timeout = _transcribe_timeout(self._client.timeout, read_timeout_s)
        if read_timeout_s is None:
            timeout = self._whole(model, timeout)
        response = self._client.post(_TRANSCRIBE_PATH, headers=headers, timeout=timeout, **upload)
        return _transcript_from_response(response, response_format)


    def ask_about_video(
        self, model: str, video: Source, question: str, *, transcribe_model: Optional[str] = None,
        language: Optional[str] = None, every_s: float = 1.0, most: int = 16, side: Optional[int] = None,
        session_id: Optional[str] = None, tag: Optional[str] = None, cache: Optional[str] = "use", as_video: bool = False, **chat: Any,
    ) -> "VideoAnswer":
        """A question about a clip — a path, bytes or a binary file object — answered by `model`
        from its frames, and, where `transcribe_model` is named and the clip has sound, from what is
        said in it, transcribed with its times: one answer about both (S23, D250).

        Frames are taken on this machine, one each `every_s` seconds or `most` across a longer
        clip; it needs the decoder: `pip install "gpm-client[video]"`. At most the clip's first
        12 minutes of sound are sent (`sound_cut` says where it went on).

        `as_video=True` sends the clip itself, for a build that reads a clip as video (S23 step 2,
        D334): its frames are the model's own choice, and its sound — which such a build
        never reads — is transcribed here as above. Where no build of `model` reads a clip, the pool
        says so (`input_not_accepted`) and the clip is asked about as its frames instead
        (`VideoAnswer.as_video` says which). Without `transcribe_model` it needs no decoder until then.

        With a `session_id`, the question is asked to be kept for the session (`cache="use"`,
        D245): the same question about the same clip is answered again without asking a host; the
        pool keeps nothing without a session. `cache=None` leaves it to the pool; `"off"` is passed
        to the transcription too, which the pool otherwise keeps by its own default.
        """
        from .video import (
            VideoAnswer,
            _sound_file,
            clip_question,
            clip_sound,
            prepare_video,
            video_question,
        )

        _, data = _read_source(video)
        frames, length = None, None
        if not as_video:
            frames, length, _ = prepare_video(data, every_s=every_s, most=most, side=side)
        sound = clip_sound(data) if transcribe_model else None
        transcript = None
        if sound is not None:
            transcript = self.transcribe(transcribe_model, _sound_file(sound.wav), language=language,
                                         response_format="verbose_json", session_id=session_id, tag=tag,
                                         cache="off" if cache == "off" else None)
        heard = sound.seconds if sound is not None and sound.cut else None
        if frames is None:
            try:
                reply = self.chat(model, clip_question(data, question, transcript=transcript, heard_s=heard),
                                  session_id=session_id, tag=tag, cache=cache, **chat)
                return VideoAnswer(text=reply.content, reply=reply, frames_at=[], duration_s=None,
                                   transcript=transcript, heard_s=sound.seconds if sound else None,
                                   sound_cut=bool(sound and sound.cut), as_video=True)
            except PoolRequestError as refused:
                if refused.reason != "input_not_accepted":
                    raise
            frames, length, _ = prepare_video(data, every_s=every_s, most=most, side=side)
        reply = self.chat(model, video_question(frames, question, transcript=transcript, duration_s=length,
                                                heard_s=heard),
                          session_id=session_id, tag=tag, cache=cache, **chat)
        return VideoAnswer(text=reply.content, reply=reply, frames_at=[f.at_s for f in frames],
                           duration_s=length, transcript=transcript,
                           heard_s=sound.seconds if sound else None, sound_cut=bool(sound and sound.cut))

    def rerank(
        self,
        model: str,
        query: str,
        documents: list[str],
        *,
        top_n: Optional[int] = None,
        session_id: Optional[str] = None, tag: Optional[str] = None,
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None, cache: Optional[str] = None,
    ) -> Ranking:
        """`documents` ranked against `query`, best first, with the facts of the call."""
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        body = _rerank_body(model, query, documents, top_n)
        response = self._client.post(_RERANK_PATH, json=body, headers=headers, timeout=self._whole(model))
        return _ranking_from_response(response)

    def predict(self, model: str, inputs: dict, *, session_id: Optional[str] = None, tag: Optional[str] = None,
                      priority: Optional[str] = None, keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None) -> Prediction:
        """A trained model's answer to `inputs` — named as its build declares them; a picture as
        bytes (D178). `prediction["label"]` reads one output."""
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = self._client.post(_PREDICT_PATH, json=_predict_body(model, inputs), headers=headers,
                                     timeout=self._whole(model))
        return _prediction_from_response(response)

    def images(self, model: str, prompt: str, *, n: int = 1, size: Optional[str] = None,
               session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None, keep_on: Optional[str] = None,
               substitute: Optional[bool] = None, cache: Optional[str] = None, repeatable: bool = False, variation: int = 0,
               **extra: Any) -> Pictures:
        """Pictures made from `prompt` (S21), as bytes: by a hosted picture model, or the pool's own
        text-to-image build. `extra` goes in the request as the provider names it (`quality`, ...).
        What it cost is `cost_usd`: each picture was held at its model's dearest before it went.
        `repeatable=True`: the same call gives the same picture again — drawn from a seed worked out
        from the request (`picture_seed`), and, with `session_id`, given again from what the pool
        kept (`cached`). `variation=1, 2, ...`: another picture of the same request, as repeatable.
        For the pool's own picture builds, which draw from a `seed`: a hosted picture API may
        refuse one or pass it over."""
        extra, _ = _repeatable(extra, prompt, (), repeatable, variation)
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = self._client.post(_IMAGES_PATH, json=_images_body(model, prompt, n, size, extra), headers=headers,
                                     timeout=self._whole(model))
        return _pictures_from_response(response)

    def edit_image(self, model: str, prompt: str, images: Iterable[Any], *, mask: Any = None, n: int = 1,
                   size: Optional[str] = None, session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None,
                   keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None, repeatable: bool = False,
                   variation: int = 0, **extra: Any) -> Pictures:
        """Pictures made from `images` — each bytes or a path, sent inside the request — and
        `prompt` (S21)."""
        extra, images = _repeatable(extra, prompt, images, repeatable, variation)
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        body = _edit_body(model, prompt, images, mask, n, size, extra)
        response = self._client.post(_EDIT_PATH, json=body, headers=headers, timeout=self._whole(model))
        return _pictures_from_response(response)

    def speech(self, model: str, text: str, *, voice: str = "alloy", format: str = "mp3", speed: Optional[float] = None,
               session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None, keep_on: Optional[str] = None,
               substitute: Optional[bool] = None, cache: Optional[str] = None, **extra: Any) -> Speech:
        """`text` spoken (S21): the audio bytes in `format`."""
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = self._client.post(_SPEECH_PATH, json=_speech_body(model, text, voice, format, speed, extra),
                                     headers=headers, timeout=self._whole(model))
        return _speech_from_response(response)

    def read_as(self, model: str, text: str, *, voice: Optional[str] = None, session_id: Optional[str] = None, tag: Optional[str] = None,
                priority: Optional[str] = None, keep_on: Optional[str] = None, substitute: Optional[bool] = None,
                **extra: Any) -> ReadAs:
        """How `speech()` would read `text` aloud, without speaking it (D280): the text the speech
        model is handed — Hebrew in Latin letters with no stress mark, where the model's build has
        its Hebrew step (D291) — and whether that step read it. Free; never kept by the pool or this client's
        cache. `voice` and `extra` are held to the rules speech is; a model only a hosted API
        speaks is answered with `text` unchanged."""
        headers = self._headers(session_id, priority, keep_on, substitute, tag=tag)
        response = self._client.post(_SPEECH_PATH, json=_read_as_body(model, text, voice, extra), headers=headers,
                                     timeout=self._whole(model))
        return _read_as_from_response(response)

    def sound(self, model: str, prompt: str, *, seconds: Optional[float] = None, format: Optional[str] = None,
              seed: Optional[int] = None, negative_prompt: Optional[str] = None, steps: Optional[int] = None,
              guidance: Optional[float] = None, session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None,
              keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None,
              **extra: Any) -> Sound:
        """A sound that is not speech, made from words (S29, D346): `seconds` long — the
        pool's default where None — in `format` (`wav`, `flac`, `mp3` or `opus`; `wav` where None),
        from `seed` where given. Answered whole, in the model's own channels; its length, rate,
        channels and seed are on the `Sound` returned."""
        headers = self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        body = _sound_body(model, prompt, seconds, format, seed, negative_prompt, steps, guidance, extra)
        response = self._client.post(_SOUND_PATH, json=body, headers=headers, timeout=self._whole(model))
        return _sound_from_response(response, seed)

    def enhance(self, model: str, file: Source, *, format: Optional[str] = None, session_id: Optional[str] = None, tag: Optional[str] = None,
                priority: Optional[str] = None, keep_on: Optional[str] = None,
                substitute: Optional[bool] = None) -> Enhanced:
        """A recording made cleaner (S29): `file` — a path, bytes or a binary file object holding
        WAV, FLAC or MP3, 8 to 48 kHz, one or two channels, half a second up to the pool's
        `enhancements.max_seconds` — answered the same length in one channel, in `format` (`wav`,
        `flac`, `mp3` or `opus`; `wav` where None). Nothing is kept: no cache option is taken, and
        the pool keeps neither the recording nor the answer."""
        upload = _transcription_upload(model, file, response_format=format)
        headers = self._headers(session_id, priority, keep_on, substitute, tag=tag)
        response = self._client.post(_ENHANCE_PATH, headers=headers, timeout=self._whole(model), **upload)
        return _enhanced_from_response(response)

    def transcribe_cleaned(self, model: str, file: Source, *, enhance_model: str, language: Optional[str] = None,
                           prompt: Optional[str] = None, response_format: Optional[str] = None,
                           temperature: Optional[float] = None, session_id: Optional[str] = None, tag: Optional[str] = None,
                           read_timeout_s: Optional[float] = None, priority: Optional[str] = None,
                           keep_on: Optional[str] = None, substitute: Optional[bool] = None,
                           cache: Optional[str] = None) -> Transcript:
        """A recording cleaned by `enhance_model`, then its cleaned WAV transcribed by `model` —
        the two requests an app chains (S29: no option on transcription cleans first). `cache`
        is the transcription's alone; the cleaning is never kept."""
        name, data = _read_source(file)
        cleaned = self.enhance(enhance_model, _named(data, name), format="wav", session_id=session_id, tag=tag, priority=priority,
                               keep_on=keep_on, substitute=substitute)
        return self.transcribe(model, _named(cleaned.audio, _cleaned_name(name)), language=language, prompt=prompt,
                               response_format=response_format, temperature=temperature, session_id=session_id, tag=tag,
                               read_timeout_s=read_timeout_s, priority=priority, keep_on=keep_on,
                               substitute=substitute, cache=cache)

    def cutout(self, image: bytes, *, model: str, output: str = "rgba", session_id: Optional[str] = None,
               tag: Optional[str] = None, priority: Optional[str] = None, keep_on: Optional[str] = None,
               substitute: Optional[bool] = None) -> bytes:
        """A picture's foreground cut out (D386): `image` — the bytes of a PNG, JPEG or WebP, up to the
        pool's `cutouts.max_pixels` — answered as PNG bytes at the picture's own size: the picture
        with its background made transparent (`output="rgba"`, the default), or the mask alone in
        one 8-bit channel (`output="mask"`). The pool must have `cutouts` on for this key. Nothing
        is kept: no cache option is taken, and the pool keeps neither the picture nor the answer."""
        upload = _cutout_upload(model, image, output)
        headers = self._headers(session_id, priority, keep_on, substitute, tag=tag)
        response = self._client.post(_CUTOUT_PATH, headers=headers, timeout=self._whole(model), **upload)
        return _cutout_from_response(response)

    # --- video, as a job (S25, D256 to D259) ---

    def create_video(self, model: str, prompt: Optional[str] = None, *, seconds: Optional[int] = None,
                     size: Optional[str] = None, input_reference: Any = None, reference_images: Any = None,
                     seed: Optional[int] = None, negative_prompt: Optional[str] = None, steps: Optional[int] = None,
                     guidance: Optional[float] = None, source_video: Optional[VideoRef] = None,
                     tag: Optional[str] = None,
                     sound: Optional[bool] = None, client_ref: Optional[str] = None) -> VideoJob:
        """Start a clip of `prompt` (S25) and return the job at once, `queued`: it runs on the
        pool's machines for minutes or hours, so follow it with `wait_for_video()` (or
        `video_status()`) and fetch it with `video_content()`.

        `seconds` and `size` (`"WIDTHxHEIGHT"`, each side a multiple of 16) left out are the pool's
        defaults; `steps`, `guidance`, `negative_prompt` and `seed` left out are the build's own.
        `input_reference` is one picture to bring to life and `reference_images` up to three of the
        people, objects or places to draw into the scene — each a path, bytes, an open binary file or
        a `data:` address, PNG, JPEG or WebP, sent inside the request; only builds that take them
        are given them (`400 input_not_accepted` where none does). Refusals are `PoolRequestError`:
        a bound passed (`invalid_field`), too many jobs or clips for this key (`429 video_limit`,
        which in `.body["limit"]`), the pool's store full (`507 store_full`).

        **A finished clip given sound** (D354): `source_video` — a completed job of
        this client's key, or its id — and `model` a model that gives a clip sound. The new job's clip
        is that clip with sound that fits what it shows; `prompt` may describe the sound, or be left
        out, and `seed` and `steps` go with it — nothing else: its length and size are its source's.
        The pool opens the source clip with this key; nothing is uploaded. Refused: a job of another
        key or none (`404 source_video_not_found`), one not completed (`409
        source_video_not_ready`), one past its time or no longer kept (`410 source_video_expired`,
        `source_video_gone`), one too long or large (`invalid_field`), or a model that gives no
        clip sound (`input_not_accepted`).

        **No sound** (D376): `sound=False` asks for a clip with no sound track, from a
        model that makes its clips' sound (Kandinsky 6's builds) or any other; left out (None), a clip
        has the sound its model makes, and `True` asks the same. Refused: no ready machine whose
        engine takes it (`400 input_not_accepted` — an agent older than this feature, or no machine
        up: none is rented for it), a hosted
        API's clip (`400 unsupported_feature`, unless the client drops what is not supported), and
        with `source_video` (`invalid_field`).

        A pool that cannot be reached, or answers `503`, is waited for under the transport's rules,
        as on every call. A start is never sent twice: a connection that fails after the request may
        have reached the pool is `PoolRequestError` 502 `connection_lost` — `list_videos()` shows
        whether the job started.

        `tag` is what the app attributes the job to (`X-GPM-Tag`): the job keeps it, and every
        charge of it carries it.

        **The app's own reference** (D387): `client_ref` — 1 to 64 characters of letters, digits
        and `. _ : = @ -`, as a tag — is kept on the job and said on it (`job.client_ref`), and is
        this key's alone among the jobs the pool keeps: a start naming one a kept job of this key
        carries starts nothing and raises `ClientRefInUse`, whose `.video_id` is that job. So an app
        whose start ended in `connection_lost` or a timeout sends it again with the same reference,
        or asks `list_videos(client_ref=...)`, and never starts the clip twice. A job removed, or
        past its time, frees its reference. It needs gpm-server 0.163.0 or later: an older pool
        refuses the field (`400`), or — where unsupported fields are dropped — starts the job without
        it, so `job.client_ref` is None."""
        _job_options_honoured(self._options)
        headers = _tag_header(tag)
        body = _video_body(model, prompt, seconds=seconds, size=size, input_reference=input_reference,
                           reference_images=reference_images, seed=seed, negative_prompt=negative_prompt, steps=steps,
                           guidance=guidance, source_video=source_video, sound=sound, client_ref=client_ref)
        return job_from_response(self._client.post(VIDEOS_PATH, json=body, headers=headers,
                                                   extensions={UNSENT_ONLY: True}))

    def video_status(self, video: VideoRef) -> VideoJob:
        """How a job is going: its state, and its progress from 0 to 100 as the machine's steps go.
        Another key's job, and one removed or past its time, are `PoolRequestError` 404 alike."""
        return job_from_response(self._client.get(job_path(video)))

    def list_videos(self, *, client_ref: Optional[str] = None) -> list[VideoJob]:
        """This key's jobs, newest first, those past their time left out; with `client_ref`
        (D387), only the job carrying it — an empty list where none does."""
        return _carrying(jobs_from_response(self._client.get(VIDEOS_PATH, **_list_params(client_ref))), client_ref)

    def wait_for_video(self, video: VideoRef, *, timeout_s: Optional[float] = None, poll_s: float = POLL_S,
                       max_poll_s: float = MAX_POLL_S, on_progress: Any = None) -> VideoJob:
        """Wait for a job to end, and return it `completed`. Looks at it `poll_s` after each change,
        and half as long again after each look that finds none, up to `max_poll_s` — never sooner
        than a `Retry-After` the pool asks — so an hours-long clip is looked at about twice a minute.
        `on_progress(job)` is called with the job each time its state or progress changed.

        A job that ended `failed` raises `VideoFailed`, with its error's code and words. With
        `timeout_s`, a job still queued or running then raises `VideoWaitTimedOut` — the job goes
        on — and so does a pool not answering a look by then: each look, the transport's waits for
        an unreachable pool included, is bounded by the time left (at least a 2 s attempt at the
        deadline). Unset, it waits until the job ends: the pool itself ends one that waits or runs
        past its limits (`no_capacity`, `deadline`)."""
        pace = Pace(poll_s, max_poll_s, timeout_s)
        job = video if isinstance(video, VideoJob) else None
        while True:
            try:
                response = self._client.get(job_path(video), **_look_bounds(pace))
            except (PoolUnavailable, PoolRequestError) as error:
                if _ran_out(error, pace):
                    raise VideoWaitTimedOut(video_id_of(video), job, timeout_s) from error
                raise
            job = job_from_response(response)
            if pace.saw(job) and on_progress is not None:
                on_progress(job)
            if made(job):
                return job
            wait = pace.next_wait(retry_after_s(response))
            if wait is None:
                raise VideoWaitTimedOut(job.id, job, timeout_s)
            time.sleep(wait)

    def video_content(self, video: VideoRef) -> VideoClip:
        """A completed job's clip — `clip.content`, `clip.save(path)`. The pool opens it only for
        the key that started the job, to which it is sealed (D258): this client's key. Fetched as
        often as wanted until the job's `expires_at`; before it is completed, `PoolRequestError`
        409 `video_not_ready`."""
        return clip_from_response(self._client.get(job_path(video, "/content")), video)

    def delete_video(self, video: VideoRef) -> bool:
        """Remove a job whatever its state: one queued is never run, one running is stopped — its
        machine stops between steps — and a finished one's clip goes with it. True once removed;
        `PoolRequestError` 404 where this key has no such job."""
        data = self._client.delete(job_path(video)).json()
        return bool(data.get("deleted")) if isinstance(data, dict) else False

    def realtime(self, model: str) -> tuple[str, dict[str, str]]:
        """Where to open a live voice session (S21) — the pool's WebSocket address for `model`, and
        the headers to open it with — for the WebSocket library of the app's choosing. The session
        speaks the provider's events; every answer is held against the app's budget."""
        return _realtime(self.base_url, self.api_key, model)

    def _headers(self, session_id: Optional[str], priority: Optional[str], keep_on: Optional[str],
                 substitute: Optional[bool] = None, cache: Optional[str] = None, *,
                 tag: Optional[str] = None) -> dict[str, str]:
        headers = {"X-GPM-Session": session_id} if session_id else {}
        headers.update(_cache_header(cache))
        headers.update(_tag_header(tag))
        options = {**self._options, **_options(priority, keep_on, substitute)}
        if substitute is True:
            options.pop("substitute", None)  # this call allows what the client refuses
        if options:
            honoured = self._honoured
            if honoured is None:
                status = self._client.get("/pool/status")
                self._adopt(_status_of(status))
                honoured = _honoured_by(status)
                # Kept only once the pool lists options: one upgraded later is asked again.
                self._honoured = honoured or None
            headers.update(_option_headers(options, honoured))
        return headers

    def wait_until_ready(self, timeout: Optional[float] = None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            data = self._client.get("/pool/status").json()
            self._adopt(data)
            wider = _budget_from_status(data, self._client.timeout)
            if wider is not None:
                self._client.timeout = wider
            if any(h.get("state") == "ready" for h in data.get("hosts", [])):
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise PoolUnavailable(reason="no_ready_host", detail="no host became ready before the timeout")
            time.sleep(1.0)

    def _adopt(self, data: Any) -> None:
        """What a look at the pool's status says of its waits for whole answers (D321)."""
        self._waits, self._waits_read_at = _whole_answer_waits(data), time.monotonic()

    def _waits_stale(self) -> bool:
        return self._waits_read_at is None or time.monotonic() - self._waits_read_at >= _WAITS_FRESH_S

    def _whole(self, model: str, timeout: Optional[httpx.Timeout] = None) -> Any:
        """The timeout for one call to `model`, whose answer comes back whole (D321): `timeout` — the
        client's own where none is given — its read time widened to what the pool waits for the
        model. What the pool waits is read from its status first where this client has not read it
        in `_WAITS_FRESH_S`: one look, never waited out or retried, which calls made meanwhile wait
        for; a look that fails leaves the call as it was, and is tried again `_WAITS_FRESH_S` later."""
        if self._waits_stale():
            with self._waits_lock:
                if self._waits_stale():
                    try:
                        self._adopt(self._client.get("/pool/status", timeout=_STATUS_LOOK,
                                                     extensions={ONCE: True}).json())
                    except Exception:  # noqa: BLE001 - the call goes on with the timeouts it had
                        pass
                    finally:
                        self._waits_read_at = time.monotonic()
        wider = _wider_for(timeout or self._client.timeout, self._waits, model)
        return wider or timeout or httpx.USE_CLIENT_DEFAULT

    def status(self) -> dict[str, Any]:
        """The pool's status as it says it (`GET /pool/status`, app contract §3): the models it
        serves (`model_set`), its machines and their states, the supervisor's, the request options
        it honours, its limits and its hosted budget — for a workload's key, the workload's view.
        Waited for as any call is; what it says of the pool's waits is used by the calls after it."""
        data = _status_body(self._client.get("/pool/status"))
        self._adopt(data)
        return data

    def directory(self, query: Optional[str] = None) -> dict[str, Any]:
        """What this pool could serve, beyond its model set: the directory its operator keeps
        (app contract §2). Each entry's `in_pool` says whether a request may name it today."""
        response = self._client.get("/pool/directory", params={"q": query} if query else None)
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "PoolClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class AsyncPoolClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        retry_policy: Optional[RetryPolicy] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout: httpx.Timeout = _DEFAULT_TIMEOUT,
        api: str = "openai",
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None,
        cache_dir: Union[str, os.PathLike, None] = None,
        cache_ttl_s: float = 4 * 3600.0,
        cache_max_mb: float = 512.0,
        verify: Any = None,
    ):
        if api not in DIALECTS:
            raise ValueError(f"api must be one of {sorted(DIALECTS)}, not {api!r}")
        if transport is not None and verify is not None:
            raise ValueError("verify is for the client's own connection: a transport given checks the "
                             "pool's certificate itself (an httpx transport made with verify=...)")
        #: The request options every call sends unless it says otherwise (S19, D201).
        self._options = _options(priority, keep_on, substitute)
        #: The options the pool says it honours, read from its status the first time one is sent.
        self._honoured: Optional[dict] = None
        self.base_url = pool_root(base_url or env_url())
        self.api_key = api_key or env_api_key()
        self._paths = DIALECTS[api]
        self._api = api
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._substitution = _SubstitutionNotice()
        #: As `PoolClient`'s (D321).
        self._waits: Optional[dict[str, float]] = None
        self._waits_read_at: Optional[float] = None
        #: Calls that find the waits stale while one look is out wait for it rather than go unwidened.
        self._waits_lock = asyncio.Lock()
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            transport=_over(transport or _checked(async_pool_transport, retry_policy, verify,
                                                     httpx.AsyncHTTPTransport),
                            cache_dir, cache_ttl_s, cache_max_mb, AsyncCachedTransport),
            timeout=timeout,
            event_hooks={"response": [self._substitution.seen_async]},
        )

    async def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        format: Any = None,
        session_id: Optional[str] = None, tag: Optional[str] = None,
        tools: Optional[list[dict]] = None,
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None, cache: Optional[str] = None,
        **kwargs: Any,
    ) -> Reply:
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if format is not None:
            body[_schema_field(self._api)] = format
        if tools is not None:
            body["tools"] = tools
        body.update(kwargs)
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = await self._client.post(self._paths["chat"], json=body, headers=headers,
                                           timeout=await self._whole(model))
        return _reply_from_response(response)

    async def embed(self, model: str, texts: list[str], *, session_id: Optional[str] = None, tag: Optional[str] = None,
                    priority: Optional[str] = None, keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None) -> list[list[float]]:
        body = {"model": model, "input": texts}
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = await self._client.post(self._paths["embed"], json=body, headers=headers,
                                           timeout=await self._whole(model))
        return _embeddings_of(response.json())

    async def transcribe(
        self,
        model: str,
        file: Source,
        *,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: Optional[str] = None,
        temperature: Optional[float] = None,
        session_id: Optional[str] = None, tag: Optional[str] = None,
        read_timeout_s: Optional[float] = None,
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None, cache: Optional[str] = None,
    ) -> Transcript:
        """See `PoolClient.transcribe`."""
        upload = _transcription_upload(
            model, file, language=language, prompt=prompt,
            response_format=response_format, temperature=temperature,
        )
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        timeout = _transcribe_timeout(self._client.timeout, read_timeout_s)
        if read_timeout_s is None:
            timeout = await self._whole(model, timeout)
        response = await self._client.post(_TRANSCRIBE_PATH, headers=headers, timeout=timeout, **upload)
        return _transcript_from_response(response, response_format)


    async def ask_about_video(
        self, model: str, video: Source, question: str, *, transcribe_model: Optional[str] = None,
        language: Optional[str] = None, every_s: float = 1.0, most: int = 16, side: Optional[int] = None,
        session_id: Optional[str] = None, tag: Optional[str] = None, cache: Optional[str] = "use", as_video: bool = False, **chat: Any,
    ) -> "VideoAnswer":
        """See `PoolClient.ask_about_video`. The clip is read and decoded on a worker thread."""
        from .video import (
            VideoAnswer,
            _sound_file,
            clip_question,
            clip_sound,
            prepare_video,
            video_question,
        )

        _, data = await asyncio.to_thread(_read_source, video)
        frames, length = None, None
        if not as_video:
            frames, length, _ = await asyncio.to_thread(prepare_video, data, every_s=every_s, most=most, side=side)
        sound = await asyncio.to_thread(clip_sound, data) if transcribe_model else None
        transcript = None
        if sound is not None:
            transcript = await self.transcribe(transcribe_model, _sound_file(sound.wav), language=language,
                                               response_format="verbose_json", session_id=session_id, tag=tag,
                                               cache="off" if cache == "off" else None)
        heard = sound.seconds if sound is not None and sound.cut else None
        if frames is None:
            asked = await asyncio.to_thread(clip_question, data, question, transcript=transcript, heard_s=heard)
            try:
                reply = await self.chat(model, asked, session_id=session_id, tag=tag, cache=cache, **chat)
                return VideoAnswer(text=reply.content, reply=reply, frames_at=[], duration_s=None,
                                   transcript=transcript, heard_s=sound.seconds if sound else None,
                                   sound_cut=bool(sound and sound.cut), as_video=True)
            except PoolRequestError as refused:
                if refused.reason != "input_not_accepted":
                    raise
            frames, length, _ = await asyncio.to_thread(prepare_video, data, every_s=every_s, most=most, side=side)
        reply = await self.chat(model, video_question(frames, question, transcript=transcript, duration_s=length,
                                                      heard_s=heard),
                                session_id=session_id, tag=tag, cache=cache, **chat)
        return VideoAnswer(text=reply.content, reply=reply, frames_at=[f.at_s for f in frames],
                           duration_s=length, transcript=transcript,
                           heard_s=sound.seconds if sound else None, sound_cut=bool(sound and sound.cut))

    async def rerank(
        self,
        model: str,
        query: str,
        documents: list[str],
        *,
        top_n: Optional[int] = None,
        session_id: Optional[str] = None, tag: Optional[str] = None,
        priority: Optional[str] = None,
        keep_on: Optional[str] = None,
        substitute: Optional[bool] = None, cache: Optional[str] = None,
    ) -> Ranking:
        """See `PoolClient.rerank`."""
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        body = _rerank_body(model, query, documents, top_n)
        response = await self._client.post(_RERANK_PATH, json=body, headers=headers, timeout=await self._whole(model))
        return _ranking_from_response(response)

    async def predict(self, model: str, inputs: dict, *, session_id: Optional[str] = None, tag: Optional[str] = None,
                      priority: Optional[str] = None, keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None) -> Prediction:
        """See `PoolClient.predict`."""
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = await self._client.post(_PREDICT_PATH, json=_predict_body(model, inputs), headers=headers,
                                           timeout=await self._whole(model))
        return _prediction_from_response(response)

    async def images(self, model: str, prompt: str, *, n: int = 1, size: Optional[str] = None,
                     session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None, keep_on: Optional[str] = None,
                     substitute: Optional[bool] = None, cache: Optional[str] = None, repeatable: bool = False, variation: int = 0,
               **extra: Any) -> Pictures:
        """See `PoolClient.images`."""
        extra, _ = _repeatable(extra, prompt, (), repeatable, variation)
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = await self._client.post(_IMAGES_PATH, json=_images_body(model, prompt, n, size, extra),
                                           headers=headers, timeout=await self._whole(model))
        return _pictures_from_response(response)

    async def edit_image(self, model: str, prompt: str, images: Iterable[Any], *, mask: Any = None, n: int = 1,
                         size: Optional[str] = None, session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None,
                         keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None, repeatable: bool = False,
                   variation: int = 0, **extra: Any) -> Pictures:
        """See `PoolClient.edit_image`."""
        extra, images = _repeatable(extra, prompt, images, repeatable, variation)
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        body = _edit_body(model, prompt, images, mask, n, size, extra)
        response = await self._client.post(_EDIT_PATH, json=body, headers=headers, timeout=await self._whole(model))
        return _pictures_from_response(response)

    async def speech(self, model: str, text: str, *, voice: str = "alloy", format: str = "mp3",
                     speed: Optional[float] = None, session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None,
                     keep_on: Optional[str] = None, substitute: Optional[bool] = None, cache: Optional[str] = None, **extra: Any) -> Speech:
        """See `PoolClient.speech`."""
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        response = await self._client.post(_SPEECH_PATH, json=_speech_body(model, text, voice, format, speed, extra),
                                           headers=headers, timeout=await self._whole(model))
        return _speech_from_response(response)

    async def read_as(self, model: str, text: str, *, voice: Optional[str] = None, session_id: Optional[str] = None, tag: Optional[str] = None,
                      priority: Optional[str] = None, keep_on: Optional[str] = None,
                      substitute: Optional[bool] = None, **extra: Any) -> ReadAs:
        """See `PoolClient.read_as`."""
        headers = await self._headers(session_id, priority, keep_on, substitute, tag=tag)
        response = await self._client.post(_SPEECH_PATH, json=_read_as_body(model, text, voice, extra),
                                           headers=headers, timeout=await self._whole(model))
        return _read_as_from_response(response)

    async def sound(self, model: str, prompt: str, *, seconds: Optional[float] = None, format: Optional[str] = None,
                    seed: Optional[int] = None, negative_prompt: Optional[str] = None, steps: Optional[int] = None,
                    guidance: Optional[float] = None, session_id: Optional[str] = None, tag: Optional[str] = None,
                    priority: Optional[str] = None, keep_on: Optional[str] = None,
                    substitute: Optional[bool] = None, cache: Optional[str] = None, **extra: Any) -> Sound:
        """See `PoolClient.sound`."""
        headers = await self._headers(session_id, priority, keep_on, substitute, cache, tag=tag)
        body = _sound_body(model, prompt, seconds, format, seed, negative_prompt, steps, guidance, extra)
        response = await self._client.post(_SOUND_PATH, json=body, headers=headers, timeout=await self._whole(model))
        return _sound_from_response(response, seed)

    async def enhance(self, model: str, file: Source, *, format: Optional[str] = None,
                      session_id: Optional[str] = None, tag: Optional[str] = None, priority: Optional[str] = None,
                      keep_on: Optional[str] = None, substitute: Optional[bool] = None) -> Enhanced:
        """See `PoolClient.enhance`."""
        upload = _transcription_upload(model, file, response_format=format)
        headers = await self._headers(session_id, priority, keep_on, substitute, tag=tag)
        response = await self._client.post(_ENHANCE_PATH, headers=headers, timeout=await self._whole(model), **upload)
        return _enhanced_from_response(response)

    async def transcribe_cleaned(self, model: str, file: Source, *, enhance_model: str,
                                 language: Optional[str] = None, prompt: Optional[str] = None,
                                 response_format: Optional[str] = None, temperature: Optional[float] = None,
                                 session_id: Optional[str] = None, tag: Optional[str] = None, read_timeout_s: Optional[float] = None,
                                 priority: Optional[str] = None, keep_on: Optional[str] = None,
                                 substitute: Optional[bool] = None, cache: Optional[str] = None) -> Transcript:
        """See `PoolClient.transcribe_cleaned`."""
        name, data = _read_source(file)
        cleaned = await self.enhance(enhance_model, _named(data, name), format="wav", session_id=session_id, tag=tag, priority=priority,
                                     keep_on=keep_on, substitute=substitute)
        return await self.transcribe(model, _named(cleaned.audio, _cleaned_name(name)), language=language,
                                     prompt=prompt, response_format=response_format, temperature=temperature,
                                     session_id=session_id, tag=tag, read_timeout_s=read_timeout_s, priority=priority,
                                     keep_on=keep_on, substitute=substitute, cache=cache)

    async def cutout(self, image: bytes, *, model: str, output: str = "rgba", session_id: Optional[str] = None,
                     tag: Optional[str] = None, priority: Optional[str] = None, keep_on: Optional[str] = None,
                     substitute: Optional[bool] = None) -> bytes:
        """See `PoolClient.cutout`."""
        upload = _cutout_upload(model, image, output)
        headers = await self._headers(session_id, priority, keep_on, substitute, tag=tag)
        response = await self._client.post(_CUTOUT_PATH, headers=headers, timeout=await self._whole(model), **upload)
        return _cutout_from_response(response)

    # --- video, as a job (S25, D256 to D259) ---

    async def create_video(self, model: str, prompt: Optional[str] = None, *, seconds: Optional[int] = None,
                           size: Optional[str] = None, input_reference: Any = None, reference_images: Any = None,
                           seed: Optional[int] = None, negative_prompt: Optional[str] = None,
                           steps: Optional[int] = None, guidance: Optional[float] = None,
                           source_video: Optional[VideoRef] = None, tag: Optional[str] = None,
                           sound: Optional[bool] = None, client_ref: Optional[str] = None) -> VideoJob:
        """See `PoolClient.create_video`. Its pictures are read on a worker thread."""
        _job_options_honoured(self._options)
        headers = _tag_header(tag)
        body = await asyncio.to_thread(
            _video_body, model, prompt, seconds=seconds, size=size, input_reference=input_reference,
            reference_images=reference_images, seed=seed, negative_prompt=negative_prompt, steps=steps,
            guidance=guidance, source_video=source_video, sound=sound, client_ref=client_ref)
        return job_from_response(await self._client.post(VIDEOS_PATH, json=body, headers=headers,
                                                         extensions={UNSENT_ONLY: True}))

    async def video_status(self, video: VideoRef) -> VideoJob:
        """See `PoolClient.video_status`."""
        return job_from_response(await self._client.get(job_path(video)))

    async def list_videos(self, *, client_ref: Optional[str] = None) -> list[VideoJob]:
        """See `PoolClient.list_videos`."""
        return _carrying(jobs_from_response(await self._client.get(VIDEOS_PATH, **_list_params(client_ref))),
                         client_ref)

    async def wait_for_video(self, video: VideoRef, *, timeout_s: Optional[float] = None, poll_s: float = POLL_S,
                             max_poll_s: float = MAX_POLL_S, on_progress: Any = None) -> VideoJob:
        """See `PoolClient.wait_for_video`. `on_progress` may be a plain function or a coroutine
        function; it is awaited where it is one."""
        pace = Pace(poll_s, max_poll_s, timeout_s)
        job = video if isinstance(video, VideoJob) else None
        while True:
            try:
                response = await self._client.get(job_path(video), **_look_bounds(pace))
            except (PoolUnavailable, PoolRequestError) as error:
                if _ran_out(error, pace):
                    raise VideoWaitTimedOut(video_id_of(video), job, timeout_s) from error
                raise
            job = job_from_response(response)
            if pace.saw(job) and on_progress is not None:
                said = on_progress(job)
                if inspect.isawaitable(said):
                    await said
            if made(job):
                return job
            wait = pace.next_wait(retry_after_s(response))
            if wait is None:
                raise VideoWaitTimedOut(job.id, job, timeout_s)
            await asyncio.sleep(wait)

    async def video_content(self, video: VideoRef) -> VideoClip:
        """See `PoolClient.video_content`."""
        return clip_from_response(await self._client.get(job_path(video, "/content")), video)

    async def delete_video(self, video: VideoRef) -> bool:
        """See `PoolClient.delete_video`."""
        data = (await self._client.delete(job_path(video))).json()
        return bool(data.get("deleted")) if isinstance(data, dict) else False

    def realtime(self, model: str) -> tuple[str, dict[str, str]]:
        """See `PoolClient.realtime`."""
        return _realtime(self.base_url, self.api_key, model)

    async def _headers(self, session_id: Optional[str], priority: Optional[str], keep_on: Optional[str],
                 substitute: Optional[bool] = None, cache: Optional[str] = None, *,
                 tag: Optional[str] = None) -> dict[str, str]:
        headers = {"X-GPM-Session": session_id} if session_id else {}
        headers.update(_cache_header(cache))
        headers.update(_tag_header(tag))
        options = {**self._options, **_options(priority, keep_on, substitute)}
        if substitute is True:
            options.pop("substitute", None)  # this call allows what the client refuses
        if options:
            honoured = self._honoured
            if honoured is None:
                status = await self._client.get("/pool/status")
                self._adopt(_status_of(status))
                honoured = _honoured_by(status)
                # Kept only once the pool lists options: one upgraded later is asked again.
                self._honoured = honoured or None
            headers.update(_option_headers(options, honoured))
        return headers

    async def wait_until_ready(self, timeout: Optional[float] = None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            resp = await self._client.get("/pool/status")
            data = resp.json()
            self._adopt(data)
            wider = _budget_from_status(data, self._client.timeout)
            if wider is not None:
                self._client.timeout = wider
            if any(h.get("state") == "ready" for h in data.get("hosts", [])):
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise PoolUnavailable(reason="no_ready_host", detail="no host became ready before the timeout")
            await asyncio.sleep(1.0)

    def _adopt(self, data: Any) -> None:
        """See `PoolClient._adopt`."""
        self._waits, self._waits_read_at = _whole_answer_waits(data), time.monotonic()

    def _waits_stale(self) -> bool:
        return self._waits_read_at is None or time.monotonic() - self._waits_read_at >= _WAITS_FRESH_S

    async def _whole(self, model: str, timeout: Optional[httpx.Timeout] = None) -> Any:
        """See `PoolClient._whole`."""
        if self._waits_stale():
            async with self._waits_lock:
                if self._waits_stale():
                    try:
                        status = await self._client.get("/pool/status", timeout=_STATUS_LOOK, extensions={ONCE: True})
                        self._adopt(status.json())
                    except Exception:  # noqa: BLE001 - the call goes on with the timeouts it had
                        pass
                    finally:
                        self._waits_read_at = time.monotonic()
        wider = _wider_for(timeout or self._client.timeout, self._waits, model)
        return wider or timeout or httpx.USE_CLIENT_DEFAULT

    async def status(self) -> dict[str, Any]:
        """See `PoolClient.status`."""
        data = _status_body(await self._client.get("/pool/status"))
        self._adopt(data)
        return data

    async def directory(self, query: Optional[str] = None) -> dict[str, Any]:
        """See `PoolClient.directory`."""
        response = await self._client.get("/pool/directory", params={"q": query} if query else None)
        response.raise_for_status()
        return response.json()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "AsyncPoolClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()
