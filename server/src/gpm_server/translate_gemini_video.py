"""A clip from Gemini's Interactions API (D340): a `/v1/videos` job, as the pool read it,
to the request that starts one, and the provider's answers about it back.

Google makes clips through its Interactions API, not `generateContent`: `POST interactions` with
`background: true` starts one and answers at once with its `id` and `status: in_progress`;
`GET interactions/{id}` says how it is going and, once `completed`, carries the clip as base64 in
the `video` content of its last `model_output` step; `POST interactions/{id}/cancel` stops it and
`DELETE interactions/{id}` removes it from Google's store (kept 55 days otherwise, on the paid tier).
Each is relative to the host's versioned base URL, as every other Gemini path is.

The mapping is closed, as the chat translation's is (D231): a job's prompt, length, size and its
picture to start from or reference pictures are carried; `seed`, `negative_prompt`, `steps` and
`guidance` are not — the provider's guide says negative prompts are not taken, and names no seed —
and a job naming one is refused before anything is written (`video_jobs.read_request`). The clip
comes with the sound the model makes for it: no field asks for it or leaves it out.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
from typing import Any, Optional

from . import content_refusal, hosted_video

#: Where an operation is started, read, stopped and removed, under the host's base URL.
START_PATH = "interactions"
#: A size the provider makes, as `WIDTHxHEIGHT`: its aspect ratio and resolution words.
SIZES = {
    "640x360": ("16:9", "360p"), "360x640": ("9:16", "360p"),
    "1280x720": ("16:9", "720p"), "720x1280": ("9:16", "720p"),
    "1920x1080": ("16:9", "1080p"), "1080x1920": ("9:16", "1080p"),
    "3840x2160": ("16:9", "4k"), "2160x3840": ("9:16", "4k"),
}
#: What a job may ask of it: these sizes, 720p landscape where it names none (the provider's own
#: default); 3 to 15 whole seconds; 24 frames a second; a picture to start from, or up to 6 reference
#: pictures — not both (the provider documents no way to say which is which) — and nothing else.
LIMITS = hosted_video.Limits(
    sizes=frozenset(SIZES), default_size="1280x720", least_seconds=3, most_seconds=15, fps=24,
    takes=frozenset({"input_reference", "reference_images"}), most_references=6, picture_with_references=False)
#: An operation's name as it may be put in a path: no slash, no dot-only name.
_NAME = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,255}$")
#: The statuses the provider says an operation is in, as the runner reads them. `requires_action`,
#: `incomplete` and `requires_continuation` are no clip operation's: anything else is `OTHER`.
_STATES = {"in_progress": hosted_video.RUNNING, "completed": hosted_video.DONE, "failed": hosted_video.FAILED,
           "cancelled": hosted_video.CANCELLED}
#: How a picture's format begins, as the job keeps it (base64 of a PNG, JPEG or WebP, D242).
_MAGIC = ((b"\x89PNG", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"RIFF", "image/webp"))
#: An error code, of the provider's REST errors or of a failed operation's `errors`, by what it means
#: for the job. Codes are snake_case in the Interactions API and Google's `status` words elsewhere;
#: both are read lower-cased.
_BUSY_CODES = frozenset({"rate_limit_exceeded", "too_many_requests", "quota_exceeded", "resource_exhausted",
                         "service_unavailable", "unavailable"})
_NO_ACCESS_CODES = frozenset({"permission_denied", "authentication", "unauthenticated", "failed_precondition",
                              "model_not_found"})
_OUT_OF_FUNDS_CODES = frozenset({"payment_required"})
_TRANSIENT_CODES = frozenset({"api_error", "internal", "deadline_exceeded", "aborted", "cancelled", "unknown"})
#: A limit of nothing, in a rate limit's words: this key may never use the model as it stands (D229).
_NO_QUOTA = re.compile(r"(?<![A-Za-z_])limit:\s*0(?![\d.xX]|,\d)|\"quotaValue\"\s*:\s*\"?0\"?\s*[,}]")


def model_of(tag: str) -> str:
    """The model as the Interactions API names it: without the `models/` a build's tag is listed under."""
    return tag[len("models/"):] if tag.startswith("models/") else tag


def _media_type(encoded: str) -> str:
    try:
        head = base64.b64decode(encoded[:16], validate=True)
    except (binascii.Error, ValueError):
        head = b""
    return next((kind for magic, kind in _MAGIC if head.startswith(magic)), "image/png")


def start(tag: str, inputs: dict[str, Any], seconds: int, size: str) -> tuple[str, dict[str, Any]]:
    """The path and body that start a job's clip: its prompt, after the pictures it carries; its
    aspect ratio, resolution and length; run in the background, so the answer names it at once.
    A picture to start from is said as `image_to_video`, reference pictures as `reference_to_video`:
    the provider otherwise decides from the prompt alone how to use a picture."""
    aspect, resolution = SIZES[size]
    pictures: list[dict[str, Any]] = []
    task = None
    if inputs.get("image") is not None:
        pictures, task = [inputs["image"]], "image_to_video"
    elif inputs.get("images"):
        pictures, task = list(inputs["images"]), "reference_to_video"
    prompt = inputs.get("prompt") or ""
    given: Any = prompt
    if pictures:
        given = [{"type": "image", "data": data, "mime_type": _media_type(data)} for data in pictures]
        given.append({"type": "text", "text": prompt})
    body: dict[str, Any] = {
        "model": model_of(tag), "input": given, "background": True, "store": True,
        "response_format": {"type": "video", "aspect_ratio": aspect, "resolution": resolution,
                            "duration": f"{seconds}s"},
    }
    if task is not None:
        body["generation_config"] = {"video_config": {"task": task}}
    return START_PATH, body


def operation_path(name: str) -> Optional[str]:
    """Where an operation is read and removed; None for a name that cannot be put in a path."""
    return f"{START_PATH}/{name}" if isinstance(name, str) and _NAME.match(name) else None


def cancel_path(name: str) -> Optional[str]:
    path = operation_path(name)
    return f"{path}/cancel" if path is not None else None


def _count(value: Any) -> int:
    """A count of tokens the provider gave; 0 for anything not a finite positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return 0
    return int(value)


def _usage(usage: Any) -> Optional[hosted_video.Usage]:
    """An operation's usage: its input; its thinking, with any words it wrote, at the output price;
    and its clip's tokens — its pictures and sound — which the pool prices by the second instead.
    Where it does not say its output by kind, none of its output is taken for words: only its
    thinking said apart is (the clip is charged by the second either way)."""
    if not isinstance(usage, dict):
        return None
    kinds = [item for item in usage.get("output_tokens_by_modality") or [] if isinstance(item, dict)]
    clip = sum(_count(item.get("tokens")) for item in kinds
               if str(item.get("modality", "")).lower() in ("video", "audio", "image"))
    thinking = _count(usage.get("total_thought_tokens"))
    if kinds:
        # Its output besides the clip is words it wrote, billed at the output price as thinking is.
        thinking += max(0, _count(usage.get("total_output_tokens")) - clip)
    return hosted_video.Usage(input_tokens=_count(usage.get("total_input_tokens")), thinking_tokens=thinking,
                              clip_tokens=clip, by_kind=bool(kinds))


def _video(answer: dict[str, Any]) -> tuple[Optional[str], Optional[str], bool]:
    """The clip of an operation's last `model_output` step (or of its `outputs`, the API's earlier
    shape): its base64, its media type, and whether it named one only by an address."""
    found: list[Any] = []
    for step in answer.get("steps") or []:
        if isinstance(step, dict) and step.get("type") == "model_output":
            found.extend(step.get("content") or [])
    found.extend(answer.get("outputs") or [])
    data, kind, addressed = None, None, False
    for item in found:
        if not isinstance(item, dict) or item.get("type") != "video":
            continue
        if isinstance(item.get("data"), str) and item["data"]:
            data, kind = item["data"], item.get("mime_type") if isinstance(item.get("mime_type"), str) else None
        elif item.get("uri"):
            addressed = True
    return data, kind, addressed


def read(answer: Any) -> hosted_video.Operation:
    """The provider's answer about an operation — to its start, or to a read of it — as the runner
    reads it. A clip named only by an address is no clip: the pool fetches nothing from an address a
    provider gives (the guide says a read always carries the clip itself)."""
    if not isinstance(answer, dict):
        return hosted_video.Operation(name=None, state=hosted_video.OTHER)
    name = answer.get("id") if isinstance(answer.get("id"), str) and _NAME.match(answer["id"]) else None
    state = _STATES.get(str(answer.get("status", "")).lower(), hosted_video.OTHER)
    data, kind, addressed = _video(answer)
    errors = tuple((str(e.get("code") or ""), str(e.get("message") or "")[:500])
                   for e in answer.get("errors") or [] if isinstance(e, dict))
    if state == hosted_video.DONE and data is None and addressed:
        errors += (("addressed", "the provider named the clip by an address, not in its answer"),)
    return hosted_video.Operation(name=name, state=state, clip=data, media_type=kind,
                                  usage=_usage(answer.get("usage")), errors=errors)


def _meaning(code: str, words: str) -> Optional[str]:
    code = code.lower().rsplit("/", 1)[-1]  # a code may be a URI naming its type
    if content_refusal.is_interactions_code(code):
        # Its "generation blocked" family, where it names a policy (D383): final, the job's own.
        return hosted_video.CONTENT_REFUSED
    if code in _OUT_OF_FUNDS_CODES:
        return hosted_video.OUT_OF_FUNDS
    if code in _BUSY_CODES:
        # A rate limit whose limit is nothing: no tier this key is on may use the model (D229).
        return hosted_video.NO_ACCESS if _NO_QUOTA.search(words) else hosted_video.BUSY
    if code in _NO_ACCESS_CODES:
        return hosted_video.NO_ACCESS
    if code in _TRANSIENT_CODES:
        return hosted_video.TRANSIENT
    return None


def refusal(status: int, body: bytes, fallback: str) -> str:
    """What the provider's error answer to starting a clip means for the job (`hosted_video`'s
    words). Its `error.code` first; else its status; `fallback` — the engine's reading of any hosted
    refusal (`HostedOpenAIEngine.refusal`) — for what neither says."""
    text = body[:65536].decode("utf-8", "replace")
    code = ""
    found = re.search(r'"code"\s*:\s*"([A-Za-z0-9_./:-]{1,200})"', text) or re.search(
        r'"status"\s*:\s*"([A-Z_]{1,64})"', text)
    if found is not None:
        code = found.group(1)
    meaning = _meaning(code, text) if code else None
    if meaning is not None:
        return meaning
    if status == 402:
        return hosted_video.OUT_OF_FUNDS
    if status in (401, 403, 404):
        return hosted_video.NO_ACCESS
    if status == 429:
        return hosted_video.NO_ACCESS if _NO_QUOTA.search(text) else hosted_video.BUSY
    if status in (502, 503, 529):
        return hosted_video.BUSY
    if status >= 500 or status == 499:
        return hosted_video.TRANSIENT
    return {"out_of_funds": hosted_video.OUT_OF_FUNDS, "busy": hosted_video.BUSY,
            "no_quota": hosted_video.NO_ACCESS, "content_refused": hosted_video.CONTENT_REFUSED}.get(
                fallback, hosted_video.REFUSED)


def failure(errors: tuple[tuple[str, str], ...]) -> str:
    """What a failed operation's `errors` mean for its job: the provider checks quotas and rate
    limits once it runs one in the background, and says them here, not as an HTTP status. A block
    for what the clip asks or shows (`safety`, `content_blocked`, …): `CONTENT_REFUSED` (D383).
    Anything not known: the job's own (`REFUSED`)."""
    for code, message in errors:
        meaning = _meaning(code, message)
        if meaning is not None:
            return meaning
    return hosted_video.REFUSED
