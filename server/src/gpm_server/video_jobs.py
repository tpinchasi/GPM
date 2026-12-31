"""Video as a job (S25): what an app asks on `POST /v1/videos`, read once, and the job table both
processes share (D256, D257).

A clip takes minutes, sometimes an hour, so the app does not wait on one request: the router writes
the job down when it accepts it — a restart does not lose it — and answers `202`; a job runner in
the router's process claims it, **once**, runs it on an engine off the request path, and the app
asks how it is going and fetches the clip when it is done. Every write the runner makes is guarded
by its claim, so a job taken away from it — deleted by its app or the operator, or queued again
after its router stopped saying it was alive — is never written over by it.

Pure SQL and parsing here; nothing waits on a network. The router calls these off its event loop.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import dataclasses
import hashlib
import json
import math
import re
import secrets
import time
from typing import Any, Callable, Iterator, Optional, Sequence

from . import audio_header, request_tag
from .engines import GUIDANCE, NO_SOUND, SOURCE_VIDEO, SPEECH_TRACK, multipart, openai_api
from .hosted_video import Limits

#: The path a job is started on, and under which it is read, fetched and removed (OpenAI's).
PATH = "/v1/videos"
#: What a job is while it waits, while an engine makes it, and once it has ended (OpenAI's words).
QUEUED, IN_PROGRESS, COMPLETED, FAILED = "queued", "in_progress", "completed", "failed"
ACTIVE = (QUEUED, IN_PROGRESS)
#: The longest prompt a job may carry, as a picture's (pytorch_tasks.json's text-to-image).
MAX_PROMPT = 4000
#: A picture to bring to life, or one to draw from: at most this many bytes, as one of D242's.
MAX_PICTURE_BYTES = 4 * 2**20
#: The most pixels a picture may say it has, and the longest its side may be to its shortest, read
#: from its header before anything else is done with it — D242's bounds, which the machine holds
#: again when it decodes it (D284).
MAX_PICTURE_PIXELS = 16_000_000
PICTURE_SIDES_RATIO = 8
#: Reference pictures a job may send (D284): at most this many, each at least this many pixels on
#: its shorter side. The most is the most any engine takes — a hosted API's (`Limits.most_references`,
#: 6 for Gemini's clips) — read before the job's model is known to its engine (D385); each model is
#: then held to its own: `MACHINE_MOST_REFERENCES` for the pool's own builds, what the `text-to-video`
#: task's shape takes (held by a test), and a hosted API's limits for its clips.
MAX_REFERENCE_IMAGES = 6
MACHINE_MOST_REFERENCES = 3
REFERENCE_LEAST_SIDE = 16
#: How each picture format starts: read by its bytes, never by what the request calls it (D242).
_PICTURE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpeg"))
#: A JPEG's frame headers, which say its size: the SOF markers, C0 to CF but for DHT (C4), JPG (C8)
#: and DAC (CC), which are no frame headers.
_JPEG_FRAMES = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
#: The most markers and fill bytes a JPEG's header is read through for its frame header.
_JPEG_MOST_STEPS = 100_000
#: The most chunks a PNG is read through, before its image data, for an animation's control chunk.
_PNG_MOST_CHUNKS = 1_000
#: The fields a job reads; any other is refused by name, or dropped where the app allows drops.
FIELDS = frozenset({"model", "prompt", "seconds", "size", "input_reference", "reference_images", "seed",
                    "negative_prompt", "steps", "guidance", "input_audio", "consent", "source_video", "sound",
                    "client_ref"})
#: What a job's `client_ref` is (D387): the app's own reference for it, held to `X-GPM-Tag`'s rule.
CLIENT_REF_RULE = "`client_ref` is " + request_tag.RULE
#: A job's id, as `source_video` names one (D354): `new_id`'s shape.
_JOB_ID = re.compile(r"^video_[0-9a-f]{32}$")
#: The most a source clip may be, in bytes, whatever `videos.foley.max_mb` says: D334's bound for a
#: clip read, within a pool's default request.
SOURCE_MOST_BYTES = 16_000_000
#: The fields a job giving a clip sound may not name with `source_video` (D354): its
#: length and size are its source's, and it draws nothing from a picture, a track or guidance.
_NOT_WITH_SOURCE = ("seconds", "size", "input_reference", "reference_images", "input_audio", "consent",
                    "negative_prompt", "guidance")
#: A `data:` address of a picture, and nothing else.
_DATA_URL = re.compile(r"^data:image/(png|jpeg|jpg|webp);base64,(.*)$", re.DOTALL | re.IGNORECASE)
#: A `data:` address of a speech track (D337): any audio type it says, for the track is read
#: by its own first bytes, never by what the address calls it.
_DATA_AUDIO = re.compile(r"^data:audio/[A-Za-z0-9.+-]{1,40};base64,(.*)$", re.DOTALL | re.IGNORECASE)
#: The shortest speech track a clip follows: a line, not a voice to clone (a sample's 5 s is that).
MIN_TRACK_SECONDS = 1.0
#: What a job's row records of a speech track's attestation (D337), as a voice's is (D253).
ATTESTED = "attested"
#: How many UTC days of counts of speech-driven jobs are kept, today's among them.
SPEECH_DAYS_KEPT = 7
_SIZE = re.compile(r"^([1-9][0-9]{1,4})x([1-9][0-9]{1,4})$")
#: The context the owner's digest is taken under: no other digest of the same key matches it.
_OWNER_CONTEXT = b"gpm video job owner v1\0"
_SEED_MAX = 2**63 - 1
#: The context a workload's `owner` is taken under (D394): its jobs are the workload's, whichever of its
#: keys started them, so a key rotated loses none.
_WORKLOAD_CONTEXT = b"gpm video job workload v1\0"
#: Why a workload's unfinished job failed when its workload was over (D394): ended — by the program or
#: the operator that made it, or unused — its hours run out, or its dollars.
WORKLOAD_ENDED, WORKLOAD_TIME_UP, WORKLOAD_CAP_REACHED = \
    "workload_ended", "workload_time_up", "workload_cap_reached"
_OVER_WORDS = {
    WORKLOAD_ENDED: "its workload was ended before the clip was made",
    WORKLOAD_TIME_UP: "its workload's time ran out before the clip was made",
    WORKLOAD_CAP_REACHED: "its workload reached its spending cap before the clip was made",
}
#: What a workload's queued job waits for (D394): a machine found and coming up; none to rent that
#: suits it now; no more rented, its machines having failed alike (D313); its turn on one that serves.
MACHINE_STARTING, NO_MACHINE_AVAILABLE, RENTING_STOPPED, WAITING_TURN = \
    "machine_starting", "no_machine_available", "renting_stopped", "waiting_turn"
#: What the supervisor says of a model whose machine serves: its jobs wait their turn.
READY = "ready"
_WAITING_WORDS = {
    MACHINE_STARTING: "a machine for this workload is starting; the job runs once it is ready",
    NO_MACHINE_AVAILABLE: "no machine that suits this workload, within its budget and the pool's limits, can be rented at "
                          "present; the pool keeps looking",
    RENTING_STOPPED: "this workload's machines failed one after another the same way, so the pool rents no more for it",
    WAITING_TURN: "the workload's machines are making other clips; the job waits its turn",
}
#: Why no machine is rented for a workload where its own hours, dollars or model are the reason, said
#: in place of `NO_MACHINE_AVAILABLE`'s own words: what the renting found, in words an application reads.
NONE_IN_TIME, NONE_READY_SOON_ENOUGH, NONE_WITHIN_BUDGET, NONE_POOL_LIMIT = "hours", "preparing", "budget", "pool"
NONE_WORDS = {
    NONE_IN_TIME: "no machine could be ready within what is left of this workload's hours, so none is rented",
    NONE_READY_SOON_ENOUGH: "every machine on offer would take longer to fetch the model than this pool gives one to "
                            "be ready, so none is rented; the pool keeps looking",
    NONE_WITHIN_BUDGET: "what is left of this workload's dollars does not pay for a machine to the end of its hours, so "
                        "none is rented; the pool looks again as they run down",
    NONE_POOL_LIMIT: "this pool can rent no further machine at present: a limit of its own holds it back, not one of this "
                     "workload's; it rents one as soon as it can",
}
#: The most a job's machine may be taken from under it with its runs given back (D394). A job that takes
#: its machine down with it cannot always be told from one whose machine was outbid, and each time costs
#: the workload another machine's start: past this it fails `host_lost`.
MOST_GIVEN_BACK = 3

#: The columns an app's reads take: never `request` — what it sent, a picture among it, is read
#: only by the runner that claims the job.
_SHOWN = ("id, owner, app, model, status, progress, seconds, size, public_key, created_at, queued_at, not_before, "
          "cost_usd, cost_max_usd, held_usd, charged_at, client_ref, "
          "attempts, claimed_by, heartbeat_at, started_at, finished_at, expires_at, host_id, served_model, "
          "clip_bytes, media_type, error_code, error_message, workload")
#: Failures whose words are the engine's, which may repeat what the app sent: the operator sees
#: only their code.
ENGINE_WORDS = frozenset({"engine_refused", "engine_failed", "content_refused"})
#: A hosted API's clip whose start is being sent (D340): its `provider_job` until the
#: provider's name for the operation is written — no name a provider gives, which never has a `/`.
STARTING = "/starting"


@dataclasses.dataclass
class Charge:
    """What a hosted API's operation is charged by the transition that ends it (D340): in
    that transaction, once — a job whose operation was started (`provider_job` set) and is not yet
    charged (`charged_at` NULL) is charged `amount` (None: its `held_usd`; never more than it), and
    the request log gets the row that says so, with these fields. A transition that finds the job
    not started, or charged already, charges nothing. `charged`: what the write charged, set once its
    transaction has committed — readable even by a run stopped while the write was in its thread; a
    transaction rolled back leaves it unset. A transition given no charge charges a started operation
    its hold: nothing is ever ended uncharged."""

    amount: Optional[float]
    outcome: str
    reason: Optional[str]
    status_code: Optional[int] = None
    latency_ms: Optional[float] = None
    request_bytes: Optional[int] = None
    charged: Optional[float] = None
    #: What `_charge` wrote in the transaction still open; `charged` once it commits.
    pending: Optional[float] = dataclasses.field(default=None, repr=False)


#: The fields every job is read for; what else a hosted API's clip takes, its limits say.
_ALWAYS = frozenset({"model", "prompt", "seconds", "size"})


@dataclasses.dataclass(frozen=True)
class SourceClip:
    """What the pool knows of a job a new one names as its source (D354), from its row
    alone — nothing is read from the clip: its state, when it goes, the length and size it was asked
    at, what its clip is served as, and how many bytes the clip is (as sealed, less the seal's)."""

    status: str
    expires_at: Optional[float]
    seconds: int
    size: str
    media_type: Optional[str]
    clip_bytes: Optional[int]


class ClientRefInUse(Exception):
    """A job of the same key, still kept, carries the `client_ref` a new one names (D387): `video_id`
    is that job's. Nothing of the new one is written."""

    def __init__(self, video_id: str, client_ref: str):
        super().__init__(video_id)
        self.video_id, self.client_ref = video_id, client_ref


class WorkloadOver(Exception):
    """The workload a job was asked of is over, or its hours are past (D394): nothing is written."""


class VideoRefused(Exception):
    """A request the pool will not start a job for: its status, reason and words."""

    def __init__(self, status: int, reason: str, detail: str, limit: Optional[str] = None):
        super().__init__(detail)
        self.status, self.reason, self.detail, self.limit = status, reason, detail, limit


@dataclasses.dataclass(frozen=True)
class VideoRequest:
    """What a job asks, as the pool read it: its model, what the app sees of it, and the inputs its
    engine is sent (the `text-to-video` task's `predict` shape, S25 §2)."""

    model: str
    seconds: int
    size: str
    inputs: dict[str, Any]
    #: Fields the request named that no engine takes, dropped because the app said so.
    dropped: tuple[str, ...] = ()
    #: A speech track's length, as its header says, where the job carries one (D337).
    track_seconds: Optional[float] = None
    #: What the job's row records of its app's attestation, where it carries a speech track.
    consent: Optional[str] = None
    #: The finished job whose clip it gives sound to, where it names one (D354): its
    #: clip is opened, and put in `inputs`, by the router once the job is otherwise accepted.
    source_video: Optional[str] = None
    #: The app's own reference for the job (D387): opaque, kept and echoed, read by nothing else.
    client_ref: Optional[str] = None

    @property
    def carries(self) -> frozenset[str]:
        """What it carries besides text (D143): a picture to bring to life, reference pictures to draw
        from (D284), guidance (D326), a speech track (D337), a source clip (D354), an ask
        for no sound (D376), or nothing."""
        return carried(self.inputs) | (frozenset({SOURCE_VIDEO}) if self.source_video is not None else frozenset())


#: Everything a job may carry besides text, as `carried` names it.
#: A source clip is not among them: a job carrying one is for a video-to-audio model alone, whose
#: jobs carry nothing else (D354).
CARRIED = frozenset({"image", "reference_images", GUIDANCE, SPEECH_TRACK, NO_SOUND})


def carried(inputs: dict[str, Any]) -> frozenset[str]:
    """What a job's inputs, as its engine is sent them, carry besides text (D143): `image`, a picture
    to bring to life (D262); `reference_images`, pictures whose people and objects it draws (D284);
    `guidance`, a `guidance` over 1 or a negative prompt — what a build distilled to draw without
    guidance refuses (D297), so the job goes to a build that takes it (D326); `speech_track`, the
    speech its clip follows (`audio`), sent only to a build whose engine says it takes one
    (D337); `source_video`, a finished clip given sound (`video`), sent only to a video-to-audio
    build (D354); `no_sound`, a clip asked for with no sound track (`sound: false`), sent only
    to a build whose engine says it takes that (D376)."""
    found = set()
    if inputs.get("video") is not None:
        found.add(SOURCE_VIDEO)
    if inputs.get("image") is not None:
        found.add("image")
    if inputs.get("images"):
        found.add("reference_images")
    if inputs.get("audio") is not None:
        found.add(SPEECH_TRACK)
    if inputs.get("sound") is False:
        found.add(NO_SOUND)
    guidance = inputs.get("guidance")
    if inputs.get("negative_prompt") is not None or (
            isinstance(guidance, (int, float)) and not isinstance(guidance, bool) and guidance > 1):
        found.add(GUIDANCE)
    return frozenset(found)


def owner_of(token: str) -> str:
    """Whose a job is: a digest of the key that made it. Keys are 32 random bytes (keys.py), so a
    plain digest cannot be walked back; a job is found by no other key."""
    return hashlib.sha256(_OWNER_CONTEXT + token.encode("utf-8", "surrogateescape")).hexdigest()


def owner_of_workload(lease_id: str) -> str:
    """Whose a workload's jobs are (D394): the workload's, known by its lease — its own for life, and
    never another's — not one key's, so every key of the workload finds them."""
    return hashlib.sha256(_WORKLOAD_CONTEXT + lease_id.encode("utf-8")).hexdigest()


def ending_code(closed_reason: Optional[str]) -> str:
    """What a workload's unfinished jobs fail with, by why its lease closed (D394)."""
    return {"dollar cap reached": WORKLOAD_CAP_REACHED, "time limit reached": WORKLOAD_TIME_UP}.get(
        closed_reason or "", WORKLOAD_ENDED)


def waiting_of(row: Any, machines: dict[str, Any], since: float,
               builds: Optional[dict[str, str]] = None) -> Optional[dict[str, Any]]:
    """Why a workload's queued job waits (D394), as its object says it: `{code, since, message}` — from
    what the supervisor last said of its model's machines (`machines`), or, before its first pass, a
    machine starting since the workload was made (`since`). None for any other job. A job that named
    the model's build by its tag is found by `builds`, the workload's models and their tags."""
    if row["status"] != QUEUED or not row["workload"]:
        return None
    asked = row["model"]
    model = asked if asked in machines else next((m for m, tag in (builds or {}).items() if tag == asked), asked)
    said = machines.get(model) or {"code": MACHINE_STARTING, "since": since}
    code = said["code"]
    if code not in _WAITING_WORDS:  # `ready`: its turn, counted from when it last went into the queue
        code, said = WAITING_TURN, {"since": row["queued_at"]}
    return {"code": code, "since": int(said["since"]), "message": said.get("message") or _WAITING_WORDS[code]}


def machine_said(model: str, said: Optional[dict[str, Any]], since: float) -> dict[str, Any]:
    """What the machines of a workload's model are doing (D394), as the workload's status says it."""
    said = said or {"code": MACHINE_STARTING, "since": since}
    return {"model": model, "code": said["code"], "since": int(said["since"]),
            "message": said.get("message") or _WAITING_WORDS.get(said["code"])}


def _utc_day(when: float, ago: int = 0) -> str:
    """The UTC day `when` falls on, or the one `ago` days before it, as `YYYY-MM-DD` (as voices')."""
    return time.strftime("%Y-%m-%d", time.gmtime(when - ago * 86_400))


def new_id() -> str:
    return f"video_{secrets.token_hex(16)}"


def _whole(value: Any, field: str, low: int, high: int) -> int:
    """A whole number from `low` to `high`, sent as a number or — in a form, as OpenAI's own
    `seconds` is — as its digits."""
    digits = value.strip() if isinstance(value, str) else None
    # At most 20 digits — more than any bound here — before `int` reads them: a long run of digits
    # is refused, not turned into a number Python itself refuses.
    if digits is not None and digits.isascii() and digits.isdecimal() and len(digits) <= 20:
        value = int(digits)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise VideoRefused(400, "invalid_field", f"`{field}` is a whole number from {low} to {high}")
    return value


def _number(value: Any, field: str, low: float, high: float) -> float:
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            pass
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise VideoRefused(400, "invalid_field", f"`{field}` is a number from {low:g} to {high:g}")
    return float(value)


def _text(value: Any, field: str, required: bool) -> Optional[str]:
    if value is None and not required:
        return None
    if not isinstance(value, str) or (required and not value.strip()) or len(value) > MAX_PROMPT:
        raise VideoRefused(400, "invalid_field", f"`{field}` is text of at most {MAX_PROMPT} characters"
                           + (", not empty" if required else ""))
    return value


def client_ref_of(value: Any) -> Optional[str]:
    """A job's `client_ref` (D387): None where it is left out or null, else text `X-GPM-Tag`'s
    rule allows (D370) — or `400 invalid_field` naming it."""
    if value is None:
        return None
    if not request_tag.well_formed(value):
        raise VideoRefused(400, "invalid_field", CLIENT_REF_RULE)
    return value


def _sound(value: Any, form: bool) -> Optional[bool]:
    """`sound` (D376): JSON's true or false, or a form's `true` or `false`; None where it is
    left out or null — the model's own way, with sound where it makes some."""
    if value is None:
        return None
    if not form and isinstance(value, bool):
        return value
    if form and isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise VideoRefused(400, "invalid_field", "`sound` is true or false: false asks for a clip with no sound track; "
                                             "left out, a clip has the sound its model makes")


def picture_size(data: bytes) -> Optional[tuple[int, int]]:
    """The width and height a PNG, JPEG or WebP file says it has, read from its header — no pixel
    decoded, nothing but the bytes that say it — or None where it says none this reads."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(data) < 24 or data[12:16] != b"IHDR":
            return None
        size = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    elif data.startswith(b"\xff\xd8"):
        found = _jpeg_size(data)
        if found is None:
            return None
        size = found
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        kind, body = data[12:16], data[20:]
        if kind == b"VP8 " and len(body) >= 10 and body[3:6] == b"\x9d\x01\x2a":
            size = int.from_bytes(body[6:8], "little") & 0x3FFF, int.from_bytes(body[8:10], "little") & 0x3FFF
        elif kind == b"VP8L" and len(body) >= 5 and body[0] == 0x2F:
            bits = int.from_bytes(body[1:5], "little")
            size = (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        elif kind == b"VP8X" and len(body) >= 10:
            size = int.from_bytes(body[4:7], "little") + 1, int.from_bytes(body[7:10], "little") + 1
        else:
            return None
    else:
        return None
    return size if size[0] > 0 and size[1] > 0 else None


def _jpeg_size(data: bytes) -> Optional[tuple[int, int]]:
    """A JPEG's size from its first frame header, read past the segments before it by their lengths;
    None where the scan or the end comes first, or a segment is not one."""
    at, steps = 2, 0
    while at + 4 <= len(data) and steps < _JPEG_MOST_STEPS:
        steps += 1
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:  # a fill byte before a marker
            at += 1
            continue
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:  # markers with no segment
            at += 2
            continue
        if marker in (0xD9, 0xDA):  # the end, or the scan: no frame header came before it
            return None
        length = int.from_bytes(data[at + 2:at + 4], "big")
        if length < 2:
            return None
        if marker in _JPEG_FRAMES:
            if at + 9 > len(data):
                return None
            return int.from_bytes(data[at + 7:at + 9], "big"), int.from_bytes(data[at + 5:at + 7], "big")
        at += 2 + length
    return None


def moves(data: bytes) -> bool:
    """Whether a picture's header says it is animated — an animated PNG's `acTL` chunk, which comes
    before its first `IDAT`, or an extended WebP's animation flag — which the engine refuses (D242:
    one still picture). A JPEG's further images (MPF: a phone's gain map or depth map, a second
    view) are not frames of it: the engine reads its first, the picture itself (D284)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        at = 8
        for _ in range(_PNG_MOST_CHUNKS):
            if at + 8 > len(data):
                return False
            kind = data[at + 4:at + 8]
            if kind == b"acTL":
                return True
            if kind in (b"IDAT", b"IEND"):
                return False
            at += 12 + int.from_bytes(data[at:at + 4], "big")
        return False
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and data[12:16] == b"VP8X" and len(data) > 20:
        return bool(data[20] & 0x02)
    return False


def _picture(data: bytes, field: str = "input_reference", least_side: int = 1) -> str:
    """A picture sent in — to bring to life, or to draw from — checked as far as the pool reads one
    (D242 (4)): its length, its format by its first bytes, and the size its header says: at most
    `MAX_PICTURE_PIXELS`, no side more than `PICTURE_SIDES_RATIO` times the other, the shorter at
    least `least_side` (D284) — and that it is still, not animated. Decoded, bounded again and
    scaled on the machine, by the engine."""
    if not data or len(data) > MAX_PICTURE_BYTES:
        raise VideoRefused(400, "invalid_field", f"`{field}` is one picture of at most {MAX_PICTURE_BYTES // 2**20} MB")
    is_webp = data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if not is_webp and not any(data.startswith(magic) for magic, _ in _PICTURE_MAGIC):
        raise VideoRefused(400, "invalid_field", f"`{field}` is a PNG, JPEG or WebP picture")
    size = picture_size(data)
    if size is None:
        raise VideoRefused(400, "invalid_field", f"`{field}` is a PNG, JPEG or WebP picture whose header says its size")
    width, height = size
    if width * height > MAX_PICTURE_PIXELS:
        raise VideoRefused(400, "invalid_field", f"`{field}` is a picture of at most "
                                                 f"{MAX_PICTURE_PIXELS // 1_000_000} megapixels; this one says {width}x{height}")
    if max(width, height) > PICTURE_SIDES_RATIO * min(width, height):
        raise VideoRefused(400, "invalid_field", f"`{field}` is a picture no more than {PICTURE_SIDES_RATIO} times as "
                                                 f"long as it is wide; this one says {width}x{height}")
    if min(width, height) < least_side:
        raise VideoRefused(400, "invalid_field", f"`{field}` is a picture at least {least_side} pixels on its shorter "
                                                 f"side; this one says {width}x{height}")
    if moves(data):
        raise VideoRefused(400, "invalid_field", f"`{field}` is one still picture, not an animated PNG or WebP")
    return base64.b64encode(data).decode("ascii")


def _picture_from_text(value: Any, field: str = "input_reference", least_side: int = 1) -> str:
    """A picture sent as text: a `data:` address, never a link or a provider's file."""
    if not isinstance(value, str):
        raise VideoRefused(400, "invalid_field", f"`{field}` is a picture: a `data:` address, or a file of a form")
    found = _DATA_URL.match(value.strip())
    if found is None:
        raise VideoRefused(400, "media_not_inline", f"{field}: send the picture inside the request, as a "
                                                    "`data:` address or a file of a form — never a link or a file id")
    encoded = found.group(2)
    if len(encoded) > (MAX_PICTURE_BYTES * 4) // 3 + 8:
        raise VideoRefused(400, "invalid_field", f"`{field}` is one picture of at most {MAX_PICTURE_BYTES // 2**20} MB")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VideoRefused(400, "invalid_field", f"`{field}` is not base64") from exc
    return _picture(data, field, least_side)


def _references_from_text(value: Any) -> list[str]:
    """`reference_images` in JSON (D284): a list of 1 to `MAX_REFERENCE_IMAGES` pictures, each a
    `data:` address held as `input_reference` is, its shorter side at least `REFERENCE_LEAST_SIDE`."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_REFERENCE_IMAGES:
        raise VideoRefused(400, "invalid_field", f"`reference_images` is a list of 1 to {MAX_REFERENCE_IMAGES} "
                                                 "pictures, each a `data:` address")
    return [_picture_from_text(item, f"reference_images[{at}]", REFERENCE_LEAST_SIDE) for at, item in enumerate(value)]


def _from_json(body: bytes) -> dict[str, Any]:
    found = openai_api.members(body)
    if found is None:
        raise VideoRefused(400, "model_missing", "the body is one JSON object in UTF-8, or a form")
    seen: set[str] = set()
    fields: dict[str, Any] = {}
    for key, value, _, _ in found:
        folded = key.casefold()
        if folded in seen:
            raise VideoRefused(400, "ambiguous_field", f"the body names `{key}` more than once or in another letter "
                                                       "case; name it once, in lower case")
        seen.add(folded)
        if folded in FIELDS and key != folded:
            raise VideoRefused(400, "ambiguous_field", f"`{key}`: name it in lower case")
        fields[key] = value
    if "input_reference" in fields and fields["input_reference"] is not None:
        fields["input_reference"] = _picture_from_text(fields["input_reference"])
    elif "input_reference" in fields:
        del fields["input_reference"]
    if fields.get("reference_images") not in (None, []):
        fields["reference_images"] = _references_from_text(fields["reference_images"])
    elif "reference_images" in fields:
        del fields["reference_images"]  # null or none: no reference pictures (D284)
    return fields


class _TrackBytes(bytes):
    """A speech track sent as a file of a form: its bytes, told apart from a `data:` address."""


def _track_from_text(value: Any, most_bytes: int) -> bytes:
    """A speech track sent as text (D337): a `data:` address of audio, never a link or a
    file id; its length bounded before it is decoded."""
    if not isinstance(value, str):
        raise VideoRefused(400, "invalid_field", "`input_audio` is a speech track: a `data:` address, or a file of "
                                                 "a form")
    found = _DATA_AUDIO.match(value.strip())
    if found is None:
        raise VideoRefused(400, "media_not_inline", "input_audio: send the speech track inside the request, as a "
                                                    "`data:audio/…;base64,` address or a file of a form — never a "
                                                    "link or a file id")
    encoded = found.group(1)
    if len(encoded) > (most_bytes * 4) // 3 + 8:
        raise VideoRefused(400, "invalid_field", f"`input_audio` is a speech track of at most {most_bytes / 1e6:g} MB "
                                                 "(videos.speech_driven.max_audio_mb)")
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VideoRefused(400, "invalid_field", "`input_audio` is not base64") from exc


def _track(data: bytes, speech: Any) -> audio_header.AudioFacts:
    """A speech track held to its bounds (D337), from its header and never decoded here —
    the reader voices use (D253 (2), D319 (2)): WAV, FLAC or MP3, told by its first bytes, 8 to
    48 kHz, one or two channels, `MIN_TRACK_SECONDS` to `videos.speech_driven.max_seconds` long and
    at most `videos.speech_driven.max_audio_mb`."""
    most = int(speech.max_audio_mb * 1_000_000)
    if not data or len(data) > most:
        raise VideoRefused(400, "invalid_field", f"`input_audio` is a speech track of at most {most / 1e6:g} MB "
                                                 "(videos.speech_driven.max_audio_mb)")
    try:
        facts = audio_header.read(data)
    except audio_header.AudioRefused as refused:
        # The reader's own fixed words, said of a track rather than a voice's sample.
        raise VideoRefused(400, "invalid_field", "input_audio: " + refused.why.replace("the sample", "the track")) \
            from None
    if not MIN_TRACK_SECONDS <= facts.seconds <= speech.max_seconds:
        raise VideoRefused(400, "invalid_field", f"`input_audio` is {facts.seconds:.1f} s; a speech track a clip "
                                                 f"follows is {MIN_TRACK_SECONDS:g} to {speech.max_seconds} s on this "
                                                 "pool (videos.speech_driven.max_seconds)")
    return facts


def _from_form(content_type: str, body: bytes) -> dict[str, Any]:
    """OpenAI's own client sends a job as a form (its `input_reference` a file); read as the pool
    reads every form (D144): each field once, plain text, the picture's bytes untouched — but for
    `reference_images` (D284), a file part each, named alike, the way a form sends a list. A field
    the pool reads, named in another letter case, is refused rather than taken for another field."""
    try:
        parts = multipart.parse(content_type, body, max_parts=len(FIELDS) + 4 + MAX_REFERENCE_IMAGES,
                                repeatable=frozenset({"reference_images"}))
        fields: dict[str, Any] = {}
        references: list[str] = []
        for part in parts:
            if part.name.casefold() in FIELDS and part.name != part.name.casefold():
                raise VideoRefused(400, "ambiguous_field", f"`{part.name}`: name it in lower case")
            if part.name == "input_reference":
                fields[part.name] = _picture(part.data) if part.filename is not None else \
                    _picture_from_text(multipart.field(parts, part.name))
            elif part.name == "input_audio":
                # A speech track (D337): its bytes as sent, read once the switch and the
                # attestation have been held — a file of the form, or a `data:` address.
                fields[part.name] = _TrackBytes(part.data) if part.filename is not None else \
                    multipart.field(parts, part.name)
            elif part.name == "reference_images":
                if part.filename is None:
                    raise VideoRefused(400, "bad_upload", "`reference_images` in a form: send each picture as a file "
                                                          "of the form, under that name")
                if len(references) == MAX_REFERENCE_IMAGES:
                    raise VideoRefused(400, "invalid_field", f"`reference_images` is 1 to {MAX_REFERENCE_IMAGES} "
                                                             "pictures")
                references.append(_picture(part.data, f"reference_images[{len(references)}]", REFERENCE_LEAST_SIDE))
            elif part.filename is not None:
                raise VideoRefused(400, "bad_upload", f"`{part.name}` is a text field, not a file")
            else:
                fields[part.name] = multipart.field(parts, part.name)
        if references:
            fields["reference_images"] = references
    except multipart.BadUpload as exc:
        raise VideoRefused(400, "bad_upload", f"the upload could not be read as one clean form: {exc.why}") from exc
    return fields


def read_request(content_type: str, body: bytes, settings: Any, *, lenient: bool = False,
                 fps_of: Optional[Callable[[str], int]] = None, speech_off: Optional[str] = "",
                 limits_of: Optional[Callable[[str], Optional[Limits]]] = None,
                 source_of: Optional[Callable[[str], Optional[SourceClip]]] = None,
                 now: Optional[float] = None) -> VideoRequest:
    """A job's request, read once (D141): its model, prompt, length, size and what it is drawn from —
    a picture to start from, reference pictures (D284), a speech track its clip follows
    (D337) — JSON, or a form as OpenAI's client sends one. Every value is held to the pool's
    bounds here, before anything is written; a field no engine takes is refused by name, or dropped
    where the app sent `X-GPM-Unsupported: drop` — never a picture or a track. Its frames are its
    seconds at its model's frame rate, `fps_of(model)` — what the model's catalog entry states, else
    the pool's `videos.fps` (D296) — or, with a track, the track's seconds at it.

    `speech_off` says why the key presented may not send a speech track (None: it may); unsaid, as
    `videos.speech_driven` says of the shared workload's keys.

    A model whose clips a hosted API makes is read against that API's own limits too (`limits_of`,
    D340): its sizes, its shortest and longest clip, its frame rate, and the fields it takes
    — so a job it could not make is refused here, before any call, and never held or charged. It
    takes no speech track: one sent is refused, never dropped.

    A job naming `source_video` gives that finished clip sound (D354): `source_of(id)`
    is the job of the key presented by that id, past its time or not (None: no such job of this
    key's), and the bounds are held on what it says (`_giving_sound`).

    `sound: false` (D376) asks for a clip with no sound track: put in the engine's inputs
    (`sound`), refused where it contradicts the job — with `source_video` or `input_audio` — and,
    for a hosted API's clip, refused as a field it does not take or dropped where drops are allowed.
    `sound: true` is the model's own way and asks nothing.

    `client_ref` (D387), the app's own reference for the job, is held to `X-GPM-Tag`'s rule and
    carried on the request read, never in what an engine is sent."""
    kind = content_type.split(";")[0].strip().lower()
    form = kind == "multipart/form-data"
    fields = _from_form(content_type, body) if form else _from_json(body)
    unknown = sorted(k for k in fields if k not in FIELDS)
    if unknown and not lenient:
        raise VideoRefused(400, "unsupported_feature",
                           f"a video job takes no {', '.join(f'`{k}`' for k in unknown)}; remove it, or send "
                           "`X-GPM-Unsupported: drop` to have it dropped")
    model = fields.get("model")
    if not isinstance(model, str) or not model:
        raise VideoRefused(400, "model_missing", "the request names no model")
    # The app's own reference (D387): the pool's alone, taken out before anything is read for an
    # engine, and put on the job as it is read.
    reference = client_ref_of(fields.pop("client_ref", None))
    # `sound` (D376): only false asks anything — true is the model's own way, never sound
    # added to a model that makes none — so only false is kept, to be held, refused or dropped.
    if _sound(fields.pop("sound", None), form) is False:
        fields["sound"] = False
    limits = limits_of(model) if limits_of is not None else None
    if limits is not None:
        if fields.get("source_video") is not None:
            raise VideoRefused(400, "input_not_accepted", f"{model!r}'s clips are made by a hosted API, which gives no "
                                                          "finished clip sound (`source_video`, D354)")
        if fields.get("input_audio") is not None:
            raise VideoRefused(400, "input_not_accepted", f"{model!r}'s clips are made by a hosted API, which takes no "
                                                          "speech track (D337)")
        unknown = unknown + _beyond(model, fields, limits, lenient)
    elif len(fields.get("reference_images") or []) > MACHINE_MOST_REFERENCES:
        # The pool's own builds take fewer than the most any engine does (D385): said with the limit.
        raise VideoRefused(400, "invalid_field", f"`reference_images`: {model!r} takes at most "
                                                 f"{MACHINE_MOST_REFERENCES} reference pictures")
    if fields.get("source_video") is not None:
        return dataclasses.replace(_giving_sound(model, fields, settings, tuple(unknown), source_of,
                                                 time.time() if now is None else now), client_ref=reference)
    speech = settings.speech_driven
    if speech_off == "":
        speech_off = None if speech.allows(None) else speech.why_off(None)
    track, facts, consent = fields.get("input_audio"), None, fields.get("consent")
    if track is None:
        if consent is not None:
            raise VideoRefused(400, "invalid_field", "`consent` goes with `input_audio`: it attests the people a "
                                                     "speech track's clip shows and makes heard agreed")
    else:
        # The switch first, then the attestation: a pool that takes no track says so whatever is sent.
        if speech_off is not None:
            raise VideoRefused(403, "speech_driven_off", "a video job carries a speech track only where the operator "
                                                         f"turns it on: {speech_off}")
        if not (consent is True if not form else isinstance(consent, str) and consent.strip().lower() == "true"):
            raise VideoRefused(400, "consent_required", "a clip that follows a speech track is made only with "
                                                        "consent: true — the app's statement that the people it shows "
                                                        "and makes heard agreed, or are not real people")
        if fields.get("sound") is False:
            raise VideoRefused(400, "invalid_field", "`sound: false` asks for a clip with no sound, and `input_audio` is "
                                                     "the sound its clip follows and carries: send one or the other")
        if fields.get("input_reference") is None:
            raise VideoRefused(400, "invalid_field", "`input_audio` makes a picture speak: send the picture as "
                                                     "`input_reference` with it")
        data = bytes(track) if isinstance(track, _TrackBytes) else \
            _track_from_text(track, int(speech.max_audio_mb * 1_000_000))
        facts = _track(data, speech)
        track = base64.b64encode(data).decode("ascii")
    prompt = _text(fields.get("prompt"), "prompt", required=facts is None)
    if facts is not None and prompt is not None and not prompt.strip():
        raise VideoRefused(400, "invalid_field", f"`prompt` is text of at most {MAX_PROMPT} characters, not empty — or "
                                                 "left out, for the model's own")
    if facts is not None:
        # The clip is the track's length (D337), under the track's own bound: a `seconds`
        # shorter is refused, one longer cut to the track.
        longest = math.ceil(round(facts.seconds, 6))
        seconds = longest
        if fields.get("seconds") is not None:
            asked = _whole(fields["seconds"], "seconds", 1, max(speech.max_seconds, longest))
            if asked < facts.seconds - 1e-6:
                raise VideoRefused(400, "invalid_field", f"`seconds` ({asked}) is shorter than the speech track "
                                                         f"({facts.seconds:.1f} s): the clip is the track's length — "
                                                         "leave `seconds` out")
    elif limits is None:
        seconds = _whole(fields.get("seconds", settings.default_seconds), "seconds", 1, settings.max_seconds)
    else:
        seconds = _hosted_seconds(model, fields.get("seconds"), settings, limits)
    size = fields.get("size", settings.default_size if limits is None else limits.default_size)
    shape = _SIZE.match(size) if isinstance(size, str) else None
    if shape is None:
        raise VideoRefused(400, "invalid_field", "`size` is `WIDTHxHEIGHT`, in pixels")
    width, height = int(shape.group(1)), int(shape.group(2))
    if limits is not None:
        made = sorted((s for s in limits.sizes if max(_sides(s)) <= settings.max_side), key=_sides)
        if f"{width}x{height}" not in made:
            raise VideoRefused(400, "invalid_field", f"`size`: {model!r}'s clips are made at "
                                                     f"{', '.join(made) or 'no size within videos.max_side'}")
    elif width % 16 or height % 16 or not (64 <= width <= settings.max_side and 64 <= height <= settings.max_side):
        raise VideoRefused(400, "invalid_field",
                           f"`size`: each side a multiple of 16, from 64 to {settings.max_side} pixels")
    fps = limits.fps if limits is not None else fps_of(model) if fps_of is not None else settings.fps
    if facts is not None:
        # The whole clip's frames, the track's seconds at its model's rate: bounded by the track's own
        # bound, never by `videos.max_frames`, which keeps bounding every other clip (D337).
        frames = max(1, math.ceil(round(facts.seconds * fps, 6)))
    else:
        frames = seconds * fps
        if frames > settings.max_frames:
            raise VideoRefused(400, "invalid_field", f"{seconds} s at {fps} frames a second, the rate this model's "
                                                     f"clips are made at, is {frames} frames; this pool makes at most "
                                                     f"{settings.max_frames} in one job")
    inputs: dict[str, Any] = {"width": width, "height": height, "frames": frames, "fps": fps}
    if prompt is not None:
        inputs = {"prompt": prompt, **inputs}
    negative = _text(fields.get("negative_prompt"), "negative_prompt", required=False)
    if negative is not None:
        inputs["negative_prompt"] = negative
    if fields.get("seed") is not None:
        inputs["seed"] = _whole(fields["seed"], "seed", 0, _SEED_MAX)
    if fields.get("steps") is not None:
        inputs["steps"] = _whole(fields["steps"], "steps", 1, 100)
    if fields.get("guidance") is not None:
        inputs["guidance"] = _number(fields["guidance"], "guidance", 0, 50)
    if "input_reference" in fields:
        inputs["image"] = fields["input_reference"]
    if fields.get("reference_images"):
        # Reference pictures (D284): the `text-to-video` task's `images`, as D242's are a picture's.
        inputs["images"] = list(fields["reference_images"])
    if facts is not None:
        # The track as sent, its bytes untouched: the engine decodes it, bounded by its header again.
        inputs["audio"] = track
    if fields.get("sound") is False:
        # A clip with no sound track (D376): sent only to a build whose engine says it
        # takes it; a model whose clips have none hands back what it always does.
        inputs["sound"] = False
    return VideoRequest(model=model, seconds=seconds, size=f"{width}x{height}", inputs=inputs,
                        dropped=tuple(unknown), track_seconds=None if facts is None else facts.seconds,
                        consent=None if facts is None else ATTESTED, client_ref=reference)


def _giving_sound(model: str, fields: dict[str, Any], settings: Any, dropped: tuple[str, ...],
                  source_of: Optional[Callable[[str], Optional[SourceClip]]], now: float) -> VideoRequest:
    """A job that gives a finished clip of its own key's sound (D354): `source_video`,
    `prompt` (optional: the model's own where left out), `seed` and `steps` — nothing else it is
    drawn from, and no length or size of its own, which are its source's. The source is the key's
    own job, completed and not past its time, its clip within `videos.foley.max_seconds` (the length
    it asked) and `videos.foley.max_mb` (and D334's 16 MB). Its clip is not read here: the router
    opens it once the job is otherwise accepted."""
    source = fields["source_video"]
    if not isinstance(source, str) or not _JOB_ID.match(source.strip()):
        raise VideoRefused(400, "invalid_field", "`source_video` is the id of a finished video job of this key's: "
                                                 "`video_` and 32 hex digits")
    source = source.strip()
    if fields.get("sound") is False:
        raise VideoRefused(400, "invalid_field", "`source_video` gives a finished clip sound, and `sound: false` asks "
                                                 "for a clip with none: remove `sound`")
    named = [k for k in _NOT_WITH_SOURCE if fields.get(k) is not None]
    if named:
        raise VideoRefused(400, "invalid_field", "`source_video` gives a finished clip sound: its length and size are "
                                                 "its source's, and it is drawn from nothing else — remove "
                                                 + ", ".join(f"`{k}`" for k in named))
    prompt = _text(fields.get("prompt"), "prompt", required=False)
    if prompt is not None and not prompt.strip():
        raise VideoRefused(400, "invalid_field", f"`prompt` is text of at most {MAX_PROMPT} characters, not empty — or "
                                                 "left out, for the model's own")
    inputs: dict[str, Any] = {} if prompt is None else {"prompt": prompt}
    if fields.get("seed") is not None:
        inputs["seed"] = _whole(fields["seed"], "seed", 0, _SEED_MAX)
    if fields.get("steps") is not None:
        inputs["steps"] = _whole(fields["steps"], "steps", 1, 100)
    clip = source_of(source) if source_of is not None else None
    if clip is None:
        raise VideoRefused(404, "source_video_not_found", f"no video job {source!r} for this key (another key's, "
                                                          "removed, or never made): `source_video` names a job this "
                                                          "key started")
    if clip.expires_at is not None and clip.expires_at <= now:
        raise VideoRefused(410, "source_video_expired", f"video job {source!r} is past the time it is kept "
                                                        "(videos.keep_s); its clip is gone")
    if clip.status != COMPLETED:
        said = "failed, and made no clip" if clip.status == FAILED else f"{clip.status}; its clip is not made yet"
        raise VideoRefused(409, "source_video_not_ready", f"video job {source!r} is {said} — `source_video` names a "
                                                          "completed job")
    foley = settings.foley
    if clip.seconds > foley.max_seconds:
        raise VideoRefused(400, "invalid_field", f"`source_video`: its clip is {clip.seconds} s; this pool gives sound to "
                                                 f"clips of at most {foley.max_seconds} s (videos.foley.max_seconds)")
    most = min(SOURCE_MOST_BYTES, int(foley.max_mb * 1_000_000))
    if clip.clip_bytes is not None and clip.clip_bytes > most:
        raise VideoRefused(400, "invalid_field", f"`source_video`: its clip is {clip.clip_bytes / 1e6:.1f} MB; this pool "
                                                 f"gives sound to clips of at most {most / 1e6:g} MB "
                                                 "(videos.foley.max_mb, and 16 MB at most)")
    return VideoRequest(model=model, seconds=clip.seconds, size=clip.size, inputs=inputs, dropped=dropped,
                        source_video=source)


def _sides(size: str) -> tuple[int, int]:
    width, _, height = size.partition("x")
    return int(width), int(height)


def _beyond(model: str, fields: dict[str, Any], limits: Limits, lenient: bool) -> list[str]:
    """A hosted API's clip: the fields a job may name that it takes none of (`seed`, say) refused by
    name, or dropped where the app allows drops — and the pictures it carries held to what it takes.
    The names dropped."""
    beyond = sorted(k for k in fields if k in FIELDS and k not in _ALWAYS | limits.takes and fields[k] is not None)
    if beyond and not lenient:
        raise VideoRefused(400, "unsupported_feature",
                           f"{model!r}'s clips are made by a hosted API that takes no "
                           f"{', '.join(f'`{k}`' for k in beyond)}; remove it, or send `X-GPM-Unsupported: drop` "
                           "to have it dropped")
    for key in beyond:
        del fields[key]
    references = fields.get("reference_images") or []
    if len(references) > limits.most_references:
        raise VideoRefused(400, "invalid_field", f"`reference_images`: {model!r} takes at most "
                                                 f"{limits.most_references} reference pictures")
    if references and "input_reference" in fields and not limits.picture_with_references:
        raise VideoRefused(400, "invalid_field", f"{model!r} takes a picture to start from or reference pictures, "
                                                 "not both in one job")
    return beyond


def _hosted_seconds(model: str, asked: Any, settings: Any, limits: Limits) -> int:
    """A hosted API's clip's length: what it makes, within the pool's `videos.max_seconds`; unsaid,
    the pool's `videos.default_seconds`, brought within what it makes."""
    most = min(limits.most_seconds, settings.max_seconds)
    if most < limits.least_seconds:
        raise VideoRefused(400, "invalid_field", f"{model!r}'s clips are {limits.least_seconds} s or longer, past this "
                                                 f"pool's videos.max_seconds ({settings.max_seconds})")
    if asked is None:
        return min(max(settings.default_seconds, limits.least_seconds), most)
    return _whole(asked, "seconds", limits.least_seconds, most)


def costs_of(row: Any) -> tuple[Optional[float], Optional[float]]:
    """What a job says of its money (D371), `(cost_usd, cost_max_usd)`: once it has
    ended, what it was charged, all told, and no bound; while it waits or runs, no charge yet and the
    most it can be charged as things stand — what earlier runs were charged, plus what the run in
    progress holds, or, where none holds anything, the most a run was worked out to hold when the job
    was written. Either is None where the pool cannot know it: a job written before the pool kept
    them, or one written without its bound."""
    keys = row.keys()
    spent = row["cost_usd"] if "cost_usd" in keys else None
    if row["status"] not in ACTIVE:
        return (None if spent is None else round(float(spent), 9)), None
    held = row["held_usd"] if "held_usd" in keys and row["charged_at"] is None else None
    most = held if held is not None else (row["cost_max_usd"] if "cost_max_usd" in keys else None)
    if spent is None or most is None:
        return None, None
    return None, round(float(spent) + float(most), 9)


def video_object(row: Any, waiting: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """A job as OpenAI's video paths answer it, with what it costs (`costs_of`) and what it waits for
    (`waiting_of`): fields OpenAI's object does not have, which its clients keep or ignore."""
    error = {"code": row["error_code"], "message": row["error_message"]} if row["error_code"] else None
    cost, cost_max = costs_of(row)
    return {
        "id": row["id"], "object": "video", "model": row["model"], "status": row["status"],
        "progress": 100 if row["status"] == COMPLETED else int(row["progress"] or 0),
        "created_at": int(row["created_at"]),
        "completed_at": int(row["finished_at"]) if row["status"] == COMPLETED and row["finished_at"] else None,
        "expires_at": int(row["expires_at"]) if row["expires_at"] else None,
        "seconds": str(row["seconds"]), "size": row["size"], "remixed_from_video_id": None, "error": error,
        "cost_usd": cost, "cost_max_usd": cost_max,
        "client_ref": row["client_ref"] if "client_ref" in row.keys() else None,
        "waiting": waiting,
    }


class JobsFull(Exception):
    """A key has as many jobs, or clips, as it may; or the store as many bytes."""

    def __init__(self, limit: str, detail: str):
        super().__init__(detail)
        self.limit, self.detail = limit, detail


class VideoJobs:
    """The `video_jobs` table, as both processes use it."""

    def __init__(self, db: Any):
        self.db = db

    # --- the app's side (the router's request path, off its loop) ---

    def create(self, job_id: str, owner: str, app: Optional[str], request: VideoRequest, public_key: bytes,
               settings: Any, now: Optional[float] = None, *, tag: Optional[str] = None,
               cost_max_usd: Optional[float] = None, workload: Optional[str] = None) -> dict[str, Any]:
        """Write a job down, queued — unless its key already has as many jobs or clips as it may,
        or the store is full: counted and written in one transaction, so two requests at once
        cannot both take the last place. It starts charged nothing; `cost_max_usd` is the most a run
        of it can be charged, as worked out when it is written (D371) — None where that was
        not worked out.

        A request carrying a `client_ref` (D387) that a job of the same key the pool still keeps
        carries is `ClientRefInUse`, before its limits are counted and with nothing written: the
        look and the write are one transaction, and the table's unique index holds it besides.

        A `workload`'s job (D394) is held to the workload's own limits, and `WorkloadOver` where the
        workload is over: read in the same transaction, so none is written behind its ending."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            if workload is not None:
                found = conn.execute("SELECT state, ends_at FROM workloads WHERE name = ?", (workload,)).fetchone()
                if found is None or found["state"] not in ("preparing", "serving") or (
                        found["ends_at"] is not None and found["ends_at"] <= now):
                    raise WorkloadOver()
            if request.client_ref is not None:
                held = self._holding(conn, owner, request.client_ref, now)
                if held is not None:
                    raise ClientRefInUse(held, request.client_ref)
            self._room(conn, owner, settings, now, workload)
            day = None
            if request.consent is not None:
                day = self._count_speech(conn, app, settings.speech_driven.max_per_day, now)
            conn.execute(
                "INSERT INTO video_jobs (id, owner, app, model, status, seconds, size, request, public_key, created_at, "
                "queued_at, consent, counted_day, tag, client_ref, workload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, owner, app, request.model, QUEUED, request.seconds, request.size,
                 json.dumps(request.inputs), public_key, now, now, request.consent, day, tag, request.client_ref,
                 workload))
            conn.execute("UPDATE video_jobs SET cost_usd = 0, cost_max_usd = ? WHERE id = ?", (cost_max_usd, job_id))
            return dict(conn.execute(f"SELECT {_SHOWN} FROM video_jobs WHERE id = ?", (job_id,)).fetchone())

    def holding(self, owner: str, client_ref: str, now: Optional[float] = None) -> Optional[str]:
        """The id of the job of this key the pool still keeps that carries `client_ref` (D387),
        or None — asked as a start is read, so a reference in use is said before anything else is
        done for it; `create` asks again as it writes."""
        now = time.time() if now is None else now
        rows = self.db.query("SELECT id FROM video_jobs WHERE owner = ? AND client_ref = ? AND "
                             "(expires_at IS NULL OR expires_at > ?)", (owner, client_ref, now))
        return rows[0]["id"] if rows else None

    @staticmethod
    def _holding(conn: Any, owner: str, client_ref: str, now: float) -> Optional[str]:
        """`holding`, in a transaction that may write: a job past its time — which the app no
        longer sees, and the sweep removes — lets go of its reference first, so it is free again
        at once rather than at the next sweep."""
        conn.execute("UPDATE video_jobs SET client_ref = NULL WHERE owner = ? AND client_ref = ? AND "
                     "expires_at IS NOT NULL AND expires_at <= ?", (owner, client_ref, now))
        row = conn.execute("SELECT id FROM video_jobs WHERE owner = ? AND client_ref = ?",
                           (owner, client_ref)).fetchone()
        return row["id"] if row is not None else None

    def room_for(self, owner: str, settings: Any, now: Optional[float] = None,
                 workload: Optional[str] = None) -> None:
        """`JobsFull` where a job of this key would be refused now for its limits or the store —
        asked before a source clip is opened for it (D354); `create` asks again as it writes."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            self._room(conn, owner, settings, now, workload)

    @staticmethod
    def _room(conn: Any, owner: str, settings: Any, now: float, workload: Optional[str] = None) -> None:
        """A key's limits and the store's, as a new job is held to them (D256 (4), D259 (2)) — for a
        workload's key, the workload's own limits, whichever of its keys asks (D394)."""
        whose, most_jobs, most_clips = ("key", settings.max_jobs_per_key, settings.max_clips_per_key) \
            if workload is None else ("workload", settings.max_jobs_per_workload, settings.max_clips_per_workload)
        active = conn.execute("SELECT COUNT(*) FROM video_jobs WHERE owner = ? AND status IN (?, ?)",
                              (owner, *ACTIVE)).fetchone()[0]
        if active >= most_jobs:
            raise JobsFull(f"jobs_per_{whose}", f"this {whose} has {active} video jobs queued or running, the most it "
                                                f"may (videos.max_jobs_per_{whose}); wait for one to finish")
        kept = conn.execute("SELECT COUNT(*) FROM video_jobs WHERE owner = ? AND status = ? AND expires_at > ?",
                            (owner, COMPLETED, now)).fetchone()[0]
        if kept >= most_clips:
            raise JobsFull(f"clips_per_{whose}", f"this {whose} has {kept} finished clips kept, the most it may "
                                                 f"(videos.max_clips_per_{whose}); remove one with DELETE "
                                                 "/v1/videos/{id}")
        if VideoJobs._stored(conn) >= settings.store_max_mb * 1_000_000:
            raise JobsFull("store", "the pool's store of clips is full (videos.store_max_mb); try again once "
                                    "kept clips are fetched and removed, or expire")

    @staticmethod
    def _count_speech(conn: Any, app: Optional[str], most_per_day: int, now: float) -> str:
        """Count one job carrying a speech track against its app's UTC day (D337) — the
        app as voices count it (D319): a named key's app, or the configured app key — or
        `JobsFull("speech_driven_per_day")` once it has started `most_per_day`. In the job's own
        transaction, so two at once never both pass the cap; days past those kept pruned in it."""
        day = _utc_day(now)
        conn.execute("DELETE FROM speech_clip_days WHERE day < ?", (_utc_day(now, ago=SPEECH_DAYS_KEPT - 1),))
        row = conn.execute("SELECT jobs FROM speech_clip_days WHERE workload = '' AND app = ? AND day = ?",
                           (app or "", day)).fetchone()
        made = row[0] if row is not None else 0
        if made >= most_per_day:
            raise JobsFull("speech_driven_per_day",
                           f"this app started {made} clips that follow a speech track today (UTC), its most on this "
                           "pool (videos.speech_driven.max_per_day); start more tomorrow")
        conn.execute("INSERT INTO speech_clip_days (workload, app, day, jobs) VALUES ('', ?, ?, 1) "
                     "ON CONFLICT (workload, app, day) DO UPDATE SET jobs = jobs + 1", (app or "", day))
        return day

    @staticmethod
    def _uncount_speech(conn: Any, job_id: str) -> None:
        """Give a job's count back where no engine was ever sent it — refused before it ran, waited
        out its queue time, or removed while queued — so an app is never charged for a clip no
        machine tried. Once: the row's day is cleared as it is given back."""
        row = conn.execute("SELECT app, counted_day, attempts FROM video_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None or row["counted_day"] is None or int(row["attempts"] or 0) > 0:
            return
        conn.execute("UPDATE speech_clip_days SET jobs = jobs - 1 WHERE workload = '' AND app = ? AND day = ? "
                     "AND jobs > 0", (row["app"] or "", row["counted_day"]))
        conn.execute("UPDATE video_jobs SET counted_day = NULL WHERE id = ?", (job_id,))

    def speech_today(self, now: Optional[float] = None) -> list[dict[str, Any]]:
        """How many clips that follow a speech track each app started today (UTC): counts alone."""
        now = time.time() if now is None else now
        rows = self.db.query("SELECT app, jobs FROM speech_clip_days WHERE day = ? AND jobs > 0 ORDER BY app",
                             (_utc_day(now),))
        return [{"app": r["app"] or None, "jobs": r["jobs"]} for r in rows]

    @staticmethod
    def _stored(conn: Any) -> int:
        return int(conn.execute("SELECT COALESCE(SUM(clip_bytes), 0) FROM video_jobs WHERE status = ?",
                                (COMPLETED,)).fetchone()[0])

    def get_for(self, owner: str, job_id: str, now: Optional[float] = None) -> Optional[dict[str, Any]]:
        """The job, where it is this key's and not past its time; None otherwise — another key's job
        and one that never was look the same."""
        now = time.time() if now is None else now
        rows = self.db.query(f"SELECT {_SHOWN} FROM video_jobs WHERE id = ? AND owner = ? AND "
                             "(expires_at IS NULL OR expires_at > ?)", (job_id, owner, now))
        return dict(rows[0]) if rows else None

    def source_for(self, owner: str, job_id: str) -> Optional[dict[str, Any]]:
        """The job a new one names as its source (D354), where it is this key's —
        past its time too, so that is said rather than taken for one that never was; None otherwise."""
        rows = self.db.query("SELECT id, status, seconds, size, expires_at, media_type, clip_bytes FROM video_jobs "
                             "WHERE id = ? AND owner = ?", (job_id, owner))
        return dict(rows[0]) if rows else None

    def list_for(self, owner: str, limit: int, now: Optional[float] = None, *,
                 client_ref: Optional[str] = None) -> list[dict[str, Any]]:
        """This key's jobs not past their time, newest first; with `client_ref` (D387), only
        the one carrying it — none or one."""
        now = time.time() if now is None else now
        which, args = ("", ()) if client_ref is None else (" AND client_ref = ?", (client_ref,))
        return [dict(r) for r in self.db.query(
            f"SELECT {_SHOWN} FROM video_jobs WHERE owner = ? AND (expires_at IS NULL OR expires_at > ?){which} "
            "ORDER BY created_at DESC LIMIT ?", (owner, now, *args, limit))]

    def delete_for(self, owner: str, job_id: str, charged: Optional[list[float]] = None) -> bool:
        """Remove the job: one queued is never run; one running is taken from its runner, which
        stops its engine at its next look; one finished goes with its clip (the caller's to remove).
        A hosted API's clip being made — `STARTING` or named, whoever holds it — is charged its hold
        in the same transaction (`_charge`), and what it was charged added to `charged`."""
        charge = Charge(None, "cancelled", "job_removed")
        with self._ending(charge) as conn:
            if conn.execute("SELECT 1 FROM video_jobs WHERE id = ? AND owner = ? AND status = ?",
                            (job_id, owner, IN_PROGRESS)).fetchone() is not None:
                self._charge(conn, job_id, charge)
            self._uncount_speech(conn, job_id)
            gone = conn.execute("DELETE FROM video_jobs WHERE id = ? AND owner = ?", (job_id, owner)).rowcount > 0
        if gone and charge.charged and charged is not None:
            charged.append(charge.charged)
        return gone

    @contextlib.contextmanager
    def _ending(self, *charges: Optional[Charge]) -> Iterator[Any]:
        """A transaction that may charge `charges` (`_charge`): each `charged` set only once it has
        committed, so a transaction rolled back is never counted by the router that asked for it."""
        for charge in charges:
            if charge is not None:
                charge.pending = None
        with self.db.transaction() as conn:
            yield conn
        for charge in charges:
            if charge is not None and charge.pending is not None:
                charge.charged, charge.pending = charge.pending, None

    @staticmethod
    def _charge(conn: Any, job_id: str, charge: Optional[Charge], now: Optional[float] = None) -> None:
        """Charge a hosted API's operation, once, in the transaction that ends it (D340):
        where the job's operation was started and is not yet charged, mark it charged and write the
        request log's row of it — every router's budget counts it from that row (at its next start;
        the router whose run or removal wrote it, at once). Nothing for any other job, nor for one
        charged already. Run inside `_ending`, which sets `charged` once the transaction commits."""
        if charge is None:
            return
        found = conn.execute("SELECT * FROM video_jobs WHERE id = ? AND provider_job IS NOT NULL AND charged_at IS NULL",
                             (job_id,)).fetchone()
        if found is None:
            return
        held = found["held_usd"]
        amount = float(held or 0.0) if charge.amount is None else max(0.0, float(charge.amount))
        if held is not None:
            amount = min(amount, float(held))
        now = time.time() if now is None else now
        conn.execute("UPDATE video_jobs SET charged_at = ?, charged_usd = ? WHERE id = ? AND charged_at IS NULL",
                     (now, amount, job_id))
        # What the job was charged, all told, as its app reads it (D371): every run's charge
        # added. NULL stays NULL — a job written before the pool kept it says it cannot know.
        conn.execute("UPDATE video_jobs SET cost_usd = cost_usd + ? WHERE id = ?", (amount, job_id))
        conn.execute("INSERT INTO request_log (ts, request_id, host_id, model_requested, model_served, outcome, reason, "
                     "kind, cost_usd, app, status_code, latency_ms, request_bytes, tag) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, 'video', ?, ?, ?, ?, ?, ?)",
                     (now, job_id, found["host_id"], found["model"], found["served_model"], charge.outcome, charge.reason,
                      amount, found["app"], charge.status_code, charge.latency_ms, charge.request_bytes, found["tag"]))
        charge.pending = amount

    # --- the operator's side (the control API) ---

    def all(self) -> list[dict[str, Any]]:
        """Every job, without what any app sent or got: what the operator sees (S25). An engine's
        own words on a failure are the app's — they may repeat its prompt — so only their code is
        shown for those; the pool's own words (a lost host, a deadline, a full store) are shown."""
        rows = [dict(r) for r in self.db.query(
            "SELECT id, app, model, status, progress, seconds, size, created_at, started_at, finished_at, "
            "expires_at, attempts, host_id, served_model, clip_bytes, error_code, error_message, workload, "
            "claimed_by IS NOT NULL AS claimed FROM video_jobs ORDER BY created_at DESC")]
        for row in rows:
            if row["error_code"] in ENGINE_WORDS:
                row["error_message"] = None
        return rows

    def stored_bytes(self) -> int:
        return int(self.db.query("SELECT COALESCE(SUM(clip_bytes), 0) AS stored FROM video_jobs WHERE status = ?",
                                 (COMPLETED,))[0]["stored"])

    def delete(self, job_id: str) -> bool:
        """The operator's removal: as `delete_for`, a hosted API's clip being made charged its hold."""
        charge = Charge(None, "cancelled", "job_removed")
        with self._ending(charge) as conn:
            if conn.execute("SELECT 1 FROM video_jobs WHERE id = ? AND status = ?", (job_id, IN_PROGRESS)).fetchone():
                self._charge(conn, job_id, charge)
            self._uncount_speech(conn, job_id)
            return conn.execute("DELETE FROM video_jobs WHERE id = ?", (job_id,)).rowcount > 0

    # --- the runner's side (the router's job runner, off its loop) ---

    def claim(self, router: str, now: Optional[float] = None, *, hosted: Optional[bool] = None,
              hosted_models: frozenset[str] = frozenset()) -> Optional[dict[str, Any]]:
        """The oldest queued job no runner holds, claimed by this router — once: two runners asking
        at the same moment cannot both have it. Still `queued` to its app until an engine has it.
        A hosted API's clip whose router stopped or went quiet while the provider made it is taken
        over the same way (D340): `in_progress`, its `provider_job` written — read by that
        name, or, where its start was sent and its name never written (`STARTING`), failed.
        `hosted`: True, only a hosted API's clips — one started, or for one of `hosted_models`; False,
        only the machines'; None, either — the runner's room for each, chosen in the query itself.
        Never a workload's job, whatever is asked (`claim_for`, D394)."""
        now = time.time() if now is None else now
        which, extra = "", ()
        marks = ",".join("?" for _ in hosted_models)
        if hosted is True:
            which = f" AND (provider_job IS NOT NULL{f' OR model IN ({marks})' if marks else ''})"
            extra = tuple(sorted(hosted_models))
        elif hosted is False:
            which = f" AND provider_job IS NULL{f' AND model NOT IN ({marks})' if marks else ''}"
            extra = tuple(sorted(hosted_models))
        for row in self.db.query("SELECT id FROM video_jobs WHERE (status = ? OR (status = ? AND provider_job IS NOT NULL)) "
                                 f"AND claimed_by IS NULL AND workload IS NULL AND not_before <= ?{which} "
                                 "ORDER BY created_at LIMIT 8", (QUEUED, IN_PROGRESS, now, *extra)):
            taken = self._take(row["id"], router, now)
            if taken is not None:
                return taken
        return None

    def _take(self, job_id: str, router: str, now: float) -> Optional[dict[str, Any]]:
        with self.db.transaction() as conn:
            taken = conn.execute("UPDATE video_jobs SET claimed_by = ?, heartbeat_at = ? WHERE id = ? AND "
                                 "(status = ? OR (status = ? AND provider_job IS NOT NULL)) AND claimed_by IS NULL",
                                 (router, now, job_id, QUEUED, IN_PROGRESS)).rowcount
            return dict(conn.execute("SELECT * FROM video_jobs WHERE id = ?", (job_id,)).fetchone()) if taken else None

    def claim_for(self, workload: str, models: frozenset[str], hosts: Sequence[str], router: str,
                  now: Optional[float] = None) -> Optional[dict[str, Any]]:
        """The next queued job of a workload for one of `models`, with the machine that will make it:
        one of `hosts` — the workload's ready machines that hold them — that no router has a job for
        (D394), kept in `host_id` from here on. The look and the claim are one transaction, so two
        routers never have one machine make two clips; and it reads the host table itself, so a router
        whose copy is a moment old sends none to a machine that is gone. A workload's job is claimed no other way, so it
        waits queued and untouched, for as long as it takes, until such a machine is there. The one
        longest in the queue comes first: one that lost its machine joined it again then, behind those
        already waiting and before those that come later."""
        now = time.time() if now is None else now
        marks = ",".join("?" for _ in models)
        with self.db.transaction() as conn:
            busy = {r["host_id"] for r in conn.execute(
                "SELECT host_id FROM video_jobs WHERE workload = ? AND claimed_by IS NOT NULL", (workload,))}
            here = {r["host_id"] for r in conn.execute(
                "SELECT host_id FROM hosts WHERE workload = ? AND state = 'ready'", (workload,))}
            free = [host_id for host_id in hosts if host_id in here and host_id not in busy]
            if not free:
                return None
            row = conn.execute("SELECT id, host_id FROM video_jobs WHERE workload = ? AND status = ? AND claimed_by IS NULL "
                               f"AND not_before <= ? AND model IN ({marks}) "
                               "ORDER BY queued_at, rowid LIMIT 1",
                               (workload, QUEUED, now, *sorted(models))).fetchone()
            if row is None:
                return None
            # Another machine than its last, where there is one.
            host_id = next((h for h in free if h != row["host_id"]), free[0])
            conn.execute("UPDATE video_jobs SET claimed_by = ?, heartbeat_at = ?, host_id = ?, "
                         "host_runs = CASE WHEN host_id = ? THEN host_runs ELSE 0 END WHERE id = ?",
                         (router, now, host_id, host_id, row["id"]))
            return dict(conn.execute("SELECT * FROM video_jobs WHERE id = ?", (row["id"],)).fetchone())

    # --- a workload's jobs, as its machines and its life go (D394) ---

    def end_workload(self, name: str, code: str, message: str, settings: Any, now: Optional[float] = None) -> int:
        """The workload is over: `ending`, why, and every job of it not finished failed with that code —
        one transaction, against which a clip's completion and a job's start are each their own. So a
        clip is completed only where it was whole and kept before this, and no job is left behind or
        written after. How many were failed."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            conn.execute("UPDATE workloads SET state = 'ending', ending = ?, updated_at = ? WHERE name = ? AND "
                         "state IN ('preparing', 'serving')",
                         (json.dumps({"code": code, "at": now, "message": message}), now, name))
            rows = conn.execute("SELECT id FROM video_jobs WHERE workload = ? AND status IN (?, ?)",
                                (name, *ACTIVE)).fetchall()
            for row in rows:
                self._end(conn, row["id"], FAILED, code, _OVER_WORDS[code], settings, now)
            return len(rows)

    def fail_left_behind(self, settings: Any, now: Optional[float] = None) -> list[str]:
        """Unfinished jobs of a workload that is over, or whose hours are past — what `end_workload`
        does, held besides by every router's clock, so no job outlives its workload while no supervisor
        runs. The ids failed."""
        now = time.time() if now is None else now
        over = ("FROM video_jobs j LEFT JOIN workloads w ON w.name = j.workload WHERE j.workload IS NOT NULL AND "
                "j.status IN (?, ?) AND (w.name IS NULL OR w.state NOT IN ('preparing', 'serving') OR w.ends_at <= ?)")
        if not self.db.query(f"SELECT 1 {over} LIMIT 1", (*ACTIVE, now)):
            return []
        failed = []
        with self.db.transaction() as conn:
            for row in conn.execute(f"SELECT j.id, w.state, w.ending {over}", (*ACTIVE, now)).fetchall():
                said = json.loads(row["ending"]) if row["ending"] else {}
                code = said.get("code") if said.get("code") in _OVER_WORDS else \
                    WORKLOAD_TIME_UP if row["state"] in ("preparing", "serving") else WORKLOAD_ENDED
                self._end(conn, row["id"], FAILED, code, _OVER_WORDS[code], settings, now)
                failed.append(row["id"])
        return failed

    def machine_taken(self, workload: str, host_id: str, settings: Any, now: Optional[float] = None,
                      *, counted: bool = False) -> int:
        """A workload's machine was taken away — interrupted or gone, or given up by the pool while it
        served: the job it was making is queued again, and its runs lost on that machine are not counted against its attempts — but
        `MOST_GIVEN_BACK` times in all, and then it fails `host_lost`: a job may be what takes its
        machines down. Called once the host table no longer says the machine is ready, so `claim_for`
        gives it no other; a job claimed for it and not yet sent is let go untried. How many jobs were
        given their runs back. `counted`: the machine stopped and nothing says its provider
        took it, or had stopped serving before it was given up, so the run it was making counts, as
        one lost any other way."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            conn.execute("UPDATE video_jobs SET claimed_by = NULL, heartbeat_at = NULL WHERE workload = ? AND host_id = ? "
                         "AND status = ? AND claimed_by IS NOT NULL", (workload, host_id, QUEUED))
            rows = conn.execute("SELECT id, status, given_back, attempts FROM video_jobs WHERE workload = ? AND host_id = ? AND "
                                "host_runs > 0 AND status IN (?, ?)", (workload, host_id, *ACTIVE)).fetchall()
            back = 0
            for row in rows:
                if counted:
                    if row["status"] == IN_PROGRESS:
                        self._lost(conn, row["id"], int(row["attempts"]), "its machine stopped", settings, 0.0, now)
                    continue
                if row["given_back"] >= MOST_GIVEN_BACK:
                    self._end(conn, row["id"], FAILED, "host_lost",
                              f"its machine was taken away or stopped {row['given_back'] + 1} times while it was made, the "
                              "most a job is given another", settings, now)
                    continue
                conn.execute(
                    "UPDATE video_jobs SET queued_at = CASE WHEN status = ? THEN ? ELSE queued_at END, status = ?, "
                    "claimed_by = NULL, heartbeat_at = NULL, progress = 0, not_before = 0, "
                    "attempts = MAX(0, attempts - host_runs), host_runs = 0, given_back = given_back + 1, "
                    "error_message = 'its machine was taken away' WHERE id = ?",
                    (IN_PROGRESS, now, QUEUED, row["id"]))
                back += 1
            return back

    def used_at(self, workload: str) -> tuple[bool, float]:
        """(whether a job of the workload is queued or running, when one last came or ended): what its
        idle cutoff reads beside the request log (D394)."""
        row = self.db.query("SELECT COALESCE(SUM(status IN (?, ?)), 0) AS active, "
                            "MAX(MAX(created_at, COALESCE(finished_at, 0))) AS at FROM video_jobs WHERE workload = ?",
                            (*ACTIVE, workload))[0]
        return row["active"] > 0, float(row["at"] or 0.0)

    def beat(self, router: str, now: Optional[float] = None) -> set[str]:
        """Say this router still runs its jobs; the ids it still holds — one deleted, or queued again
        by another router after this one went quiet, is not among them."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            conn.execute("UPDATE video_jobs SET heartbeat_at = ? WHERE claimed_by = ?", (now, router))
            return {r["id"] for r in conn.execute("SELECT id FROM video_jobs WHERE claimed_by = ?", (router,))}

    def unclaim(self, job_id: str, router: str, not_before: float) -> bool:
        """Back to the queue, untried: no machine took it this time."""
        with self.db.transaction() as conn:
            return conn.execute("UPDATE video_jobs SET claimed_by = NULL, heartbeat_at = NULL, not_before = ? "
                                "WHERE id = ? AND claimed_by = ? AND status = ?",
                                (not_before, job_id, router, QUEUED)).rowcount > 0

    def dispatched(self, job_id: str, router: str, host_id: str, served_model: str,
                   now: Optional[float] = None) -> bool:
        """An engine has it: `in_progress`, one attempt more. False where it was taken meanwhile."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            return conn.execute(
                "UPDATE video_jobs SET status = ?, attempts = attempts + 1, started_at = COALESCE(started_at, ?), "
                "host_runs = CASE WHEN host_id = ? THEN host_runs ELSE 0 END + 1, "
                "host_id = ?, served_model = ?, progress = 0, heartbeat_at = ? WHERE id = ? AND claimed_by = ?",
                (IN_PROGRESS, now, host_id, host_id, served_model, now, job_id, router)).rowcount > 0

    def starting(self, job_id: str, router: str, host_id: str, served_model: str, held_usd: float,
                 now: Optional[float] = None) -> bool:
        """A hosted API's clip about to be started (D340), written before the request that
        starts it is sent: `in_progress`, one attempt more, its operation `STARTING`, and what its
        start holds. From here on it is never started again by anyone: a router that stops before
        the operation's name is written leaves it to be failed `provider_lost` by the next, charged
        as held. False where it was taken meanwhile."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            return conn.execute(
                "UPDATE video_jobs SET status = ?, attempts = attempts + 1, started_at = COALESCE(started_at, ?), "
                "host_id = ?, served_model = ?, progress = 0, heartbeat_at = ?, provider_job = ?, provider_at = ?, "
                "held_usd = ?, charged_at = NULL, charged_usd = NULL WHERE id = ? AND claimed_by = ? AND status = ?",
                (IN_PROGRESS, now, host_id, served_model, now, STARTING, now, held_usd, job_id, router,
                 QUEUED)).rowcount > 0

    def named(self, job_id: str, router: str, provider_job: str) -> bool:
        """The provider's name for the operation a `starting` job's request started: what a router
        that takes it over reads it by. False where the job was taken or removed meanwhile."""
        with self.db.transaction() as conn:
            return conn.execute(
                "UPDATE video_jobs SET provider_job = ? WHERE id = ? AND claimed_by = ? AND status = ? AND "
                "provider_job = ?", (provider_job, job_id, router, IN_PROGRESS, STARTING)).rowcount > 0

    def where(self, job_id: str) -> Optional[tuple[str, Optional[str]]]:
        """A job's status and operation, or None where it is gone."""
        rows = self.db.query("SELECT status, provider_job FROM video_jobs WHERE id = ?", (job_id,))
        return (rows[0]["status"], rows[0]["provider_job"]) if rows else None

    def started_over(self, job_id: str, router: str, why: str, not_before: float, *,
                     charge: Optional[Charge] = None) -> bool:
        """A hosted API's clip that its provider would not make now — busy, or out of money — after it
        was started (D340): back to the queue untried, its operation forgotten (and charged,
        `charge`; its hold where none is given), to be started again; `videos.max_queued_s` still counts
        from when it was first queued."""
        charge = charge if charge is not None else Charge(None, "redispatched", "started_over")
        with self._ending(charge) as conn:
            if conn.execute("SELECT 1 FROM video_jobs WHERE id = ? AND claimed_by = ? AND status = ?",
                            (job_id, router, IN_PROGRESS)).fetchone() is None:
                return False
            self._charge(conn, job_id, charge)
            return conn.execute(
                "UPDATE video_jobs SET status = ?, attempts = MAX(0, attempts - 1), claimed_by = NULL, "
                "heartbeat_at = NULL, progress = 0, not_before = ?, error_message = ?, provider_job = NULL, "
                "provider_at = NULL, held_usd = NULL WHERE id = ? AND claimed_by = ? AND status = ?",
                (QUEUED, not_before, why[:500], job_id, router, IN_PROGRESS)).rowcount > 0

    def holder(self, job_id: str) -> tuple[bool, Optional[str]]:
        """Whether the job is still there, and which router holds it: what a run taken from its
        runner reads to know whether the app removed its job, or another router took it over."""
        rows = self.db.query("SELECT claimed_by FROM video_jobs WHERE id = ?", (job_id,))
        return (True, rows[0]["claimed_by"]) if rows else (False, None)

    def progressed(self, job_id: str, router: str, progress: int) -> bool:
        with self.db.transaction() as conn:
            return conn.execute("UPDATE video_jobs SET progress = ? WHERE id = ? AND claimed_by = ? AND status = ?",
                                (max(0, min(99, progress)), job_id, router, IN_PROGRESS)).rowcount > 0

    def lost(self, job_id: str, router: str, why: str, settings: Any, not_before: float,
             now: Optional[float] = None, *, charge: Optional[Charge] = None) -> Optional[str]:
        """Its host was lost mid-job: queued again, a bounded number of times, then failed naming
        why — a hosted API's operation that failed so charged first (`charge`). The status it is left
        in; None where it was taken meanwhile. A hosted API's operation given no charge is charged its
        hold."""
        now = time.time() if now is None else now
        charge = charge if charge is not None else Charge(None, "redispatched", "host_lost")
        with self._ending(charge) as conn:
            row = conn.execute("SELECT attempts FROM video_jobs WHERE id = ? AND claimed_by = ?",
                               (job_id, router)).fetchone()
            if row is None:
                return None
            self._charge(conn, job_id, charge, now)
            return self._lost(conn, job_id, int(row["attempts"]), why, settings, not_before, now)

    @staticmethod
    def _lost(conn: Any, job_id: str, attempts: int, why: str, settings: Any, not_before: float, now: float) -> str:
        # A workload's is failed by the runner that claims it next (D394): by then the supervisor has
        # said whether its machine was taken away, which gives those runs back.
        if attempts >= settings.max_attempts and conn.execute(
                "SELECT workload FROM video_jobs WHERE id = ?", (job_id,)).fetchone()["workload"] is None:
            VideoJobs._end(conn, job_id, FAILED, "host_lost", VideoJobs.lost_words(attempts, why), settings, now)
            return FAILED
        conn.execute("UPDATE video_jobs SET status = ?, claimed_by = NULL, heartbeat_at = NULL, progress = 0, "
                     "not_before = ?, queued_at = ?, error_message = ?, provider_job = NULL, provider_at = NULL, "
                     "held_usd = NULL WHERE id = ?",
                     (QUEUED, not_before, now, why[:500], job_id))
        return QUEUED

    @staticmethod
    def lost_words(attempts: int, why: Optional[str]) -> str:
        return (f"it was lost {attempts} times, the most a job is run (videos.max_attempts) — with its machine, or "
                f"with the router running it; the last time: {why}")

    @staticmethod
    def _let_go(conn: Any, row: Any, why: str, settings: Any, not_before: float, now: float) -> None:
        """A job its router lets go of — stopping, gone quiet, or its run broken off: one a hosted API
        is making goes on being made, and is left `in_progress` for the next runner to read by its
        operation's name (D340) — never started again, nor counted as an attempt; one a
        machine had is lost with it; one only claimed goes back untried."""
        if row["status"] == IN_PROGRESS and row["provider_job"]:
            conn.execute("UPDATE video_jobs SET claimed_by = NULL, heartbeat_at = NULL, not_before = ? WHERE id = ?",
                         (not_before, row["id"]))
        elif row["status"] == IN_PROGRESS:
            VideoJobs._lost(conn, row["id"], int(row["attempts"]), why, settings, not_before, now)
        else:
            conn.execute("UPDATE video_jobs SET claimed_by = NULL, heartbeat_at = NULL, not_before = ? WHERE id = ?",
                         (not_before, row["id"]))

    @staticmethod
    def _end(conn: Any, job_id: str, status: str, code: Optional[str], message: Optional[str], settings: Any,
             now: float, **more: Any) -> None:
        """Ended, either way: what the app sent — a speech track among it — is let go, and the job is
        kept `keep_s` from now. A job carrying a track that no engine was ever sent gives its count
        back (D337)."""
        VideoJobs._uncount_speech(conn, job_id)
        sets = ", ".join(f"{k} = ?" for k in more)
        conn.execute(
            "UPDATE video_jobs SET status = ?, error_code = ?, error_message = ?, request = NULL, claimed_by = NULL, "
            f"heartbeat_at = NULL, finished_at = ?, expires_at = ?{', ' + sets if sets else ''} WHERE id = ?",
            (status, code, (message or "")[:1000] or None, now, now + settings.keep_s, *more.values(), job_id))

    def fail(self, job_id: str, router: str, code: str, message: str, settings: Any,
             now: Optional[float] = None, *, charge: Optional[Charge] = None) -> bool:
        """Failed, where this router still holds it — and a hosted API's operation charged in the same
        transaction (`charge`, `_charge`; its hold where none is given). False, charging nothing, where
        it was taken or removed."""
        now = time.time() if now is None else now
        charge = charge if charge is not None else Charge(None, "failed", code)
        with self._ending(charge) as conn:
            if conn.execute("SELECT 1 FROM video_jobs WHERE id = ? AND claimed_by = ?", (job_id, router)).fetchone() is None:
                return False
            self._charge(conn, job_id, charge, now)
            self._end(conn, job_id, FAILED, code, message, settings, now)
            return True

    def complete(self, job_id: str, router: str, clip_bytes: int, media_type: str, settings: Any,
                 keep: Callable[[], None], now: Optional[float] = None, *, charge: Optional[Charge] = None) -> str:
        """The clip is made and sealed: `kept` — the job completed and `keep` (which gives the staged
        file its name) run inside the same transaction; `store_full` — the store has no room for it,
        and the job failed so; `gone` — the job was taken meanwhile, and nothing is kept. A hosted
        API's operation is charged in the same transaction, kept or not (`charge`; its hold where none
        is given)."""
        now = time.time() if now is None else now
        charge = charge if charge is not None else Charge(None, "ok", None)
        with self._ending(charge) as conn:
            if conn.execute("SELECT 1 FROM video_jobs WHERE id = ? AND claimed_by = ? AND status = ?",
                            (job_id, router, IN_PROGRESS)).fetchone() is None:
                return "gone"
            if self._stored(conn) + clip_bytes > settings.store_max_mb * 1_000_000:
                charge.outcome, charge.reason = "failed", "store_full"
                self._charge(conn, job_id, charge, now)
                self._end(conn, job_id, FAILED, "store_full",
                          "the pool's store of clips filled while this one was made (videos.store_max_mb)", settings, now)
                return "store_full"
            keep()
            self._charge(conn, job_id, charge, now)
            self._end(conn, job_id, COMPLETED, None, None, settings, now, clip_bytes=clip_bytes, media_type=media_type,
                      progress=100)
            return "kept"

    def recover(self, settings: Any, stale_s: float, now: Optional[float] = None) -> list[str]:
        """Jobs whose router stopped saying it runs them: one an engine had was lost with it, and
        is queued again (or failed, past its attempts); one only claimed goes back untried. The ids
        moved."""
        now = time.time() if now is None else now
        moved = []
        with self.db.transaction() as conn:
            for row in conn.execute("SELECT id, status, attempts, provider_job FROM video_jobs WHERE claimed_by IS NOT "
                                    "NULL AND heartbeat_at < ?", (now - stale_s,)).fetchall():
                self._let_go(conn, row, "the router running it stopped", settings, now, now)
                moved.append(row["id"])
        return moved

    def abandon(self, router: str, settings: Any, now: Optional[float] = None) -> int:
        """Every job this router holds, given back as it stops: one an engine had is lost with it
        and queued again at once for the next router, rather than when this one is found quiet."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT id, status, attempts, provider_job FROM video_jobs WHERE claimed_by = ?",
                                (router,)).fetchall()
            for row in rows:
                self._let_go(conn, row, "the router running it stopped", settings, now, now)
            return len(rows)

    def give_back(self, job_ids: set[str], router: str, settings: Any, not_before: float,
                  now: Optional[float] = None) -> int:
        """These jobs, where this router still holds them, given back after their run broke off
        unexpectedly: one an engine had is lost (and counts against its attempts), one only claimed
        goes back untried. How many were given back."""
        now = time.time() if now is None else now
        given = 0
        with self.db.transaction() as conn:
            for job_id in sorted(job_ids):
                row = conn.execute("SELECT id, status, attempts, provider_job FROM video_jobs WHERE id = ? AND "
                                   "claimed_by = ?", (job_id, router)).fetchone()
                if row is None:
                    continue
                self._let_go(conn, row, "its run broke off in the router", settings, not_before, now)
                given += 1
        return given

    def expire(self, settings: Any, now: Optional[float] = None) -> list[str]:
        """Jobs past their time removed — their clips are the caller's to remove — and jobs that
        waited longer than `max_queued_s` for a machine failed. The ids removed."""
        now = time.time() if now is None else now
        with self.db.transaction() as conn:
            gone = [r["id"] for r in conn.execute("SELECT id FROM video_jobs WHERE expires_at IS NOT NULL AND "
                                                  "expires_at <= ?", (now,)).fetchall()]
            conn.execute("DELETE FROM video_jobs WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            # A workload's waits for as long as the workload lives (D394).
            for row in conn.execute("SELECT id FROM video_jobs WHERE status = ? AND claimed_by IS NULL AND "
                                    "workload IS NULL AND queued_at < ?", (QUEUED, now - settings.max_queued_s)).fetchall():
                self._end(conn, row["id"], FAILED, "no_capacity",
                          f"no machine could take it within {settings.max_queued_s:g} s (videos.max_queued_s)",
                          settings, now)
        return gone

    def kept_ids(self) -> set[str]:
        return {r["id"] for r in self.db.query("SELECT id FROM video_jobs WHERE status = ?", (COMPLETED,))}
