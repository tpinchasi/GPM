"""Video as a job, from the SDK (S25; D256 to D259 in the pool, D325 here).

A clip takes minutes, sometimes hours, so it is not one call: `create_video()` starts a job on the
pool's `POST /v1/videos` and returns at once; `video_status()` says how it is going;
`wait_for_video()` asks again, politely, until the job ends; `video_content()` fetches the clip,
which the pool opens only for the key that started the job (it is sealed to that key, D258); and
`delete_video()` removes the job whatever its state — a running one is stopped, a finished one's
clip goes with it.

What both clients share is here: what a job's answers are read into, the errors a wait ends in, and
how long to wait between looks. Nothing here decodes video: making a clip needs `httpx` alone.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import quote

import httpx

from .errors import VideoFailed

#: Where a job is started, and under which it is read, fetched and removed (OpenAI's video paths).
VIDEOS_PATH = "/v1/videos"
#: What a job is while it waits, while a machine makes it, and once it has ended (OpenAI's words).
QUEUED, IN_PROGRESS, COMPLETED, FAILED = "queued", "in_progress", "completed", "failed"
ACTIVE = (QUEUED, IN_PROGRESS)

#: How long `wait_for_video()` waits before its next look, by default: this long after a look that
#: found the job changed, half as long again after each that found it as it was, up to the most.
POLL_S = 2.0
MAX_POLL_S = 30.0
_GROWTH = 1.5


@dataclasses.dataclass
class VideoJob:
    """A video job as the pool answers it — OpenAI's video object (D256). `status` is `queued`,
    `in_progress`, `completed` or `failed`; `progress` 0 to 100 as the machine's steps go; `error`
    `{code, message}` where it failed. `expires_at` is when the pool lets it and its clip go (24 hours
    from when it finished, by default)."""

    id: str
    status: str
    model: Optional[str] = None
    progress: int = 0
    #: The clip's length as asked, in seconds (OpenAI's object says it as a string).
    seconds: Optional[int] = None
    size: Optional[str] = None
    created_at: Optional[int] = None
    completed_at: Optional[int] = None
    expires_at: Optional[int] = None
    error: Optional[dict] = None
    #: What the job was charged, in dollars, once it has ended — 0 on the pool's own machines; None
    #: while it waits or runs, or where the pool cannot say (D371).
    cost_usd: Optional[float] = None
    #: The most it can be charged as things stand, in dollars, while it waits or runs; None once it
    #: has ended, or where the pool cannot say.
    cost_max_usd: Optional[float] = None
    #: The app's own reference for the job, as it started it (`client_ref`, D387); None where it
    #: gave none.
    client_ref: Optional[str] = None
    #: What a workload's queued job waits for: `{code, since, message}` — `machine_starting`,
    #: `no_machine_available`, `renting_stopped` or `waiting_turn`. None for any other job.
    waiting: Optional[dict] = None
    raw: dict = dataclasses.field(default_factory=dict, repr=False)

    @property
    def done(self) -> bool:
        """Whether the job has ended, made or not: nothing about it changes any more."""
        return self.status not in ACTIVE

    @property
    def waiting_code(self) -> Optional[str]:
        return self.waiting.get("code") if isinstance(self.waiting, dict) else None

    @property
    def error_code(self) -> Optional[str]:
        return self.error.get("code") if isinstance(self.error, dict) else None

    @property
    def error_message(self) -> Optional[str]:
        return self.error.get("message") if isinstance(self.error, dict) else None


@dataclasses.dataclass
class VideoClip:
    """A finished job's clip (`video_content()`): its bytes as the machine encoded them — H.264 in an
    MP4 by default, with its sound where its model makes one — and the facts of the job."""

    content: bytes
    content_type: Optional[str]
    video_id: str
    #: The build that made it, and the machine it ran on (`X-GPM-Served-Model`, `X-GPM-Host`).
    served_model: Optional[str] = None
    host: Optional[str] = None

    @property
    def suffix(self) -> str:
        """The file name's ending its type calls for: `mp4`, `webm`, or `mov` (a clip given sound
        comes back in its source's container, which an image may write as a QuickTime file)."""
        kind = (self.content_type or "").split(";")[0].strip().lower()
        return {"video/webm": "webm", "video/quicktime": "mov"}.get(kind, "mp4")

    def save(self, path: Union[str, os.PathLike]) -> Path:
        """Write the clip to `path` — a file, or a directory to put `<job id>.<suffix>` in — and
        return where it went."""
        target = Path(path)
        if target.is_dir():
            target = target / f"{self.video_id}.{self.suffix}"
        target.write_bytes(self.content)
        return target


def video_id_of(video: Union[str, VideoJob]) -> str:
    """A job's id, from the job or the id itself."""
    found = video.id if isinstance(video, VideoJob) else video
    if not isinstance(found, str) or not found:
        raise TypeError("a video job is a VideoJob, or its id as a string")
    return found


def job_path(video: Union[str, VideoJob], suffix: str = "") -> str:
    """The job's own path; its id written so that it can only ever be one path segment."""
    return f"{VIDEOS_PATH}/{quote(video_id_of(video), safe='')}{suffix}"


def _whole_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _dollars_or_none(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def job_from(data: Any) -> VideoJob:
    """A `VideoJob` from the pool's video object."""
    if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not isinstance(data.get("status"), str):
        raise ValueError(f"the pool's answer is not a video job: {str(data)[:200]}")
    progress = _whole_or_none(data.get("progress"))
    error = data.get("error")
    return VideoJob(
        id=data["id"], status=data["status"],
        model=data.get("model") if isinstance(data.get("model"), str) else None,
        progress=min(max(progress or 0, 0), 100),
        seconds=_whole_or_none(data.get("seconds")),
        size=data.get("size") if isinstance(data.get("size"), str) else None,
        created_at=_whole_or_none(data.get("created_at")),
        completed_at=_whole_or_none(data.get("completed_at")),
        expires_at=_whole_or_none(data.get("expires_at")),
        error=error if isinstance(error, dict) else None,
        cost_usd=_dollars_or_none(data.get("cost_usd")), cost_max_usd=_dollars_or_none(data.get("cost_max_usd")),
        client_ref=data.get("client_ref") if isinstance(data.get("client_ref"), str) else None,
        waiting=data["waiting"] if isinstance(data.get("waiting"), dict) else None,
        raw=data)


def job_from_response(response: httpx.Response) -> VideoJob:
    return job_from(response.json())


def jobs_from_response(response: httpx.Response) -> list[VideoJob]:
    data = response.json()
    rows = data.get("data") if isinstance(data, dict) else None
    return [job_from(row) for row in rows or []]


def clip_from_response(response: httpx.Response, video: Union[str, VideoJob]) -> VideoClip:
    return VideoClip(content=response.content, content_type=response.headers.get("content-type"),
                     video_id=video_id_of(video), served_model=response.headers.get("X-GPM-Served-Model") or None,
                     host=response.headers.get("X-GPM-Host") or None)


def retry_after_s(response: httpx.Response) -> Optional[float]:
    """What a `Retry-After` header asks, in seconds, where it gives a number; None otherwise."""
    said = response.headers.get("Retry-After")
    try:
        seconds = float(said) if said is not None else None
    except ValueError:
        return None  # a date, which nothing in the pool sends
    return seconds if seconds is not None and math.isfinite(seconds) and seconds >= 0 else None


class Pace:
    """How long `wait_for_video()` waits before its next look: `poll_s` after a look that found the
    job changed — its state or its progress — and half as long again after each that found it as it
    was, up to `max_poll_s`; never sooner than a `Retry-After` the answer asked for; never past the
    deadline, at which one last look is made. A clip of hours is then looked at about twice a
    minute, and one of seconds as it finishes."""

    def __init__(self, poll_s: float, max_poll_s: float, timeout_s: Optional[float]):
        if not (isinstance(poll_s, (int, float)) and poll_s > 0 and math.isfinite(poll_s)):
            raise ValueError("poll_s is a number of seconds above 0")
        if not (isinstance(max_poll_s, (int, float)) and max_poll_s >= poll_s and math.isfinite(max_poll_s)):
            raise ValueError("max_poll_s is a number of seconds, at least poll_s")
        if timeout_s is not None and not (isinstance(timeout_s, (int, float)) and timeout_s >= 0):
            raise ValueError("timeout_s is a number of seconds, 0 or more, or None to wait until the job ends")
        self.poll_s, self.max_poll_s = float(poll_s), float(max_poll_s)
        self.deadline = None if timeout_s is None else time.monotonic() + timeout_s
        self._wait_s = self.poll_s
        self._seen: Optional[tuple[str, int]] = None

    def saw(self, job: VideoJob) -> bool:
        """Note a look at the job; whether it changed since the last (the first look always has)."""
        now = (job.status, job.progress)
        changed, self._seen = now != self._seen, now
        self._wait_s = self.poll_s if changed else min(self._wait_s * _GROWTH, self.max_poll_s)
        return changed

    def next_wait(self, retry_after: Optional[float] = None) -> Optional[float]:
        """Seconds to wait before the next look, or None where the deadline has passed."""
        wait = max(self._wait_s, retry_after or 0.0)
        if self.deadline is None:
            return wait
        left = self.deadline - time.monotonic()
        return None if left <= 0 else min(wait, left)

    def left(self) -> Optional[float]:
        """Seconds until the deadline, 0 once it has passed; None where there is none. A look is
        bounded by it — its transport's waits and retries included — so that a pool not answering
        cannot hold a wait far past it."""
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    def passed(self) -> bool:
        """Whether the deadline has come."""
        return self.deadline is not None and time.monotonic() >= self.deadline


def made(job: VideoJob) -> bool:
    """Whether the job ended with its clip made; False while it is still queued or running. A job
    that ended any other way — `failed`, or a state this SDK does not know — raises `VideoFailed`."""
    if job.status == COMPLETED:
        return True
    if job.status in ACTIVE:
        return False
    raise VideoFailed(job)
