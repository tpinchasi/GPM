"""Video as a job, on OpenAI's video paths (S25 stage 1; D256 to D259).

The pool's first asynchronous request. `POST /v1/videos` reads the request once, writes the job down
and answers `202` — nothing slow is done while the app waits. The **job runner** here, a task of
the router's process (the router owns the workers, so it is the one place that can hold one), claims
a queued job once, waits for a worker of a machine whose build makes clips, and asks its engine for
the clip as one `predict` that streams **step events** on the held connection: they are the job's
progress, and keep the connection alive through hours of work. The clip that comes back is sealed to
the job's public key (D258) and kept in the clip store (D259) until it is fetched and removed,
or its time is up.

A host lost mid-job — the connection cut, the engine silent past `event_timeout_s`, a `5xx`, a
stream that ends with no clip — loses the job with it: queued again, a bounded number of times, then
failed naming why. A router that stops gives its jobs back as it goes; one that dies is found quiet
by another, which queues them again. The app deleting its job takes it from the runner, which closes
the engine's connection — the engine stops between steps (D216).

**A workload's jobs** (D394) are run on that workload's own machines alone — one at a time on each — and
belong to the workload, whichever of its keys started them. They are claimed only when such a machine
has nothing in hand, so they wait `queued`, untried, for as long as the workload lives; what they wait
for is said on them. When the workload is over they are failed with why, in one transaction with it.

A model whose clips a hosted API makes (D340) is run by `hosted_videos` instead: started at
the provider with a worker held only to start it, then read there by its operation's name.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import dataclasses
import json
import logging
import re
import time
from typing import Any, Optional, Sequence

import anyio
import httpx
from fastapi.responses import JSONResponse, Response

from .. import clip_store, hosted_video, pytorch_builds, run_limits, sealing, video_jobs
from ..config import PYTORCH_ENGINE
from ..contract import CONTRACT_VERSION
from ..db import RequestRecord
from ..engines import GUIDANCE, NO_SOUND, SOURCE_VIDEO, SPEECH_TRACK, VIDEO, kinds_of
from ..models import HostState
from . import hosted_videos
from .dispatch import Assignment, BudgetSpent, Need, NoEligibleHost, NoReadyHost, QueueTimeout

log = logging.getLogger("gpm.router.videos")

#: The path a job is run on, on its engine: the build's own predict (D178), streaming its steps.
PREDICT_PATH = "/v1/predict"
#: What a streamed answer is: one JSON object a line.
NDJSON = "application/x-ndjson"
#: A clip's format, as its engine names it, and what it is served as.
MEDIA_TYPES = {"mp4": "video/mp4", "webm": "video/webm"}
#: How long a job waits for a worker at one go before it is put back in the queue, and how soon it
#: is looked at again after no machine could take it.
WAIT_FOR_WORKER_S = 30.0
RETRY_AFTER_NO_MACHINE_S = 10.0
#: How soon a job lost with its host is tried again.
RETRY_AFTER_LOST_S = 5.0
#: How soon a workload's is (D394), and how long the machine it was lost on is passed over: long
#: enough for the supervisor to say whether the provider took it away, which gives its runs back.
WORKLOAD_RETRY_AFTER_LOST_S = 30.0
#: A runner that has not said it is alive for this long — or ten of its looks, if longer — is
#: taken to be gone, and its jobs queued again.
STALE_AFTER_S = 30.0
#: How often what is past its time is removed.
SWEEP_EVERY_S = 60.0
#: The most of an engine's refusal read, to say why a job failed.
_MOST_REFUSAL_BYTES = 64 * 1024
#: A line of an engine's answer longer than this is read off the event loop: a step or a keep-alive
#: is a few bytes, a clip megabytes.
_SMALL_LINE_BYTES = 64 * 1024
#: The kinds of error line that say the machine had no room or no build for the job now, not that the
#: job cannot be made (D262): the job is queued again, as for the engine's `503`.
_ROOM_TYPES = frozenset({"does_not_fit", "not_loaded"})
#: How much longer than the deadline it sends the runner waits on an engine (D262).
RUN_MARGIN_S = 60.0
#: Where the router says a run's limit to the engine as the pool's own word (D314): in place of its
#: task's own deadline, longer or shorter — seconds, or `none` for the engine's longest. Only the
#: pool sets it: an app's own `X-GPM-*` headers never reach an engine. A clip's here, by its own rule;
#: every other request to an engine the pool runs carries it too, from the router's forward (D324).
RUN_LIMIT_HEADER = "x-gpm-run-limit-s"
#: The most jobs a list answers with: a key never has more than its limits allow.
LIST_LIMIT = 100
#: ... and with a workload's (D394), whose limits are its own.
WORKLOAD_LIST_LIMIT = 1000
#: The most clips opened at once by one router: each is held whole in memory while it is opened.
MOST_FETCHES = 4
#: A dropped field's name, as `X-GPM-Dropped` may carry it; any other name is only counted.
_HEADER_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,64}")


def _error(status: int, error: str, reason: str, detail: str, **more: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "reason": reason, "detail": detail, **more},
                        headers={"X-GPM-Contract": CONTRACT_VERSION})


def _answer(content: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(content, status_code=status, headers={"X-GPM-Contract": CONTRACT_VERSION})


def store_for(state: Any) -> clip_store.ClipStore:
    """The clip store, where the configuration says now: `video-clips/` beside the database."""
    return clip_store.of(state.config, state.db.path)


def run_seconds(variant: Any, settings: Any, own: Optional[run_limits.Setting] = None) -> Optional[float]:
    """The longest one run of a job may take, or None for no limit. `own` is its model's limit as
    its host's entry sets it there (`hosts[].models[].max_run_s`, D321), else as the shared workload
    sets it in the pool's file (`pool.max_run_s`, D314): seconds or `unlimited`,
    which take the place of both defaults — raised or lifted as well as lowered. Unset, the defaults
    (D262): `videos.max_run_s`, or the deadline the build's task names on its engine
    (`pytorch_tasks.json`) where that is shorter — the one the engine itself stops at."""
    if own is not None:
        return run_limits.seconds(own)
    run_s = float(settings.max_run_s)
    if getattr(variant, "engine", None) == PYTORCH_ENGINE:
        task = pytorch_builds.tasks().get(getattr(variant, "task", None) or "", {}).get("deadline_s")
        if isinstance(task, (int, float)) and not isinstance(task, bool) and task > 0:
            run_s = min(run_s, float(task))
    return run_s


def video_engines(state: Any) -> frozenset[str]:
    """The engines this pool runs that make clips."""
    return frozenset(name for name, engine in state.engines.items() if VIDEO in kinds_of(engine))


# --- the app's side ---


@dataclasses.dataclass(frozen=True)
class Caller:
    """Whose jobs a request reaches (D394): a shared key's own, or its workload's."""

    token: str
    app: Optional[str] = None
    #: The workload its key is of (`workload_store.Workload`); None, a key of the shared workload.
    workload: Optional[Any] = None

    @property
    def owner(self) -> str:
        return (video_jobs.owner_of(self.token) if self.workload is None
                else video_jobs.owner_of_workload(self.workload.lease_id))

    @property
    def name(self) -> Optional[str]:
        return self.workload.name if self.workload is not None else None


def _objects(state: Any, caller: Caller, rows: Sequence[Any]) -> list[dict[str, Any]]:
    """Jobs as they are answered, a workload's queued ones with what they wait for (D394), read with
    them from the workload's row. Off the event loop."""
    if caller.workload is None or not any(r["status"] == video_jobs.QUEUED for r in rows):
        return [video_jobs.video_object(r) for r in rows]
    machines, _ = state.registry.workload_store.told(caller.workload.name)
    return [video_jobs.video_object(r, video_jobs.waiting_of(r, machines, caller.workload.created_at,
                                                             caller.workload.builds)) for r in rows]


def workload_over(name: str) -> JSONResponse:
    return _error(503, "workload_ended", "workload_ended",
                  f"workload {name!r} has ended: it starts nothing more. The clips it finished are fetched and "
                  "removed with this key until they expire.")


def _not_the_workloads(state: Any, workload: Any, model: str) -> Optional[JSONResponse]:
    """Why a workload's key may not start a job for `model` (D394), or None: it is none of the
    workload's models, or one no machine rented for the workload runs."""
    own = next((m for m in workload.models if model in (m, workload.builds.get(m))), None)
    if own is None:
        return _error(404, "model_not_in_pool", "model_not_in_pool",
                      f"{model!r} is not one of this workload's models: {', '.join(workload.models)}")
    if workload.hosted_alone(own) or not workload.rents_base:
        return _error(400, "bad_request", "kind_not_served",
                      f"no machine is rented for {own!r} in this workload, and a workload's clips are made on its own "
                      "rented machines alone")
    return None


#: What a refusal of a job's request is called, by its status.
_REFUSED_AS = {403: "forbidden", 404: "not_found", 409: "conflict", 410: "gone"}


async def create(state: Any, caller: Caller, content_type: str, body: bytes,
                 lenient: bool, fetching: Optional[asyncio.Semaphore] = None, *, tag: Optional[str] = None) -> Response:
    """`POST /v1/videos`: read once, held to every bound, written down queued — or refused, with
    nothing written. The job's key pair is derived here, from the key presented, and only its
    public half kept. A job naming a finished clip to give sound (`source_video`, D354)
    has that clip opened here with the key presented — among `fetching`'s places, as a clip
    fetched is — and kept in its row while it may run. `tag`, what the app attributes the job to
    (D370), is kept on its row for every log row of it, its charge's included. A `client_ref`
    (D387) a kept job of this key carries is `409 client_ref_in_use` naming that job, with nothing
    written. A workload's key starts jobs for that workload's own models alone (D394)."""
    settings = state.config.pool.videos
    token, owner, workload = caller.token, caller.owner, caller.name

    def limits_of(model: str) -> Optional[hosted_video.Limits]:
        engine = state.hosted_clips(model)[0] if workload is None else None  # never a hosted API's (D394)
        return engine.video_limits() if engine is not None else None

    def source_of(job_id: str) -> Optional[video_jobs.SourceClip]:
        row = video_jobs.VideoJobs(state.db).source_for(owner, job_id)
        if row is None:
            return None
        sealed = row["clip_bytes"]
        # What its seal adds is by how many keys it was sealed to, which its first bytes say (D394).
        seal = sealing.OVERHEAD if workload is None or sealed is None else \
            sealing.overhead_of(store_for(state).read(job_id, 16) or b"")
        return video_jobs.SourceClip(status=row["status"], expires_at=row["expires_at"], seconds=int(row["seconds"]),
                                     size=row["size"], media_type=row["media_type"],
                                     clip_bytes=None if sealed is None else max(0, int(sealed) - seal))

    try:
        # Its frames at its model's own frame rate, where its catalog entry states one (D296); a
        # hosted API's clip within what that API makes (D340).
        asked = await asyncio.to_thread(video_jobs.read_request, content_type, body, settings, lenient=lenient,
                                        fps_of=state.config.video_fps, limits_of=limits_of, source_of=source_of,
                                        speech_off="" if workload is None else settings.speech_driven.why_off(workload))
    except video_jobs.VideoRefused as refused:
        # A speech track where the operator has not turned them on is this key's to be refused (403);
        # a source clip not found, not finished or gone, the key's own to know (D354).
        return _error(refused.status, _REFUSED_AS.get(refused.status, "bad_request"), refused.reason, refused.detail)
    if asked.client_ref is not None:
        # The app's own reference (D387), in use by a job of this key's the pool still keeps: that
        # job is said once the request's fields are read and bounded, before the model, the key's
        # limits, the hosted budget or the store are looked at — an app that lost the answer to its
        # start, and sends it again, finds the job it started. `create` holds it again as it writes.
        held = await asyncio.to_thread(video_jobs.VideoJobs(state.db).holding, owner, asked.client_ref)
        if held is not None:
            return _client_ref_in_use(held, asked.client_ref)
    if caller.workload is not None:
        refused_model = _not_the_workloads(state, caller.workload, asked.model)
        if refused_model is not None:
            return refused_model
    elif not (asked.model in state.config.pool.model_set or state.dispatcher.knows_model(asked.model)):
        return _error(404, "model_not_in_pool", "model_not_in_pool",
                      f"{asked.model!r} is not in this pool's model set; it will not be loaded on demand")
    gives_sound = state.config.video_to_audio(asked.model)
    if asked.source_video is not None and not gives_sound:
        return _error(400, "bad_request", "input_not_accepted",
                      f"`source_video` names a finished clip to give sound: {asked.model!r} is not a model that does "
                      "(a container build of `task: video-to-audio`) — name one that is, or leave `source_video` out")
    if asked.source_video is None and gives_sound:
        return _error(400, "bad_request", "invalid_field",
                      f"{asked.model!r} gives a finished clip sound: name the clip in `source_video`, the id of a "
                      "completed video job of this key's")
    refusal = state.refusal_for(_build_of(state, workload, asked.model), VIDEO, asked.carries)
    if refusal is not None:
        return _error(400, "bad_request", refusal[0], refusal[1])
    hosted_engine, hosted_builds = state.hosted_clips(asked.model) if workload is None else (None, [])
    # The most a run of it can be charged (D371): a hosted API's clip, the worst case the
    # dearest of its builds would hold; the pool's own machines charge an app nothing.
    cost_max = 0.0
    if hosted_engine is not None:
        worst = _hosted_worst(state, asked, hosted_builds)
        refused_here = _hosted_refusal(state, asked, worst)
        if refused_here is not None:
            return refused_here
        cost_max = max(held.total for held in worst)
    elif asked.carries and (refused := refused_now(
            state, Need(model=asked.model, kind=VIDEO, inputs=asked.carries, engines=video_engines(state),
                        workload=workload))):
        # Every ready machine that holds a build of it says the build takes no picture to start a clip
        # from (D143, D282), or no reference pictures (D284), or draws without guidance (D326),
        # and none the pool could rent would take what it carries: waiting cannot help, so it is
        # refused now rather than queued until `videos.max_queued_s`.
        return _error(400, "bad_request", "input_not_accepted", refused)
    job_id = video_jobs.new_id()
    dropped = _dropped_header(asked.dropped)

    def write(asked: video_jobs.VideoRequest) -> dict[str, Any]:
        public = sealing.public_key(token, job_id)
        return video_jobs.VideoJobs(state.db).create(job_id, owner, caller.app, asked, public, settings, tag=tag,
                                                     cost_max_usd=cost_max, workload=workload)

    try:
        if asked.source_video is None:
            row = await asyncio.to_thread(write, asked)
        else:
            # The key's limits first, counted without the clip: a key at its most is refused before
            # a source is opened for it. Then the clip is held — opened, encoded and written — within
            # one of `fetching`'s places, as a clip fetched is, so at most that many are in memory.
            await asyncio.to_thread(video_jobs.VideoJobs(state.db).room_for, owner, settings,
                                    workload=workload)
            gate = fetching or asyncio.Semaphore(1)
            async with gate:
                with_clip = await _with_source_clip(state, caller, asked)
                if isinstance(with_clip, Response):
                    return with_clip
                row = await asyncio.to_thread(write, with_clip)
    except video_jobs.ClientRefInUse as in_use:
        return _client_ref_in_use(in_use.video_id, in_use.client_ref)
    except video_jobs.WorkloadOver:
        return workload_over(str(workload))
    except video_jobs.JobsFull as full:
        if full.limit == "store":
            return _error(507, "insufficient_storage", "store_full", full.detail)
        return _error(429, "too_many_requests", "video_limit", full.detail, limit=full.limit)
    answer = _answer((await asyncio.to_thread(_objects, state, caller, [row]))[0], status=202)
    if dropped:
        answer.headers["X-GPM-Dropped"] = dropped
    return answer


def _client_ref_in_use(video_id: str, client_ref: str) -> JSONResponse:
    """`409 client_ref_in_use` (D387): the job of this key's carrying the reference, by its id.
    Only ever this key's own job: another key's reference is never looked at."""
    return _error(409, "conflict", "client_ref_in_use",
                  f"video job {video_id!r} of this key's carries client_ref {client_ref!r}; it was not started "
                  "again — follow that job, or remove it to use the reference again",
                  video_id=video_id, client_ref=client_ref)


#: A source clip's format, by what it is served as: what the container is told it is sent.
_FORMATS = {"video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov"}


async def _with_source_clip(state: Any, caller: Caller, asked: video_jobs.VideoRequest) -> Any:
    """The job with its source clip in its inputs (D354): opened with the key presented —
    the only key it opens with (D258) — as base64, with its format from the source's row; nothing
    is read from the clip. A clip no longer in the store, or that no longer opens, is
    `410 source_video_gone`; one past `videos.foley.max_mb` is refused as its row would have been."""
    source = str(asked.source_video)
    store = store_for(state)
    foley = state.config.pool.videos.foley
    most = min(video_jobs.SOURCE_MOST_BYTES, int(foley.max_mb * 1_000_000))

    def opened() -> Optional[tuple[str, str]]:
        sealed = store.read(source)
        if sealed is None:
            return None
        row = video_jobs.VideoJobs(state.db).source_for(caller.owner, source)
        if row is None:
            return None
        clip = sealing.open_any(caller.token, source, sealed)
        if len(clip) > most:
            raise _TooLarge(len(clip), most)
        kind = _FORMATS.get(str(row.get("media_type") or "video/mp4"), "mp4")
        return base64.b64encode(clip).decode("ascii"), kind

    try:
        found = await asyncio.to_thread(opened)
    except sealing.Unsealable as why:
        if caller.workload is not None:
            shut = await asyncio.to_thread(_sealed_to_another, state, caller, source, why)
            if shut is not None:
                return shut
        else:
            log.warning("video %s: its clip does not open with its own key; it is removed", source)
            await asyncio.to_thread(store.remove, source)
        found = None
    except _TooLarge as large:
        return _error(400, "bad_request", "invalid_field",
                      f"`source_video`: its clip is {large.size / 1e6:.1f} MB; this pool gives sound to clips of at "
                      f"most {large.most / 1e6:g} MB (videos.foley.max_mb, and 16 MB at most)")
    if found is None:
        return _error(410, "gone", "source_video_gone", f"video job {source!r}'s clip is no longer in the pool's store")
    encoded, kind = found
    return dataclasses.replace(asked, inputs={**asked.inputs, "video": encoded, "format": kind})


class _TooLarge(Exception):
    def __init__(self, size: int, most: int):
        super().__init__(size)
        self.size, self.most = size, most


def refused_now(state: Any, need: Need) -> Optional[str]:
    """Why no machine will ever run a job for what it carries, or None (D143): every build of its
    model the pool could hold refuses it by its catalog entry, or every ready machine holding one
    says its build does not take it and none the pool could rent would. Asked when a job is created
    and again whenever no machine can take it, so one accepted before its machines (or a change to
    the catalog) said so fails then, rather than waiting out its queue time asking for a machine."""
    if not need.inputs:
        return None
    if need.workload is not None:
        return _refused_by_its_build(state, need)
    refusal = state.refusal_for(need.model, VIDEO, need.inputs)
    if refusal is not None and refusal[0] == "input_not_accepted":
        return refusal[1]
    if not state.refused_for_inputs_alone(need, frozenset()):
        return None
    return f"no build of {need.model!r} on this pool's ready machines takes {_carried_words(need.inputs)}"


def _build_of(state: Any, workload: Optional[str], model: str) -> str:
    """The one build a workload's machines run for the model a job names (D394), by its tag — or, for
    the shared workload's, the name itself: any of its builds may serve it."""
    spec = state.registry.workloads.get(workload) if workload is not None else None
    return spec.builds.get(model, model) if spec is not None else model


def _refused_by_its_build(state: Any, need: Need) -> Optional[str]:
    """`refused_now` for a workload's job (D394): its machines run one build of the model, so what
    another build of it takes helps nothing. That build's catalog entry says it does not take what the
    job carries, or the engine of every ready machine of the workload's says so."""
    tag = _build_of(state, need.workload, need.model)
    refusal = state.refusal_for(tag, VIDEO, need.inputs)
    if refusal is not None:
        return (f"the build this workload runs of {need.model!r} does not take {_carried_words(need.inputs)}"
                if refusal[0] == "input_not_accepted" else refusal[1])
    said = state.workloads_machines_take(need.workload, tag, need.inputs)
    if said and not any(said):
        return f"the build of {need.model!r} on this workload's machines does not take {_carried_words(need.inputs)}"
    return None


#: What a job may carry besides text, in words (D143, D326).
_CARRIED = {"image": "a picture to start a clip from", "reference_images": "reference pictures to draw from",
            GUIDANCE: "guidance (a `guidance` over 1, or a `negative_prompt`: a build distilled to draw without "
                      "guidance takes neither)",
            SPEECH_TRACK: "a speech track for its clip to follow",
            SOURCE_VIDEO: "a finished clip to give sound to",
            NO_SOUND: "a clip with no sound track (`sound: false`: its engine must say it takes it — an older agent "
                      "does not)"}


def _hosted_worst(state: Any, asked: video_jobs.VideoRequest, builds: list[Any]) -> list[hosted_video.Held]:
    """The worst case of the clip asked at each build whose price names a rate for its size: what a
    run that starts it there holds (D166)."""
    pictures = (1 if asked.inputs.get("image") is not None else 0) + len(asked.inputs.get("images") or [])
    return [held for held in (hosted_video.worst_case(state.price_of(v.tag), asked.seconds, asked.size,
                                                      str(asked.inputs.get("prompt") or ""), pictures)
                              for v in builds if state.price_of(v.tag) is not None) if held is not None]


def _hosted_refusal(state: Any, asked: video_jobs.VideoRequest,
                    worst: list[hosted_video.Held]) -> Optional[JSONResponse]:
    """A hosted API's clip the pool could never pay for, refused before it is written (D340):
    the shared workload has no hosted budget; no build's price names a rate for its size (`worst`
    empty, `_hosted_worst`); or its worst case is past the budget's `per_request`, `per_day` or
    `per_month` — a hold no day or month could take. A budget only full for today is not refused:
    the job waits, as one waits for a machine."""
    burst = state.hosted_burst_for(None)
    if burst is None:
        return _error(503, "no_capacity", "no_allowed_source",
                      f"{asked.model!r}'s clips are made by a hosted API, and the pool's shared workload has no hosted "
                      "budget to pay for one (pool.bursts.hosted)")
    if not worst:
        return _error(400, "bad_request", "invalid_field",
                      f"`size`: {asked.model!r}'s price names no rate a second for clips {asked.size} "
                      f"({hosted_video.short_side(asked.size)} pixels on the shorter side, `video_per_second`); "
                      "ask a size it prices")
    least = min(held.total for held in worst)
    for level in ("per_request", "per_day", "per_month"):
        # A worst case past any of its limits could never be held: the job would only wait out
        # videos.max_queued_s. One past what is left of today's waits, as one waits for a machine.
        limit = getattr(burst.budget, level, None)
        if limit is not None and least > limit:
            return _error(503, "no_capacity", "no_allowed_source",
                          f"a clip of {asked.seconds} s at {asked.size} could cost up to ${least:.2f}, past the hosted "
                          f"budget's {level} (${limit:g}); ask a shorter or smaller clip")
    return None


def _carried_words(carries: frozenset[str]) -> str:
    # Guidance last, its words the longest.
    said = [_CARRIED.get(name, name) for name in sorted(carries, key=lambda name: (name == GUIDANCE, name))]
    if len(said) == 1:
        return said[0]
    if len(said) == 2:
        return "both " + " and ".join(said)
    return "all of " + ", ".join(said[:-1]) + " and " + said[-1]


def _dropped_header(names: tuple[str, ...]) -> str:
    """The fields dropped, as a header can carry them — worked out before anything is written:
    a name with anything but plain letters, digits and `_.-` in it is counted, not named."""
    plain = [n for n in names if _HEADER_NAME.fullmatch(n)]
    other = len(names) - len(plain)
    said = "; ".join(plain + ([f"{other} other field{'s' if other > 1 else ''}"] if other else []))
    return said[:1000]


async def status(state: Any, caller: Caller, job_id: str) -> Response:
    row = await asyncio.to_thread(video_jobs.VideoJobs(state.db).get_for, caller.owner, job_id)
    if row is None:
        return _not_found(job_id)
    return _answer((await asyncio.to_thread(_objects, state, caller, [row]))[0])


def _sealed_to_another(state: Any, caller: Caller, job_id: str, why: sealing.Unsealable) -> Optional[JSONResponse]:
    """Why a workload's clip does not open with the key presented (D394), said as it is: it was sealed to
    other keys of the workload's than this one — finished before this key was made, or this key made by a
    pool that kept nothing to seal a clip to. None where the clip itself is not whole. Never removed
    here: another key may open it. Off the event loop."""
    row = video_jobs.VideoJobs(state.db).get_for(caller.owner, job_id)
    if row is None:
        return _not_found(job_id)
    made_at, sealed_to = state.registry.workload_store.key_facts(caller.token)
    started_it = bytes(row["public_key"]) == sealing.public_key(caller.token, job_id)
    if isinstance(why, sealing.Damaged) or started_it or (sealed_to and made_at <= row["created_at"]):
        return None
    whose = ("was finished before this key was made: it opens only with the workload's earlier key, while that key still "
             "works" if sealed_to else
             "was started with another of the workload's keys, and this key was made before the pool sealed clips to every "
             "key of a workload: it opens only with the key that started it, while that key still works")
    return _error(409, "conflict", "video_sealed_to_another_key", f"video job {job_id!r}'s clip {whose}")


async def listing(state: Any, caller: Caller, client_ref: Sequence[str] = ()) -> Response:
    """`GET /v1/videos`: this key's jobs, newest first. `?client_ref=` (D387), given once and held
    to its rule, lists only the job of this key's carrying it — none or one."""
    if len(client_ref) > 1:
        return _error(400, "bad_request", "invalid_field", "`client_ref` is given once")
    try:
        reference = video_jobs.client_ref_of(client_ref[0]) if client_ref else None
    except video_jobs.VideoRefused as refused:
        return _error(refused.status, "bad_request", refused.reason, refused.detail)
    most = LIST_LIMIT if caller.workload is None else WORKLOAD_LIST_LIMIT
    rows = await asyncio.to_thread(video_jobs.VideoJobs(state.db).list_for, caller.owner, most + 1, client_ref=reference)
    return _answer({"object": "list", "data": await asyncio.to_thread(_objects, state, caller, rows[:most]),
                    "has_more": len(rows) > most})


def _not_found(job_id: str) -> JSONResponse:
    # Another key's job and one that never was, or is past its time, are answered alike.
    return _error(404, "not_found", "video_not_found", f"no video job {job_id!r} for this key (another key's, removed, "
                                                       "or past the time it is kept)")


async def content(state: Any, caller: Caller, job_id: str, variant: Optional[str],
                  fetching: Optional[asyncio.Semaphore] = None) -> Response:
    """`GET /v1/videos/{id}/content`: the clip, opened with the key presented — the only key it
    opens with. At most `MOST_FETCHES` are opened at once (`fetching`): each is whole in memory."""
    if variant not in (None, "video"):
        return _error(400, "bad_request", "invalid_field", "`variant` is `video`; no thumbnail or spritesheet is made")
    row = await asyncio.to_thread(video_jobs.VideoJobs(state.db).get_for, caller.owner, job_id)
    if row is None:
        return _not_found(job_id)
    if row["status"] != video_jobs.COMPLETED:
        return _error(409, "conflict", "video_not_ready", f"the job is {row['status']}; its clip is fetched once it is "
                                                          "completed")
    store = store_for(state)

    def opened() -> Optional[bytes]:
        sealed = store.read(job_id)
        if sealed is None:
            return None
        return sealing.open_any(caller.token, job_id, sealed)

    gate = fetching or asyncio.Semaphore(1)
    await gate.acquire()
    handed = False
    try:
        try:
            clip = await asyncio.to_thread(opened)
        except sealing.Unsealable as why:
            if caller.workload is not None:
                shut = await asyncio.to_thread(_sealed_to_another, state, caller, job_id, why)
                return shut if shut is not None else _error(
                    404, "not_found", "video_gone",
                    f"video job {job_id!r}'s clip is damaged in the pool's store and opens no more; start the job again")
            log.warning("video %s: its clip does not open with its own key; it is removed", job_id)
            await asyncio.to_thread(store.remove, job_id)
            clip = None
        if clip is None:
            return _error(404, "not_found", "video_gone", "the clip is no longer in the pool's store")
        answer = _HeldResponse(content=clip, media_type=row["media_type"] or "video/mp4", release=gate.release,
                               headers={"X-GPM-Contract": CONTRACT_VERSION,
                                        "X-GPM-Served-Model": row["served_model"] or "",
                                        "X-GPM-Host": row["host_id"] or ""})
        handed = True
        return answer
    finally:
        if not handed:
            gate.release()


class _HeldResponse(Response):
    """A clip's answer, holding its place among `MOST_FETCHES` until it has been sent: the clip is
    in memory until then, however slowly its app reads it."""

    def __init__(self, *args: Any, release: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._release = release

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


async def delete(state: Any, caller: Caller, job_id: str) -> Response:
    """`DELETE /v1/videos/{id}`: the job removed, whatever its state, and its clip with it."""
    charged: list[float] = []
    gone = await asyncio.to_thread(video_jobs.VideoJobs(state.db).delete_for, caller.owner, job_id, charged)
    if not gone:
        return _not_found(job_id)
    for amount in charged:
        # A hosted API's clip being made: charged its hold as it went (D340), counted here at once.
        state.budgets.settle(state.budgets.hold_again(None, amount, capped=True), None)
    await asyncio.to_thread(store_for(state).remove, job_id)
    return _answer({"id": job_id, "object": "video.deleted", "deleted": True})


# --- the job runner ---


class _Lost(Exception):
    """The job's host was lost mid-job: it is queued again."""


class _Failed(Exception):
    """The job failed for good: its code and words."""

    def __init__(self, code: str, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.code, self.message, self.status_code = code, message, status_code


#: The longest a stopping router waits for its runs to end.
SHUTDOWN_S = 60.0


class VideoRunner:
    """Claims queued jobs, runs each on an engine, and keeps what they make — one task per job, at
    most `videos.max_running` on machines and `videos.max_hosted_running` at hosted APIs at once —
    and removes what is past its time."""

    def __init__(self, state: Any):
        self.state = state
        self.jobs = video_jobs.VideoJobs(state.db)
        self.running: dict[str, asyncio.Task] = {}
        #: Jobs whose engine has answered, or whose task is ending: what is left — keeping the clip,
        #: giving the worker back, the log row — is short and never cancelled midway.
        self.settling: set[str] = set()
        #: Jobs already told to stop: told once.
        self.stopping: set[str] = set()
        #: How many clips are being opened for their apps now (MOST_FETCHES).
        self.fetching = asyncio.Semaphore(MOST_FETCHES)
        self._swept = 0.0
        #: The router is stopping: a hosted API's clip is left being made, for the next runner.
        self.closing = False
        #: (host, build) pairs whose key a provider said may not use the build, said once as an
        #: event by this router — until a clip of it is made (D340).
        self.no_access_said: set[tuple[str, Optional[str]]] = set()
        #: The jobs among `running` a hosted API makes, counted against `videos.max_hosted_running`
        #: rather than `max_running`; and when each hosted host may next be sent a request about them.
        self.hosted: set[str] = set()
        self.pace = hosted_videos.ProviderPace()
        #: The jobs among `running` that are a workload's (D394): bounded by that workload's machines,
        #: one job each, never by `max_running` — so a workload's queue takes no place of the shared
        #: workload's, nor of another's.
        self.for_workload: set[str] = set()
        #: A workload's machines a job was just lost on, and until when each is passed over.
        self.passed_over: dict[str, float] = {}

    @property
    def settings(self) -> Any:
        return self.state.config.pool.videos

    @property
    def router(self) -> str:
        return self.state.router_id

    async def run_forever(self) -> None:
        try:
            while True:
                try:
                    await self.pass_once()
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — the runner outlives anything one pass does
                    log.exception("video runner: a pass failed; trying again")
                await asyncio.sleep(self.settings.poll_s)
        finally:
            with anyio.CancelScope(shield=True):
                await self.aclose()

    async def pass_once(self) -> None:
        settings = self.settings
        # Alive, for each job this router holds; a job taken from it (deleted, or queued again by
        # another router) is stopped, and its engine's connection closed.
        held = await asyncio.to_thread(self.jobs.beat, self.router)
        for job_id, task in list(self.running.items()):
            if task.done():
                self.running.pop(job_id, None)
                self.hosted.discard(job_id)
                self.for_workload.discard(job_id)
                self.stopping.discard(job_id)
            elif job_id not in held and job_id not in self.settling and job_id not in self.stopping:
                self.stopping.add(job_id)
                task.cancel()
        # A job this router holds with no task running it — its task ended without giving it back,
        # say on a database error — is given back now, not held for ever by this router's beats.
        orphans = held - set(self.running)
        if orphans:
            log.warning("video runner: %d held jobs had no task running them; given back", len(orphans))
            await asyncio.to_thread(self.jobs.give_back, orphans, self.router, settings,
                                    time.time() + RETRY_AFTER_LOST_S)
        await asyncio.to_thread(self.jobs.recover, settings, max(STALE_AFTER_S, 10 * settings.poll_s))
        await asyncio.to_thread(self.jobs.fail_left_behind, settings)
        if time.monotonic() - self._swept >= SWEEP_EVERY_S:
            self._swept = time.monotonic()
            await asyncio.to_thread(self.sweep)
        await self._start_workloads_jobs()
        while True:
            # A hosted API's clips and the machines' are counted apart: minutes-long operations at a
            # provider, holding no worker, never take a machine's job's place, nor the reverse.
            hosted_now = len(self.hosted)
            hosted_room = hosted_now < settings.max_hosted_running
            machine_room = len(self.running) - hosted_now - len(self.for_workload) < settings.max_running
            if not hosted_room and not machine_room:
                break
            row = await asyncio.to_thread(self.jobs.claim, self.router, None,
                                          hosted=None if hosted_room and machine_room else hosted_room,
                                          hosted_models=self._hosted_models())
            if row is None:
                break
            if row["id"] in self.running:
                # Queued again while this router's last run of it is still ending: that run's
                # writes are guarded by this router's claim alone, so the job waits for it to end.
                await asyncio.to_thread(self.jobs.unclaim, row["id"], self.router, time.time() + 1.0)
                break
            if self._hosted(row):
                self.hosted.add(row["id"])
            self.running[row["id"]] = asyncio.create_task(self._run(row), name=f"video {row['id']}")

    def _workloads_machines(self) -> dict[tuple[str, frozenset[str]], list[str]]:
        """Each workload's ready machines (D394), by workload and the models (and builds) they hold —
        but one a job was just lost on. One draining is not among them, whatever it still makes."""
        now = time.monotonic()
        self.passed_over = {host_id: until for host_id, until in self.passed_over.items() if until > now}
        found: dict[tuple[str, frozenset[str]], list[str]] = {}
        for host in self.state.hosts:
            if host.workload is None or host.state is not HostState.READY or host.host_id in self.passed_over:
                continue
            spec = self.state.registry.workloads.get(host.workload)
            if spec is None or not spec.rents_base:
                continue
            held = frozenset(name for model in spec.models if model in host.variants and not spec.hosted_alone(model)
                             for name in (model, spec.builds.get(model, model)))
            if held:
                found.setdefault((host.workload, held), []).append(host.host_id)
        return found

    async def _start_workloads_jobs(self) -> None:
        """Each workload's queued jobs, one on each of its own machines no router has a job for."""
        for (workload, held), hosts in self._workloads_machines().items():
            while True:
                row = await asyncio.to_thread(self.jobs.claim_for, workload, held, hosts, self.router)
                if row is None:
                    break
                if row["id"] in self.running:  # its last run here is still ending, as below
                    await asyncio.to_thread(self.jobs.unclaim, row["id"], self.router, time.time() + 1.0)
                    break
                self.for_workload.add(row["id"])
                self.running[row["id"]] = asyncio.create_task(self._run(row), name=f"video {row['id']}")

    def _hosted_models(self) -> frozenset[str]:
        """The names a job may ask for whose clips a hosted API makes: each such model and its builds'
        tags."""
        names: set[str] = set()
        for name in self.state.config.catalog:
            engine, builds = self.state.hosted_clips(name)
            if engine is not None:
                names.add(name)
                names.update(v.tag for v in builds)
        return frozenset(names)

    def _hosted(self, row: Any) -> bool:
        """Whether a hosted API makes this job's clip: one it started, or one for a model whose clip
        builds are hosted."""
        if row.get("workload"):
            return False  # a workload's jobs run on its own machines alone (D394)
        started = row["provider_job"] if "provider_job" in row.keys() else None
        return bool(started) or self.state.hosted_clips(row["model"])[0] is not None

    def sweep(self) -> None:
        """Jobs past their time removed with their clips; jobs that waited too long for a machine
        failed; files in the store no job keeps removed."""
        store = store_for(self.state)
        for job_id in self.jobs.expire(self.settings):
            store.remove(job_id)
        store.sweep(self.jobs.kept_ids())

    async def aclose(self) -> None:
        """Stop every job this router runs, and give them back at once — one an engine had is lost
        with it and queued again for the next router; one a hosted API is making goes on being made,
        and the next router reads it by its operation's name (D340)."""
        self.closing = True
        try:
            tasks = list(self.running.values())
            for job_id, task in self.running.items():
                if job_id not in self.settling:  # one settling ends on its own, in moments
                    task.cancel()
            if tasks:
                # Waited for at most SHUTDOWN_S: a run still going then is left — a hosted API's job
                # it held is charged by whichever transition ends it (D340), never by its run.
                done, pending = await asyncio.wait(tasks, timeout=SHUTDOWN_S)
                for task in done:
                    if not task.cancelled():
                        task.exception()  # read: what it ended with is said by its run
                if pending:
                    log.warning("video runner: %d runs still going after %g s; left as the router stops",
                                len(pending), SHUTDOWN_S)
            self.running.clear()
            self.hosted.clear()
            self.for_workload.clear()
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self.jobs.abandon, self.router, self.settings)
        finally:
            self.closing = False

    async def _run(self, row: dict[str, Any]) -> None:
        job_id = row["id"]
        try:
            await self._run_job(job_id, row)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a job is never left held by a task that is gone
            log.exception("video %s: its run failed unexpectedly; the job is given back", job_id)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self.jobs.give_back, {job_id}, self.router, self.settings,
                                        time.time() + RETRY_AFTER_LOST_S)
        finally:
            self.settling.discard(job_id)

    async def _run_job(self, job_id: str, row: dict[str, Any]) -> None:
        # What the app sent — a picture among it, megabytes — is read off the event loop, and not
        # held past here.
        sent = row.pop("request", None) or "{}"
        inputs = await asyncio.to_thread(json.loads, sent)
        state = self.state
        workload = row.get("workload")
        if workload is not None and int(row["attempts"] or 0) >= self.settings.max_attempts:
            # Lost as often as a job is run, on machines that were not taken away (D394).
            await asyncio.to_thread(self.jobs.fail, job_id, self.router, "host_lost",
                                    self.jobs.lost_words(int(row["attempts"]), row["error_message"]), self.settings)
            return
        if self._hosted(row) and inputs.get("sound") is False and not row.get("provider_job"):
            # Accepted for a model its machines made, which a hosted API makes now (D376):
            # the API is asked nothing about sound and its clip has the sound it makes, so the job
            # fails, said — never made with the sound the app asked to be without.
            log.info("video %s: its model's clips are made by a hosted API now, which leaves no sound out", job_id)
            await asyncio.to_thread(self.jobs.fail, job_id, self.router, "engine_refused",
                                    f"{row['model']!r}'s clips are made by a hosted API now, which cannot leave out "
                                    "their sound (`sound: false`); start the job again without it", self.settings)
            return
        if self._hosted(row):
            # A hosted API makes its clip (D340): started there — or, started already, read
            # there by its operation's name — holding no worker while it is made.
            await hosted_videos.HostedRun(self, job_id, row, inputs, len(sent)).run()
            return
        if state.config.video_to_audio(row["model"]) != (inputs.get("video") is not None):
            # Its model's builds changed while it waited — to builds that give a clip sound, or from them:
            # a job is sent only to a build of its own kind (D354), so it fails, said.
            log.info("video %s: its model no longer serves its kind of job", job_id)
            await asyncio.to_thread(self.jobs.fail, job_id, self.router, "input_not_accepted",
                                    f"{row['model']!r} " + ("no longer gives a finished clip sound" if inputs.get("video")
                                                            is not None else "now gives a finished clip sound, and this "
                                                            "job names none (`source_video`)"), self.settings)
            return
        # What it carries besides text — a picture to start from, reference pictures (D284), guidance
        # (D326) — so it goes only to a build that takes them (D143).
        need = Need(model=row["model"], kind=VIDEO, inputs=video_jobs.carried(inputs), engines=video_engines(state))
        if workload is not None:
            # Its own machines, never a lent one or a hosted API's; a machine makes one clip at a time.
            need = dataclasses.replace(need, workload=workload, cap=1)
        try:
            assignment = await state.dispatcher.acquire(
                need, request_id=job_id, deadline=time.monotonic() + min(WAIT_FOR_WORKER_S, state.config.pool.queue_timeout_s),
                # The machine it was claimed for, and no other: another router may have a job on that.
                exclude=frozenset(h.host_id for h in state.hosts if h.host_id != row["host_id"])
                if workload is not None else frozenset())
        except (NoReadyHost, NoEligibleHost, QueueTimeout, BudgetSpent) as nothing:
            refused = refused_now(state, need) if isinstance(nothing, (NoReadyHost, NoEligibleHost)) else None
            if refused is not None:
                # Nothing will run it for what it carries — its builds' entries say so, or every ready
                # machine holding one does and none the pool could rent would take it: the rule its
                # creation was held to, asked again now that they have said (D143, D326) — or its
                # workload's one build does not take it (D394). It fails at once rather than waiting
                # out `videos.max_queued_s`, or the workload's life, asking for a machine.
                log.info("video %s: %s", job_id, refused)
                await asyncio.to_thread(self.jobs.fail, job_id, self.router, "input_not_accepted", refused,
                                        self.settings)
                return
            # No machine could take it now: back to the queue, untried, looked at again in a while.
            await asyncio.to_thread(self.jobs.unclaim, job_id, self.router, time.time() + RETRY_AFTER_NO_MACHINE_S)
            return
        started = time.monotonic()
        outcome, reason, status_code = "failed", None, None
        try:
            assignment.host.last_request_at = time.time()
            if not await asyncio.to_thread(self.jobs.dispatched, job_id, self.router, assignment.host.host_id,
                                           assignment.variant.tag):
                outcome, reason = "cancelled", "job_removed"
                return
            try:
                try:
                    clip, media_type = await self._ask(assignment, job_id, inputs, row["model"], workload)
                finally:
                    # Its engine has answered, one way or another: what is left is not cancelled.
                    self.settling.add(job_id)
                kept = await self._keep(job_id, row, clip, media_type)
                outcome, reason, status_code = ("ok", None, 200) if kept == "kept" else \
                    ("cancelled", "job_removed", 200) if kept == "gone" else ("failed", kept, 200)
            except _Lost as lost:
                outcome, reason = "redispatched", "host_lost"
                assignment.host.failures += 1
                again = RETRY_AFTER_LOST_S
                if workload is not None:
                    again = WORKLOAD_RETRY_AFTER_LOST_S
                    self.passed_over[assignment.host.host_id] = time.monotonic() + again
                left = await asyncio.to_thread(self.jobs.lost, job_id, self.router, str(lost), self.settings,
                                               time.time() + again)
                if left == video_jobs.FAILED:
                    outcome = "failed"
                log.warning("video %s: host %s lost mid-job (%s); the job is %s", job_id, assignment.host.host_id,
                            lost, left)
            except _Failed as failed:
                reason, status_code = failed.code, failed.status_code
                await asyncio.to_thread(self.jobs.fail, job_id, self.router, failed.code, failed.message, self.settings)
        except asyncio.CancelledError:
            # Taken from this runner — its app or the operator removed it, or the router is stopping
            # (and `abandon` gives it back): the engine's connection is closed as this unwinds.
            outcome, reason = "cancelled", "job_taken"
            raise
        except Exception:
            outcome, reason = "failed", "runner_error"
            raise
        finally:
            self.settling.add(job_id)  # before any wait: the runner does not cancel what is left
            with anyio.CancelScope(shield=True):
                await state.dispatcher.release(assignment)
                with contextlib.suppress(Exception):
                    await state.log.record(RequestRecord(
                        request_id=job_id, outcome=outcome, reason=reason, status_code=status_code,
                        host_id=assignment.host.host_id, worker_id=assignment.worker.worker_id, workload=workload,
                        model_requested=row["model"], model_served=assignment.variant.tag,
                        runtime_class=assignment.variant.runtime_class, kind=VIDEO, app=row["app"], tag=row.get("tag"),
                        latency_ms=(time.monotonic() - started) * 1000, request_bytes=len(sent)))

    async def _ask(self, assignment: Assignment, job_id: str, inputs: dict[str, Any],
                   model: str, workload: Optional[str] = None) -> tuple[bytes, str]:
        """One run of the job on its engine: the build's predict, asked for its steps as they come.
        The clip and its media type; `_Lost` where the host was lost, `_Failed` where the job fails."""
        settings = self.settings
        tag = assignment.variant.tag
        # The limit the host's entry for its model sets there (D321); else its model's own where the
        # pool's file sets one for the shared workload, whose jobs these are (D314); else the defaults,
        # as before.
        on_host = self.state.host_run_limit(assignment.host, tag)
        own = on_host if on_host is not None else self.state.shared_run_limit(model) if workload is None \
            else self.state.run_limit_for(workload, model)  # the workload's own for its model (D394)
        run_s = run_seconds(assignment.variant, settings, own)
        steps = self.state.steps_of(tag)
        if steps is not None and inputs.get("steps") is None:
            # The steps this build's entry draws at where the job named none (D327): the
            # build's own, read as it is sent, so a job queued again onto another build draws at that one's.
            inputs = {**inputs, "steps": steps}
        # A finished clip given sound (D355): asked of a container build's predict as its
        # contract has it — the model and its inputs, the clip among them as base64 — answered whole
        # with the clip back, within `videos.foley.max_mb`. A clip made from words streams its steps.
        foley = inputs.get("video") is not None
        asked: dict[str, Any] = {"model": tag, "inputs": inputs}
        if not foley:
            asked["progress"] = True
            if run_s is not None:
                asked["deadline_s"] = run_s
        body = await asyncio.to_thread(lambda: json.dumps(asked).encode())
        connect = self.state.config.pool.upstream_connect_timeout_s
        headers = {"content-type": "application/json", "accept": f"{NDJSON}, application/json",
                   # The build chosen, for the machine's router in front of several engines (D144).
                   "x-gpm-model": tag}
        if own is not None:
            # The limit the shared workload set, said as the pool's own word: it takes the place of the
            # task's deadline on the engine, past it too. An engine before gpm-agent 0.67.0 does not
            # read it and still stops at its task's own, or at `deadline_s` where shorter.
            headers[RUN_LIMIT_HEADER] = "none" if run_s is None else f"{run_s:g}"
        request = assignment.host.client.build_request(
            "POST", PREDICT_PATH, content=body, headers=headers,
            timeout=httpx.Timeout(connect=connect, read=settings.event_timeout_s, write=settings.event_timeout_s,
                                  pool=connect))
        bound = _FOLEY_BOUND if foley else _CLIP_BOUND
        most = int((settings.foley.max_mb if foley else settings.max_clip_mb) * 1_000_000)
        # A clip comes as base64 in one line: a third more than its bytes, and its fields.
        most_line = most * 4 // 3 + 64 * 1024
        try:
            # A minute past what the engine was sent: its own deadline, said as an error line, comes
            # first, and a clip finished at the last step is not cut off on its way. No limit, no
            # timer: the engine's own longest, or the job's removal, ends it.
            async with asyncio.timeout(None if run_s is None else run_s + RUN_MARGIN_S):
                upstream = await assignment.host.client.send(request, stream=True)
                try:
                    clip, media_type = await self._read(upstream, job_id, most, most_line, bound)
                finally:
                    await upstream.aclose()
                return (clip, given_sound_type(clip, str(inputs.get("format") or "mp4"))) if foley else (clip, media_type)
        except TimeoutError as exc:
            if run_s is None:
                raise  # not the run's limit: there is none
            whose = (f"its model's max_run_s on host {assignment.host.host_id!r}'s entry (hosts[].models[].max_run_s)"
                     if on_host is not None
                     else "its model's max_run_s in its workload" if own is not None and workload is not None
                     else "its model's max_run_s in the pool's file" if own is not None
                     else "videos.max_run_s, or its task's own deadline")
            raise _Failed("deadline", f"the clip was not made within {run_s:g} s ({whose}); it was not run "
                                      "again") from exc
        except httpx.ReadTimeout as exc:
            raise _Lost(f"the engine said nothing for {settings.event_timeout_s:g} s") from exc
        except httpx.HTTPError as exc:
            raise _Lost(f"the connection to its engine failed: {exc.__class__.__name__}") from exc

    async def _read(self, upstream: httpx.Response, job_id: str, most: int, most_line: int,
                    bound: str = "") -> tuple[bytes, str]:
        bound = bound or _CLIP_BOUND
        if upstream.status_code >= 500:
            raise _Lost(f"its engine answered {upstream.status_code}")
        if upstream.status_code >= 400:
            said = await _bounded_read(upstream, _MOST_REFUSAL_BYTES)
            raise _Failed("engine_refused", f"its engine refused it ({upstream.status_code}): {_said(said)}",
                          upstream.status_code)
        kind = upstream.headers.get("content-type", "").split(";")[0].strip().lower()
        if kind != NDJSON:
            # An engine that answers whole, with no steps: the clip is its one answer.
            whole = await _bounded_read(upstream, most_line)
            if len(whole) > most_line:
                raise _Failed("clip_too_large", f"the clip is over {most / 1e6:g} MB ({bound})")
            found = await self._final(whole, most, bound)
            if found is None:
                raise _Failed("bad_output", "its engine's answer is not a clip: `outputs.video` as base64"
                                            + ("" if bound == _FOLEY_BOUND else ", and `format` mp4 or webm"))
            return found
        pending = bytearray()
        said_progress, said_at = -1, 0.0
        async for chunk in upstream.aiter_bytes():
            # Only the bytes just come are looked through for a line's end: a clip's line arrives
            # in thousands of pieces, and each is read once.
            looked = len(pending)
            pending += chunk
            while True:
                end = pending.find(b"\n", looked)
                if end < 0:
                    break
                looked = 0
                if end > _SMALL_LINE_BYTES:
                    # A clip, or its error, is that long: cut out and read off the event loop.
                    found = await asyncio.to_thread(self._final_line, pending, end, most, bound)
                    if found is not None:
                        return found
                    continue
                line = bytes(pending[:end])
                del pending[:end + 1]
                if not line.strip():
                    continue
                event = _event(line)
                if "outputs" in event or "error" in event:
                    return self._clip(event, most, bound)
                steps, step = event.get("steps"), event.get("step")
                if (isinstance(steps, int) and isinstance(step, int) and not isinstance(step, bool)
                        and steps > 0 and 0 <= step <= steps):
                    progress = min(99, int(100 * step / steps))
                    # Written as it moves, at most once a second: a step may take a fraction of one.
                    if progress != said_progress and time.monotonic() - said_at >= 1.0:
                        said_progress, said_at = progress, time.monotonic()
                        await asyncio.to_thread(self.jobs.progressed, job_id, self.router, progress)
                # Anything else — a keep-alive, a stage named — only says the engine is there.
            if len(pending) > most_line:
                raise _Failed("clip_too_large", f"the clip is over {most / 1e6:g} MB ({bound})")
        if pending.strip():
            found = await self._final(bytes(pending), most, bound)
            if found is not None:
                return found
        raise _Lost("its engine's answer ended before the clip")

    async def _final(self, line: bytes, most: int, bound: str = "") -> Optional[tuple[bytes, str]]:
        """A long line — the clip's own, or its error — read and decoded off the event loop every
        request shares: it may be a hundred megabytes. None where it is neither."""
        return await asyncio.to_thread(self._read_final, line, most, bound)

    def _final_line(self, pending: bytearray, end: int, most: int, bound: str = "") -> Optional[tuple[bytes, str]]:
        """The first line of `pending`, `end` bytes long, cut out of it and read — in a thread, while
        the loop waits on this."""
        line = bytes(pending[:end])
        del pending[:end + 1]
        return self._read_final(line, most, bound)

    def _read_final(self, line: bytes, most: int, bound: str = "") -> Optional[tuple[bytes, str]]:
        event = _event(line)
        return self._clip(event, most, bound) if "outputs" in event or "error" in event else None

    def _clip(self, event: dict[str, Any], most: int, bound: str = "") -> tuple[bytes, str]:
        """The clip an engine's last line hands back, held to `most` bytes (`bound` names the
        setting): a clip made from words says its format, `mp4` or `webm`; a clip given sound is
        told by its own first bytes once it is decoded (`given_sound_type`), so its format, if
        said, is not read."""
        bound = bound or _CLIP_BOUND
        foley = bound == _FOLEY_BOUND
        if "error" in event:
            error = event["error"]
            message = error.get("message") if isinstance(error, dict) else error
            if isinstance(error, dict) and error.get("type") == "deadline":
                # The engine's own deadline — its task's, or the one sent — passed between two steps.
                raise _Failed("deadline", f"its engine stopped it at its deadline: {str(message)[:500]}")
            if isinstance(error, dict) and error.get("type") in _ROOM_TYPES:
                # What the engine answers `503` before its stream begins, said once it has begun (it
                # begins at its first keep-alive): taken as that `503` is, never as the job's failure.
                raise _Lost(f"its engine could not run it now: {str(message)[:500]}")
            raise _Failed("engine_failed", f"its engine could not make it: {str(message)[:500]}")
        outputs = event.get("outputs")
        video = outputs.get("video") if isinstance(outputs, dict) else None
        media_type = MEDIA_TYPES.get(str(outputs.get("format", "mp4")).lower()) if isinstance(outputs, dict) else None
        if foley and isinstance(video, str):
            media_type = ""  # told by the clip's own first bytes, once it is decoded
        if not isinstance(video, str) or media_type is None:
            raise _Failed("bad_output", "its engine's answer is not a clip: `outputs.video` as base64"
                                        + ("" if foley else ", and `format` mp4 or webm"))
        if len(video) > most * 4 // 3 + 8:
            raise _Failed("clip_too_large", f"the clip is over {most / 1e6:g} MB ({bound})")
        try:
            clip = base64.b64decode(video, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise _Failed("bad_output", "its engine's clip is not base64") from exc
        if not clip:
            raise _Failed("bad_output", "its engine's clip is empty")
        if len(clip) > most:
            raise _Failed("clip_too_large", f"the clip is over {most / 1e6:g} MB ({bound})")
        return clip, media_type

    async def _keep(self, job_id: str, row: dict[str, Any], clip: bytes, media_type: str,
                    charge: Optional[video_jobs.Charge] = None) -> str:
        """Sealed to the job's public key — the runner can write it and never read it — written
        whole under a name of its own, and given its job's name in the transaction that completes
        the job: a job removed meanwhile keeps nothing. `kept`, `gone` (removed meanwhile), or why
        the job failed: `store_full`, `store_unwritable`. A hosted API's clip is charged in the
        transaction that ends its job, kept or not (`charge`, D340)."""
        store = store_for(self.state)

        def keep() -> str:
            to = [bytes(row["public_key"])]
            if row.get("workload"):  # and to each key the pool minted for the workload (D394)
                to += self.state.registry.workload_store.clip_keys(row["workload"])
            sealed = sealing.seal_to_each(to, clip, job_id)
            try:
                staged = store.stage(job_id, sealed)
            except OSError as exc:
                if charge is not None:
                    charge.outcome, charge.reason = "failed", "store_unwritable"
                self.jobs.fail(job_id, self.router, "store_unwritable",
                               f"the clip could not be written to the pool's store: {exc.__class__.__name__}",
                               self.settings, charge=charge)
                return "store_unwritable"
            try:
                return self.jobs.complete(job_id, self.router, len(sealed), media_type, self.settings,
                                          lambda: store.commit(staged, job_id), charge=charge)
            finally:
                staged.unlink(missing_ok=True)  # gone already where it was kept

        kept = await asyncio.to_thread(keep)
        if kept not in ("kept", "gone"):
            log.warning("video %s: made, but not kept (%s); the job failed", job_id, kept)
        return kept


#: The setting a clip handed back is bounded by, as a failure names it: a clip made, and a clip given
#: sound (D355).
_CLIP_BOUND = "videos.max_clip_mb"
_FOLEY_BOUND = "videos.foley.max_mb"
#: How an MP4 (or MOV) starts — ISO base media: a box's size, then `ftyp` — and a WebM: an EBML
#: header naming its document type within its first bytes.
_EBML = b"\x1a\x45\xdf\xa3"


def given_sound_type(clip: bytes, source_format: str) -> str:
    """What a clip given sound is served as, told by its first bytes alone and never parsed past
    them (D355): it comes back in its source's container — MP4 or MOV (ISO base media,
    `ftyp` at its fifth byte; MOV where its brand is `qt  `) for an MP4 or MOV, WebM (an EBML header
    whose document type is `webm`) for a WebM — or the job fails `bad_output`."""
    if source_format in ("mp4", "mov") and len(clip) >= 12 and clip[4:8] == b"ftyp":
        return "video/quicktime" if clip[8:12] == b"qt  " else "video/mp4"
    if source_format == "webm" and clip.startswith(_EBML) and b"webm" in clip[:64]:
        return "video/webm"
    expected = "WebM" if source_format == "webm" else "MP4 or MOV"
    raise _Failed("bad_output", f"its engine's clip is not {expected}, its source's container, by its first bytes: "
                                "a clip given sound comes back in the container it was sent in")


async def _bounded_read(upstream: httpx.Response, most: int) -> bytes:
    """At most `most` bytes and one chunk past it: enough to know an answer is larger."""
    held = bytearray()
    async for chunk in upstream.aiter_bytes():
        held += chunk
        if len(held) > most:
            break
    return bytes(held)


def _event(line: bytes) -> dict[str, Any]:
    try:
        event = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise _Failed("bad_output", "its engine sent a line that is not JSON") from exc
    if not isinstance(event, dict):
        raise _Failed("bad_output", "its engine sent a line that is not a JSON object")
    return event


def _said(raw: bytes) -> str:
    """An engine's refusal, in its own words where it gives them."""
    try:
        said = json.loads(raw)
        error = said.get("error") if isinstance(said, dict) else None
        message = error.get("message") if isinstance(error, dict) else (error or said.get("detail"))
        if message:
            return str(message)[:500]
    except (ValueError, AttributeError):
        pass
    return raw[:300].decode("utf-8", "replace")
