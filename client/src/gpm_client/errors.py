"""Typed errors the pool client raises. See docs/spec/app-contract.md §4."""

from __future__ import annotations


class PoolError(Exception):
    """Base class for every error this package raises."""


class PoolAuthError(PoolError):
    """The app key was missing or wrong (HTTP 401). Never retried."""


class PoolRequestError(PoolError):
    """The pool answered with an error no wait will change, or the call outlasted its time.
    Never retried.

    Raised for every 4xx other than 401 — `404 model_not_in_pool`, `400 kind_not_served`,
    `413 request_too_large` — and for a 504: `generation_timeout`, when the engine did not
    answer within the pool's read time; `deadline_exceeded`, when the request's deadline had
    passed when it arrived or passed while it waited for a worker; and `run_limit_exceeded`, when the model ran past the longest
    one run of it may take, as its workload sets it, and the pool stopped it (D314).

    Also raised, with status 504 and reason `read_timeout`, when the SDK's own read timeout runs
    out after the whole request was sent. That is the client's clock, not an answer from the
    pool: the pool may still be working on the request, so sending it again could run it twice
    (D144). Allow longer, or send shorter work.

    Also raised, with status 502 and reason `connection_lost`, where the connection failed after a
    request that must never be done twice — a video job's start — may have reached the pool: it is
    not sent again, and whether it was taken is for the app to look (`list_videos()`).

    `.body` is the pool's answer as it came, where it was a JSON object, else None: what an error
    says beyond its reason and words — which limit a `429 video_limit` met, as `body["limit"]`.
    """

    def __init__(self, status_code: int, reason: str | None = None, detail: str | None = None,
                 body: dict | None = None):
        self.status_code = status_code
        self.reason = reason
        self.detail = detail
        self.body = body
        super().__init__(f"{status_code} {reason or ''}: {detail or ''}".strip())


class ClientRefInUse(PoolRequestError):
    """A video job's start naming a `client_ref` that a job of this key, still kept, carries
    (`409 client_ref_in_use`, D387): nothing was started. `.video_id` is that job's id — the
    one an earlier start made, whose answer may have been lost — and `.client_ref` the reference.
    Never retried."""

    def __init__(self, status_code: int, reason: str | None = None, detail: str | None = None,
                 body: dict | None = None):
        super().__init__(status_code, reason, detail, body)
        body = body or {}
        found = body.get("video_id")
        self.video_id = found if isinstance(found, str) else None
        said = body.get("client_ref")
        self.client_ref = said if isinstance(said, str) else None


class ContentRefused(PoolRequestError):
    """The provider's safety system would not make what was asked (`422 content_refused`, D383):
    a picture request whose prompt, input pictures or result it refused on content grounds. Final:
    the pool did not try it elsewhere, and sending it again unchanged is refused again — change the
    request. Never retried.

    `.stage` is where it was refused — `"input"` (what was sent) or `"output"` (what was made) —
    and `.categories` the provider's own names for why, as a list of strings; each None where the
    provider did not say. `.provider_code` and `.provider_message` are the provider's own words
    (`moderation_blocked`, `IMAGE_SAFETY`, `PROHIBITED_CONTENT`); `.detail` says it in the pool's.
    `.cost_usd` is what it was charged where the provider bills a refused picture (the answer's
    `X-GPM-Cost-USD`), else None.
    """

    def __init__(self, status_code: int, reason: str | None = None, detail: str | None = None,
                 body: dict | None = None, cost_usd: float | None = None):
        super().__init__(status_code, reason, detail, body)
        body = body or {}
        stage = body.get("stage")
        self.stage = stage if isinstance(stage, str) else None
        categories = body.get("categories")
        self.categories = ([c for c in categories if isinstance(c, str)]
                           if isinstance(categories, list) else None)
        provider = body.get("provider") if isinstance(body.get("provider"), dict) else {}
        code, message = provider.get("code"), provider.get("message")
        self.provider_code = code if isinstance(code, str) else None
        self.provider_message = message if isinstance(message, str) and message else None
        self.cost_usd = cost_usd


class PoolOptionNotHonoured(PoolRequestError):
    """A request option (`priority=`, `keep_on=`) this pool does not list in its status, so the
    SDK did not send the request: an older pool would ignore the header, and a request meant to
    stay off hosted APIs must never travel as if it had not asked. Nothing reached the pool."""

    def __init__(self, detail: str):
        super().__init__(400, "option_not_honoured", detail)


class PoolUnavailable(PoolError):
    """No capacity within the time this call was willing to wait.

    Raised at once, without waiting, for a 503 whose body says `"final": true` (whatever its
    reason — `hosted_budget_spent` where no machine of the pool could serve the model, say), for
    `workload_ended` and `no_allowed_source`, and for `no_lease` where `wait_without_lease` is not
    set; and when `max_wait` is exceeded while waiting on any other 503 or transport error
    (`transport_error`); for a pool whose certificate is not trusted (`certificate_untrusted`); and
    by `wait_until_ready` when no host became ready in time (`no_ready_host`).
    A read timeout is not one of those: see `PoolRequestError`.

    `reason` and `detail` are the pool's words. `final`: the pool said, or the reason means, that
    no wait can change the answer. `retry_after`: the seconds the pool's last 503 said to wait
    (`retry_after_s`, else `Retry-After`) — for a final `hosted_budget_spent`, when the budget's
    UTC day or month starts again — or None.
    """

    def __init__(self, reason: str | None = None, detail: str | None = None, *,
                 retry_after: float | None = None, final: bool = False):
        self.reason = reason
        self.detail = detail
        self.retry_after = retry_after
        self.final = final
        super().__init__(detail or reason or "pool unavailable")


class PoolStreamInterrupted(PoolError):
    """The upstream failed after some output was already delivered.

    The app has consumed partial output; only it can decide whether to redo the call, so
    this is never retried automatically.
    """


class VideoFailed(PoolError):
    """A video job ended without its clip (`wait_for_video()`): `.job` is the job as last read,
    `.code` and `.message` its error — `host_lost` (its machine was lost more times than the pool
    tries), `engine_refused`, `engine_failed`, `content_refused` (the provider's safety system would
    not make it, D383: final — change the prompt or pictures; `.content_refused` says it), `bad_output`,
    `deadline`, `no_capacity`, `store_full`, `clip_too_large`; in a workload also `workload_ended`,
    `workload_time_up` and `workload_cap_reached` (D394: it was over before the clip was made). Nothing is retried: the pool already ran
    it as many times as it would."""

    def __init__(self, job):  # a VideoJob
        self.job = job
        self.code = job.error_code
        self.message = job.error_message
        said = self.code or job.status
        super().__init__(f"video job {job.id} {job.status}: {said}" + (f": {self.message}" if self.message else ""))

    @property
    def content_refused(self) -> bool:
        """Whether the provider refused the clip on content grounds (`code == "content_refused"`)."""
        return self.code == "content_refused"


class VideoWaitTimedOut(PoolError):
    """`wait_for_video()` reached its `timeout_s` with the job still queued or running, or with the
    pool not answering a look in time. The job goes on: `.job` is it as last read — None where no
    look was answered and only its id was given — and `.video_id` its id; wait for it again, or
    remove it with `delete_video()`."""

    def __init__(self, video_id, job, timeout_s):  # the job's id, a VideoJob or None, the seconds waited
        self.video_id = video_id
        self.job = job
        self.timeout_s = timeout_s
        said = (f"still {job.status} ({job.progress}%) after {timeout_s:g} s; it goes on" if job is not None
                else f"not looked at within {timeout_s:g} s: the pool did not answer in time")
        super().__init__(f"video job {video_id} {said}")
