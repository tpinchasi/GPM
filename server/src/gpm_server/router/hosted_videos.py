"""A clip a hosted API makes, run by the router's job runner (S25 stage 6, D340).

The provider makes the clip as an operation of its own. The runner holds a worker of the hosted host
only to **start** it — one short request, answered at once with the operation's name — holding the
job's worst case against the shared workload's hosted budget (D166); then it lets the worker go and
**reads the operation by its name** until it ends or the job's run limit passes, as any job's runner
does, off the request path: every `PROVIDER_POLL_S`, longer after a read the provider did not answer
(its `retry-after`, else twice as long each time, to `BACKOFF_MOST_S`), and within
`videos.hosted_requests_per_minute` across all the clips one host makes (`ProviderPace`).

**Never started twice.** Before the request that starts it is sent, the job is written `in_progress`
with its operation `STARTING` and what its start holds; the provider's name for the operation is
written the moment it answers (tried again a few times where the database is busy — and, never
written, the operation is cancelled there by the name the run holds). Writing, sending and naming
are one shielded piece, waited for however often the run is told to stop. A start answered with a
`5xx` — the provider's gateway's, or its own after it made the operation — may have started it, as a
start whose answer was lost: it fails `provider_lost`, charged as held, and is never sent again. A
router that stops or goes quiet leaves the job to the next runner to claim: one with a name is read
by it, its hold held again; one still `STARTING` — its start sent, its name never learned — is
failed `provider_lost` and charged as held, never started again.

**Charged once, where it ends.** The clip that comes back is sealed and kept exactly as a machine's
is (D258, D259); the job is charged the seconds it asked at its size's rate — what the provider
bills — and its prompt and the model's thinking at what the provider says it used, never more than
its hold (`hosted_video.cost`). **A run charges nothing itself**: each transition that ends a
started operation — the clip kept, the job failed, started over or lost, or removed by its app or
the operator, whoever holds it — charges it in its own transaction, once (`video_jobs.Charge`: the
job's `charged_at`, and the request log's row). A run's write that finds the job taken, ended or
removed charges nothing; the run's hold in this router's budget is settled at what its own writes
charged, and let go otherwise. A run whose job another runner now holds neither cancels nor removes
what that runner reads; one that leaves its operation for the next runner — stopping, or broken off
(keeping its clip failed, say) — leaves the operation there. Once the job has ended here, the
operation is removed from the provider's store; a job removed by its app, or past its run limit, is
cancelled there first.

What the provider refuses or fails says what happens next (`video_refusal`, `video_failure`): busy
(a `429`) or out of money — the job goes back to the queue untried; no access — the key may not use
the model, said on the job and, once, as an event; an operation the provider failed by its own fault
— started again, as a lost host's job is; a block for what the clip asks or shows — failed
`content_refused`, never started again (D383); anything else — the job's own, failed with the provider's
words to its app (the operator sees only `engine_refused`, `engine_failed` or `content_refused`, D259
(4)). Everywhere
else the pool says it in its own words, naming at most the provider's error code.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import time
from typing import Any, Optional

import httpx

from .. import hosted_video, ledger, video_jobs
from ..db import RequestRecord
from ..engines import VIDEO
from ..engines.hosted import said as provider_words
from .dispatch import BudgetSpent, Need, NoEligibleHost, NoReadyHost, QueueTimeout

log = logging.getLogger("gpm.router.videos")

#: How often an operation is read while it is being made: a clip takes a minute or more.
PROVIDER_POLL_S = 10.0
#: The longest wait between reads after reads the provider did not answer, each twice the last.
BACKOFF_MOST_S = 120.0
#: The longest one request to the provider may take: a start is answered at once, a read of a made
#: clip carries it whole.
PROVIDER_TIMEOUT_S = 120.0
#: How soon a job the provider was too busy for is started again, where it does not say.
RETRY_AFTER_BUSY_S = 30.0
#: How soon a job is looked at again after no hosted host could start it now.
RETRY_AFTER_NO_HOST_S = 10.0
#: How soon a job lost with the provider's own fault is started again.
RETRY_AFTER_FAULT_S = 5.0
#: How many times, and after how long, the operation's name is written again where the database
#: would not take it — before the operation is cancelled by the name the run holds.
NAME_WRITES = 4
NAME_RETRY_S = 0.25
#: How many times a write that ends the job's operation is tried while the database is busy — each
#: one guarded, so one that committed and is tried again finds the job ended and charges nothing.
#: One never written leaves the job for the next runner, which charges it as held.
END_WRITES = 5
#: The event said once per host and build, by each router, when its key may not use the build.
NO_ACCESS_EVENT = "hosted_no_access"


class ProviderPace:
    """When a router may next send a hosted host's clip operations a request, per host, across all the
    clips it makes there: one every `60 / videos.hosted_requests_per_minute` seconds.

    Reads book their turns in order and wait for them. A start never waits holding a worker: it goes
    where no other start went in the last turn's time, and otherwise back to the queue until it may —
    so reads, which always have a turn booked, never keep a start out. A start, a cancel and a removal
    each take the next turn from the reads, so the reads that follow are pushed back by one: in any
    minute a host is sent at most its rate and a start or two more."""

    def __init__(self) -> None:
        self._next: dict[str, float] = {}
        self._next_start: dict[str, float] = {}

    def _take(self, host_id: str, per_minute: float, now: float) -> float:
        at = max(now, self._next.get(host_id, 0.0))
        self._next[host_id] = at + 60.0 / per_minute
        return at

    def take_start(self, host_id: str, per_minute: float) -> float:
        """A start's turn: 0 where it may go now (and the turn is taken); else the seconds until it
        may, taking none."""
        now = time.monotonic()
        wait = max(0.0, self._next_start.get(host_id, 0.0) - now)
        if wait <= 0:
            self._next_start[host_id] = now + 60.0 / per_minute
            self._take(host_id, per_minute, now)
        return wait

    async def turn(self, host_id: str, per_minute: float) -> None:
        """A read's turn, waited for."""
        now = time.monotonic()
        at = self._take(host_id, per_minute, now)
        if at > now:
            await asyncio.sleep(at - now)

    def used(self, host_id: str, per_minute: float) -> None:
        """A turn taken without waiting for it: a cancel or a removal."""
        self._take(host_id, per_minute, time.monotonic())


class _Ended(Exception):
    """The run is over, and what its own row of the request log says where no transition of the job
    wrote one: a run charges nothing itself (`video_jobs.Charge`)."""

    def __init__(self, outcome: str, reason: Optional[str], status_code: Optional[int] = None):
        super().__init__(reason or outcome)
        self.outcome, self.reason, self.status_code = outcome, reason, status_code


class _StoppedAfter(Exception):
    """The run was told to stop while a piece it waits for to its end ran; what that piece ended with."""

    def __init__(self, result: Any):
        super().__init__("stopped")
        self.result = result


class HostedRun:
    """One run of a hosted API's clip: started here or taken over, read until it ends.

    **It charges nothing itself.** Every transition that ends the job's operation — kept, failed,
    started over, lost, or the job removed — charges it in its own transaction, once
    (`video_jobs.Charge`): the run only says, with the write it asks for, what the operation costs.
    A write that finds the job taken, ended or removed charges nothing, and what the run held is let
    go. The run's hold, in this router's budget, is settled at what its own writes charged."""

    def __init__(self, runner: Any, job_id: str, row: dict[str, Any], inputs: dict[str, Any], sent: int):
        self.runner, self.state, self.jobs = runner, runner.state, runner.jobs
        self.job_id, self.row, self.inputs, self.sent = job_id, row, inputs, sent
        self.host: Any = None
        self.engine: Any = None
        self.tag: Optional[str] = row.get("served_model")
        self.name: Optional[str] = row.get("provider_job")
        self.hold: Any = None
        self.held: Optional[hosted_video.Held] = None
        #: How starting it ended the job, where the run was stopped while it was being started.
        self.start_ended: Optional[_Ended] = None
        #: The start's path and body, built before the job is written `STARTING`.
        self._request: tuple[str, bytes] = ("", b"")
        #: What this run's writes asked to charge — each filled in by the write that charged it.
        self.charges: list[video_jobs.Charge] = []
        #: A write of this run found the job no longer held by it: taken by another runner, or removed.
        self.lost_claim = False
        self._elsewhere_known: Optional[bool] = None
        self.started = time.monotonic()

    @property
    def settings(self) -> Any:
        return self.runner.settings

    @property
    def router(self) -> str:
        return self.runner.router

    def _pictures(self) -> int:
        return (1 if self.inputs.get("image") is not None else 0) + len(self.inputs.get("images") or [])

    def _worst_case(self, tag: str) -> Optional[hosted_video.Held]:
        price = self.state.price_of(tag)
        if price is None:
            return None
        return hosted_video.worst_case(price, int(self.row["seconds"]), self.row["size"],
                                       str(self.inputs.get("prompt") or ""), self._pictures())

    def _per_minute(self) -> float:
        return float(self.settings.hosted_requests_per_minute)

    async def run(self) -> None:
        ended = _Ended("failed", "runner_error")
        try:
            try:
                if self.name is None:
                    operation = await self._start()
                else:
                    operation = None
                    await self._take_over()
                await self._follow(operation)
            except _Ended as done:
                ended = done
        except asyncio.CancelledError:
            self.runner.settling.add(self.job_id)  # told once: what is left is not cancelled again
            ended = self.start_ended or await self._taken()
            raise
        except Exception:
            ended = await self._broken()
            raise
        finally:
            self.runner.settling.add(self.job_id)  # before any wait: what is left is not cancelled
            await self._close(ended)

    # --- the job's writes: each that ends the operation charges it, once ---

    def _charge(self, amount: Optional[float], outcome: str, reason: Optional[str],
                status_code: Optional[int] = None) -> video_jobs.Charge:
        """What an operation-ending write is to charge (None: the hold), noted on the run."""
        charge = video_jobs.Charge(amount, outcome, reason, status_code,
                                   latency_ms=(time.monotonic() - self.started) * 1000, request_bytes=self.sent)
        self.charges.append(charge)
        return charge

    async def _write(self, write: Any, *args: Any, **kwargs: Any) -> Any:
        """A write guarded by this router's claim on the job, run to its end whatever stops the run
        meanwhile: in `settling` first, so its runner does not stop it, and waited for through any
        cancel, so a write that commits is never taken for one that did not. One that finds the job
        taken or removed (False, or None) is noted: the run then neither cancels nor removes at the
        provider what another runner now reads. Tried again while the database is busy (`END_WRITES`):
        a definite answer — nothing made — is not turned into a charge of the whole hold by a busy
        moment."""
        for attempt in range(END_WRITES):
            try:
                result = await self._to_its_end(asyncio.to_thread(write, *args, **kwargs))
            except _StoppedAfter as stopped:
                if stopped.result is False or stopped.result is None:
                    self.lost_claim = True
                raise asyncio.CancelledError from None
            except Exception as exc:  # noqa: BLE001 — the database busy: its transaction rolled back
                if attempt + 1 >= END_WRITES:
                    raise
                log.warning("video %s: could not write how it ended (%s, try %d of %d)", self.job_id,
                            exc.__class__.__name__, attempt + 1, END_WRITES)
                await asyncio.sleep(NAME_RETRY_S * 2 ** attempt)
                continue
            if result is False or result is None:
                self.lost_claim = True
            return result
        raise AssertionError("unreachable")

    async def _to_its_end(self, work: Any) -> Any:
        """Run `work` to its end whatever stops the run meanwhile — the job in `settling` first, so
        its runner does not stop it, and waited for through any cancel. Where the run was told to
        stop meanwhile, `_StoppedAfter` carries what the work ended with."""
        self.runner.settling.add(self.job_id)
        doing = asyncio.ensure_future(work)
        if not await self._waited_through(doing):
            return doing.result()
        if doing.cancelled():
            raise asyncio.CancelledError
        if doing.exception() is not None:
            raise doing.exception()
        raise _StoppedAfter(doing.result())

    async def _waited_through(self, doing: asyncio.Future) -> bool:
        """Wait for `doing` to end, however often the run is told to stop meanwhile — `asyncio.wait`
        never cancels what it waits for — and whether it was: the job is then in `settling`, so its
        runner tells it once."""
        stopped = False
        while not doing.done():
            try:
                await asyncio.wait({doing})
            except asyncio.CancelledError:
                stopped = True
                self.runner.settling.add(self.job_id)
        return stopped

    async def _fail(self, code: str, message: str, amount: Optional[float], status_code: Optional[int] = None) -> None:
        """Fail the job — charging its operation `amount` (None: its hold) where one was started — and
        end the run."""
        await self._write(self.jobs.fail, self.job_id, self.router, code, message, self.settings,
                          charge=self._charge(amount, "failed", code, status_code))
        raise _Ended("failed", code, status_code)

    async def _elsewhere(self) -> bool:
        """Whether another runner has the job — or will, the next to claim it — after a write of this
        run found it no longer held here: it is still there. False where none did, or it is gone."""
        if not self.lost_claim:
            return False
        if self._elsewhere_known is None:
            exists, _ = await asyncio.to_thread(self.jobs.holder, self.job_id)
            self._elsewhere_known = exists
        return self._elsewhere_known

    # --- starting it ---

    async def _start(self) -> Optional[hosted_video.Operation]:
        """A worker of a hosted host that makes this model's clips, its worst case held, the job
        written `STARTING`, and the operation started there. The operation as the provider
        answered; `_Ended` where it was not started (back in the queue, or failed)."""
        state, row = self.state, self.row
        burst = state.hosted_burst_for(None)
        if burst is None:
            await self._fail("no_allowed_source",
                             f"{row['model']!r}'s clips are made by a hosted API, and the pool's shared workload has no "
                             "hosted budget to pay for one (pool.bursts.hosted)", 0.0)
        parts: dict[str, hosted_video.Held] = {}

        def reserve(host: Any, variant: Any) -> Any:
            held = self._worst_case(variant.tag)
            if held is None:
                return None
            hold = state.budgets.hold(None, burst.budget, held.total, capped=True)
            if hold is not None:
                parts[variant.tag] = held
            return hold

        from .videos import video_engines  # the runner's own module, which imports this one

        need = Need(model=row["model"], kind=VIDEO, inputs=video_jobs.carried(self.inputs),
                    engines=video_engines(state), hosted_after=time.monotonic(), reserve=reserve)
        try:
            assignment = await state.dispatcher.acquire(
                need, request_id=self.job_id, deadline=time.monotonic() + min(30.0, state.config.pool.queue_timeout_s),
                exclude=frozenset())
        except (NoReadyHost, NoEligibleHost, QueueTimeout, BudgetSpent):
            # No hosted host could start it now — busy, out of money, or the budget full: back to the
            # queue, untried, looked at again in a while; it fails `no_capacity` past max_queued_s.
            await asyncio.to_thread(self.jobs.unclaim, self.job_id, self.router, time.time() + RETRY_AFTER_NO_HOST_S)
            raise _Ended("untried", None) from None
        self.host, self.tag, self.hold = assignment.host, assignment.variant.tag, assignment.hold
        self.engine = state.engine_of(self.host)
        self.held = parts.get(self.tag)
        try:
            wait = self.runner.pace.take_start(self.host.host_id, self._per_minute())
            if wait > 0:
                # A start went to its host within the last turn: back to the queue untried, no
                # worker held while it waits.
                await asyncio.to_thread(self.jobs.unclaim, self.job_id, self.router, time.time() + wait)
                raise _Ended("untried", None)
            # The request is built before the job is written `STARTING`: what fails building it
            # leaves a job never started.
            path, body = self.engine.video_start(self.tag, self.inputs, int(row["seconds"]), row["size"])
            self._request = (path, await asyncio.to_thread(lambda: json.dumps(body).encode()))
            # Written `STARTING`, sent and named as one shielded piece: a run stopped at any point of
            # it knows how it ended — never written, written and sent, or named.
            # Once sent, a start is the provider's to make: a run stopped meanwhile still learns its
            # name and writes it down, so the next one reads it rather than start it again — waited
            # for however often the run is told to stop.
            sending = asyncio.ensure_future(self._mark_and_send())
            if not await self._waited_through(sending):
                return sending.result()
            if not sending.cancelled() and isinstance(sending.exception(), _Ended):
                self.start_ended = sending.exception()  # how it ended, not that it was stopped
            raise asyncio.CancelledError
        finally:
            with contextlib.suppress(Exception):
                await asyncio.shield(state.dispatcher.release(assignment))

    async def _mark_and_send(self) -> Optional[hosted_video.Operation]:
        try:
            marked = await asyncio.to_thread(self.jobs.starting, self.job_id, self.router, self.host.host_id,
                                             self.tag, self.hold.amount if self.hold is not None else 0.0)
        except Exception as exc:  # noqa: BLE001 — nothing sent: the job is given back untried
            log.warning("video %s: could not write it as starting (%s); not started", self.job_id,
                        exc.__class__.__name__)
            raise _Ended("untried", None) from exc
        if not marked:
            raise _Ended("untried", None)  # taken or removed meanwhile: nothing sent
        return await self._send_start()

    async def _not_sent(self, why: str) -> None:
        """The start never left the pool: started again later, untried, charged nothing."""
        log.warning("video %s: its start was not sent to hosted API %s (%s); the job waits", self.job_id,
                    self.host.host_id, why)
        await self._write(self.jobs.started_over, self.job_id, self.router,
                          f"its hosted API could not be reached ({why}); it waits", time.time() + RETRY_AFTER_NO_HOST_S,
                          charge=self._charge(0.0, "redispatched", "provider_unreachable"))
        raise _Ended("redispatched", "provider_unreachable")

    async def _send_start(self) -> Optional[hosted_video.Operation]:
        host = self.host
        path, content = self._request
        connect = self.state.config.pool.upstream_connect_timeout_s
        most = self._most_answer()
        try:
            request = host.client.build_request("POST", path, content=content, headers={
                "content-type": "application/json"}, timeout=httpx.Timeout(PROVIDER_TIMEOUT_S, connect=connect))
            closed = host.client.is_closed
        except Exception as exc:  # noqa: BLE001 — nothing has gone out
            await self._not_sent(exc.__class__.__name__)
        if closed:
            # Its client closed — retired by the registry, or the router stopping: `send` would refuse
            # before anything went out (it checks first, and nothing runs between).
            await self._not_sent("its client was closed")
        host.last_request_at = time.time()
        try:
            response = await host.client.send(request, stream=True)
            try:
                answer = await _bounded_read(response, most)
            finally:
                await response.aclose()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.UnsupportedProtocol) as exc:
            await self._not_sent(exc.__class__.__name__)  # no connection made, or none free: never sent
        except Exception as exc:  # noqa: BLE001 — httpx's, or anything else once it may have gone out
            # Sent, and its answer lost: the provider may be making it under a name the pool never
            # learned. It is not started again — that could make and charge it twice — and it is
            # charged as held, the most it could cost (D166).
            await self._fail("provider_lost",
                             f"the provider's answer to starting it was lost ({exc.__class__.__name__}); it is not "
                             "started again, as the provider may be making it", None)
        if response.status_code >= 400:
            await self._refused(response.status_code, answer, response.headers)
        operation = await self._operation(answer)
        if operation is None or operation.name is None:
            await self._fail("bad_output", "the provider's answer to starting it named no operation", None,
                             response.status_code)
        self.name = operation.name
        await self._write_name()
        return operation

    async def _write_name(self) -> None:
        """Write the operation's name on the job, trying again while the database is busy. Never
        written, the operation is cancelled and removed there by the name held here, and the job is
        failed `provider_lost`, charged as held — by this run where it can write that, else by
        whichever transition ends the job, still `STARTING`."""
        for attempt in range(NAME_WRITES):
            try:
                written = await asyncio.to_thread(self.jobs.named, self.job_id, self.router, self.name)
            except Exception as exc:  # noqa: BLE001 — the database busy, or gone for now
                log.warning("video %s: could not write its operation's name (%s, try %d of %d)", self.job_id,
                            exc.__class__.__name__, attempt + 1, NAME_WRITES)
                await asyncio.sleep(NAME_RETRY_S * 2 ** attempt)
                continue
            if written:
                return
            # Taken or removed while it was started — and charged by whatever ends it there, `STARTING`:
            # no runner can read it by a name never written, so it is stopped at the provider.
            self.lost_claim = True
            await self._cancel_there(force=True)
            await self._remove_there(force=True)
            raise _Ended("cancelled", "job_gone")
        await self._cancel_there(force=True)
        await self._remove_there(force=True)
        try:
            await self._fail("provider_lost", "the pool could not write down the operation the provider started for "
                             "it; it was cancelled there, and is not started again", None)
        except _Ended:
            raise
        except Exception:  # noqa: BLE001 — left `STARTING`: whatever ends the job charges it
            raise _Ended("redispatched", "name_not_written") from None

    async def _refused(self, status: int, answer: bytes, headers: Any) -> None:
        """The provider would not start it: what that means for the job, done."""
        meaning = self.engine.video_refusal(status, answer)
        code = hosted_video.code_in(answer)
        said = f"{status}" + (f", {code}" if code else "")
        if status >= 500 or meaning == hosted_video.TRANSIENT:
            # The provider's fault, after it was sent: it may have started it — a gateway's `5xx`, or
            # its own after the operation was made — exactly as an answer lost. Never started again;
            # charged as held (D166).
            await self._fail("provider_lost", f"its provider answered {said} to starting it; it may have started it, "
                             "so it is not started again", None, status)
        if meaning in (hosted_video.BUSY, hosted_video.OUT_OF_FUNDS):
            busy = meaning == hosted_video.BUSY
            if not busy:
                self._out_of_funds(said)
            reason = "provider_busy" if busy else "provider_out_of_funds"
            await self._write(self.jobs.started_over, self.job_id, self.router,
                              f"its provider was too busy to start it ({said}); it waits" if busy else
                              f"its provider's account is out of money ({said}); it waits for another",
                              time.time() + (_retry_after(headers, RETRY_AFTER_BUSY_S) if busy else RETRY_AFTER_NO_HOST_S),
                              charge=self._charge(0.0, "redispatched", reason, status))
            raise _Ended("redispatched", reason, status)
        if meaning == hosted_video.NO_ACCESS:
            await self._no_access(said, status)
        if meaning == hosted_video.CONTENT_REFUSED:
            # Its safety system would not make it (D383): final — never started again, here or on
            # another host — and nothing held against the host. Charged nothing: nothing was started.
            words = provider_words(answer) or f"it answered {status}"
            await self._fail("content_refused", f"its provider refused it on content grounds ({said}): {words}",
                             0.0, status)
        # The job's own: its app is told in the provider's words; the operator sees only the code.
        words = provider_words(answer) or f"it answered {status}"
        await self._fail("engine_refused", f"its provider refused it ({status}): {words}", 0.0, status)

    # --- taking it over ---

    async def _take_over(self) -> None:
        """A job whose operation another run started: its host and build as written on it, and its
        hold held again in this router's budget — nothing checked, as the provider is making it
        whatever the budget says. One whose start was sent and whose name was never written is failed,
        charged as held."""
        row = self.row
        self.held = self._worst_case(self.tag or "")
        amount = row.get("held_usd")
        if amount is None:
            amount = self.held.total if self.held is not None else 0.0
        self.hold = self.state.budgets.hold_again(None, float(amount), capped=True)
        host = self.state.registry.by_id.get(row.get("host_id") or "")
        self.host = host
        if self.name == video_jobs.STARTING:
            await self._fail("provider_lost", "the router starting it stopped before it learned the operation's name; "
                             "it is not started again, as the provider may be making it", None)
        engine = self.state.engine_of(host) if host is not None and host.hosted else None
        if engine is None or not callable(getattr(engine, "video_path", None)):
            # It cannot be read, nor stopped: what it costs is not known, and it is charged as held.
            await self._fail("provider_lost", f"the hosted API that was making it ({row.get('host_id')!r}) is no longer "
                             "in the pool, or makes no clips", None)
        self.engine = engine
        log.info("video %s: reading its clip at hosted API %s by the operation's name, started by another run",
                 self.job_id, self.host.host_id)

    # --- reading it until it ends ---

    def _deadline(self) -> Optional[float]:
        """When the operation's run limit passes, as wall-clock time: its model's limit on its host's
        entry, else the shared workload's, else `videos.max_run_s` — from when it was started."""
        from .videos import run_seconds

        on_host = self.state.host_run_limit(self.host, self.tag or "")
        own = on_host if on_host is not None else self.state.shared_run_limit(self.row["model"])
        run_s = run_seconds(None, self.settings, own)
        if run_s is None:
            return None
        rows = self.state.db.query("SELECT provider_at FROM video_jobs WHERE id = ?", (self.job_id,))
        began = rows[0]["provider_at"] if rows and rows[0]["provider_at"] else time.time()
        return float(began) + run_s

    async def _follow(self, operation: Optional[hosted_video.Operation]) -> None:
        """Read the operation until it ends: never two reads without a wait between them, and every
        read in its host's turn (`ProviderPace`)."""
        deadline = await asyncio.to_thread(self._deadline)
        # Taken over: read at once. Started here: it was just answered, and is read in a while.
        wait = 0.0 if operation is None else PROVIDER_POLL_S
        misses = 0
        while operation is None or operation.state == hosted_video.RUNNING:
            if deadline is not None and time.time() >= deadline:
                try:
                    await self._fail("deadline", "the clip was not made within its run limit (its model's max_run_s, "
                                     "or videos.max_run_s); it was stopped at the provider and not started again", None)
                finally:
                    await self._cancel_there()
                    await self._remove_there()
            await asyncio.sleep(wait if deadline is None else max(0.0, min(wait, deadline - time.time())))
            await self.runner.pace.turn(self.host.host_id, self._per_minute())
            if deadline is not None and time.time() >= deadline:
                continue  # its turn came past its limit: ended above, not read
            read, hint = await self._read()
            if read is None:
                # Not answered just now: read again later, longer each time, as long as it asks.
                misses += 1
                wait = max(hint or 0.0, min(BACKOFF_MOST_S, PROVIDER_POLL_S * 2 ** misses))
            else:
                operation, misses, wait = read, 0, PROVIDER_POLL_S
        self.runner.settling.add(self.job_id)  # it has ended there: what is left is short, and finished
        await self._ended(operation)

    async def _read(self) -> tuple[Optional[hosted_video.Operation], Optional[float]]:
        """The operation as the provider says it is now; None where it could not say just now (the
        connection, a `5xx`, a rate limit), with how long it asked to be left, where it did."""
        path = self.engine.video_path(self.name)
        if path is None:
            await self._fail("bad_output", "the provider named its operation in a way the pool cannot read it by", None)
        connect = self.state.config.pool.upstream_connect_timeout_s
        try:
            request = self.host.client.build_request("GET", path, timeout=httpx.Timeout(PROVIDER_TIMEOUT_S, connect=connect))
            response = await self.host.client.send(request, stream=True)
            try:
                answer = await _bounded_read(response, self._most_answer())
            finally:
                await response.aclose()
        except httpx.HTTPError as exc:
            log.info("video %s: hosted API %s could not be read just now (%s)", self.job_id, self.host.host_id,
                     exc.__class__.__name__)
            return None, None
        if response.status_code == 429 or response.status_code >= 500:
            return None, _retry_after(response.headers, 0.0) if response.headers.get("retry-after") else None
        if response.status_code == 404:
            await self._fail("provider_lost", "the provider no longer has the operation making it (removed there, or "
                             "past the time it keeps one)", None, 404)
        if response.status_code >= 400:
            code = hosted_video.code_in(answer)
            await self._fail("provider_lost", f"the provider would not say how it is going ({response.status_code}"
                             f"{', ' + code if code else ''})", None, response.status_code)
        operation = await self._operation(answer)
        if operation is None:
            await self._fail("bad_output", "the provider's answer about it is not JSON, or larger than "
                             "videos.max_clip_mb", None, response.status_code)
        return operation, None

    async def _ended(self, operation: hosted_video.Operation) -> None:
        """The operation has ended there: its clip kept, or the job ended or started again as its
        provider's words say — and the operation removed from the provider's store."""
        try:
            if operation.state == hosted_video.DONE:
                await self._done(operation)
            if operation.state == hosted_video.FAILED:
                await self._failed(operation)
            if operation.state == hosted_video.CANCELLED:
                await self._fail("provider_cancelled", "the provider cancelled it", self._cost(operation, made=False))
            await self._fail("bad_output", "the provider's operation ended in a way no clip's does",
                             self._cost(operation, made=False))
        except _Ended:
            # The job has ended, or gone back to be started afresh: what the provider holds of it is
            # removed — stopped first where it said nothing the pool knows. A run broken off before
            # (keeping the clip failed, say) leaves it for the next runner to read and keep.
            if operation.state == hosted_video.OTHER:
                await self._cancel_there()
            await self._remove_there()
            raise

    async def _done(self, operation: hosted_video.Operation) -> None:
        settings = self.settings
        most = int(settings.max_clip_mb * 1_000_000)
        media_type = operation.media_type or "video/mp4"
        if operation.clip is None or media_type not in ("video/mp4", "video/webm"):
            await self._fail("bad_output", "the provider's answer carried no clip, or not an MP4 or WebM one",
                             self._cost(operation, made=True), 200)
        if len(operation.clip) > most * 4 // 3 + 8:
            await self._fail("clip_too_large", f"the clip is over {settings.max_clip_mb:g} MB (videos.max_clip_mb)",
                             self._cost(operation, made=True), 200)
        try:
            clip = await asyncio.to_thread(base64.b64decode, operation.clip, validate=True)
        except (binascii.Error, ValueError):
            clip = b""
        if not clip:
            await self._fail("bad_output", "the provider's clip is not base64", self._cost(operation, made=True), 200)
        self.runner.no_access_said.discard((self.host.host_id, self.tag))
        charge = self._charge(self._cost(operation, made=True), "ok", None, 200)
        try:
            kept = await self._to_its_end(self.runner._keep(self.job_id, self.row, clip, media_type, charge))
        except _StoppedAfter as stopped:
            if stopped.result == "gone":
                self.lost_claim = True
            raise asyncio.CancelledError from None
        if kept == "kept":
            raise _Ended("ok", None, 200)
        if kept == "gone":
            # Removed — or taken by another runner, which reads and keeps it (`_elsewhere`).
            self.lost_claim = True
            raise _Ended("cancelled", "job_gone", 200)
        raise _Ended("failed", kept, 200)

    async def _failed(self, operation: hosted_video.Operation) -> None:
        meaning = self.engine.video_failure(operation.errors)
        codes = hosted_video.codes_of(operation.errors)
        if meaning in (hosted_video.BUSY, hosted_video.OUT_OF_FUNDS):
            # It checks its limits once it runs one in the background, and says them here: nothing
            # was made, nothing is charged, and the job is started again — untried — when the
            # provider may take it.
            if meaning == hosted_video.OUT_OF_FUNDS:
                self._out_of_funds(codes)
            await self._write(self.jobs.started_over, self.job_id, self.router,
                              f"its provider would not make it now ({codes}); it waits",
                              time.time() + (RETRY_AFTER_BUSY_S if meaning == hosted_video.BUSY else RETRY_AFTER_NO_HOST_S),
                              charge=self._charge(0.0, "redispatched", f"provider_{meaning}"))
            raise _Ended("redispatched", f"provider_{meaning}")
        if meaning == hosted_video.NO_ACCESS:
            await self._no_access(codes, None)
        if meaning == hosted_video.TRANSIENT:
            await self._write(self.jobs.lost, self.job_id, self.router, f"its provider failed to make it ({codes})",
                              self.settings, time.time() + RETRY_AFTER_FAULT_S,
                              charge=self._charge(self._cost(operation, made=False), "redispatched", "provider_failed"))
            raise _Ended("redispatched", "provider_failed")
        # The job's own: its app is told in the provider's words; the operator sees only the code.
        words = "; ".join(f"{code}: {message}" if code else message for code, message in operation.errors)[:500] \
            or "it said no more"
        if meaning == hosted_video.CONTENT_REFUSED:
            # Its safety system would not make it (D383): final — never started again, here or on
            # another host — and nothing held against the host; charged as any failed operation is.
            await self._fail("content_refused", f"its provider refused it on content grounds: {words}",
                             self._cost(operation, made=False))
        await self._fail("engine_failed", f"its provider could not make it: {words}", self._cost(operation, made=False))

    # --- what it costs, and what is said ---

    def _cost(self, operation: hosted_video.Operation, *, made: bool) -> Optional[float]:
        """What the operation costs (`hosted_video.cost`), or None — its whole hold — where the pool
        cannot price it now (its build's price gone from the catalog meanwhile)."""
        price = self.state.price_of(self.tag or "")
        if price is None or self.held is None:
            return None
        return hosted_video.cost(price, self.held, size=self.row["size"], seconds=int(self.row["seconds"]), made=made,
                                 usage=operation.usage)

    def _out_of_funds(self, said: str) -> None:
        host = self.host
        host.out_of_funds = f"its provider said its account is out of money ({said})"
        host.out_of_funds_at = time.time()
        host.out_of_funds_by_balance = False  # the provider's own word (D188)
        log.warning("hosted API %s is out of money (%s)", host.host_id, said)

    async def _no_access(self, said: str, status: Optional[int]) -> None:
        """This key may not use this build, as the provider said: the job fails saying so, charged
        nothing, and the operator is told once by this router — as an event — until a clip of it is
        made here. In the pool's words, with at most the provider's status and code."""
        host_id, tag = self.host.host_id, self.tag
        if (host_id, tag) not in self.runner.no_access_said:
            self.runner.no_access_said.add((host_id, tag))
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    ledger.EventLog(self.state.db).record, NO_ACCESS_EVENT,
                    f"hosted API {host_id}: its key may not use {tag} for clips, as the provider said ({said}) — "
                    "its account's tier or billing",
                    numbers={"status": status} if status is not None else None, host_id=host_id)
        await self._fail("no_access", f"the key of hosted API {host_id!r} may not use {tag!r}, as its provider said "
                         f"({said}). Whether it may is the provider's account's — its tier, or its billing", 0.0, status)

    # --- the provider's side of ending it ---

    async def _cancel_there(self, force: bool = False) -> None:
        """Stop the operation at the provider, where it has a name: one cancelled is made no further.
        Never one another runner has the job of (`_elsewhere`), unless `force`d: a name only this run
        knows. Best effort: nothing it meets replaces how the job ended."""
        try:
            path = self.engine.video_cancel_path(self.name) if self.name and self.engine is not None else None
            if path is None or (not force and await self._elsewhere()):
                return
            self.runner.pace.used(self.host.host_id, self._per_minute())
            response = await self.host.client.post(path, timeout=httpx.Timeout(30.0))
            if response.status_code >= 400:
                log.warning("video %s: hosted API %s would not cancel it (%d)", self.job_id, self.host.host_id,
                            response.status_code)
        except Exception as exc:  # noqa: BLE001 — the connection, a closed client, the database
            log.warning("video %s: could not cancel it at its hosted API (%s)", self.job_id, exc.__class__.__name__)

    async def _remove_there(self, force: bool = False) -> None:
        """Remove the operation from the provider's store — its prompt and its clip with it — once
        the pool has what it needs of it. Best effort: the provider removes it in time of itself.
        Never one another runner has the job of, and reads (`_elsewhere`), unless `force`d."""
        try:
            path = self.engine.video_path(self.name) if self.name and self.engine is not None else None
            if path is None or (not force and await self._elsewhere()):
                return
            self.runner.pace.used(self.host.host_id, self._per_minute())
            response = await self.host.client.delete(path, timeout=httpx.Timeout(30.0))
            if response.status_code >= 400 and response.status_code != 404:
                log.warning("video %s: hosted API %s would not remove its operation (%d)", self.job_id,
                            self.host.host_id, response.status_code)
        except Exception as exc:  # noqa: BLE001 — as `_cancel_there`
            log.warning("video %s: could not remove it at its hosted API (%s)", self.job_id, exc.__class__.__name__)

    async def _taken(self) -> _Ended:
        """The run was stopped from outside, and charges nothing: the router stopping — the job is
        left being made, for the next runner; another router took it over — likewise; its app or the
        operator removed it — the removal charged it, and it is cancelled and removed at the provider."""
        if self.runner.closing:
            return _Ended("redispatched", "router_stopped")
        try:
            exists, _ = await asyncio.to_thread(self.jobs.holder, self.job_id)
        except Exception:  # noqa: BLE001 — not known: left as it is
            return _Ended("redispatched", "runner_error")
        if exists:
            return _Ended("redispatched", "job_taken")
        if self.name is not None and self.host is not None:
            await self._cancel_there(force=True)
            await self._remove_there(force=True)
        return _Ended("cancelled", "job_gone")

    async def _broken(self) -> _Ended:
        """The run broke off unexpectedly; its job is given back (`VideoJobs.give_back`), and the run
        charges nothing: whatever ends the job charges it."""
        try:
            where = await asyncio.to_thread(self.jobs.where, self.job_id)
        except Exception:  # noqa: BLE001
            where = None
        if where is not None and where[0] == video_jobs.QUEUED and not self.charges:
            return _Ended("untried", None)
        return _Ended("redispatched", "runner_error")

    # --- the end of a run ---

    async def _close(self, ended: _Ended) -> None:
        """Settle this router's hold at what the run's own writes charged — nothing, where none did —
        and, where none wrote the request log's row of the job, write the run's own, charging nothing:
        none for a job removed meanwhile, whose removal wrote its row — whatever the run was writing
        when it found the job gone."""
        charged = sum(c.charged for c in self.charges if c.charged is not None)
        if self.hold is not None:
            self.state.budgets.settle(self.hold, charged)
        if ended.outcome == "untried" or any(c.charged is not None for c in self.charges):
            return
        with contextlib.suppress(Exception):
            if self.lost_claim:
                if not await self._elsewhere():
                    return  # removed meanwhile: its removal wrote its row, and charged it
                ended = _Ended("redispatched", "job_taken", ended.status_code)
            if ended.reason == "job_gone":
                return
            await self.state.log.record(RequestRecord(
                request_id=self.job_id, outcome=ended.outcome, reason=ended.reason, status_code=ended.status_code,
                host_id=self.host.host_id if self.host is not None else None,
                model_requested=self.row["model"], model_served=self.tag, kind=VIDEO, app=self.row["app"],
                tag=self.row.get("tag"),
                latency_ms=(time.monotonic() - self.started) * 1000, request_bytes=self.sent,
                cost_usd=0.0 if self.hold is not None else None))

    def _most_answer(self) -> int:
        """The most of an answer read: a clip as base64 — a third more than its bytes — and its fields."""
        return int(self.settings.max_clip_mb * 1_000_000) * 4 // 3 + 64 * 1024

    async def _operation(self, answer: bytes) -> Optional[hosted_video.Operation]:
        """An answer about the operation, read off the event loop — it may carry a clip of a hundred
        megabytes; None where it is not JSON, not shaped as an operation, or larger than any clip the
        pool keeps."""
        if len(answer) > self._most_answer():
            return None

        def read() -> Optional[hosted_video.Operation]:
            try:
                return self.engine.video_read(json.loads(answer))
            except Exception:  # noqa: BLE001 — not JSON, or a shape no operation's is: unreadable
                return None

        return await asyncio.to_thread(read)


async def _bounded_read(response: httpx.Response, most: int) -> bytes:
    """At most `most` bytes and one chunk past it: enough to know an answer is larger."""
    held = bytearray()
    async for chunk in response.aiter_bytes():
        held += chunk
        if len(held) > most:
            break
    return bytes(held)


def _retry_after(headers: Any, default: float) -> float:
    try:
        return min(300.0, max(0.5, float(headers.get("retry-after") or default)))
    except ValueError:
        return default
