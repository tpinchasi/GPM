"""A live voice session through the pool (S21): OpenAI's Realtime API, relayed between the app's
WebSocket and the provider's, within the app's hosted budget.

The app connects to the pool's `/v1/realtime?model=<model>` with its app key, as it would to the
provider, and speaks the provider's events both ways; the pool relays them untouched but for what
it must see to keep the budget:

- **Every answer is held before it can begin** (the `Session` class says how): one the app asks
  for by a hold of its own, taken before its request is sent; one the provider may begin by itself
  (turn detection on, as it says) by a hold kept ahead while none is under way. Each answer's
  `usage` is charged in place of its hold; where the budget cannot hold the next, the session ends
  with a `hosted_budget_spent` error event.
- **Transcription inside a session is refused**, and so is a session naming its own model: an event
  setting either is answered with an error event and not sent. Transcription is billed by another
  model's prices, per second, with no answer the pool can hold it against; the pool's
  transcription path serves it. The fields read are held to D141's rule.
- **The key and the workload are checked again while the session lasts**: a key revoked or a
  workload ended ends it.
- **Only a server's connection is relayed.** Ephemeral client secrets, WebRTC and SIP calls connect
  an app's users to the provider directly, past every budget, and are not offered; neither is a
  transcription-only session (`intent`) nor a sideband one (`call_id`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from typing import Any, Optional

import anyio
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from .. import media
from ..config import HOSTED_ENGINE
from ..db import RequestRecord
from ..engines import REALTIME, openai_api
from .budgets import Hold, day_and_month
from .dispatch import BudgetSpent, Need, NoEligibleHost, NoReadyHost, QueueTimeout

log = logging.getLogger(__name__)

PATH = "/v1/realtime"
#: The most one answer may hear and say, in tokens: a context no realtime model's passes, and the
#: most `max_output_tokens` may be (4 096; "inf" is the model's own most).
MOST_CONTEXT_TOKENS = 128_000
MOST_OUT_PER_ANSWER = 4_096
#: Query parameters the pool passes on; any other is refused, since it would open another kind of
#: session than the one the pool holds a budget for.
_PASSED_QUERY = frozenset({"model"})
#: The largest event relayed either way: a few seconds of audio, base64.
MOST_EVENT_BYTES = 16_000_000
#: WebSocket close codes: a policy refusal, and the server's failure.
_POLICY, _FAILED = 1008, 1011


def close_reason(text: str) -> str:
    """A WebSocket close reason within its 123 bytes, never cut inside a character."""
    return text.encode("utf-8")[:120].decode("utf-8", "ignore")


def _error_event(code: str, message: str) -> str:
    return json.dumps({"type": "error", "error": {"type": "gpm_error", "code": code, "message": message}})


def _upstream_url(base_url: str, tag: str) -> str:
    """The provider's realtime address under its base URL: `https` becomes `wss`."""
    base = base_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://"):]
    from urllib.parse import urlencode

    return f"{base}/realtime?{urlencode({'model': tag})}"


def _read_once(obj: Any, key: str) -> tuple[bool, Any]:
    """(whether `key` is in a decoded object, its value), held to D141's rule: a key the pool reads
    appears once, spelled in lower case — never twice, never in another letter case, which the
    provider might read where the pool did not. `_Ambiguous` otherwise."""
    written = [k for k in getattr(obj, "written", obj) if k.casefold() == key]
    if len(written) > 1 or (written and written[0] != key):
        raise _Ambiguous()
    return (True, obj[key]) if written else (False, None)


class _Ambiguous(Exception):
    pass


def _event_problem(text: str) -> tuple[Optional[str], Optional[str]]:
    """(why an app's event is not relayed, or None; its `type`). The pool reads only what bears on
    the money, each field by D141's rule: the event's `type`, and in a session it sets, its `type`,
    `model` and transcription. Refused: anything that is not one JSON object; a field read named
    twice or in another letter case; an event whose type names transcription; a session set to
    transcription, or with transcription turned on (`audio.input.transcription`, the older
    `input_audio_transcription`), billed by another model with nothing to hold it against; and a
    session naming its own `model`, which would be served at a price the pool did not hold."""
    found = openai_api.members(text.encode("utf-8", "surrogatepass"), keep_written=True)
    if found is None:
        return "event_not_json", None
    top = openai_api._keep_written([(key, value) for key, value, _, _ in found])
    try:
        _, kind = _read_once(top, "type")
        kind = kind if isinstance(kind, str) else None
        if kind is not None and "transcription" in kind.casefold():
            return "transcription_not_relayed", kind
        _, session = _read_once(top, "session")
        if not isinstance(session, dict):
            return None, kind
        _, session_type = _read_once(session, "type")
        if isinstance(session_type, str) and "transcription" in session_type.casefold():
            return "transcription_not_relayed", kind
        if _read_once(session, "model")[0]:
            return "model_not_relayed", kind
        if _read_once(session, "input_audio_transcription")[1] is not None:
            return "transcription_not_relayed", kind
        _, audio = _read_once(session, "audio")
        _, audio_in = _read_once(audio, "input") if isinstance(audio, dict) else (False, None)
        if isinstance(audio_in, dict) and _read_once(audio_in, "transcription")[1] is not None:
            return "transcription_not_relayed", kind
    except _Ambiguous:
        return "ambiguous_event", None
    return None, kind


def _answers_by_itself(session: Any) -> Optional[bool]:
    """Whether a session the provider says it holds begins answers by itself (turn detection on),
    or None where it does not say: `audio.input.turn_detection`, or the older `turn_detection`."""
    if not isinstance(session, dict):
        return None
    audio = session.get("audio")
    audio_in = audio.get("input") if isinstance(audio, dict) else None
    for holder in (audio_in, session):
        if isinstance(holder, dict) and "turn_detection" in holder:
            return holder["turn_detection"] is not None
    return None


_EVENT_PROBLEMS = {
    "event_not_json": "an event the pool relays is one JSON object",
    "ambiguous_event": "an event names a field the pool reads twice or in another letter case; name it once, in lower case",
    "transcription_not_relayed": ("transcription inside a voice session is billed apart and is not relayed; use "
                                  "the pool's /v1/audio/transcriptions"),
    "model_not_relayed": "a session's model is the one it was opened for; open another session for another model",
}


class _NoRedirects(connect):
    """The provider's session, opened where its host says and nowhere else: a redirect would carry
    the provider's key to another address."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


class Session:
    """One relayed session's money: the holds it has taken and what it has been charged.

    Every answer is held before it can begin: one the app asks for (`response.create`) by a hold of
    its own, taken before the request is sent; one the provider may begin by itself (turn
    detection on, as the provider says) by the hold kept *ahead* while no answer is under way. An
    answer the provider begins beside another, with no hold left — the one case the pool cannot
    hold before — is cancelled and charged the most an answer may cost, and the session ends."""

    def __init__(self, state: Any, who: Any, model: str, tag: str, price: Any, budget: Any, first_hold: Any,
                 host_id: str) -> None:
        self.state, self.who, self.model, self.tag = state, who, model, tag
        self.price, self.budget, self.host_id = price, budget, host_id
        self.most = media.most_per_answer(price, MOST_CONTEXT_TOKENS, MOST_OUT_PER_ANSWER)
        #: Holds for answers begun and not ended, oldest first; for answers the app asked for and
        #: the provider has not begun; and the one held ahead of an answer the provider begins.
        self.answering: list[Any] = []
        self.requested: list[Any] = []
        self.ahead: Optional[Any] = first_hold
        #: Whether the provider begins answers by itself: until it says otherwise, it does.
        self.auto = True
        self.charged = 0.0
        self.answers = 0

    def _hold(self) -> Optional[Any]:
        return self.state.budgets.hold(self.who.workload, self.budget, self.most)

    def _settle(self, hold: Optional[Any], cost: Optional[float]) -> float:
        """Charge `cost` (the hold where None) in place of `hold`; with no hold, charge it anyway."""
        if hold is None:
            day, month = day_and_month()
            hold = Hold(self.who.workload, 0.0, day, month)
            cost = cost if cost is not None else self.most
        charged = self.state.budgets.settle(hold, cost)
        self.charged += charged
        return charged

    async def _log(self, outcome: str, charged: float, usage: Any = None, reason: Optional[str] = None,
                   hold: Any = None) -> None:
        await self.state.log.record(RequestRecord(
            request_id=uuid.uuid4().hex, outcome=outcome, model_requested=self.model, model_served=self.tag,
            host_id=self.host_id, workload=self.who.workload, app=self.who.app, kind=REALTIME,
            status_code=101, cost_usd=charged, reason=reason,
            tokens_in=usage.get("input_tokens") if isinstance(usage, dict) else None,
            tokens_out=usage.get("output_tokens") if isinstance(usage, dict) else None,
            budget=(hold.budget_id or None) if hold is not None else None))

    def _keep_ahead(self) -> bool:
        """With the provider answering by itself and no answer under way, one answer held ahead."""
        if self.auto and not self.answering and self.ahead is None:
            self.ahead = self._hold()
            return self.ahead is not None
        return True

    def hold_for_request(self) -> bool:
        """The app asks for an answer: held now, before the request reaches the provider. False
        where the budget cannot hold it: the request is not sent."""
        hold = self._hold()
        if hold is None:
            return False
        self.requested.append(hold)
        return True

    def heard_session(self, session: Any) -> bool:
        """The provider says what the session is now: an answer is held ahead only while it begins
        answers by itself. False where one must be and the budget cannot hold it."""
        auto = _answers_by_itself(session)
        if auto is None:
            return True
        self.auto = auto
        if not auto and self.ahead is not None:
            self.state.budgets.settle(self.ahead, 0.0)
            self.ahead = None
        return self._keep_ahead()

    def begun(self) -> bool:
        """An answer has begun: it takes the hold of a request the app sent, else the one held
        ahead, else one of its own. False where none can be had."""
        if self.requested:
            hold = self.requested.pop(0)
        elif self.ahead is not None:
            hold, self.ahead = self.ahead, None
        else:
            hold = self._hold()
        if hold is None:
            return False
        self.answering.append(hold)
        return True

    async def unheld(self) -> None:
        """An answer the provider began with no hold, cancelled: charged at once the most an answer
        may cost — never free, whatever the budget says — then logged."""
        charged = self._settle(None, self.most)
        await self._log("cancelled", charged, reason="hosted_budget_spent")

    async def ended(self, usage: Any) -> bool:
        """An answer has ended: its usage charged in place of its hold, the next answer held ahead
        where it must be — both before anything else can run — and then logged. False where the
        budget cannot hold the next: the session ends before the provider could begin it unheld."""
        if self.answering:
            hold = self.answering.pop(0)
        elif self.ahead is not None:
            hold, self.ahead = self.ahead, None  # an answer the pool did not see begin
        else:
            hold = None
        cost = media.answer_cost(self.price, usage) if isinstance(usage, dict) else None
        charged = self._settle(hold, cost)
        self.answers += 1
        kept = self._keep_ahead()
        await self._log("ok", charged, usage, hold=hold)
        return kept

    async def close(self) -> None:
        """The session is over: answers cut short are charged their whole hold — the provider may
        have charged what it began — and logged; every other hold is given back."""
        cut, self.answering = self.answering, []
        charges = [(hold, self._settle(hold, None)) for hold in cut]
        for hold in self.requested:
            self.state.budgets.settle(hold, 0.0)
        self.requested.clear()
        if self.ahead is not None:
            self.state.budgets.settle(self.ahead, 0.0)
            self.ahead = None
        for hold, charged in charges:
            await self._log("cancelled", charged, reason="session_ended", hold=hold)


async def relay(state: Any, websocket: WebSocket, who: Any, workload_models: Optional[tuple[str, ...]],
                still_allowed: Any, hosted_ids: Optional[frozenset[str]] = None) -> None:
    """Admit, hold, connect and relay one session; every refusal closes the app's socket with a
    reason, before or after accepting it as the case allows. `still_allowed` says, when asked
    during the session, why its key or workload no longer reaches the pool — or None; `hosted_ids`
    the hosted hosts its serving plan's sources allow (None: any)."""
    started = time.monotonic()
    request_id = uuid.uuid4().hex

    async def refuse(code: str, message: str, reason_code: int = _POLICY) -> None:
        await state.log.record(RequestRecord(
            request_id=request_id, outcome="rejected", model_requested=websocket.query_params.get("model"),
            workload=who.workload, app=who.app, kind=REALTIME, status_code=reason_code, reason=code))
        await websocket.close(code=reason_code, reason=close_reason(f"{code}: {message}"))

    extra = sorted(set(websocket.query_params) - _PASSED_QUERY)
    if extra:
        return await refuse("unsupported_session", f"the pool relays a model's voice session only, not {extra}")
    model = websocket.query_params.get("model")
    if not model:
        return await refuse("model_missing", "name the model: /v1/realtime?model=...")
    if workload_models is not None and model not in workload_models:
        return await refuse("model_not_in_workload", f"this workload does not serve {model!r}")
    if workload_models is None and not (model in state.config.pool.model_set or state.dispatcher.knows_model(model)):
        return await refuse("model_not_in_pool", f"{model!r} is not in this pool's model set")
    refusal = state.refusal_for(model, REALTIME, frozenset())
    if refusal is not None:
        return await refuse(refusal[0], refusal[1])
    burst = state.hosted_burst_for(who.workload)
    if burst is None:
        return await refuse("no_hosted_budget", "a voice session is a hosted API's, and this workload has no hosted budget")

    def reserve(host: Any, variant: Any) -> Any:
        price = state.price_of(variant.tag)
        if price is None:
            return None
        return state.budgets.hold(who.workload, burst.budget,
                                  media.most_per_answer(price, MOST_CONTEXT_TOKENS, MOST_OUT_PER_ANSWER))

    need = Need(model=model, kind=REALTIME, engines=frozenset({HOSTED_ENGINE}), workload=who.workload,
                hosted_after=started, reserve=reserve, hosted_ids=hosted_ids)
    try:
        assignment = await state.dispatcher.acquire(
            need, request_id=request_id, deadline=started + state.config.pool.queue_timeout_s, exclude=frozenset())
    except BudgetSpent:
        return await refuse("hosted_budget_spent", "the hosted budget cannot hold one answer of this session")
    except (NoEligibleHost, NoReadyHost, QueueTimeout) as exc:
        return await refuse("no_capacity", f"no hosted API could take the session now ({type(exc).__name__})", _FAILED)

    host = assignment.host
    upstream_headers = {"Authorization": host.client.headers.get("authorization", "")}
    session: Optional[Session] = None
    try:
        price = state.price_of(assignment.variant.tag)
        if price is None:
            return await refuse("no_price", "the build has no price; the pool cannot hold a session to a budget")
        session = Session(state, who, model, assignment.variant.tag, price, burst.budget, assignment.hold, host.host_id)
        try:
            upstream = await _NoRedirects(_upstream_url(str(host.client.base_url), assignment.variant.tag),
                                          additional_headers=upstream_headers, max_size=MOST_EVENT_BYTES,
                                          open_timeout=state.config.pool.upstream_connect_timeout_s)
        except (OSError, InvalidStatus, WebSocketException, asyncio.TimeoutError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            log.warning("realtime: %s refused the session: %s", host.host_id, status or type(exc).__name__)
            return await refuse("provider_refused", f"the provider did not open the session ({status or 'unreachable'})",
                                _FAILED)
        async with upstream:
            await websocket.accept()
            await _pump(websocket, upstream, session, still_allowed)
    finally:
        with anyio.CancelScope(shield=True):
            if session is not None:
                await session.close()
            elif assignment.hold is not None:
                state.budgets.settle(assignment.hold, 0.0)
            await state.dispatcher.release(assignment)
            if websocket.client_state != WebSocketState.DISCONNECTED:
                with contextlib.suppress(Exception):
                    await websocket.close()


#: How often a session's key and workload are checked again.
RECHECK_S = 15.0


async def _pump(websocket: WebSocket, upstream: Any, session: Session, still_allowed: Any) -> None:
    """Both directions at once, until either side ends, the budget does, or the key is no longer
    good."""

    async def from_app() -> None:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            text = message.get("text")
            if text is None:
                # The provider's events are text; a binary frame could carry one unread.
                await websocket.send_text(_error_event("event_not_json", "an event the pool relays is JSON text"))
                continue
            if len(text) > MOST_EVENT_BYTES:
                await websocket.send_text(_error_event("event_too_large", "an event larger than the pool relays"))
                continue
            problem, kind = _event_problem(text)
            if problem is not None:
                await websocket.send_text(_error_event(problem, _EVENT_PROBLEMS[problem]))
                continue
            if kind == "response.create" and not session.hold_for_request():
                await websocket.send_text(_error_event(
                    "hosted_budget_spent", "the hosted budget cannot hold the answer asked for"))
                continue
            await upstream.send(text)

    async def watch() -> None:
        while True:
            await asyncio.sleep(RECHECK_S)
            reason = await still_allowed()
            if reason is not None:
                await websocket.send_text(_error_event(reason, "the session's key or workload no longer reaches this pool"))
                return

    async def from_provider() -> None:
        async for message in upstream:
            if isinstance(message, bytes):
                await websocket.send_bytes(message)
                continue
            event: Any = None
            if any(name in message for name in ('"response.created"', '"response.done"', '"session.created"',
                                                '"session.updated"')):
                # Found by the event's own type, never by the text alone: an echo of the app's own
                # words may quote either name.
                try:
                    event = json.loads(message)
                except ValueError:
                    event = None
            kind = event.get("type") if isinstance(event, dict) else None
            response = event.get("response") if isinstance(event, dict) else None
            response = response if isinstance(response, dict) else {}
            if kind in ("session.created", "session.updated"):
                if not session.heard_session(event.get("session")):
                    await websocket.send_text(message)
                    await websocket.send_text(_error_event(
                        "hosted_budget_spent", "the hosted budget cannot hold an answer; the session ends"))
                    return
            elif kind == "response.created":
                if not session.begun():
                    # Charged before anything else can fail, then cancelled by its id.
                    await session.unheld()
                    cancel: dict[str, Any] = {"type": "response.cancel"}
                    if isinstance(response.get("id"), str):
                        cancel["response_id"] = response["id"]
                    with contextlib.suppress(ConnectionClosed):
                        await upstream.send(json.dumps(cancel))
                    await websocket.send_text(message)
                    await websocket.send_text(_error_event(
                        "hosted_budget_spent", "the hosted budget cannot hold another answer; the session ends"))
                    return
            elif kind == "response.done":
                if not await session.ended(response.get("usage")):
                    await websocket.send_text(message)
                    await websocket.send_text(_error_event(
                        "hosted_budget_spent", "the hosted budget cannot hold another answer; the session ends"))
                    return
            await websocket.send_text(message)

    tasks = [asyncio.create_task(from_app()), asyncio.create_task(from_provider()), asyncio.create_task(watch())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, ConnectionClosed, WebSocketDisconnect, RuntimeError):
                await task
        for task in done:
            with contextlib.suppress(ConnectionClosed, WebSocketDisconnect, RuntimeError):
                task.result()
    finally:
        for task in tasks:
            task.cancel()
