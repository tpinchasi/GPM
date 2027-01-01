"""The router: the only process in the request path. Nothing slow or blocking belongs here.

It passes requests through in the engine's own API, rewriting the model field and nothing else,
and adds the small pool dialect described in docs/spec/app-contract.md §2.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import hmac
import json
import logging
import math
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Collection, Mapping, Optional

import anyio
import httpx
from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import ClientDisconnect

from .. import (
    content_refusal,
    media,
    picture_links,
    plan_assistant,
    refusal_figures,
    request_tag,
    run_limits,
    translate,
    video_jobs,
    voices,
    whole_answer,
)
from ..catalog import carried_words, select_variant
from ..config import ANY_INPUT, Budget, ConfigError, PoolConfig, load_config
from ..contract import CONTRACT_VERSION
from ..db import Database, RequestRecord
from ..directory import read_directory
from ..engines import (
    CUTOUT,
    ENHANCE,
    IMAGE,
    PREDICT,
    SOUND,
    SPEECH,
    AmbiguousField,
    BadUpload,
    InvalidField,
    MediaNotInline,
    RequestFacts,
    anthropic_api,
    facts_of,
    kind_of_path,
    openai_api,
    rewrite_of,
)
from ..engines.anthropic import AnthropicHostedEngine
from ..engines.hosted import HostedOpenAIEngine
from ..engines.hosted import said as provider_words
from ..engines.thinking import says_thinking, with_thinking
from ..hosted_presets import preset_for
from ..keys import match, verify
from ..models import HostState
from ..provisioning_store import HashTaken
from ..serving_plan import (
    HOST_KINDS,
    OPTIONS,
    kept_off,
    request_options,
    route_label,
    substitute_allowed,
    why_kept_off,
)
from ..state import RouterState, open_database
from . import affinity, answers, realtime, videos
from .browser import ConsoleOrigin
from .budgets import days_in_month, period_starts
from .dispatch import Assignment, BudgetSpent, Need, NoEligibleHost, NoReadyHost, QueueTimeout

#: How much of a response's end is held to read the engine's own counts out of it (D67).
_USAGE_TAIL_BYTES = 4096
#: Requests a provisioning key may make a minute (D117): each may cost a market search.
REQUESTS_PER_MINUTE = 20

log = logging.getLogger("gpm.router")

#: Never forwarded upstream: hop-by-hop headers, the app's own credentials, and anything the
#: transport recomputes.
_DROP_UPSTREAM = frozenset(
    {
        "host",
        "authorization",
        "content-length",
        "accept-encoding",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "proxy-authorization",
        "proxy-authenticate",
        # The pool's key, as Anthropic's SDK may send it: it never leaves the pool (S12).
        "x-api-key",
        # An app's own Google key: never in place of the host's (D231).
        "x-goog-api-key",
    }
)

#: Never copied back to the client: hop-by-hop headers and ones the server regenerates.
_DROP_DOWNSTREAM = frozenset(
    {
        "connection",
        "keep-alive",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "date",
        "server",
    }
)

_RETRY_AFTER_S = {
    "queue_timeout": 5,
    "preparing": 10,
    "hosts_unreachable": 30,
    "no_eligible_host": 30,
    # A workload whose own hosts are still coming up, and which may not borrow (D115).
    "workload_preparing": 30,
    # A machine the shared lease rents for the model is being rented or started (D315): minutes,
    # and an app still waiting asks again within the minute the supervisor counts asking over.
    "machine_starting": 30,
    # Nothing will serve this until an operator acts: the SDK stops unless told to wait, and then
    # an operator's lease and a machine's start take minutes, not seconds.
    "no_lease": 60,
    # The router is holding as many request bytes as it allows (D144): uploads finish quickly.
    "uploads_full": 5,
}

#: A body larger than this is read in a worker thread, never on the event loop every stream in
#: flight shares (D144).
_READ_OFF_LOOP_BYTES = 1_000_000

#: How much past a whole answer's run limit its read waits (D321): the limit ends the run itself
#: (D314), so the answer given is `run_limit_exceeded`, never the read's `generation_timeout` racing it.
_PAST_THE_RUN_LIMIT_S = 5.0
#: How much past the router's own end an engine the pool runs is told it may run (D324): the router
#: gives up first, so its answer — naming its wait and where it came from — is the one given, and its
#: close ends the engine's run (D312); the engine's own end is only for where that close never
#: reaches it.
_ENGINE_PAST_THE_ROUTER_S = 5.0


def _engine_run_limit(run_limit: Optional[float], wait: whole_answer.Wait, stream: bool) -> str:
    """How long a request may run on an engine the pool runs, as the pool tells it in
    `X-GPM-Run-Limit-S` (D324) — in place of the engine's own deadline (the `pytorch` engine's 600 s
    for a picture, 300 s for speech), which is only for a pool that says nothing. The router's own
    end and a little more: a run limit set on the host or the model (D314, D321), on a stream too;
    else, for a whole answer, its wait — learned on this host, learned elsewhere, or its first run;
    else `none`, the engine's longest, for a stream, which the router bounds by its silence and
    never by a total. Whole seconds, rounded up; `none` (an engine's 7 days) where that would be more."""
    if run_limit is not None:
        ends = run_limit
    elif stream:
        return "none"
    else:
        ends = wait.seconds
    if not ends + _ENGINE_PAST_THE_ROUTER_S < run_limits.MOST_S:  # past an engine's most, or unbounded
        return "none"
    return str(math.ceil(ends + _ENGINE_PAST_THE_ROUTER_S))


@dataclasses.dataclass(frozen=True)
class Identity:
    """Who a request is from, as its key says (D115, D117, D193): the shared workload (an app key —
    the configured one, or a named one, whose app is `app`), one workload (its `gpmw_` key), or a
    program's provisioning key (`gpmp_`), which asks for workloads and never for a completion."""

    workload: Optional[str] = None
    provisioner: Optional[str] = None
    #: The app a named app key was made for (D193); None for the configured app key.
    app: Optional[str] = None


def _prepared(engine: Any, path: str, content_type: str, body: bytes, tag: str,
              thinking: Optional[str]) -> tuple[str, bytes]:
    """The body as the host gets it: its model named, and the build's thinking default added
    where the request says nothing of its own (D187)."""
    content_type, body = rewrite_of(engine, path, content_type, body, tag)
    if thinking is not None:
        body = with_thinking(getattr(engine, "name", ""), path, body, thinking)
    return content_type, body


def _token(request: Request) -> str:
    """The key a request presents, as `_identity` reads it: a bearer, else `x-api-key`."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        token = (request.headers.get("x-api-key") or "").strip()
    return token


def _identity(state: RouterState, request: Request) -> Optional[Identity]:
    """The request's workload, by its key — or None when the key reaches nothing. An app key is
    the shared workload's; a workload key is its workload's while it has not passed its time."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        # Anthropic's SDK sends its key as a bearer; an older client of that format sends it as
        # `x-api-key`, which reaches the same keys and never leaves the pool (S12).
        token = (request.headers.get("x-api-key") or "").strip()
        if not token:
            return None
    if verify(token, state.app_hashes):
        return Identity()
    if hmac.compare_digest(token.encode("utf-8", "surrogateescape"), state.internal_key.encode()):
        # The router's own plan chat (D204), sent in process: the app `console`.
        return Identity(app=plan_assistant.APP)
    # A named app key (D193): the shared workload's, exactly as the app key is, with a name.
    app = match(token, state.registry.app_keys)
    if app is not None:
        return Identity(app=app)
    now = time.time()
    reach = match(token, state.registry.provisioners)
    if reach is not None:
        if reach.expires_at is not None and reach.expires_at <= now:
            return None
        return Identity(provisioner=reach.name)
    grant = match(token, state.registry.grants)
    if grant is None or (grant.not_after is not None and grant.not_after <= now):
        return None
    return Identity(workload=grant.workload)


def _peer_certificate_matches(request: Request, fingerprint: Optional[str]) -> bool:
    """Is this connection's client certificate — verified against the pool's client CA in the
    handshake — the one the workload's was signed as? Compared by fingerprint: the router never
    parses a certificate (D117). A workload with no fingerprint needs none."""
    if not fingerprint:
        return True
    der = getattr(request.state, "peer_cert", None) if hasattr(request, "state") else None
    return bool(der) and hashlib.sha256(der).hexdigest() == fingerprint


def _workload_prefix(path: str) -> tuple[Optional[str], str]:
    """`/w/<name>/rest` → (name, `/rest`); any other path → (None, path)."""
    if not path.startswith("/w/"):
        return None, path
    name, _, rest = path[3:].partition("/")
    return name, "/" + rest


class ClientGone(Exception):
    """The client disconnected while its request was still queued."""


class RunLimitPassed(Exception):
    """A run passed its model's limit (D314): its request to the engine is ended, as a caller that
    goes ends it (D312), so the engine stops within its step."""


#: Reads a request in Anthropic's format where no engine of this pool serves it natively — it is
#: then translated for every host (S12). The engines that do serve it read it the same way.
_ANTHROPIC_READER = AnthropicHostedEngine()
#: Who reads a picture, speech or sound request where no engine of the pool claims its path — a
#: pool whose pictures come from its own text-to-image builds alone (S21), and every sound request:
#: no hosted API serves the pool's sound path (D346).
_OPENAI_MEDIA_READER = HostedOpenAIEngine()
_MEDIA_PATHS = (openai_api.IMAGE_PATHS | openai_api.SPEECH_PATHS | openai_api.SOUND_PATHS | openai_api.ENHANCE_PATHS
                | openai_api.CUTOUT_PATHS)


async def _who(state: RouterState, request: Request) -> Optional[Identity]:
    """The request's identity, as `_identity` — and where its key reaches nothing yet, after one
    look at the keys again: a workload's or a named app's key works from the moment the control
    API answers with it."""
    who = _identity(state, request)
    if who is None and (request.headers.get("authorization") or request.headers.get("x-api-key")):
        await state.registry.catch_up()
        who = _identity(state, request)
    return who


def _video_caller_refused(who: Identity, named: Optional[str]) -> Optional[JSONResponse]:
    """Why this caller may not reach the video job paths, or None: an app key at `/v1/videos`, or a
    workload's key there or under its own `/w/<name>` (D394)."""
    if who.provisioner is not None:
        return _error(403, "forbidden", "provisioning_key", "a provisioning key creates workloads; it starts no job")
    if named is not None and named != who.workload:
        return _error(403, "forbidden", "wrong_workload", f"this key is not for workload {named!r}")
    return None


def _certificate_refused(state: RouterState, request: Request, workload: Optional[str]) -> Optional[JSONResponse]:
    """Refused where the workload is reached with its client certificate and this connection did not
    present it (D117)."""
    spec = state.registry.workloads.get(workload) if workload is not None else None
    if spec is None or _peer_certificate_matches(request, spec.cert_fingerprint):
        return None
    return _error(
        403, "forbidden", "client_certificate_required",
        f"workload {workload!r} is reached with its client certificate; this connection did not present it",
    )


def _no_capacity(reason: str, detail: Optional[str] = None, provider: Optional[dict[str, Any]] = None, *,
                 final: bool = False, retry_after: Optional[int] = None) -> JSONResponse:
    """`503 no_capacity`. `final`: no wait within this request can change the answer, whatever
    its reason (D378) — the SDK says so at once rather than retry; `retry_after`, where
    the pool knows when it may change (a budget's period starting again), in place of the reason's
    own."""
    if retry_after is None:
        retry_after = _RETRY_AFTER_S.get(reason, 30)
    content: dict[str, Any] = {"error": "no_capacity", "reason": reason, "retry_after_s": retry_after, "detail": detail}
    if final:
        content["final"] = True
    if provider is not None:
        # What the hosted API last said when it would not take the request (D223's follow-up).
        content["provider"] = provider
    return JSONResponse(
        status_code=503,
        content=content,
        headers={"Retry-After": str(retry_after), "X-GPM-Contract": CONTRACT_VERSION},
    )


def _error(status_code: int, error: str, reason: Optional[str] = None, detail: Optional[str] = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": error, "reason": reason, "detail": detail},
        headers={"X-GPM-Contract": CONTRACT_VERSION},
    )


def _content_refused(refused: content_refusal.ContentRefusal, assignment: Assignment, provider_status: int,
                     cost: Optional[float] = None) -> JSONResponse:
    """`422 content_refused` (D383): the provider's safety system would not make the picture asked
    for. Final — never tried on another host or model — and in the router's own envelope, with the
    stage and categories where the provider said them, and its own words under `provider`."""
    headers = {"X-GPM-Contract": CONTRACT_VERSION, "X-GPM-Host": assignment.host.host_id,
               "X-GPM-Served-Model": assignment.variant.tag}
    if cost is not None:
        headers["X-GPM-Cost-USD"] = f"{cost:.6f}"
    return JSONResponse(status_code=content_refusal.STATUS, headers=headers,
                        content=content_refusal.envelope(refused, assignment.host.host_id, provider_status))


def _parse_deadline(raw: Optional[str]) -> Optional[float]:
    """`X-GPM-Deadline` as epoch seconds or an ISO-8601 instant, returned on the monotonic
    clock. An unparseable value is ignored rather than failing the request."""
    if not raw:
        return None
    try:
        wall = float(raw)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        wall = parsed.timestamp()
    return time.monotonic() + (wall - time.time())


def _upstream_headers(request: Request) -> dict[str, str]:
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _DROP_UPSTREAM and not key.lower().startswith(("x-gpm-", "x-goog-"))
    }
    # Identity encoding keeps the response bytes — and its Content-Length — exactly as the
    # engine produced them, which is what passthrough fidelity means.
    headers["accept-encoding"] = "identity"
    return headers


def _max_tokens(content_type: str, body: bytes) -> Optional[int]:
    """The most a request asks to generate (`max_tokens`, or `max_completion_tokens`), where it
    says — what its worst case is reserved for (D166)."""
    if "json" not in (content_type or "application/json").lower():
        return None
    try:
        request = json.loads(body)
    except ValueError:
        return None
    if not isinstance(request, dict):
        return None
    for key in ("max_completion_tokens", "max_tokens"):
        value = request.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


#: Bytes of a request taken for a token, at most — counted generously, so the worst case held
#: is never less than what the provider charges for the prompt (D166).
_BYTES_PER_TOKEN = 3
#: Audio bytes a second, at least, for a recording's length where its build is priced per minute.
_AUDIO_BYTES_PER_S = 16_000


def _worst_case(price: Any, request_bytes: int, most_out: int, facts: Optional[RequestFacts] = None,
                engine: Any = None) -> float:
    """What a hosted request could cost at most: its whole body as input, and all it may generate —
    or, for a picture or speech, what its kind is priced by (S21)."""
    if facts is not None and facts.kind == IMAGE:
        # An engine whose picture models think before they draw holds their thinking too (D231);
        # a build that prices its sizes apart is held at the size asked (D384).
        return media.most_for_pictures(price, facts.pictures, facts.characters, facts.pictures_in, facts.partials,
                                       thinks=bool(getattr(engine, "pictures_think", False)),
                                       tier=_picture_tier(facts, engine))
    if facts is not None and facts.kind == SPEECH:
        return media.speech_cost(price, facts.characters, facts.speed)
    if price.per_minute is not None:
        return price.per_minute * max(1.0, request_bytes / _AUDIO_BYTES_PER_S / 60)
    # Each picture sent counts as at least a tile or more, however few its bytes (D231).
    sent = facts.pictures_in * media.TOKENS_PER_PICTURE_SENT if facts is not None else 0
    return price.most_for_input(request_bytes // _BYTES_PER_TOKEN + 1 + sent) + price.of(0, 0, most_out)


def _picture_tier(facts: RequestFacts, engine: Any) -> Optional[str]:
    """The size tier a picture request asks for (D384): its `size`'s, by the longest side — or,
    where it names none (or `auto`), the tier its engine makes when sent none, where the engine
    says one (`picture_default_tier`: Gemini's 1K, which its translation sends no size for); else
    None, held at the dearest."""
    if facts.size is None or facts.size.strip().lower() == "auto":
        return getattr(engine, "picture_default_tier", None)
    return media.picture_size_tier(facts.size)


def _charge(state: RouterState, assignment: Assignment, tail: bytes, path: str = "",
            facts: Optional[RequestFacts] = None, refused: bool = False) -> dict[str, Any]:
    """What a hosted answer cost, from its own counts at its build's price — or its whole hold
    where it said none (D166): `tokens_in` and `cost_usd` for the request log. Counting a
    prompt's tokens costs nothing anywhere. A picture is charged by `media.picture_cost`, and
    speech what it was held at: its answer says nothing of its own (S21)."""
    if path in anthropic_api.FREE_PATHS:
        return {"cost_usd": 0.0, "tokens_in": None}
    if facts is not None and facts.kind in (IMAGE, SPEECH):
        price = state.price_of(assignment.variant.tag)
        # A stream of several pictures may count each in its own event, and only the last is in the
        # tail: it is charged its hold.
        counted = facts.kind == IMAGE and not (facts.stream and facts.pictures > 1)
        # An engine that translates reads its provider's own counts (D231).
        host_engine = state.engine_of(assignment.host)
        read_usage = getattr(host_engine, "picture_usage", None)
        if refused and facts.kind == IMAGE and price is not None:
            # Refused for its content (D383): nothing drawn, so only its own counts — never a picture.
            return {"cost_usd": media.refused_picture_cost(
                price, read_usage(tail) if read_usage else media.last_usage(tail)), "tokens_in": None}
        cost = media.picture_cost(price, tail, facts.pictures_in, usage=read_usage(tail) if read_usage else None,
                                  tier=_picture_tier(facts, host_engine)) \
            if (price is not None and counted) else None
        return {"cost_usd": assignment.hold.amount if cost is None else cost, "tokens_in": None}
    engine = state.engine_of(assignment.host)
    counts = engine.counts(tail) if hasattr(engine, "counts") else None
    price = state.price_of(assignment.variant.tag)
    if counts is None or price is None or price.per_minute is not None:
        return {"cost_usd": assignment.hold.amount, "tokens_in": counts[0] if counts else None}
    prompt, cached, completion, *written = counts
    cost = price.of(prompt, cached, completion, written[0] if written else 0)
    # Sound heard, where the answer counts it apart (Gemini's), at its own price (D232): the hold
    # where the build names none — it counts the recording's bytes, far above its tokens.
    audio_of = getattr(engine, "audio_tokens_in", None)
    audio = audio_of(tail) if audio_of is not None else 0
    if audio:
        if price.audio_input is None:
            return {"cost_usd": assignment.hold.amount, "tokens_in": prompt}
        cost += audio * max(0.0, price.audio_input - (price.input or 0.0)) / 1e6
    return {"cost_usd": cost, "tokens_in": prompt}


def _out_of_money_for(state: RouterState, need: Need) -> Optional[dict[str, Any]]:
    """Where the only hosts left for a request are hosted APIs out of money: the first of them as
    the app is told it — `{host, status, message, detail}` — with the provider's own words, or its
    balance read at nothing (D188). None where any other reason left no host."""
    def might_serve(host: Any) -> bool:
        # The dispatcher's own reasons a host could never take this request, its money aside: a
        # provider the request may not use is never blamed for being out of money.
        if host.state is not HostState.READY or state.dispatcher.variant_for(host, need) is None:
            return False
        if need.engines and host.engine not in need.engines:
            return False
        if host.hosted:
            return (need.hosted_after is not None and need.reserve is not None and "hosted" not in need.kept_off
                    and (need.hosted_ids is None or host.host_id in need.hosted_ids))
        return host.workload in (None, need.workload)

    holders = [host for host in state.hosts if might_serve(host)]
    broke = [host for host in holders if host.hosted and host.out_of_funds is not None]
    if not broke or len(broke) != len(holders):
        return None
    host = broke[0]
    if host.out_of_funds_by_balance:
        message = "its balance was read at nothing"
    else:
        message = provider_words(host.out_of_funds.encode("utf-8", "replace")) or "it answered that it is out of money"
    since = datetime.fromtimestamp(host.out_of_funds_at, timezone.utc).strftime("%Y-%m-%d %H:%M UTC") \
        if host.out_of_funds_at else "earlier"
    others = f" (and {len(broke) - 1} more)" if len(broke) > 1 else ""
    return {"host": host.host_id, "status": None, "message": message,
            "detail": (f"the hosted API {host.host_id!r}{others} that serves {need.model!r} is out of money since "
                       f"{since}: {message}. Nothing is sent to it until an operator adds credit and says so "
                       "(Money is back, on its card)")}


#: What a final out-of-money refusal adds to its detail (D380).
_NO_WAIT_FOR_MONEY = "nothing else in this pool could serve it, so waiting within the request cannot help"


def _only_broke_could_serve(state: RouterState, need: Need) -> bool:
    """Whether nothing but hosted APIs out of money could ever serve this request, its model or a
    substitute it may be answered by (D380): then a refusal for their money is `final`,
    since an empty provider account does not fill while a request waits. Not where a machine of
    the pool could (`machine_could_serve`, D378's count), nor where a hosted API not out of money
    could — in any state but out of service, whatever a serving plan's sources in force name now.
    Errs, as D378 does, towards something that could: a wrong "could" keeps today's answer.

    A hosted API counts by the builds it is configured with, not by what it lists loaded now: one
    whose health check failed, or that is starting, lists nothing, and may come back. The
    request's schema, runtime class, kind and inputs still choose among those builds."""
    if state.machine_could_serve(need):
        return False
    names = [need.model, *(model for model, _ in need.substitutes)]
    for host in state.hosts:
        if not host.hosted or host.out_of_funds is not None or host.state is HostState.DISABLED:
            continue
        if need.engines and host.engine not in need.engines:
            continue
        if any(_could_hold(state, host, need, name) for name in names):
            return False
    return True


def _could_hold(state: RouterState, host: Any, need: Need, model: str) -> bool:
    """Whether a build of `model` this host is configured with would serve this request, loaded
    or not: the dispatcher's own choice (`variant_for`) over every build it has, not only those
    servable now."""
    variants = host.variants.get(model)
    if variants is None:
        literal = host.literal_variants.get(model)
        if literal is None:
            return False
        variants = (literal,)
    return select_variant(
        variants, frozenset(variant.tag for variant in variants), wants_schema=need.wants_schema,
        runtime_class_pin=need.runtime_class_pin, kind=need.kind, inputs=need.inputs,
        traits=state.dispatcher.traits, observed=host.observed_inputs,
    ) is not None


def _translating(state: RouterState, path: str) -> frozenset[str]:
    """The engines that serve this OpenAI path by translating it to their provider's own format
    (D231) — never one that serves it natively."""
    return frozenset(name for name, candidate in state.engines.items()
                     if getattr(candidate, "translates", None) is not None and candidate.translates(path)
                     and path not in candidate.inference_paths())


def _takes_now(host: Any, model: str) -> bool:
    """Whether a host counts toward a model's `ready` (D362, D382): it is ready, holds the model,
    and — a hosted API — is not marked out of money, which the router would never send to until the
    mark is cleared (D164, D188). Other reasons dispatch may pass a hosted API by (no hosted burst,
    a request kept off hosted APIs, a serving plan's choice) are not read here."""
    return (host.state is HostState.READY and host.serves(model)
            and not (host.hosted and host.out_of_funds is not None))


def _provider_paths(state: RouterState, host: Any) -> Optional[dict[str, str]]:
    """Where a hosted host's provider serves a path elsewhere, from the preset its URL matches
    (S21): OpenRouter's pictures."""
    config = state.registry.host_config(host.host_id)
    base_url = getattr(getattr(config, "transport", None), "base_url", None)
    found = preset_for(base_url or "", host.engine) if base_url else None
    return dict(found.paths) if found is not None and found.paths else None


def _retry_after(headers: Any, default: float = 5.0) -> float:
    try:
        return min(300.0, max(0.5, float(headers.get("retry-after") or default)))
    except ValueError:
        return default


class _UsageFrameFilter:
    """Removes from a stream the usage chunk the pool asked for and the app did not (D166):
    frames are passed on whole, as they complete, and nothing else changes."""

    def __init__(self, is_usage: Any) -> None:
        self.is_usage = is_usage
        self.pending = b""

    def feed(self, chunk: bytes) -> bytes:
        self.pending += chunk
        out = bytearray()
        while b"\n\n" in self.pending:
            frame, self.pending = self.pending.split(b"\n\n", 1)
            if not self.is_usage(frame):
                out += frame + b"\n\n"
        return bytes(out)

    def flush(self) -> bytes:
        rest, self.pending = self.pending, b""
        return rest


#: A blank line in an event stream: a line's end — `\r\n`, `\n`, or a `\r` not before a `\n` — and
#: another, in any mix of the three.
_BLANK_LINE = re.compile(rb"(?:\r\n|\n|\r(?!\n))(?:\r\n|\n|\r)")


def _data_of(frame: bytes) -> Optional[bytes]:
    """A frame's data — its `data:` lines' payloads joined by a line feed, as an event stream says
    — or None where it has none."""
    said = [line[len(b"data:"):] for line in frame.splitlines() if line.startswith(b"data:")]
    if not said:
        return None
    return b"\n".join(part[1:] if part.startswith(b" ") else part for part in said).strip()


class _CostAtTheEnd:
    """What a streamed chat answer cost, said in its last chunk (D372): `"gpm": {"cost_usd":
    …}` added to the last chunk before `[DONE]` — the usage chunk where the app asked for one, else
    the chunk that ends its choices. The frames that close a stream — a chunk ending a choice, one
    with no choices (the usage chunk), and `[DONE]` — are held back as they come, and passed on at
    once should a chunk with more to say follow them; every other frame passes as it comes, whole and
    untouched. Nothing new is ever sent: an OpenAI client ignores a key it does not know, and a chunk
    with no choices is sent only where the provider sent one. Each read is scanned once, from where
    the last scan stopped: a frame however large costs its own length, never the buffer's again."""

    def __init__(self) -> None:
        self.pending = b""
        self.held: list[tuple[bytes, bytes]] = []
        #: Where in `pending` to look for the next blank line: before it, none.
        self._from = 0

    @staticmethod
    def _closes(frame: bytes) -> Optional[bool]:
        """True: a frame that closes the stream; False: one with more to say; None: neither (a
        comment, a frame with no data) — held with the frames before it, so their order is kept."""
        data = _data_of(frame)
        if data is None:
            return None
        if data == b"[DONE]":
            return True
        try:
            chunk = json.loads(data)
        except (ValueError, RecursionError):
            return False
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        if not isinstance(choices, list):
            return False  # an error, or not a chunk at all
        return not choices or any(isinstance(c, dict) and c.get("finish_reason") is not None for c in choices)

    def _flush(self) -> bytes:
        out = b"".join(frame + sep for frame, sep in self.held)
        self.held = []
        return out

    def feed(self, chunk: bytes) -> bytes:
        buffer = self.pending + chunk
        out = bytearray()
        at = 0
        while (found := _BLANK_LINE.search(buffer, max(at, self._from))) is not None:
            if found.end() == len(buffer) and buffer.endswith(b"\r"):
                break  # perhaps a `\r\n` whose `\n` is still to come
            frame, sep = buffer[at:found.start()], found.group()
            at, self._from = found.end(), found.end()
            closes = self._closes(frame)
            if closes or (closes is None and self.held):
                self.held.append((frame, sep))
            else:
                out += self._flush()
                out += frame + sep
        self.pending = buffer[at:]
        # A blank line's first end may be the read's last byte: looked at again with the next.
        self._from = max(0, len(self.pending) - 3)
        return bytes(out)

    @staticmethod
    def _with_cost(frame: bytes, sep: bytes, data: bytes, chunk: dict, cost_usd: float) -> bytes:
        gpm = {"cost_usd": round(float(cost_usd), 9)}
        lines = frame.splitlines()
        data_lines = [i for i, line in enumerate(lines) if line.startswith(b"data:")]
        if "gpm" in chunk or len(data_lines) > 1 or not data.endswith(b"}"):
            # Written again, on one line: a chunk that names `gpm` itself, or one said over several.
            chunk["gpm"] = gpm
            said = json.dumps(chunk, ensure_ascii=False, separators=(",", ":")).encode()
        else:
            # The provider's own bytes, the one key added before the chunk's last brace.
            said = (data[:-1] + (b"," if chunk else b"") + b'"gpm":'
                    + json.dumps(gpm, separators=(",", ":")).encode() + b"}")
        kept = [b"data: " + said if i == data_lines[0] else line
                for i, line in enumerate(lines) if i == data_lines[0] or i not in data_lines]
        newline = b"\r\n" if sep.startswith(b"\r\n") else b"\r" if sep.startswith(b"\r") else b"\n"
        return newline.join(kept)

    def finish(self, cost_usd: Optional[float]) -> bytes:
        """The frames held, the last chunk among them saying `cost_usd` (unchanged where it is None,
        or no chunk is held), and what was left unended."""
        if cost_usd is not None:
            for at in range(len(self.held) - 1, -1, -1):
                frame, sep = self.held[at]
                data = _data_of(frame)
                if data is None or data == b"[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except (ValueError, RecursionError):
                    break
                if isinstance(chunk, dict):
                    self.held[at] = (self._with_cost(frame, sep, data, chunk, cost_usd), sep)
                break
        left, self.pending, self._from = self.pending, b"", 0
        return self._flush() + left


async def _with_its_cost(frames: AsyncIterator[bytes], costed: _CostAtTheEnd,
                         settled: list[Optional[float]]) -> AsyncIterator[bytes]:
    """A stream with what it cost in its last chunk (D372): worked out as the stream's own
    end settles it (`settled[0]`), so said only of one that ended well. A stream that fails after its
    closing frames were held — its provider's connection lost, its run limit passed — still sends
    them, as they came and with no cost, before it is cut: a whole answer never looks cut short."""
    try:
        async for chunk in frames:
            passed = costed.feed(chunk)
            if passed:
                yield passed
    except Exception:
        left = costed.finish(None)
        if left:
            yield left
        raise
    left = costed.finish(settled[0])
    if left:
        yield left


def dropped_header(names: Any) -> str:
    """What was dropped, as a header can carry it. The names come from the request — its own keys,
    and its values as `repr` writes them — so anything but printable ASCII is written `?`: a line
    break would end the header, and a character beyond Latin-1 cannot be sent in one at all; either
    would fail the answer after its host had made it (and been paid for it)."""
    said = "; ".join(str(name) for name in names)
    return "".join(c if " " <= c <= "~" else "?" for c in said)[:1000]


#: An engine's refusal read for the request log: at most this much of its answer.
_REFUSAL_BYTES = 64 * 1024


def engine_refusal(status: int, body: bytes) -> dict[str, str]:
    """Why an engine refused, for the request log (D261): its error's code as `reason`, where it
    is a code (`does_not_fit`), and its memory figures as `detail`, written here from numbers alone.
    The engine's own words are never kept: they may repeat what the app sent."""
    if status < 400 or not body or len(body) > _REFUSAL_BYTES:
        return {}
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError, RecursionError):
        return {}
    if not isinstance(error, dict):
        return {}
    said: dict[str, str] = {}
    code = error.get("type")
    if isinstance(code, str) and 0 < len(code) <= 40 and code.replace("_", "").isalpha() and code.isascii() \
            and code.islower():
        said["reason"] = code
    figures = refusal_figures.written(error.get("memory"))
    if figures:
        said["detail"] = figures
    return said


def _downstream_headers(
    upstream: httpx.Response,
    assignment: Assignment,
    wait_s: float,
    delivery: str = "stream",
    attempts: int = 1,
    cost: Optional[str] = None,
    translation: Any = None,
    route: Optional[str] = None,
    affinity: Optional[str] = None,
) -> dict[str, str]:
    headers = {
        key: value for key, value in upstream.headers.items() if key.lower() not in _DROP_DOWNSTREAM
        # A translated answer is not the bytes the host sent: its length is its own (S12).
        and not (translation is not None and key.lower() in ("content-length", "content-encoding"))
    }
    if translation is not None:
        headers["X-GPM-Translated"] = f"{translation.target_path} -> {translation.source_path}"
        media_type = getattr(translation, "media_type", None)
        if media_type and upstream.status_code < 400:
            # The answer is the audio itself, of the format the request asked for (D269).
            headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
            headers["content-type"] = media_type
        for name, value in (getattr(translation, "headers", None) or {}).items():
            # What a sound build says of the sound it made (D346): its length, rate and
            # channels, and the seed it was drawn from where the request named none.
            if upstream.status_code < 400:
                headers[name] = value
        if translation.dropped:
            # Dropped only because the app asked for it (`X-GPM-Unsupported: drop`) — or a clip's
            # sound, which a build reading the clip as video never reads (D334) — and said here.
            headers["X-GPM-Dropped"] = dropped_header(translation.dropped)
    headers["X-GPM-Served-Model"] = assignment.variant.tag
    if assignment.substituted_for is not None:
        # A substitute model answered (S19, D202): the model the request asked for.
        headers["X-GPM-Substituted-For"] = assignment.substituted_for
    headers["X-GPM-Host"] = assignment.host.host_id
    headers["X-GPM-Runtime-Class"] = assignment.variant.runtime_class
    headers["X-GPM-Wait-S"] = f"{wait_s:.3f}"
    headers["X-GPM-Contract"] = CONTRACT_VERSION
    headers["X-GPM-Delivery"] = delivery
    headers["X-GPM-Attempts"] = str(attempts)
    if route is not None:
        # Which role of the serving plan, and which source, answered (S19, workloads.md §14.7).
        headers["X-GPM-Route"] = route
    if affinity is not None:
        # Whether the session's own host answered (D244): `kept`, `moved` from it, or `new`.
        headers["X-GPM-Affinity"] = affinity
    if cost is not None:
        # What a hosted answer cost the app's budget — or, ahead of a stream, the most it may (D165).
        name, value = cost.split("=", 1)
        headers[name] = value
    return headers


def _delivery_for(state: RouterState, host_kind: str, request: Request) -> str:
    """Stream as the engine generates, or hold the response until it is whole? (D62)

    By host kind, because it is the kind that says whether the host can vanish mid-generation.
    An app may ask for tokens as they come, where the operator allows it.
    """
    cfg = state.config.pool.delivery
    wanted = cfg.for_kind(host_kind)
    asked = (request.headers.get("x-gpm-delivery") or "").strip().lower()
    if asked in ("stream", "buffered") and cfg.allow_request_override:
        return asked
    return wanted


async def _wait_for_disconnect(request: Request) -> None:
    while not await request.is_disconnected():
        await asyncio.sleep(0.2)


async def _unless_gone(request: Request, work: Any, until: Optional[float] = None) -> Any:
    """`work`'s result — unless the client goes away first, when `work` is cancelled and
    `ClientGone` raised. App contract §5 rule 1: cancel on disconnect, queued *or generating*;
    a whole answer is generating until its first byte, and a buffered one until its last.

    `until` (the monotonic clock) is the run's limit (D314): passed first, `work` is cancelled the
    same way — its request to the engine ended — and `RunLimitPassed` raised."""
    task = asyncio.ensure_future(work)
    gone = asyncio.create_task(_wait_for_disconnect(request))
    timeout = None if until is None else max(0.0, until - time.monotonic())
    try:
        done, _ = await asyncio.wait({task, gone}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        gone.cancel()
    if task in done:
        return task.result()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    if gone in done:
        raise ClientGone()
    raise RunLimitPassed()


async def _within(chunks: AsyncIterator[bytes], until: float) -> AsyncIterator[bytes]:
    """`chunks` as they come, until the run's limit (D314): `RunLimitPassed` once it passes, the
    read waiting then cancelled — which ends the request to the engine, its connection closed. One
    timer for each read, and none at all for a request with no limit: it is not wrapped."""
    reading = chunks.__aiter__()
    while True:
        left = until - time.monotonic()
        if left <= 0:
            raise RunLimitPassed()
        timer = asyncio.timeout(left)
        try:
            async with timer:
                chunk = await reading.__anext__()
        except StopAsyncIteration:
            return
        except TimeoutError:
            if timer.expired():
                raise RunLimitPassed() from None
            raise
        yield chunk


async def _acquire(state: RouterState, request: Request, need: Need, request_id: str, deadline: float, exclude: frozenset[str]) -> Assignment:
    """Wait for a worker, but stop waiting the moment the client goes away."""
    acquire = asyncio.create_task(
        state.dispatcher.acquire(need, request_id=request_id, deadline=deadline, exclude=exclude)
    )
    disconnect = asyncio.create_task(_wait_for_disconnect(request))
    done, _ = await asyncio.wait({acquire, disconnect}, return_when=asyncio.FIRST_COMPLETED)
    if acquire in done:
        # Cancelled, never awaited: the watcher sits inside Starlette's own pre-cancelled
        # scope, which swallows the cancellation, so awaiting it here would never return.
        disconnect.cancel()
        return acquire.result()
    acquire.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await acquire
    raise ClientGone()


def _ineligible_detail(
    path: str, serving: frozenset[str], ready: frozenset[str], paths_by_engine: Mapping[str, set[str]],
) -> str:
    """Why hosts are ready and none may take this request, said as specifically as the pool
    can tell.

    The commonest case has a specific answer: the request arrived on one engine's own API and
    every ready host runs another (D93). Found live: an app on Ollama's `/api/chat` against a
    pool whose only ready host ran vLLM was told "none holds a build of this model" ninety
    times, and the operator spent ten minutes and a parked host on a message that did not say
    the path was the problem — or that the `/v1` paths would have reached every engine.
    """
    if serving and ready and not (serving & ready):
        shared = sorted(
            set.intersection(*(set(paths_by_engine.get(name, set())) for name in serving | ready))
        ) if (serving | ready) <= set(paths_by_engine) else []
        served_by = ", ".join(sorted(serving))
        running = ", ".join(sorted(ready))
        detail = f"{path} is served by {served_by}; the hosts ready now run {running}, which does not serve it"
        if shared:
            detail += f" — {', '.join(shared)} would reach every engine this pool runs"
        return detail
    return "hosts are ready but none holds a build of this model that satisfies the request"


def _not_ready_on(state: RouterState, need: Need) -> list[str]:
    """The ready machines of the operator's own that hold the request's model and cannot serve it
    yet (D277) — a host is ready while any of its models is — for `no_eligible_host` to say so."""
    return sorted(
        host.host_id for host in state.hosts
        if host.state is HostState.READY and not host.hosted and not host.kind.startswith("rented")
        and host.workload is None and (need.workload is None or need.may_borrow)
        and (not need.engines or host.engine in need.engines)
        and host.holds_unready(need.model)
    )


def _waiting_words(state: RouterState, need: Need, among: Optional[Collection[str]] = None) -> dict[str, str]:
    """Why the request's model is held back where its engine moves to a version that serves it, in
    each host's agent's words (D367), by host: the operator's own hosts that hold it so
    — of `among`, where named. Said beside the `503`, which is waited out."""
    said: dict[str, str] = {}
    for host in sorted(state.hosts, key=lambda h: h.host_id):
        if host.hosted or host.kind.startswith("rented") or (need.engines and host.engine not in need.engines):
            continue
        if among is not None and host.host_id not in among:
            continue
        if host.workload is not None or (need.workload is not None and not need.may_borrow):
            continue  # a workload's own host, or shared hosts this request may not borrow: never named
        tags = [variant.tag for variant in host.variants.get(need.model, ())]
        literal = host.literal_variants.get(need.model)
        if literal is not None:
            tags.append(literal.tag)
        words = next((host.waiting[tag] for tag in tags if tag in host.waiting), None)
        if words:
            said[host.host_id] = words
    return said


def _said_on(words: Mapping[str, str]) -> str:
    return "".join(f"; on {host_id}: {said}" for host_id, said in words.items())


def _unready_reason(state: RouterState) -> str:
    """Why the shared workload has no ready host. A workload's hosts coming up is not the
    shared workload preparing."""
    if any(host.state is HostState.PREPARING and host.workload is None for host in state.hosts):
        return "preparing"
    return "hosts_unreachable"


async def follow_config_file(state: RouterState, path: Path) -> None:
    """Serve under the configuration file as it is now, not as it was when the router started.

    The supervisor applies an edit — from the console or by hand — the moment the file changes,
    and the router must follow, or the two disagree. Found live: a model added to the set was
    served by a rented host within minutes, but the router kept answering `/pool/status` with
    the set it had read at start, and the app, which checks names against that list, refused
    the model without ever asking. The file is read here, off the request path; one that does
    not load leaves the running configuration exactly as it was, as it does in the supervisor.
    """
    def stamp() -> Optional[tuple]:
        # The configuration and the key files it names: `gpm key revoke` rewrites a key file and
        # leaves the configuration alone, and a revoked key must stop working without a restart.
        try:
            own = path.stat().st_mtime_ns
        except OSError:
            return None
        keys = []
        for key_file in state.config.auth.key_files():
            try:
                keys.append(key_file.stat().st_mtime_ns)
            except OSError:
                keys.append(None)
        # A hosted API's key typed into the console (D171) is not watched here: the registry
        # compares the key each client holds with the store at every read of the table.
        return (own, tuple(keys))

    seen = stamp()
    while True:
        await asyncio.sleep(state.config.pool.host_table_poll_s)
        now = stamp()
        if now is None or now == seen:
            continue
        seen = now
        try:
            new = await asyncio.to_thread(load_config, path)
        except ConfigError as exc:
            log.error("configuration did not load; keeping the running one: %s", exc)
            continue
        except Exception:  # noqa: BLE001 — the watcher must outlive anything one reading does
            log.exception("configuration could not be read; keeping the running one")
            continue
        if new.listen != state.config.listen:
            log.warning("the listen address or TLS changed in %s; that takes a router restart", path)
        try:
            state.apply(new)
        except Exception:  # noqa: BLE001
            log.exception("configuration from %s could not be applied; it is tried again at its next change", path)
            continue
        log.info("configuration reloaded from %s", path)


#: A supervisor refreshes its lock's heartbeat at the top of every pass; one older than this is
#: taken to be gone — the lock's own `stale_after`.
SUPERVISOR_STALE_S = 60.0


def _supervisor_now(database: Database, pool: str) -> dict[str, Any]:
    """`running`, and how long ago it last said so — None where no supervisor has held this pool."""
    rows = database.query("SELECT heartbeat FROM supervisor_lock WHERE pool = ?", (pool,))
    if not rows:
        return {"running": False, "heartbeat_age_s": None}
    age = max(0.0, time.time() - float(rows[0]["heartbeat"]))
    return {"running": age < SUPERVISOR_STALE_S, "heartbeat_age_s": round(age, 1)}


def create_app(
    config: PoolConfig,
    database: Optional[Database] = None,
    db_path: Optional[str | Path] = None,
    config_path: Optional[str | Path] = None,
) -> FastAPI:
    owns_database = database is None
    database = database or open_database(config, db_path)
    state = RouterState(config, database)
    video_runner = videos.VideoRunner(state)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Pick up whatever the supervisor has already published before taking requests.
        await state.registry.refresh()
        # What hosted APIs were paid this month, so a restart forgets nothing spent (D166).
        state.budgets.load(await asyncio.to_thread(state.log.hosted_spend_since, period_starts()[1]))
        tasks = [asyncio.create_task(state.registry.run_forever(state.config.pool.host_table_poll_s)),
                 asyncio.create_task(_assistant_watch()),
                 # Video jobs, run off the request path (S25, D257).
                 asyncio.create_task(video_runner.run_forever())]
        if config_path is not None:
            tasks.append(asyncio.create_task(follow_config_file(state, Path(config_path))))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await state.aclose()
            if owns_database:
                database.close()

    async def _assistant_watch(poll_s: float = 0.5) -> None:
        """The plan chat's watcher (S19, D204): claims a request the control API wrote — once,
        whichever router claims first — asks the chat's model through this router's own dispatch,
        and writes the answer back. Cancelled where its row is deleted while it waits; there, and
        at its timeout, the request it sent is ended as a client that went away is, so its worker
        and its queue place are given back."""
        requests = plan_assistant.AssistantRequests(state.db)
        while True:
            await asyncio.sleep(poll_s)
            assistant = state.config.console.plan_assistant
            if assistant is None:
                continue
            try:
                row = await asyncio.to_thread(requests.claim, state.router_id, assistant.timeout_s)
                if row is None:
                    continue
                gone = asyncio.Event()
                asking = asyncio.create_task(_ask_assistant(assistant, row, gone))
                deadline = time.monotonic() + assistant.timeout_s
                answer: Optional[dict[str, Any]] = None
                cancelled = False
                while not asking.done():
                    await asyncio.wait({asking}, timeout=1.0)
                    if asking.done():
                        break
                    if not await asyncio.to_thread(requests.exists, row["id"]):
                        cancelled = True  # by the operator: nothing to write
                    elif time.monotonic() > deadline:
                        answer = {"error": f"{assistant.model} did not answer within {assistant.timeout_s:g}s"}
                    else:
                        continue
                    gone.set()  # the request ends as a client that left: its worker is freed
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(asking, timeout=30)
                    break
                if not cancelled and answer is None:
                    answer = asking.result() if asking.done() and not asking.cancelled() and asking.exception() is None \
                        else {"error": "the chat's request failed; ask again"}
                if answer is not None and not cancelled:
                    await asyncio.to_thread(requests.answer, row["id"], state.router_id, answer)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # the watcher outlives any one request
                logging.getLogger(__name__).warning("plan chat: %s", exc)

    async def _call_self(path: str, headers: Mapping[str, str], body: bytes, gone: asyncio.Event) -> tuple[int, bytes]:
        """One request through this router's own app, in process: its client is this function,
        which goes away when `gone` is set — so the router frees its worker exactly as for any
        client that leaves (app contract §5 rule 1)."""
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
            "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]
                       + [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            "client": ("127.0.0.1", 0), "server": ("router.internal", 80),
        }
        delivered = False

        async def receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await gone.wait()
            return {"type": "http.disconnect"}

        status, chunks = 0, []

        async def send(message: Mapping[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            elif message["type"] == "http.response.body":
                chunks.append(bytes(message.get("body", b"")))

        await app(scope, receive, send)
        return status, b"".join(chunks)

    async def _ask_assistant(assistant: Any, row: Mapping[str, Any], gone: asyncio.Event) -> dict[str, Any]:
        """Two tries at a plan the pool accepts: the second is told what the first got wrong."""
        messages = plan_assistant.messages(row["description"], row.get("plan"))
        headers = {"Authorization": f"Bearer {state.internal_key}", "X-GPM-Keep-On": "owned",
                   "X-GPM-Priority": "interactive"}
        content, refusals = "", []
        for _ in range(plan_assistant.TRIES):
            status, raw = await _call_self("/v1/chat/completions", headers, json.dumps({
                "model": assistant.model, "messages": messages, "max_tokens": assistant.max_tokens,
                "stream": False, "response_format": plan_assistant.response_format()}).encode(), gone)
            try:
                answer = json.loads(raw or b"{}")
            except ValueError:
                answer = {}
            if gone.is_set():
                return {"error": "cancelled"}
            if status != 200:
                detail = (answer.get("detail") if isinstance(answer, dict) else None) or raw[:300].decode("utf-8", "replace")
                return {"error": f"{assistant.model} on this pool could not answer: {detail}"}
            choices = (answer.get("choices") if isinstance(answer, dict) else None) or [{}]
            content = (choices[0].get("message") or {}).get("content") or ""
            plan, refusals = plan_assistant.read_answer(content)
            if plan is not None:
                return plan_assistant.answer_for(plan)
            messages = [*messages, {"role": "assistant", "content": content},
                        {"role": "user", "content": "The pool refused that plan: " + "; ".join(refusals)
                         + ". Answer again with the corrected plan's JSON only."}]
        return {"words": content, "refusals": refusals}

    app = FastAPI(
        title="GPM router",
        version=CONTRACT_VERSION,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.pool = state
    app.state.videos = video_runner

    def _console_origins() -> frozenset[str]:
        trying = state.config.try_models()
        return frozenset(trying.console_origins) if trying is not None else frozenset()

    # The console's "Try a model" screen asks from the operator's browser (D241).
    app.add_middleware(ConsoleOrigin, origins=_console_origins)

    @app.get("/pool/status")
    async def pool_status(request: Request) -> Response:
        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.provisioner is not None:
            return _error(403, "forbidden", "provisioning_key", "a provisioning key asks for workloads; it reads no pool")
        if who.workload is not None:
            return await _workload_status(who.workload)
        hosts = []
        for host in state.hosts:
            if host.workload is not None:
                continue  # a workload's hosts are its own business, not the shared view's
            entry = {
                "host_id": host.host_id,
                "kind": host.kind,
                "transport": host.transport_type,
                "priority": host.priority,
                "state": host.state.value,
                "capabilities": sorted(host.capabilities),
                "workers": {"total": host.total_workers, "busy": host.busy},
                "resident": sorted(host.resident),
                "last_error": host.last_error,
            }
            hosts.append(entry)
        return JSONResponse(
            {
                "pool": state.config.pool.name,
                "contract_version": CONTRACT_VERSION,
                # The request options this pool honours (S19, D201); an SDK sends no other.
                "options": {**{option: list(values) for option, values in OPTIONS.items()}, "substitute": ["never"]},
                "engine": state.engine.name,
                "model_set": state.config.pool.model_set,
                # What each model does, and the operator's best per operation (D345, D350).
                **_what_models_do(None, list(state.config.pool.model_set), _shared_serves_now),
                "limits": {
                    "queue_timeout_s": state.config.pool.queue_timeout_s,
                    "client_time_to_first_byte_s": state.config.pool.client_time_to_first_byte_s,
                    # How long the pool waits for each model's whole answer (D321): an SDK listens
                    # at least as long, or it gives up on an answer the pool is still waiting for.
                    "whole_answer_wait_s": state.whole_answer_waits(None, list(state.config.pool.model_set)),
                },
                # How a response reaches the app, per host kind (D62). An SDK sizes its
                # time-to-first-byte from this: a held response arrives whole, so "first byte"
                # is the end of the generation, not the start.
                "delivery": {
                    "by_kind": {
                        kind: state.config.pool.delivery.for_kind(kind)
                        for kind in ("local", "fixed-remote", "rented-interruptible", "rented-on-demand")
                    },
                    "allow_request_override": state.config.pool.delivery.allow_request_override,
                    "max_redispatch": state.config.pool.delivery.max_redispatch,
                },
                "capacity": {
                    "hosts_ready": sum(1 for h in state.hosts if h.state is HostState.READY and h.workload is None),
                    "workers_total": sum(h.total_workers for h in state.hosts if h.workload is None),
                    "workers_busy": sum(h.busy for h in state.hosts if h.workload is None),
                },
                "hosts": hosts,
                # The shared workload's hosted budget and what is left of it (D165).
                "budgets": {"hosted": state.budgets.left(None, getattr(state.hosted_burst_for(None), "budget", None))},
                # Whether the supervisor is there: routing carries on without it, but nothing is
                # probed, recovered, rented or released (D163). From its lock's heartbeat.
                "supervisor": await asyncio.to_thread(_supervisor_now, database, state.config.pool.name),
            },
            headers={"X-GPM-Contract": CONTRACT_VERSION},
        )

    def _shared_serves_now(model: str) -> bool:
        """Whether a ready machine or hosted API of the shared workload's may take a request for
        the model now — a hosted API out of money does not (D382)."""
        return any(h.workload is None and _takes_now(h, model) for h in state.hosts)

    def _what_models_do(workload: Optional[str], models: list[str], ready: Callable[[str], bool]) -> dict[str, Any]:
        """`models` and `best` for a key's view of the pool (D345, D350, D351, D362).

        `models`: each of the key's models, what its builds serve (`kinds`), what they take
        (`inputs`: text, image, audio, video) and give back (`outputs`, D389), the languages their
        input is in where the catalog says (`languages`),
        whether it may be served now (`ready`) and, for a best one, what it is best for now
        (`best_for: {kind: [language or "default"]}`, or for video by input `{video: {input:
        [language, …]}}`) — never which host holds it.
        `best`: each operation the key's best models cover, by `default` and `by_language` — and for
        video by input, the same under `by_input` — each with what its model takes, whether it is
        ready, and its place in the operator's list (`choice` of `choices`), and no model's name: an
        app that knows only what it wants done reads this; one that sends the request finds the
        name in `models`. Of a list, the answer is its first ready model, or its first where none is
        ready: a request for it may still wake a machine or rent one, by the pool's own rules."""
        config = state.config
        described: dict[str, dict[str, Any]] = {}
        for model in models:
            kinds, _accepts, languages = config.model_traits(model)
            inputs, outputs = config.model_io(model)
            entry: dict[str, Any] = {"kinds": sorted(kinds), "inputs": sorted(inputs), "outputs": sorted(outputs),
                                     "ready": ready(model)}
            if languages is not None:
                entry["languages"] = sorted(languages)
            described[model] = entry

        def answer(chosen: list[str]) -> tuple[str, dict[str, Any]]:
            place = next((at for at, model in enumerate(chosen) if described[model]["ready"]), 0)
            model = chosen[place]
            return model, {"inputs": described[model]["inputs"], "input_languages": described[model].get("languages"),
                           "ready": described[model]["ready"], "choice": place + 1, "choices": len(chosen)}

        def by_language(kind: str, start: Optional[str], entry: dict[str, list[str]]) -> dict[str, Any]:
            said: dict[str, Any] = {"default": None, "by_language": {}}
            for language, chosen in entry.items():
                model, words = answer(chosen)
                marks = described[model].setdefault("best_for", {})
                (marks.setdefault(kind, []) if start is None
                 else marks.setdefault(kind, {}).setdefault(start, [])).append(language)
                if language == "default":
                    said["default"] = words
                else:
                    said["by_language"][language] = words
            said["by_language"] = dict(sorted(said["by_language"].items()))
            return said

        best: dict[str, Any] = {}
        for kind, by_input in sorted(config.best_for(workload, models).items()):
            if set(by_input) == {ANY_INPUT}:
                best[kind] = by_language(kind, None, by_input[ANY_INPUT])
            else:
                best[kind] = {"default": None, "by_language": {},
                              "by_input": {start: by_language(kind, start, entry) for start, entry in by_input.items()}}
        return {"models": described, "best": best}

    def _workload_now(name: str) -> tuple[str, tuple[str, ...]]:
        """(state, models) as the router sees it now: `ending` from the lease's end time, whether
        or not the supervisor has noticed yet."""
        workload = state.registry.workloads.get(name)
        if workload is None:
            return "ended", ()
        workload_state = workload.state
        if workload_state in ("preparing", "serving") and workload.ends_at is not None and workload.ends_at <= time.time():
            workload_state = "ending"
        return workload_state, tuple(workload.models)

    def _cap_of(name: Optional[str], model: Optional[str]) -> Optional[int]:
        """A host's share of this model, where the workload's hosts hold several (D118)."""
        workload = state.registry.workloads.get(name) if name is not None else None
        return workload.cap(model) if workload is not None and model is not None else None

    def _hosted_alone(name: Optional[str], model: Optional[str]) -> bool:
        """Whether a workload serves this model by hosted APIs alone (D165)."""
        workload = state.registry.workloads.get(name) if name is not None else None
        return workload is not None and model is not None and workload.hosted_alone(model)

    def _makes_only_clips(name: str, model: str) -> bool:
        """Whether a workload's machines for this model make clips and nothing else (D394)."""
        workload = state.registry.workloads.get(name)
        return workload is not None and state.config.makes_only_clips(model, workload.builds.get(model))

    def _plan_routing(plan: Any, name: str, model: str, options: tuple[str, str] = ("interactive", "any")) -> Any:
        """How a request of this workload may go now, by its plan (S19): the facts of the moment
        from the router's own snapshot — whether the model has a ready host of the workload's, the
        replacement gap the supervisor marked, and whether its heartbeat is recent. Cheap and
        synchronous: it is asked again each time a waiting request looks for a worker."""
        from ..serving_plan import narrowed, narrowing, route

        # Its rules in force for this request (S19, D200): those on the pass the supervisor last
        # found true, and those on its options. A stale supervisor's last word stands.
        rules = narrowing(plan, state.registry.armed.get(name, frozenset()), *options) if plan.rules else None
        seen = narrowed(plan, rules) if rules is not None else plan
        workload = state.registry.workloads.get(name)
        workload_state, _ = _workload_now(name)
        now = time.time()
        beat = state.registry.supervisor_beat
        gap = state.registry.gaps.get((name, model))
        # A replacement gap ends here the moment a host of the workload's holding the model is
        # ready that was not as the supervisor opened it, without waiting for its next pass.
        ready = {h.host_id for h in state.hosts if h.workload == name and h.state is HostState.READY
                 and (model in h.variants or model in h.literal_variants)}
        # A workload made never to borrow (an operator's choice, or a grant without it) never
        # borrows through its plan either.
        may_borrow = bool((getattr(workload, "plan", None) or {}).get("may_borrow", True))
        routing = route(
            seen, short=gap is None or ready <= gap[2],
            preparing=workload_state == "preparing", model_ready=model in _ready_models(name),
            created_at=workload.created_at if workload is not None else now, now=now,
            gap_ends_at=gap[1] if gap is not None else None,
            gap_reason=gap[3] if gap is not None else "replacement",
            fresh=beat is not None and now - beat < max(SUPERVISOR_STALE_S, 3 * state.config.pool.probe_interval_s),
            borrow_share=state.config.workloads.borrow_share if may_borrow else 0.0,
        )
        if rules is None:
            return routing
        return dataclasses.replace(routing, no_burst=plan.rented() is not None and seen.rented() is None,
                                   rules=rules.by)

    def _reserved_for(name: str) -> tuple[tuple[str, int], ...]:
        """The workers of the operator's own machines reserved for a workload now, by host kind
        (S19, §14.2): its plan's, scaled down pro rata — with every other workload's — wherever
        reservations together pass `workloads.max_reserved_share` of the ready workers of a kind."""
        plan = state.plan_for(name)
        if plan is None or not plan.reserve:
            return ()
        share = state.config.workloads.max_reserved_share
        answer = []
        for source, wanted in plan.reserve.items():
            kinds = HOST_KINDS[source]
            ready = sum(h.total_workers for h in state.hosts if h.workload is None and not h.hosted
                        and h.kind in kinds and h.state is HostState.READY)
            asked = 0
            for other, spec in state.registry.workloads.items():
                if spec.state not in ("preparing", "serving"):
                    continue
                theirs = state.plan_for(other)
                asked += theirs.reserve.get(source, 0) if theirs is not None else 0
            room = ready * share
            # Scaled down pro rata, never to nothing while a whole worker's room is left: a
            # reservation rounded to 0 would leave a workload running there no worker at all.
            have = wanted if asked <= room else max(1 if room >= 1 else 0, int(wanted * room / asked))
            answer += [(kind, have) for kind in kinds]
        return tuple(answer)

    def _budgets_of(name: str) -> dict[str, Any]:
        """A workload's hosted budgets and what is left (D165): its hosted total, and, where its
        serving plan has hosted sources, each source's own (S19, §14.2)."""
        answer: dict[str, Any] = {"hosted": state.budgets.left(name, getattr(state.hosted_burst_for(name), "budget", None))}
        plan = state.plan_for(name)
        if plan is not None and plan.hosted_sources():
            answer["hosted"] = state.budgets.left(name, plan.hosted_total(days_in_month()))
            answer["sources"] = {s.budget_id: state.budgets.left(name, s.budget, budget_id=s.budget_id)
                                 for s in plan.hosted_sources()}
        return answer

    def _route_for(host: Any, need: Need, plan: Any, routing: Any) -> str:
        """`<role>/<source>` for the host that took a request (workloads.md §14.7), by the plan's
        routing the dispatcher used. A workload with no plan is labelled by the plan its fields
        mean; the shared workload's own machines are `steady/shared`, the pool's hosted burst
        `when_full/hosted`."""
        name = need.workload
        if name is None:
            return "when_full/hosted" if host.hosted else "steady/shared"
        if routing is not None and routing.plan is not None:
            plan = routing.plan  # as this request saw it, under its rules
        if plan is None or routing is None:
            plan = plan or state.shorthand_for(name)
            # Today's fields cover only while the workload has no ready host for the model.
            covering = not _hosted_alone(name, need.model) and not state.dispatcher.ready_for(need)
        else:
            covering = routing.covering
        served = _steady_kinds(name, plan)
        if not host.hosted and host.workload is None and host.kind in served and served != plan.steady_kinds:
            return f"steady/{state.registry.steady_serving.get(name)}"  # a rule's switch (S19 5b)
        own = not host.hosted and (host.workload == name or (host.workload is None and host.kind in served))
        return route_label(plan, hosted=host.hosted, own=own,
                           burst=host.burst, host_kind=host.kind, covering=covering, host_id=host.host_id)

    def _steady_kinds(name: Optional[str], plan: Any) -> frozenset[str]:
        """The host kinds of the operator's own machines a workload's steady is served on now: a
        rule's switch (S19 5b), as the supervisor last handed it over, else its plan's."""
        serving = state.registry.steady_serving.get(name) if name is not None else None
        if serving in HOST_KINDS:
            return frozenset(HOST_KINDS[serving])
        return plan.steady_kinds if plan is not None else frozenset()

    def _ready_models(name: str) -> set[str]:
        """The workload's models one of its own ready hosts holds."""
        return {
            model for h in state.hosts if h.workload == name and h.state is HostState.READY
            for model in (*h.variants, *h.literal_variants)
        }

    async def _no_lease(need: Need) -> Optional[str]:
        """Why waiting cannot help this request until an operator acts — `503 no_lease`, which the
        SDK does not wait out — or None. Only the shared workload's: a workload's key always has
        its own lease behind it, renting or serving (D115). A request kept off rented machines
        (D201) is not told a lease is missing: one would not serve it.

        From the router's snapshot of the host and lease tables. Before saying so, the lease table
        is read once more, as the keys are for a key just handed out (`_who`), by a look begun
        after this request got here: a lease opened before it must never be answered `no_lease`.
        At most one look every `CATCH_UP_S`, off the event loop, shared by every request waiting
        for it, and only on the way to this answer. A look that fails says nothing: the request is
        answered as it was before `no_lease` was sent."""
        if need.workload is not None or "rented" in need.kept_off:
            return None
        may_use_hosted = need.hosted_after is not None
        answer = state.no_lease_for(need.model, may_use_hosted=may_use_hosted)
        if answer is None:
            return None
        if not state.a_lease_would_help(need.model):
            return answer  # no lease could change it: no fresh look at the lease table
        try:
            await state.registry.catch_up(fresh=True)
        except Exception:  # noqa: BLE001 — a database that cannot be read is no reason to give up
            log.exception("the lease table could not be read again; answering as if a lease may be open")
            return None
        return state.no_lease_for(need.model, may_use_hosted=may_use_hosted)

    def _budget_spent(need: Need, requested: str, limit: Optional[str],
                      fits_by: Mapping[str, Optional[float]]) -> JSONResponse:
        """`503 hosted_budget_spent` (D378). Said `final` where no wait within the request
        can serve it: no machine of the pool could ever serve its model, only a hosted API, whose
        budget has no room. Then `retry_after_s` and `Retry-After` say when it could first fit:
        the latest start of a UTC day or month among the limits that refused it — each budget's
        own latest, a month spent too outlasting its day — and the reason's own 30 s where it can
        never fit (a worst case over a limit by itself: `per_request`, or a day's or month's
        whole). Where a machine could serve it — not ready now, or it would have been given the
        request — the answer is as before, whatever the limit: waited out, for a machine to free or
        come back, which no hosted budget stands in the way of."""
        detail = f"only a hosted API serves {requested!r} now, and this budget has no room left for the request"
        if state.machine_could_serve(need):
            return _no_capacity("hosted_budget_spent", detail)
        detail += "; no machine of this pool could serve it, so waiting within the request cannot help"
        words = [f"refused by {limit}"] if limit is not None else []
        finite = [at for at in fits_by.values() if at is not None]
        reset = max(finite) - time.time() if finite else None
        if reset is not None and reset > 0:
            words.append(f"it could fit again in {math.ceil(reset)} s, when a UTC day or month starts")
        else:
            reset = None
            if fits_by and not finite:
                words.append("this one request's worst case — its prompt and the most it may generate — is over a "
                             "limit by itself, so it never fits; send a shorter one, or ask for fewer tokens")
        if words:
            detail += f" ({'; '.join(words)})"
        return _no_capacity("hosted_budget_spent", detail, final=True,
                            retry_after=math.ceil(reset) if reset is not None else None)

    def _out_of_money(need: Need, broke: dict[str, Any]) -> JSONResponse:
        """`503 no_eligible_host` where every hosted API that could serve the request is out of
        money (D230), with the provider's words. Said `final` where nothing else could ever serve
        it (D380): an empty account does not fill while a request waits, so the SDK raises
        at once. `Retry-After` stays the reason's own: no one knows when an operator adds credit."""
        detail = broke.pop("detail")
        if _only_broke_could_serve(state, need):
            return _no_capacity("no_eligible_host", f"{detail}; {_NO_WAIT_FOR_MONEY}", broke, final=True)
        return _no_capacity("no_eligible_host", detail, broke)

    def _machine_starting(need: Need) -> Optional[str]:
        """Why this request waits for a machine the pool rents for its model — `503
        machine_starting`, which the supervisor counts as asking for one (D315) — or None. Only the
        shared workload's, and never a request kept off rented machines: one would not serve it.
        From the router's snapshot alone, after `_no_lease` has looked at the lease table."""
        if need.workload is not None or "rented" in need.kept_off:
            return None
        return state.machine_starting_for(need)

    # --- programs asking for their own workloads (D117) ---
    #
    # The router only records what was asked and reads back what the supervisor answered: the
    # two never call each other, and nothing slow runs here. Every field is checked again by the
    # supervisor; what is checked here only keeps obvious junk out of the table.

    provisioning = state.registry.provisioning_store

    async def _provisioner_of(request: Request) -> tuple[Optional[str], Optional[JSONResponse]]:
        who = await _who(state, request)
        if who is None:
            return None, _error(401, "unauthorized", detail="missing or invalid key")
        if who.provisioner is None:
            return None, _error(403, "forbidden", "not_a_provisioning_key", "these calls take a provisioning key")
        if not state.config.provisioning.enabled:
            # Nothing would answer a request: say so now, rather than leave it pending for ever.
            return None, _error(403, "forbidden", "provisioning_disabled", "this pool does not take workloads from programs")
        return who.provisioner, None

    @app.post("/pool/provisioning/requests")
    async def provisioning_request(request: Request) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        raw = await request.body()
        if len(raw) > 16_384:
            return _error(413, "too_large", "request_too_large", "a request is a few fields and a signing request")
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return _error(400, "bad_request", "not_json", "the body is JSON")
        if not isinstance(body, dict) or body.get("kind") not in ("plan", "create"):
            return _error(400, "bad_request", "bad_kind", "kind is plan or create")
        key_hash = body.get("key_hash") if body["kind"] == "create" else None
        if body["kind"] == "create" and not (isinstance(key_hash, str) and len(key_hash) == 64):
            return _error(400, "bad_request", "key_hash", "a create carries key_hash: the sha256 of the workload key, in hex")
        try:
            # A create sent again — its answer lost — is the same request, pending or not.
            existing = key_hash and await asyncio.to_thread(provisioning.of_key_hash, provisioner, key_hash)
            if existing:
                return JSONResponse({"request_id": existing, "new": False}, status_code=202,
                                    headers={"X-GPM-Contract": CONTRACT_VERSION})
            # One request at a time per key, and a few a minute: every one may cost the
            # supervisor a market search, which the whole pool waits on (D117).
            if await asyncio.to_thread(provisioning.pending_of, provisioner):
                return _error(429, "busy", "request_pending", "this key has a request waiting; ask again when it is answered")
            if await asyncio.to_thread(provisioning.asked_since, provisioner, time.time() - 60) >= REQUESTS_PER_MINUTE:
                return _error(429, "busy", "too_many_requests",
                              f"at most {REQUESTS_PER_MINUTE} requests a minute per provisioning key")
            request_id, new = await asyncio.to_thread(provisioning.ask, provisioner, body["kind"], body, key_hash)
        except HashTaken as exc:
            return _error(409, "conflict", "key_hash_taken", str(exc))
        return JSONResponse({"request_id": request_id, "new": new}, status_code=202,
                            headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.get("/pool/provisioning/requests/{request_id}")
    async def provisioning_answer(request: Request, request_id: str) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        asked = await asyncio.to_thread(provisioning.get_request, request_id)
        if asked is None or asked.provisioner != provisioner:
            return _error(404, "not_found", "no_such_request", "no request of this key by that id")
        return JSONResponse(asked.view(), headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.get("/pool/provisioning/workloads/{name}")
    async def provisioning_workload(request: Request, name: str) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        workload = state.registry.workloads.get(name)
        if workload is None or workload.provisioner != provisioner:
            return _error(404, "not_found", "no_such_workload", "no workload of this key by that name")
        workload_state, models = _workload_now(name)
        mine = [h for h in state.hosts if h.workload == name]
        return JSONResponse({
            "workload": name, "state": workload_state, "model": workload.model, "models": list(models),
            "ends_at": workload.ends_at,
            "hosts_ready": sum(1 for h in mine if h.state is HostState.READY), "hosts": len(mine),
            "policy": workload.policy,
            "budgets": _budgets_of(name),
            **await asyncio.to_thread(_spending_of, workload),
            **await asyncio.to_thread(_machines_and_ending, name),
        }, headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.post("/pool/provisioning/workloads/{name}/policy")
    async def provisioning_policy(request: Request, name: str) -> Response:
        """A program changing its workload's spending policy (D165): recorded here, checked
        against its grant and answered by the supervisor, as every provisioning request is."""
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        workload = state.registry.workloads.get(name)
        if workload is None or workload.provisioner != provisioner:
            return _error(404, "not_found", "no_such_workload", "no workload of this key by that name")
        raw = await request.body()
        if len(raw) > 4096:
            return _error(413, "too_large", "request_too_large", "a policy is a few fields")
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return _error(400, "bad_request", "not_json", "the body is JSON")
        if not isinstance(body, dict) or not (isinstance(body.get("bursts"), dict) or isinstance(body.get("serve"), dict)):
            return _error(400, "bad_request", "bursts",
                          "send serve: a serving plan, or bursts: {\"hosted\": {...}} ({} for none)")
        if "bursts" in body and "serve" in body:
            return _error(400, "bad_request", "bursts", "send bursts or serve, not both")
        if await asyncio.to_thread(provisioning.pending_of, provisioner):
            return _error(429, "busy", "request_pending", "this key has a request waiting; ask again when it is answered")
        if await asyncio.to_thread(provisioning.asked_since, provisioner, time.time() - 60) >= REQUESTS_PER_MINUTE:
            return _error(429, "busy", "too_many_requests", f"at most {REQUESTS_PER_MINUTE} requests a minute per provisioning key")
        asked = {"serve": body["serve"]} if isinstance(body.get("serve"), dict) else {"bursts": body["bursts"]}
        request_id, _ = await asyncio.to_thread(provisioning.ask, provisioner, "policy", asked, None, name)
        return JSONResponse({"request_id": request_id}, status_code=202, headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.post("/pool/provisioning/workloads/{name}/end")
    async def provisioning_end(request: Request, name: str) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        workload = state.registry.workloads.get(name)
        if workload is None or workload.provisioner != provisioner:
            return _error(404, "not_found", "no_such_workload", "no workload of this key by that name")
        # An end already waiting is the same end; otherwise the same limits as every request.
        waiting = await asyncio.to_thread(provisioning.pending_end, provisioner, name)
        if waiting is not None:
            return JSONResponse({"request_id": waiting}, status_code=202, headers={"X-GPM-Contract": CONTRACT_VERSION})
        if await asyncio.to_thread(provisioning.asked_since, provisioner, time.time() - 60) >= REQUESTS_PER_MINUTE:
            return _error(429, "busy", "too_many_requests", f"at most {REQUESTS_PER_MINUTE} requests a minute per provisioning key")
        request_id, _ = await asyncio.to_thread(provisioning.ask, provisioner, "end", {}, None, name)
        return JSONResponse({"request_id": request_id}, status_code=202, headers={"X-GPM-Contract": CONTRACT_VERSION})

    def _delivery() -> dict:
        return {
            "by_kind": {
                kind: state.config.pool.delivery.for_kind(kind)
                for kind in ("local", "fixed-remote", "rented-interruptible", "rented-on-demand")
            },
            "allow_request_override": state.config.pool.delivery.allow_request_override,
            "max_redispatch": state.config.pool.delivery.max_redispatch,
        }

    def _spending_of(workload: Any) -> dict[str, Any]:
        """What a workload's machines may cost, have cost, and whether that can still change (D397):
        its lease's cap as it stands now, the figure the cap is enforced on, and `spent_final` — the
        workload ended, by its row and not by its time alone, and nothing of its lease open or still
        to be charged. Hosted APIs are beside it, in `budgets`. Off the event loop."""
        lease = state.registry.lease_store.get(workload.lease_id)
        spent, settled = state.registry.spend.spent_on(workload.lease_id)
        return {"max_spend": lease.max_spend if lease is not None else None, "spent_usd": round(spent, 4),
                "spent_final": workload.state == "ended" and settled}

    def _machines_and_ending(name: str) -> dict[str, Any]:
        """What each of a workload's models' machines are doing, and why it is over (D394), in words a
        program can act on, from the workload's row as the supervisor last wrote it: `machines`, a list
        of `{model, code, since, message}` — the codes a queued video job's `waiting` says, or `ready` —
        and `ending`, `{code, at, message}`, None while it runs. Off the event loop."""
        workload = state.registry.workloads.get(name)
        told, ending = state.registry.workload_store.told(name)
        now, models = _workload_now(name)
        if ending is None and now not in ("preparing", "serving") and workload is not None:
            # Its hours are past, and the supervisor has not looked since; or one ended before this was kept.
            over = workload.ends_at is not None and workload.ends_at <= time.time() and workload.ended_at is None
            ending = {"code": video_jobs.WORKLOAD_TIME_UP if over else video_jobs.WORKLOAD_ENDED,
                      "at": workload.ends_at if over else workload.updated_at, "message": None}
        machines = [] if ending is not None or workload is None or not workload.on_machines else [
            video_jobs.machine_said(m, told.get(m), workload.created_at) for m in models if not _hosted_alone(name, m)]
        return {"machines": machines,
                "ending": {**ending, "at": int(ending["at"])} if ending is not None else None}

    async def _workload_status(name: str) -> Response:
        """One workload's view, for its own key: its hosts, its state, whether it is borrowing
        — never the rest of the pool (workloads.md §3)."""
        workload_state, models = _workload_now(name)
        mine = [h for h in state.hosts if h.workload == name]
        ready = [h for h in mine if h.state is HostState.READY]
        plan = getattr(state.registry.workloads.get(name), "plan", None) or {}
        serving_plan = state.plan_for(name)
        if serving_plan is not None:
            # By its serving plan (S19): the models its stop-gap may borrow for right now.
            waiting_for = [m for m in models if not _hosted_alone(name, m)
                           and _plan_routing(serving_plan, name, m).may_borrow]
            borrowing = bool(waiting_for)
        else:
            # Per model (D118): a model borrows while none of the workload's ready hosts holds it.
            waiting_for = [m for m in models if m not in _ready_models(name) and not _hosted_alone(name, m)]
            borrowing = (
                workload_state == "preparing" and bool(waiting_for) and state.config.workloads.borrow_share > 0
                and bool(plan.get("may_borrow", True))
            )
        # A host is ready while any of its models is (D277): each model asks its own.
        own = {m for m in models if any(h.workload == name and _takes_now(h, m) for h in state.hosts)}
        alone = {m for m in models if _hosted_alone(name, m)}
        lent = set(waiting_for if borrowing else [])
        said = await asyncio.to_thread(_machines_and_ending, name)

        def serves_now(model: str) -> bool:
            # Its own ready machine holds it; while it borrows, a ready one of the shared
            # workload's may take it; a model hosted APIs alone serve counts only a shared hosted
            # API, never a shared machine, which dispatch would not send it to (D165, D382).
            if model in own:
                return True
            if model in alone:
                return any(h.workload is None and h.hosted and _takes_now(h, model) for h in state.hosts)
            return model in lent and _shared_serves_now(model)

        return JSONResponse(
            {
                "pool": state.config.pool.name,
                "workload": name,
                "state": workload_state,
                "contract_version": CONTRACT_VERSION,
                # The request options this pool honours (S19, D201); an SDK sends no other.
                "options": {**{option: list(values) for option, values in OPTIONS.items()}, "substitute": ["never"]},
                "model_set": list(models),
                # What each of its models does, and its best per operation (D345, D350).
                **_what_models_do(name, list(models), serves_now),
                "borrowing": borrowing,
                "borrowing_models": waiting_for if borrowing else [],
                "limits": {
                    "queue_timeout_s": state.config.pool.queue_timeout_s,
                    "client_time_to_first_byte_s": state.config.pool.client_time_to_first_byte_s,
                    "whole_answer_wait_s": state.whole_answer_waits(name, list(models)),
                },
                "delivery": _delivery(),
                # Its hosted budget and what is left of it (D165).
                "budgets": _budgets_of(name),
                "capacity": {
                    "hosts_ready": len(ready),
                    "workers_total": sum(h.total_workers for h in mine),
                    "workers_busy": sum(h.busy for h in mine),
                },
                "hosts": [
                    {"host_id": h.host_id, "kind": h.kind, "state": h.state.value,
                     "workers": {"total": h.total_workers, "busy": h.busy}}
                    for h in mine
                ],
                **said,
            },
            headers={"X-GPM-Contract": CONTRACT_VERSION},
        )

    @app.get("/w/{name}/pool/status")
    async def workload_pool_status(request: Request, name: str) -> Response:
        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.workload != name:
            return _error(403, "forbidden", "wrong_workload", "this key is not for that workload")
        return await _workload_status(name)

    @app.get("/pool/directory")
    async def pool_directory(request: Request, q: Optional[str] = None) -> Response:
        """What this pool could serve, beyond what it serves now (D101): the model directory the
        supervisor keeps, read from the shared file. No outbound request is made here, ever —
        this process carries inference traffic — and nothing here changes the pool: `in_pool`
        says which names a request may use today.
        """
        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.workload is not None or who.provisioner is not None:
            # The directory says what the shared pool could serve; a workload serves one model.
            return _error(403, "forbidden", "workload_key", "a workload key reaches its workload's model only")
        found = await asyncio.to_thread(read_directory, database, q, tuple(state.config.pool.model_set))
        return JSONResponse(found, headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.websocket("/v1/realtime")
    async def realtime_session(websocket: WebSocket) -> None:
        await _realtime(websocket, None)

    @app.websocket("/w/{name}/v1/realtime")
    async def workload_realtime_session(websocket: WebSocket, name: str) -> None:
        await _realtime(websocket, name)

    async def _realtime(websocket: WebSocket, named: Optional[str]) -> None:
        """A live voice session (S21, `realtime`): the key checked as for any request, before the
        socket is accepted, so a refused one is never opened."""
        who = await _who(state, websocket)  # type: ignore[arg-type]
        if who is None:
            return await websocket.close(code=1008, reason="unauthorized: missing or invalid app key")
        if who.provisioner is not None:
            return await websocket.close(code=1008, reason="forbidden: a provisioning key never opens a session")
        if named is not None and named != who.workload:
            return await websocket.close(code=1008, reason=realtime.close_reason(f"forbidden: this key is not for workload {named!r}"))
        workload_models: Optional[tuple[str, ...]] = None
        if who.workload is not None:
            workload_state, workload_models = _workload_now(who.workload)
            spec = state.registry.workloads.get(who.workload)
            if spec is not None and not _peer_certificate_matches(websocket, spec.cert_fingerprint):  # type: ignore[arg-type]
                return await websocket.close(code=1008, reason="forbidden: client_certificate_required")
            if workload_state not in ("preparing", "serving"):
                return await websocket.close(code=1008, reason="workload_ended")
        # A session is a hosted API's: what the request's options and its plan's rules in force keep
        # off every hosted source keeps it from opening (S19, D201).
        plan = state.plan_for(who.workload) if who.workload is not None else None
        try:
            chosen = request_options(plan, websocket.headers.get("x-gpm-priority"), websocket.headers.get("x-gpm-keep-on"))
        except ValueError as bad:
            return await websocket.close(code=1008, reason=realtime.close_reason(f"unknown_option: {bad}"))
        model = websocket.query_params.get("model") or ""
        ruled_off = "hosted" in kept_off(*chosen)
        hosted_ids: Optional[frozenset[str]] = None
        if plan is not None and model and not ruled_off:
            if _hosted_alone(who.workload, model):
                if plan.rules:
                    from ..serving_plan import narrowed, narrowing

                    in_force = narrowing(plan, state.registry.armed.get(who.workload, frozenset()), *chosen)
                    ruled_off = bool(in_force.by) and not narrowed(plan, in_force).hosted_sources()
            else:
                routing = _plan_routing(plan, who.workload, model, chosen)
                ruled_off = routing.hosted_after_s is None
                hosted_ids = routing.hosted_ids  # only the providers its plan's sources name
        if ruled_off:
            return await websocket.close(code=1008, reason="kept_off: this request's options or its plan keep it off hosted APIs")

        async def still_allowed() -> Optional[str]:
            now = _identity(state, websocket)  # type: ignore[arg-type]
            if now != who:
                return "key_revoked"
            if who.workload is not None and _workload_now(who.workload)[0] not in ("preparing", "serving"):
                return "workload_ended"
            return None

        await realtime.relay(state, websocket, who, tuple(workload_models) if workload_models is not None else None,
                             still_allowed, hosted_ids)

    # --- voices an app registers, with consent (S24, D253) ---
    #
    # An app's own: registered, listed and deleted with the key that registered them, and only
    # with it — what is kept is sealed under that key (D254). Registering is off unless the
    # operator turns it on for the request's workload; listing and deleting never are, so an app
    # can always see and remove what it gave. Everything that touches the store runs off the loop.

    async def _voice_caller(request: Request, named: Optional[str]) -> tuple[Optional[Identity], Optional[Response]]:
        """Who registers, lists or deletes a voice: an app key or a workload's key, admitted as an
        inference request is — never a provisioning key, never the pool's own chat."""
        who = await _who(state, request)
        if who is None:
            return None, _error(401, "unauthorized", detail="missing or invalid app key")
        if who.provisioner is not None:
            return None, _error(403, "forbidden", "provisioning_key",
                                "a provisioning key creates workloads; voices are registered with an app's or a "
                                "workload's key")
        if who.app == plan_assistant.APP:
            return None, _error(403, "forbidden", "pool_own_key", "the pool's own chat registers no voices")
        if named is not None and named != who.workload:
            return None, _error(403, "forbidden", "wrong_workload", f"this key is not for workload {named!r}")
        if who.workload is not None:
            spec = state.registry.workloads.get(who.workload)
            if spec is not None and not _peer_certificate_matches(request, spec.cert_fingerprint):
                return None, _error(403, "forbidden", "client_certificate_required",
                                    f"workload {who.workload!r} is reached with its client certificate; "
                                    "this connection did not present it")
            if _workload_now(who.workload)[0] not in ("preparing", "serving"):
                return None, _error(503, "workload_ended", "workload_ended",
                                    f"workload {who.workload!r} has ended; its key no longer reaches anything")
        return who, None

    async def _register_voice(request: Request, named: Optional[str], body: bytes) -> Response:
        """`POST /v1/audio/voices`: a form with `name`, `audio_sample`, `consent: true` and,
        optionally, `transcript` — answered with the voice's id."""
        who, refused = await _voice_caller(request, named)
        if refused is not None:
            return refused
        settings = state.config.pool.voices
        if not settings.allows(who.workload):
            return _error(403, "forbidden", "voices_off",
                          f"this pool keeps no voices for this key's workload: {settings.why_off(who.workload)}")
        if len(request.headers.getlist("content-type")) > 1:
            return _error(400, "bad_request", "bad_upload", "the request carries more than one Content-Type header")
        store = state.voices()
        try:
            form = await asyncio.to_thread(voices.read_form, request.headers.get("content-type", ""), body,
                                           int(settings.max_sample_mb * 1_000_000))
            made = await asyncio.to_thread(store.register, _token(request), who.workload, who.app, form, settings)
        except voices.VoiceRefused as no:
            return _error(no.status, no.error, no.reason, no.detail)
        return JSONResponse(made, headers={"X-GPM-Contract": CONTRACT_VERSION})

    async def _list_voices(request: Request, named: Optional[str]) -> Response:
        who, refused = await _voice_caller(request, named)
        if refused is not None:
            return refused
        found = await asyncio.to_thread(state.voices().mine, _token(request), who.workload)
        return JSONResponse({"object": "list", "data": found}, headers={"X-GPM-Contract": CONTRACT_VERSION})

    async def _delete_voice(request: Request, named: Optional[str], voice_id: str) -> Response:
        who, refused = await _voice_caller(request, named)
        if refused is not None:
            return refused
        if not await asyncio.to_thread(state.voices().delete_mine, _token(request), who.workload, voice_id):
            return _error(404, "not_found", "no_such_voice", "this key registered no voice by that id")
        return JSONResponse({"id": voice_id, "object": "audio.voice.deleted", "deleted": True},
                            headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.get(voices.PATH)
    async def list_voices(request: Request) -> Response:
        return await _list_voices(request, None)

    @app.get("/w/{name}" + voices.PATH)
    async def workload_list_voices(request: Request, name: str) -> Response:
        return await _list_voices(request, name)

    @app.delete(voices.PATH + "/{voice_id}")
    async def delete_voice(request: Request, voice_id: str) -> Response:
        return await _delete_voice(request, None, voice_id)

    @app.delete("/w/{name}" + voices.PATH + "/{voice_id}")
    async def workload_delete_voice(request: Request, name: str, voice_id: str) -> Response:
        return await _delete_voice(request, name, voice_id)

    # --- video jobs (S25, D256): started on POST /v1/videos, through `_inference` ---

    def _caller_of(who: Identity, token: str) -> videos.Caller:
        return videos.Caller(token=token, app=who.app, workload=state.registry.workloads.get(who.workload)
                             if who.workload is not None else None)

    async def _video_caller(request: Request, name: Optional[str]) -> tuple[Optional[Response], Any]:
        """Whose jobs a request to a job's paths reaches, or why it reaches none. A workload that is
        over is not refused here (D394): what it finished is read and removed until it expires."""
        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key"), None
        refused = _video_caller_refused(who, name) or _certificate_refused(state, request, who.workload)
        if refused is None and who.workload is not None and who.workload not in state.registry.workloads:
            refused = videos.workload_over(who.workload)
        return refused, None if refused is not None else _caller_of(who, _token(request))

    @app.get("/v1/videos")
    @app.get("/w/{name}/v1/videos")
    async def list_videos(request: Request) -> Response:
        refused, caller = await _video_caller(request, request.path_params.get("name"))
        return refused or await videos.listing(state, caller, request.query_params.getlist("client_ref"))

    @app.get("/v1/videos/{video_id}")
    @app.get("/w/{name}/v1/videos/{video_id}")
    async def video_status(request: Request, video_id: str) -> Response:
        refused, caller = await _video_caller(request, request.path_params.get("name"))
        return refused or await videos.status(state, caller, video_id)

    @app.get("/v1/videos/{video_id}/content")
    @app.get("/w/{name}/v1/videos/{video_id}/content")
    async def video_content(request: Request, video_id: str, variant: Optional[str] = None) -> Response:
        refused, caller = await _video_caller(request, request.path_params.get("name"))
        return refused or await videos.content(state, caller, video_id, variant, video_runner.fetching)

    @app.delete("/v1/videos/{video_id}")
    @app.delete("/w/{name}/v1/videos/{video_id}")
    async def delete_video(request: Request, video_id: str) -> Response:
        refused, caller = await _video_caller(request, request.path_params.get("name"))
        return refused or await videos.delete(state, caller, video_id)

    @app.post("/{full_path:path}")
    async def inference(request: Request, full_path: str) -> Response:
        """A request on Anthropic's format is answered in it: the pool's own refusals take that
        format's error shape, so its SDK reads them, with the pool's fields beside (S12)."""
        response = await _bounded(request, full_path)
        path = _workload_prefix("/" + full_path)[1]
        if (path in anthropic_api.INFERENCE_PATHS and isinstance(response, JSONResponse)
                and response.status_code >= 400):
            try:
                content = json.loads(response.body)
            except ValueError:
                return response
            if isinstance(content, dict) and not isinstance(content.get("error"), dict):
                headers = {k: v for k, v in response.headers.items() if k.lower() not in ("content-length", "content-type")}
                return JSONResponse(anthropic_api.pool_error(response.status_code, content),
                                    status_code=response.status_code, headers=headers)
        return response

    async def _bounded(request: Request, full_path: str) -> Response:
        """Bound the body before anything reads it (D144): the caller's key first, so an
        unknown caller never makes the router hold an upload; then its size, declared and
        actual; then the router's budget for bytes held at once — counted from the moment the
        bytes start arriving, not once they all have, or a hundred uploads being read at once
        would each find the budget empty."""
        if await _who(state, request) is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        encoding = (request.headers.get("content-encoding") or "identity").strip().lower()
        if encoding != "identity":
            return _error(400, "bad_request", "content_encoding", "send the body uncompressed, with no Content-Encoding")
        limit = int(state.config.pool.max_request_mb * 1_000_000)
        too_large = f"the body is over this pool's {state.config.pool.max_request_mb:g} MB limit"
        full = "the pool is holding as many request bytes as it allows"
        declared = (request.headers.get("content-length") or "").strip()
        if declared.isdigit() and int(declared) > limit:
            return _error(413, "request_too_large", "request_too_large", too_large)
        # Held: what this request has taken from the budget so far. Every way out before the
        # body is handed on gives it back; from then on the answer does, exactly once.
        held = 0
        handed_on = False
        try:
            if declared.isdigit():
                # The length it says it will send, taken before a byte is read: an upload that
                # will not fit is turned away now, not after it has been held.
                if not state.take_request_bytes(int(declared)):
                    return _no_capacity("uploads_full", full)
                held = int(declared)
            received = bytearray()
            async for chunk in request.stream():
                received += chunk
                if len(received) > limit:
                    return _error(413, "request_too_large", "request_too_large", too_large)
                if len(received) > held:
                    # Sent in chunks with no length said: taken as it arrives.
                    if not state.take_request_bytes(len(received) - held):
                        return _no_capacity("uploads_full", full)
                    held = len(received)
            body = bytes(received)
            del received
            # Held to what actually arrived.
            state.give_back_request_bytes(held - len(body))
            held = len(body)
            handed_on = True
        except ClientDisconnect:
            return Response(status_code=499)  # gone while sending; nobody reads the answer
        finally:
            if not handed_on:
                state.give_back_request_bytes(held)
        try:
            # A voice's registration is read once, here, under the same bounds as any upload.
            named, path = _workload_prefix("/" + full_path)
            if path == voices.PATH:
                response = await _register_voice(request, named, body)
            else:
                response = await _inference(request, full_path, body)
        except BaseException:
            state.give_back_request_bytes(held)
            raise
        if isinstance(response, StreamingResponse):
            response.body_iterator = _giving_back(response.body_iterator, held)
        else:
            state.give_back_request_bytes(held)
        return response

    async def _giving_back(chunks: AsyncIterator[bytes], size: int) -> AsyncIterator[bytes]:
        """A streamed answer holds its request's bytes until the stream ends — a resend may
        still need them until then."""
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            state.give_back_request_bytes(size)

    async def _inference(request: Request, full_path: str, body: bytes) -> Response:
        named, path = _workload_prefix("/" + full_path)
        # The **path** chooses how the request is read, not the host: it has to be understood
        # before the pool knows where it will go (D93). Engines that serve the same path read it
        # identically, by construction — they share one module for it.
        engine = state.parser_for(path) or (_ANTHROPIC_READER if path in anthropic_api.INFERENCE_PATHS else None) \
            or (_OPENAI_MEDIA_READER if path in _MEDIA_PATHS else None) or state.engine
        request_id = uuid.uuid4().hex
        session_id = request.headers.get("x-gpm-session")
        # What the app attributes this request to (D370): kept on its log rows, read by
        # nothing that routes, keeps or admits it. A bad one is refused below, once it can be logged.
        try:
            tag, bad_tag = request_tag.read(request.headers.getlist("x-gpm-tag")), None
        except request_tag.BadTag as bad:
            tag, bad_tag = None, str(bad)
        started = time.monotonic()

        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.provisioner is not None:
            return _error(403, "forbidden", "provisioning_key",
                          "a provisioning key creates workloads; it never requests a completion — use the workload's key")
        if path == video_jobs.PATH:
            # A clip is a job, written down and answered at once (S25, D256): never a request
            # the router holds a worker for while the app waits.
            refused = _video_caller_refused(who, named) or _certificate_refused(state, request, who.workload)
            if refused is not None:
                return refused
            if who.workload is not None and _workload_now(who.workload)[0] not in ("preparing", "serving"):
                return videos.workload_over(who.workload)
            if bad_tag is not None:
                return _error(400, "bad_request", "invalid_field", bad_tag)
            lenient = (request.headers.get("x-gpm-unsupported") or "").strip().lower() == "drop"
            return await videos.create(state, _caller_of(who, _token(request)), request.headers.get("content-type", ""),
                                       body, lenient, video_runner.fetching, tag=tag)
        if named is not None and named != who.workload:
            # A client pointed at one workload with another's key fails loudly, rather than
            # quietly serving under whichever the key happens to reach.
            return _error(403, "forbidden", "wrong_workload", f"this key is not for workload {named!r}")
        workload_state, workload_models = (None, ())
        if who.workload is not None:
            workload_state, workload_models = _workload_now(who.workload)
            uncertified = _certificate_refused(state, request, who.workload)
            if uncertified is not None:
                return uncertified
            if workload_state not in ("preparing", "serving"):
                return _error(
                    503, "workload_ended", "workload_ended",
                    f"workload {who.workload!r} has ended; its key no longer reaches anything. "
                    "Ask its operator for a new workload.",
                )
        if path not in state.paths() and translate.peer(path) not in state.paths() and not _translating(state, path):
            asked = openai_api.kind_of(path)
            if asked is not None:
                # A path some engine serves, but none this pool runs (D147): what it asks for
                # cannot be had here, which says more than "no such path".
                return _error(
                    400, "bad_request", "kind_not_served",
                    f"no engine this pool runs serves {asked} ({', '.join(sorted(state.engines))}); "
                    "ask the operator for a pool that does",
                )
            served = ", ".join(sorted(state.engines))
            return _error(
                404, "not_found", "unknown_path",
                f"{path} is not an inference path of any engine this pool runs ({served})",
            )

        # Read once (D144): the model, the kind, what it carries, how it wants its answer. The
        # kind comes from the path first, so a body refused below is still logged as what it
        # asked for — a broken upload as a transcription, not as chat.
        content_type = request.headers.get("content-type", "")
        facts = RequestFacts(model=None, kind=kind_of_path(engine, path))
        refused: Optional[tuple[str, str]] = None
        try:
            if len(request.headers.getlist("content-type")) > 1:
                # Which one frames the body would be a guess, and the engine might guess the
                # other way (D144).
                raise BadUpload("the request carries more than one Content-Type header")
            if len(body) > _READ_OFF_LOOP_BYTES:
                facts = await asyncio.to_thread(facts_of, engine, path, content_type, body)
            else:
                facts = facts_of(engine, path, content_type, body)
        except AmbiguousField as ambiguous:
            refused = ("ambiguous_field", f"the body names `{ambiguous.field}` more than once or in another letter case; "
                                          "name it once, in lower case")
        except MediaNotInline as inline:
            refused = ("media_not_inline", f"{inline.what}: send pictures and sound inside the request")
        except InvalidField as invalid:
            refused = ("invalid_field", f"`{invalid.field}` is {invalid.expected}" + (
                "" if invalid.field == "read_as" or facts.kind in (SOUND, ENHANCE, CUTOUT)
                else "; the most the request may cost is held from it"))
        except BadUpload as upload:
            refused = ("bad_upload", f"the upload could not be read as one clean form: {upload.why}")
        if bad_tag is not None:
            refused = ("invalid_field", bad_tag)
        requested = facts.model

        # The request's options (S19, D201): as sent, else its plan's defaults. A value not on
        # its list is refused below, once the refusal can be logged.
        plan = state.plan_for(who.workload) if who.workload is not None else None
        sent_priority = request.headers.get("x-gpm-priority")
        sent_keep_on = request.headers.get("x-gpm-keep-on")
        unknown_option: Optional[str] = None
        try:
            chosen = request_options(plan, sent_priority, sent_keep_on)
        except ValueError as bad:
            chosen, unknown_option = (None, None), str(bad)
        try:
            # `X-GPM-Substitute: never` (S19, D202): this request is answered by its own model or not at all.
            may_substitute = substitute_allowed(request.headers.get("x-gpm-substitute"))
        except ValueError as bad:
            may_substitute, unknown_option = False, unknown_option or str(bad)
        #: What the log keeps of this request beyond each call's own fields: its options, and the
        #: role and source of the host that last took it.
        logged: dict[str, Optional[str]] = {"priority": chosen[0], "keep_on": chosen[1], "route": None, "budget": None}

        #: What the answer cache made of this request (D248): `hit`, `miss`, or None — said in the log.
        cache_said: list[Optional[str]] = [None]
        #: Whether a host is asked for the answer whole — the app asked for no stream — said in the
        #: log of each row that names a host: the wait for a whole answer is learned from these (D321).
        whole_said: list[Optional[bool]] = [None]
        #: The UTC day a voice's sample this request carried was counted on (D319), while the count
        #: may still be given back: until a host is named in the log, the request has reached none.
        counted_on: list[Optional[str]] = [None]

        async def record(outcome: str, **fields: object) -> None:
            fields.setdefault("cache", cache_said[0])
            fields.setdefault("whole", whole_said[0] if fields.get("host_id") is not None else None)
            if counted_on[0] is not None and (fields.get("host_id") is not None
                                              or outcome in ("rejected", "cancelled")):
                day, counted_on[0] = counted_on[0], None
                if fields.get("host_id") is None:
                    # Turned away before any engine was asked to speak it — no host, its caller gone
                    # while it waited: the count goes back, so a client that waits out a `503` and
                    # asks again is counted once. Once a host has it, the count stays.
                    try:
                        await asyncio.to_thread(state.voices().uncount_inline, who.workload, who.app, day)
                    except Exception:  # noqa: BLE001 - a count kept is the app's loss, never a request's failure
                        log.exception("a count of a sample sent with speech could not be given back")
            await state.log.record(
                RequestRecord(
                    request_id=request_id,
                    outcome=outcome,
                    session_id=session_id,
                    model_requested=requested,
                    workload=who.workload,
                    app=who.app,
                    kind=facts.kind,
                    request_bytes=len(body),
                    priority=logged["priority"],
                    keep_on=logged["keep_on"],
                    route=logged["route"] if fields.get("host_id") is not None else None,
                    budget=logged["budget"] if fields.get("cost_usd") else None,
                    tag=tag,
                    **fields,  # type: ignore[arg-type]
                )
            )

        async def free(assignment: Assignment, *, cost: Optional[float] = 0.0) -> Optional[float]:
            """Give the worker back, and settle what was held for a hosted answer (D166): `cost`
            None charges the whole hold — the provider may have charged what it began."""
            await state.dispatcher.release(assignment)
            if assignment.hold is not None:
                return state.budgets.settle(assignment.hold, cost)
            return None

        if refused is not None:
            await record("rejected", status_code=400, reason=refused[0])
            return _error(400, "bad_request", refused[0], refused[1])

        longest_sound = state.config.pool.sounds.max_seconds
        if facts.kind == SOUND and facts.seconds is not None and facts.seconds > longest_sound:
            # The pool's own bound on a sound's length (D346), held before any host is
            # chosen; the model's own limit is held on its engine.
            await record("rejected", status_code=400, reason="invalid_field")
            return _error(400, "bad_request", "invalid_field",
                          f"`seconds` is at most {longest_sound:g} on this pool (sounds.max_seconds)")

        if facts.kind == ENHANCE:
            # A recording made better (D358): off unless the operator turned it on for this
            # key's workload — it hands the recording to the engine's audio decoder — and no longer
            # than the pool's bound; both held before any host is chosen.
            enhancements = state.config.pool.enhancements
            if not enhancements.allows(who.workload):
                await record("rejected", status_code=403, reason="enhancements_off")
                return _error(403, "forbidden", "enhancements_off",
                              "this pool cleans no recording for this key's workload: "
                              + enhancements.why_off(who.workload))
            if facts.seconds is not None and facts.seconds > enhancements.max_seconds:
                await record("rejected", status_code=400, reason="invalid_field")
                return _error(400, "bad_request", "invalid_field",
                              f"`file` is a recording of at most {enhancements.max_seconds:g} s on this pool "
                              f"(enhancements.max_seconds); it is {facts.seconds:.1f} s")

        if facts.kind == CUTOUT:
            # A picture's foreground cut out (D386): off unless the operator turned it on for this
            # key's workload — it hands the picture to the engine's picture decoder at its own size —
            # and no larger than the pool's bound; both held before any host is chosen.
            cutouts = state.config.pool.cutouts
            if not cutouts.allows(who.workload):
                await record("rejected", status_code=403, reason="cutouts_off")
                return _error(403, "forbidden", "cutouts_off",
                              "this pool cuts out no picture for this key's workload: " + cutouts.why_off(who.workload))
            if facts.pixels is not None and facts.pixels > cutouts.max_pixels:
                await record("rejected", status_code=400, reason="invalid_field")
                return _error(400, "bad_request", "invalid_field",
                              f"`image` is a picture of at most {cutouts.max_pixels:,} pixels on this pool "
                              f"(cutouts.max_pixels); it is {facts.pixels:,}")

        if unknown_option is not None:
            await record("rejected", status_code=400, reason="unknown_option")
            return _error(400, "bad_request", "unknown_option", unknown_option)

        if requested is None:
            await record("rejected", status_code=400, reason="model_missing")
            return _error(400, "bad_request", "model_missing", "the request body names no model")

        if who.workload is not None:
            in_pool = requested in workload_models
            if not in_pool:
                await record("rejected", status_code=404, reason="model_not_in_workload")
                return _error(
                    404, "model_not_in_pool", "model_not_in_workload",
                    f"workload {who.workload!r} serves {', '.join(repr(m) for m in workload_models)}, not {requested!r}",
                )
        in_pool = (
            who.workload is not None  # its own model, checked above
            or requested in state.config.pool.model_set or state.dispatcher.knows_model(requested)
        )
        if not in_pool:
            await record("rejected", status_code=404, reason="model_not_in_pool")
            return _error(
                404,
                "model_not_in_pool",
                "model_not_in_pool",
                f"{requested!r} is not in this pool's model set; it will not be loaded on demand",
            )

        # Waiting cannot help a request no host this pool has or rents could ever serve (D143).
        refusal = state.refusal_for(requested, facts.kind, facts.inputs)
        if refusal is None and who.workload is not None and facts.kind == PREDICT and _makes_only_clips(
                who.workload, requested):
            # Its machine makes one clip at a time and goes the moment the workload is over (D394): a
            # clip asked for here would hold a machine a job was promised, and be cut off with it.
            refusal = ("kind_not_served", f"{requested!r} only makes clips in this workload: ask for one as a video job "
                                          "(POST /v1/videos), which waits, is kept and is fetched when it is done")
        if refusal is not None:
            await record("rejected", status_code=400, reason=refusal[0])
            return _error(400, "bad_request", refusal[0], refusal[1])

        # A registered voice (S24, D269): opened here with the key the request presents, in its
        # workload — never another key's, never another workload's — before any host is chosen,
        # and only where the operator keeps voices for that workload. Or a voice the request
        # carries itself (D319): held here to a registration's checks, only where the operator
        # turned that on too (`pool.voices.inline_samples`), and kept nowhere.
        voice: Optional[voices.OpenedVoice] = None
        carried = False
        if path == translate.SPEECH_PATH:
            try:
                voice_id, carried_voice = (await asyncio.to_thread(translate.speech_voice, body)
                                           if len(body) > _READ_OFF_LOOP_BYTES else translate.speech_voice(body))
            except ValueError as bad:
                await record("rejected", status_code=400, reason="invalid_voice")
                return _error(400, "bad_request", "invalid_voice", str(bad))
            if carried_voice is not None:
                voice_settings = state.config.pool.voices
                if not voice_settings.allows_inline(who.workload):
                    await record("rejected", status_code=403, reason="voices_off")
                    return _error(403, "forbidden", "voices_off",
                                  "this pool speaks in no voice sent with a request for this key's workload: "
                                  + voice_settings.why_off(who.workload, inline=True))
                most = int(voice_settings.max_sample_mb * 1_000_000)
                try:
                    # Decoded from base64 and read from its header: off the loop where it is large.
                    voice = (await asyncio.to_thread(voices.read_inline, carried_voice, most)
                             if len(body) > _READ_OFF_LOOP_BYTES else voices.read_inline(carried_voice, most))
                except voices.VoiceRefused as no:
                    await record("rejected", status_code=no.status, reason=no.reason)
                    return _error(no.status, no.error, no.reason, no.detail)
                del carried_voice
                carried = True
            elif voice_id is not None:
                if not state.config.pool.voices.allows(who.workload):
                    await record("rejected", status_code=403, reason="voices_off")
                    return _error(403, "forbidden", "voices_off",
                                  "this pool speaks in no registered voice for this key's workload: "
                                  + state.config.pool.voices.why_off(who.workload))
                voice = await asyncio.to_thread(state.voices().open, _token(request), who.workload, voice_id)
                if voice is None:
                    await record("rejected", status_code=404, reason="no_such_voice")
                    return _error(404, "not_found", "no_such_voice",
                                  "this key registered no voice by that id: a voice is spoken in only with the key "
                                  "that registered it, in its workload — a rotated or revoked key's voices are gone, "
                                  "and are registered again with the new key")

        # How a speech request's text would be read aloud (`read_as`, D280): asked of the model's
        # builds on the pool's own machines alone — the engines a registered voice reaches. Where it
        # has none, the pool answers it itself: a hosted API is given the text as written. No host
        # and no hosted API is asked, and nothing is held or charged.
        own_speech = frozenset(name for name, candidate in state.engines.items()
                               if getattr(candidate, "speaks_registered_voices", False))
        if facts.read_as and voice is None and not state.reachable_through(requested, facts.kind, own_speech):
            try:
                answer = translate.read_as_written(body)
            except translate.Unsupported as refused_fields:
                await record("rejected", status_code=400, reason="unsupported_feature")
                return _error(400, "bad_request", "unsupported_feature", "; ".join(refused_fields.fields))
            except ValueError as bad:
                await record("rejected", status_code=400, reason="invalid_field")
                return _error(400, "bad_request", "invalid_field", str(bad))
            await record("ok", reason="read_as_written", status_code=200,
                         latency_ms=(time.monotonic() - started) * 1000)
            return Response(content=answer, status_code=200, media_type="application/json", headers={
                "X-GPM-Wait-S": "0.000", "X-GPM-Contract": CONTRACT_VERSION, "X-GPM-Delivery": "buffered",
                "X-GPM-Attempts": "0"})

        # A burst its machines cannot meet may spill to a hosted API, within its budget (D165):
        # after `after_s`, holding its worst case before it is sent (D166).
        burst = state.hosted_burst_for(who.workload)
        hosted_after: Optional[float] = None
        reserve: Any = None
        #: The limit this request's latest refused hold was refused by (D375).
        refused_by: list[str] = []
        #: When this request could first fit each budget that refused it, by budget id; None where
        #: it never can (D378): the latest of every limit it is over, per budget.
        fits_by: dict[str, Optional[float]] = {}
        if burst is not None:
            hosted_after = started + burst.after_s
            if len(body) > _READ_OFF_LOOP_BYTES:
                asked_out = await asyncio.to_thread(_max_tokens, content_type, body)
            else:
                asked_out = _max_tokens(content_type, body)
            most_out = asked_out or burst.reserve_max_tokens
            body_size, budget, spender = len(body), burst.budget, who.workload

            def reserve(host: Any, variant: Any) -> Any:
                price = state.price_of(variant.tag)
                if price is None:
                    return None
                return state.budgets.hold(spender, budget, _worst_case(price, body_size, most_out, facts,
                                                                       state.engine_of(host)), refused=refused_by,
                                          fits_at=fits_by)

        # Untouched wherever a host speaks the request's format; translated to one that does not
        # only where everything the request carries can be carried (S12) — or the app asked for
        # what cannot be to be dropped. Which host takes it is decided by load alone.
        lenient = (request.headers.get("x-gpm-unsupported") or "").strip().lower() == "drop"
        native = frozenset(name for name, candidate in state.engines.items() if path in candidate.inference_paths())
        translated: frozenset[str] = frozenset()
        held_back: dict[str, list[str]] = {}  # each engine left out, with what it cannot take
        other = translate.peer(path)
        if other is not None:
            reachable = frozenset(name for name, candidate in state.engines.items()
                                  if other in candidate.inference_paths()) - native
            if reachable:
                missing: list[str] = []
                if not lenient:
                    missing = (await asyncio.to_thread(translate.unsupported, path, body)
                               if len(body) > _READ_OFF_LOOP_BYTES else translate.unsupported(path, body))
                if not missing:
                    translated = reachable
                else:
                    held_back.update((name, missing) for name in reachable)
        # An engine whose provider speaks its own format and serves OpenAI's paths by translating
        # them (Gemini's native API, D231): taken only where what the request carries can be carried.
        for name in _translating(state, path) - native - translated:
            candidate = state.engines[name]
            missing = [] if lenient else (await asyncio.to_thread(candidate.unsupported, path, body)
                                          if len(body) > _READ_OFF_LOOP_BYTES else candidate.unsupported(path, body))
            if not missing:
                translated = translated | {name}
            else:
                held_back[name] = missing
        # Refused only once every engine has been asked (D379): one engine that cannot say
        # what the request carries never refuses it for another that can, whichever is asked first.
        # What is named is what the engines serving the model cannot say.
        if held_back and not state.reachable_through(requested, facts.kind, native | translated):
            serving = [name for name in sorted(held_back)
                       if state.reachable_through(requested, facts.kind, frozenset({name}))]
            fields = list(dict.fromkeys(field for name in (serving or sorted(held_back)) for field in held_back[name]))
            await record("rejected", status_code=400, reason="unsupported_feature")
            return _error(
                400, "bad_request", "unsupported_feature",
                f"{requested!r} is served here only by hosts that take this request in another format, "
                f"and it carries what that format cannot say: {'; '.join(fields)}. Remove it, or send "
                "`X-GPM-Unsupported: drop` to have it dropped (the answer names what was)",
            )
        default_max = burst.reserve_max_tokens if burst is not None else translate.DEFAULT_MAX_TOKENS
        if facts.read_as and voice is None:
            # How the text is read, asked of a build on the pool's own machines alone (D280): one is
            # there (checked above), so a hosted API — which would speak, and charge — is never asked.
            native = frozenset()
            translated = translated & own_speech
            if not state.reachable_through(requested, facts.kind, translated):
                fields = sorted({field for name, why in held_back.items() if name in own_speech for field in why})
                await record("rejected", status_code=400, reason="unsupported_feature")
                return _error(
                    400, "bad_request", "unsupported_feature",
                    f"how a text is read aloud is asked of {requested!r}'s build on the pool's own machines, and "
                    f"the request carries what it cannot take: {'; '.join(fields)}. Remove it, or send "
                    "`X-GPM-Unsupported: drop` to have it dropped (the answer names what was)",
                )
        if voice is not None:
            # Spoken only by a build on the pool's own machines, which the router hands the sample
            # to: never sent to a hosted API, which would be given the pool's id of it (D269), or an
            # app's recording (D319).
            whose = "a voice sent with the request" if carried else "a registered voice"
            native = frozenset()
            translated = frozenset(name for name in translated
                                   if getattr(state.engines[name], "speaks_registered_voices", False))
            if not state.reachable_through(requested, facts.kind, translated):
                local = {name: why for name, why in held_back.items()
                         if getattr(state.engines[name], "speaks_registered_voices", False)}
                if local and state.reachable_through(requested, facts.kind, frozenset(local)):
                    # A build here would speak it, but the request carries what that build cannot take:
                    # said as such, not as a model with no build here.
                    fields = sorted({field for why in local.values() for field in why})
                    await record("rejected", status_code=400, reason="unsupported_feature")
                    return _error(
                        400, "bad_request", "unsupported_feature",
                        f"{whose} is spoken only by {requested!r}'s build on the pool's own machines, "
                        f"and the request carries what it cannot take: {'; '.join(fields)}. Remove it, or send "
                        "`X-GPM-Unsupported: drop` to have it dropped (the answer names what was)",
                    )
                await record("rejected", status_code=400, reason="voice_local_only")
                return _error(400, "bad_request", "voice_local_only",
                              f"{whose} is spoken only by a build on the pool's own machines, and "
                              f"{requested!r} has none here")
        if carried:
            # Counted once accepted — past the voice's own checks, for a build here — and before a
            # host is chosen (D319): its app's count for the day, never anything the request carried.
            # Given back where no host ever takes it (`record`).
            try:
                counted_on[0] = await asyncio.to_thread(state.voices().count_inline, who.workload, who.app,
                                                        state.config.pool.voices.max_inline_per_day)
            except voices.VoiceRefused as no:
                await record("rejected", status_code=no.status, reason=no.reason)
                return _error(no.status, no.error, no.reason, no.detail)

        # A workload's serving plan (S19, D198) says when its stop-gap may be used and how soon a
        # hosted API may take the request. Without one, today's fields decide, as they always did.
        kept = kept_off(*chosen)
        alone_rules: tuple[str, ...] = ()
        if plan is not None and plan.rules and _hosted_alone(who.workload, requested):
            # A model served by hosted APIs alone keeps §13's path (D165), and its plan's rules in
            # force still hold: those that keep every hosted source out keep it off them (S19).
            from ..serving_plan import narrowed, narrowing

            in_force = narrowing(plan, state.registry.armed.get(who.workload, frozenset()), *chosen)
            if in_force.by and not narrowed(plan, in_force).hosted_sources():
                kept, alone_rules = kept | {"hosted"}, in_force.by
        if "hosted" in kept:
            hosted_after, reserve = None, None  # never a hosted API: nothing to wait for, nothing held
        plan_routing = None
        burst_reserve = reserve
        #: The plan's routing as the dispatcher last judged it — what the route is labelled by —
        #: and the plan's own hold for a hosted answer, once there is one.
        dispatched_by: list[Any] = [None]
        plan_reserve_now: list[Any] = [None]
        if plan is not None and not _hosted_alone(who.workload, requested):
            plan_routing = _plan_routing(plan, who.workload, requested, chosen)
            dispatched_by[0] = plan_routing
            hosted_after = None if (burst is None or plan_routing.hosted_after_s is None or "hosted" in kept) \
                else started + plan_routing.hosted_after_s
            if hosted_after is None:
                reserve = None

        # Whether the app asked for a stream: read once, and off the loop where the body is large —
        # a picture's, or speech carrying its voice's sample (D144, D319).
        asks_stream = (await asyncio.to_thread(engine.is_streaming, path, body)
                       if len(body) > _READ_OFF_LOOP_BYTES else engine.is_streaming(path, body))
        # What is learned from (D321) is an answer that came back whole — never a predict asking its
        # steps as they come (`progress`, the job runner's field, D262), though the router reads it as a
        # whole answer: its engine says it is there between steps, so its end may be the engine's — the
        # deadline the pool told it — which, learned as a run, would raise the next wait (D324).
        whole_said[0] = not asks_stream and not (facts.kind == PREDICT and facts.stream)

        # An answer kept for this session to this very request (D245): given again, and nothing asked
        # of any host. Kept and found only under the key the app sent and the session it named.
        slot: Optional[answers.Slot] = None
        cache = state.answers()
        token = _token(request)
        asked_cache = request.headers.get("x-gpm-cache")
        build = state.build_word(requested) if cache is not None else ""
        if (cache is not None and token and affinity.named(session_id) is not None and voice is None
                and not facts.read_as and answers.might(facts.kind, asked_cache)):
            # Never speech in a registered voice: deleted, its speech is kept nowhere (D269). Nor in
            # a voice the request carried: kept nowhere, nor is what is spoken in it (D319). Never
            # how a text is read (D280): an answer in JSON, kept nowhere beside the speech.
            cached = state.config.pool.answer_cache

            def read() -> tuple[Optional[answers.Slot], Optional[answers.Kept]]:
                # Whether it is one to keep, what it is, and what was kept for it: read once, and
                # off the loop where the body is large.
                if not answers.wanted(facts.kind, asked_cache, asks_stream,
                                      facts.kind == IMAGE and answers.seeded(content_type, body)):
                    return None, None
                digest = answers.fingerprint(path, content_type, body, requested, build, request.headers)
                if digest is None:
                    return None, None
                at = answers.slot(token, session_id, digest)
                kept_before = cache.get(at, cached.ttl_s)
                cache.sweep(cached.ttl_s, int(cached.max_mb * 1_000_000))  # once in a while, whatever was asked
                return at, kept_before

            slot, found = await asyncio.to_thread(read)
            if slot is not None:
                cache_said[0] = "miss" if found is None else "hit"
            if found is not None:
                await record("ok", reason="answer_cache", model_served=found.served_model,
                             runtime_class=found.runtime_class, status_code=200,
                             latency_ms=(time.monotonic() - started) * 1000)
                return Response(content=found.body, status_code=200, headers={
                    **found.headers, "X-GPM-Cache": "hit",
                    "X-GPM-Served-Model": found.served_model, "X-GPM-Host": found.host_id,
                    "X-GPM-Runtime-Class": found.runtime_class, "X-GPM-Wait-S": "0.000",
                    "X-GPM-Contract": CONTRACT_VERSION, "X-GPM-Delivery": "cache", "X-GPM-Attempts": "0"})

        async def keep(answer: bytes, answered: Assignment, its_headers: Mapping[str, str]) -> None:
            """An answer being given, kept for the session where it is one to keep: whole, a 200,
            within the largest kept, with the headers of its own that are given again with it.
            Written — off the loop — **before the answer ends**, so the app's very next request, the
            same one, is given it: an app that asks again at once never pays twice. Never a reason
            to fail; the sweep of what is old runs after, on nobody's time."""
            cached = state.config.pool.answer_cache
            if slot is None or cache is None or len(answer) > cached.max_entry_mb * 1_000_000:
                return
            said = {name.lower(): value for name, value in its_headers.items() if name.lower() in answers.KEPT_HEADERS}
            kept_answer = answers.Kept(body=answer, headers={"content-type": "application/octet-stream", **said},
                                       served_model=answered.variant.tag, host_id=answered.host.host_id,
                                       runtime_class=answered.variant.runtime_class)

            try:
                await asyncio.to_thread(cache.put, slot, kept_answer)
            except Exception:  # noqa: BLE001 — a cache that cannot write fails no answer
                return
            sweeping = asyncio.get_running_loop().run_in_executor(
                None, cache.sweep, cached.ttl_s, int(cached.max_mb * 1_000_000))
            sweeping.add_done_callback(lambda done: done.exception())

        # The host that last answered this session's model (D244), named by who asks: one app's
        # session is never another's, whatever the two call theirs.
        session_key = ((who.workload, who.app), affinity.named(session_id), requested)
        remembered = (state.affinity.host_for(session_key, state.config.pool.session_affinity_idle_s)
                      if state.config.pool.session_affinity and session_key[1] is not None else None)
        stayed: Optional[str] = None  # `kept`, `moved` or `new`, once a machine has taken the request
        need = Need(
            model=requested,
            hosted_after=hosted_after,
            reserve=reserve,
            wants_schema=facts.wants_schema,
            kind=facts.kind,
            inputs=facts.inputs,
            runtime_class_pin=request.headers.get("x-gpm-runtime-class"),
            prefer_host=remembered,
            # Only hosts whose engine serves this path (D93): a request on one engine's own API
            # would be a 404 on a host running the other, after the pool had called it eligible.
            engines=native | translated,
            workload=who.workload,
            # Only while the workload prepares: one that could always borrow would never need
            # sizing (D115).
            may_borrow=(plan_routing.may_borrow if plan_routing is not None else
                        workload_state == "preparing" and state.config.workloads.borrow_share > 0
                        and bool((getattr(state.registry.workloads.get(who.workload), "plan", None) or {}).get("may_borrow", True))
                        # A model served by hosted APIs alone never reaches a machine (D165).
                        and not _hosted_alone(who.workload, requested)),
            borrow_share=state.config.workloads.borrow_share,
            cap=_cap_of(who.workload, requested),
            borrow_kinds=plan_routing.borrow_kinds if plan_routing is not None else None,
            borrow_while_ready=plan_routing.borrow_while_ready if plan_routing is not None else False,
            order=plan_routing.order if plan_routing is not None else (),
            kept_off=kept,
            reserved=_reserved_for(who.workload) if who.workload is not None else (),
            no_burst=plan_routing.no_burst if plan_routing is not None else False,
            steady_kinds=_steady_kinds(who.workload, plan),
        )
        offered: tuple[tuple[str, float], ...] = ()
        if (plan is not None and plan.substitutes and may_substitute and not session_id
                and not _hosted_alone(who.workload, requested)):
            # A substitute model (S19, D202), opted into by the plan: never with session
            # consistency (D13), never where a rule in force keeps this request from it — judged
            # again on each look, as every rule is.
            offered = tuple((model, started + after) for model, after in plan.substitutes)
        substitute_workload = who.workload

        def substitutes_now() -> tuple[tuple[str, float], ...]:
            if not offered or not plan.rules:
                return offered
            from ..serving_plan import narrowing

            armed = state.registry.armed.get(substitute_workload, frozenset())
            return () if narrowing(plan, armed, *chosen).no_substitute else offered

        need = dataclasses.replace(need, substitutes=substitutes_now())
        if plan_routing is not None:
            # Asked again each time the request looks for a worker: a gap the supervisor opens
            # while it waits, or one that ends, reaches it too (S19).
            plan_workload = who.workload

            def again(current: Need) -> Need:
                routing = _plan_routing(plan, plan_workload, requested, chosen)
                dispatched_by[0] = routing
                after = None if (burst is None or routing.hosted_after_s is None or "hosted" in kept) \
                    else started + routing.hosted_after_s
                return dataclasses.replace(
                    current, hosted_after=after, reserve=burst_reserve if after is not None else None,
                    reserve_now=plan_reserve_now[0] if after is not None else None,
                    may_borrow=routing.may_borrow, borrow_kinds=routing.borrow_kinds,
                    borrow_while_ready=routing.borrow_while_ready, order=routing.order,
                    hosted_ids=routing.hosted_ids, hosted_order=routing.hosted_order,
                    reserved=_reserved_for(plan_workload), no_burst=routing.no_burst,
                    steady_kinds=_steady_kinds(plan_workload, plan), substitutes=substitutes_now(),
                    hosted_moments=tuple(started + w for w in routing.hosted_waits) if after is not None else ())

            need = dataclasses.replace(
                need, again=again, hosted_ids=plan_routing.hosted_ids, hosted_order=plan_routing.hosted_order,
                hosted_moments=tuple(started + w for w in plan_routing.hosted_waits) if hosted_after is not None else ())

            if burst is not None and "hosted" not in kept:
                # A plan's hosted sources each pay from their own budget, under the workload's one
                # hosted total (S19, §14.2): the first source of a role in force whose providers
                # include the host, whose wait is over (or none could serve it otherwise) and
                # whose budget and the total hold the worst case pays, and is the answer's route.
                total = plan.hosted_total(days_in_month())
                budgets_of = {s.budget_id: Budget.model_validate(s.budget) for s in plan.hosted_sources()}

                def reserve_now(host: Any, variant: Any, at_once: bool) -> Any:
                    price = state.price_of(variant.tag)
                    routing = dispatched_by[0]
                    if price is None or routing is None:
                        return None
                    moment = time.monotonic()
                    for role in routing.hosted_roles:
                        for source in (routing.plan or plan).role_hosted(role):
                            if not source.serves(host.host_id):
                                continue
                            if not at_once and moment < started + (source.after_s or 0.0):
                                continue
                            held = state.budgets.hold(
                                spender, budgets_of[source.budget_id],
                                # The most a request naming none may generate is what a translation
                                # writes for it: the largest of the sources' (`burst`'s, compiled).
                                _worst_case(price, body_size, asked_out or burst.reserve_max_tokens, facts,
                                            state.engine_of(host)),
                                budget_id=source.budget_id, total=total, route=f"{role}/{source.name}",
                                refused=refused_by, fits_at=fits_by)
                            if held is not None:
                                return held
                    return None

                plan_reserve_now[0] = reserve_now

                def burst_reserve(host: Any, variant: Any) -> Any:
                    return reserve_now(host, variant, False)

                if need.hosted_after is not None:
                    need = dataclasses.replace(need, reserve_now=reserve_now, reserve=burst_reserve)

        ruled = plan_routing.rules if plan_routing is not None else alone_rules
        # The rules in force that keep this request off every hosted source (S19, D200).
        ruled_off_hosted = bool(alone_rules) or (plan_routing is not None and bool(plan_routing.rules)
                                                  and not (plan_routing.plan or plan).hosted_sources())
        if kept or ruled_off_hosted:
            # Waiting cannot help a request whose options or rules remove every host it could ever
            # reach (D201): its workload's own in any state; the shared workload's of a kind it may
            # borrow now or, by its plan's stop-gap, later (a replacement gap); a hosted API where
            # it has a hosted burst. Said at once, naming the option or the rule.
            # Its own model, or a substitute it may be answered by (D202): reached by the same rules.
            answering = {requested, *(model for model, _ in need.substitutes)}

            def holds(h: Any) -> bool:
                return any(m in h.variants or m in h.literal_variants for m in answering)

            def removed(h: Any) -> bool:
                return ((h.hosted and ("hosted" in kept or ruled_off_hosted))
                        or (h.kind.startswith("rented") and "rented" in kept))

            def may_borrow_from(h: Any) -> bool:
                if who.workload is None or h.workload is not None or h.hosted:
                    return False
                if need.may_borrow and (need.borrow_kinds is None or h.kind in need.borrow_kinds):
                    return True
                if plan is None or not {"replacement", "scale_up"} & set(plan.during) or not plan.borrows():
                    return False
                spec = state.registry.workloads.get(who.workload)
                if not (getattr(spec, "plan", None) or {}).get("may_borrow", True) \
                        or state.config.workloads.borrow_share <= 0:
                    return False
                borrows = (plan_routing.plan if plan_routing is not None and plan_routing.plan is not None else plan).borrows()
                return "shared" in borrows or any(h.kind in HOST_KINDS[b] for b in borrows)

            reachable = [
                h for h in state.hosts if holds(h) and (
                    (h.hosted and burst is not None)
                    or (not h.hosted and h.workload == who.workload)
                    or (not h.hosted and h.workload is None and h.kind in _steady_kinds(who.workload, plan))
                    or may_borrow_from(h))
            ]
            if reachable and all(removed(h) for h in reachable):
                await record("rejected", status_code=503, reason="no_allowed_source")
                return _error(
                    503, "no_capacity", "no_allowed_source",
                    "; ".join([w for w in (why_kept_off(plan, sent_priority, sent_keep_on, chosen),
                                           ("the plan's rules in force: " + ", ".join(ruled)) if ruled else "") if w])
                    + f" leaves no source that serves {requested!r} here; waiting cannot help. Send other options, "
                    "or ask the operator",
                )

        request_deadline = _parse_deadline(request.headers.get("x-gpm-deadline"))
        if request_deadline is not None and request_deadline <= time.monotonic():
            await record("rejected", status_code=504, reason="deadline_exceeded")
            return _error(504, "deadline_exceeded", "deadline_exceeded", "the request's deadline had already passed")
        queue_deadline = started + state.config.pool.queue_timeout_s
        if request_deadline is not None:
            queue_deadline = min(queue_deadline, request_deadline)
        # How long the model may run (D314): its workload's limit for it — the pool's file for the
        # shared one — or, on a host whose entry for the model says, the host's (D321); from when an
        # engine is sent the request until its answer has all come back. And how long the router
        # waits for an answer that comes back whole: that limit, or what is learned of the model on
        # the host (D321). Both are the host's to say, so each attempt reads them once its host is
        # chosen. `X-GPM-Deadline` is neither: a deadline bounds the wait, never a run once sent.
        run_limit: Optional[float] = None
        wait: Optional[whole_answer.Wait] = None
        run_until: Optional[float] = None

        def past_its_limit(host_id: str) -> Response:
            whose = (f"host {host_id!r} sets for it (hosts[].models[].max_run_s)"
                     if wait is not None and wait.source == whole_answer.SET_ON_HOST
                     else f"workload {who.workload!r} sets" if who.workload is not None
                     else "the pool sets for its shared workload (pool.max_run_s)")
            return _error(
                504, "run_limit_exceeded", "run_limit_exceeded",
                f"{requested!r} ran past {run_limit:g} s, the longest one run of it may take as {whose}; "
                "its engine was stopped and it was not run again",
            )

        excluded: set[str] = set()
        assignment: Optional[Assignment] = None
        upstream: Optional[httpx.Response] = None
        wait_s = 0.0
        dispatched_at = started
        delivery = "stream"
        raw: Optional[AsyncIterator[bytes]] = None
        buffered: list[bytes] = []
        attempts = 0
        redispatched = 0
        #: What a hosted API last said when it would not take the request, and what it meant (D229);
        #: cleared when a later failure is the more recent cause. The answer of one that had no quota
        #: for the model, returned as it came where no other host can serve it.
        provider_said: Optional[dict[str, Any]] = None
        said_meaning: Optional[str] = None
        no_quota_answer: Optional[tuple[int, bytes, Any]] = None
        max_buffer_bytes = int(state.config.pool.delivery.max_buffer_mb * 1_000_000)

        while True:
            try:
                assignment = await _acquire(state, request, need, request_id, queue_deadline, frozenset(excluded))
                # The wait is the time to a worker, measured here — not after the engine has
                # answered, which for a non-streaming call includes the whole generation.
                wait_s = time.monotonic() - started
                stayed = None  # this attempt's own: a hosted API that takes a retry says nothing of it
                if state.config.pool.session_affinity and session_key[1] is not None and not assignment.host.hosted:
                    # Remembered as the session's host from now (D244), and said in the answer.
                    stayed = ("kept" if remembered == assignment.host.host_id else "moved" if remembered else "new")
                    state.affinity.served(session_key, assignment.host.host_id, state.config.pool.session_affinity_idle_s)
            except ClientGone:
                await record("cancelled", reason="client_disconnected", queue_wait_ms=(time.monotonic() - started) * 1000)
                return Response(status_code=499)
            except NoReadyHost:
                broke = _out_of_money_for(state, need)
                if broke is not None:
                    # A workload served by hosted APIs alone, every one of them out of money (D230).
                    await record("rejected", status_code=503, reason="provider_out_of_funds", host_id=broke["host"])
                    return _out_of_money(need, broke)
                if who.workload is not None:
                    await record("rejected", status_code=503, reason="workload_preparing")
                    return _no_capacity(
                        "workload_preparing",
                        f"workload {who.workload!r} has no host ready yet"
                        + ("" if need.may_borrow else ", and it may not borrow the shared hosts"),
                    )
                no_lease = await _no_lease(need)
                if no_lease is not None:
                    await record("rejected", status_code=503, reason="no_lease")
                    return _no_capacity("no_lease", no_lease)
                starting = _machine_starting(need)
                if starting is not None:
                    await record("rejected", status_code=503, reason="machine_starting")
                    return _no_capacity("machine_starting", starting)
                reason = _unready_reason(state)
                await record("rejected", status_code=503, reason=reason)
                return _no_capacity(reason, "no host is ready to serve this request" + _said_on(_waiting_words(state, need)))
            except NoEligibleHost:
                if need.inputs and state.refused_for_inputs_alone(need, frozenset(excluded)):
                    await record("rejected", status_code=400, reason="input_not_accepted")
                    return _error(
                        400, "bad_request", "input_not_accepted",
                        f"no host that holds {requested!r} takes {carried_words(need.inputs)}, by the catalog or by "
                        "what its engine reports, and none the pool could add would",
                    )
                no_lease = await _no_lease(need)
                if no_lease is not None:
                    await record("rejected", status_code=503, reason="no_lease")
                    return _no_capacity("no_lease", no_lease)
                if no_quota_answer is not None and said_meaning == "no_quota":
                    # No other host could serve it: the provider's own answer, as it said it.
                    status, said_body, said_upstream = no_quota_answer
                    await record("failed", status_code=status, reason="provider_no_quota", host_id=provider_said["host"])
                    return Response(content=said_body, status_code=status,
                                    headers={k: v for k, v in said_upstream.headers.items()
                                             if k.lower() not in _DROP_DOWNSTREAM and k.lower() != "retry-after"})
                broke = None if provider_said is not None else _out_of_money_for(state, need)
                if broke is not None:
                    # Every hosted API that could serve it is out of money: said, with its words,
                    # rather than "no host holds it" (D229's follow-up).
                    await record("rejected", status_code=503, reason="provider_out_of_funds", host_id=broke["host"])
                    return _out_of_money(need, broke)
                if provider_said is not None:
                    await record("rejected", status_code=503, reason=f"provider_{said_meaning}",
                                 host_id=provider_said["host"])
                    detail = (f"no other host could take it after the hosted API {provider_said['host']!r} answered "
                              f"{provider_said['status']}: {provider_said['message']}")
                    if said_meaning == "out_of_funds" and _only_broke_could_serve(state, need):
                        return _no_capacity("no_eligible_host", f"{detail}, which says its account is out of money; {_NO_WAIT_FOR_MONEY}",
                                            provider_said, final=True)
                    return _no_capacity("no_eligible_host", detail, provider_said)
                starting = _machine_starting(need)
                if starting is not None:
                    # Only a machine the pool rents could serve it, and none is ready: the shared
                    # lease rents one for it, counting this refusal as the asking (D315).
                    await record("rejected", status_code=503, reason="machine_starting")
                    return _no_capacity("machine_starting", starting)
                await record("rejected", status_code=503, reason="no_eligible_host")
                # Only where nothing else explains it: a host this request already failed on may be
                # the one that would serve it.
                coming = [] if excluded else _not_ready_on(state, need)
                # Where every such host's agent says its build waits for its engine's move, its words
                # alone; else the general words too (D367).
                waiting = _waiting_words(state, need, coming) if coming else {}
                return _no_capacity(
                    "no_eligible_host",
                    f"{need.model!r} is not ready yet on {', '.join(coming)}, which serve their other models "
                    "meanwhile" + ("" if waiting and set(waiting) == set(coming) else
                                   ": its build is still being fetched or loaded there, or failed — the host's "
                                   "status in the console says which") + _said_on(waiting) if coming else
                    _ineligible_detail(
                        path,
                        need.engines,
                        frozenset(host.engine for host in state.hosts if host.state is HostState.READY),
                        {name: candidate.inference_paths() for name, candidate in state.engines.items()},
                    ),
                )
            except BudgetSpent:
                limit = refused_by[-1] if refused_by else None
                await record("rejected", status_code=503, reason="hosted_budget_spent",
                             queue_wait_ms=(time.monotonic() - started) * 1000, budget_limit=limit)
                return _budget_spent(need, requested, limit, fits_by)
            except QueueTimeout:
                if request_deadline is not None and time.monotonic() >= request_deadline:
                    await record("rejected", status_code=504, reason="deadline_exceeded")
                    return _error(504, "deadline_exceeded", "deadline_exceeded", "the request's deadline passed while queued")
                if provider_said is not None:
                    # A hosted API refused it and nothing else took the request: the app is told what
                    # the provider said, not only that the pool waited.
                    await record("rejected", status_code=503, reason=f"provider_{said_meaning}",
                                 host_id=provider_said["host"], queue_wait_ms=(time.monotonic() - started) * 1000)
                    return _no_capacity(
                        "queue_timeout",
                        f"no worker was free past the queue limit; the hosted API {provider_said['host']!r} last "
                        f"answered {provider_said['status']}: {provider_said['message']}", provider_said)
                await record("rejected", status_code=503, reason="queue_timeout", queue_wait_ms=(time.monotonic() - started) * 1000)
                return _no_capacity("queue_timeout", "every eligible worker stayed busy past the queue limit")

            assignment.host.last_request_at = time.time()
            logged["route"] = (f"substitute/{assignment.substituted_model}" if assignment.substituted_for is not None
                               else assignment.hold.route if assignment.hold is not None and assignment.hold.route
                               else _route_for(assignment.host, need, plan, dispatched_by[0]))
            logged["budget"] = assignment.hold.budget_id or None if assignment.hold is not None else None
            concurrency = assignment.concurrency
            model_concurrency = assignment.model_concurrency
            host_engine = state.engine_of(assignment.host)
            translation = None
            send_path, send_body, send_type = path, body, content_type
            if path not in host_engine.inference_paths():
                # A host that does not speak the request's format: translated on the way in, and
                # its answer on the way out (S12). Checked before the host was chosen.
                own = getattr(host_engine, "translation", None)
                translation = (own(path, assignment.variant.tag, lenient=lenient, default_max_tokens=default_max,
                                   stream=asks_stream)
                               if own is not None else translate.Translation(path, lenient=lenient,
                                                                             default_max_tokens=default_max))
                if voice is not None:
                    # The opened sample, handed to the speech build's translation alone (D269).
                    translation.speaks_in(voice.sample, voice.transcript)
                if isinstance(translation, (translate.EnhanceTranslation, translate.CutoutTranslation)):
                    # The form is carried by its own Content-Type, its boundary in it (D358, D386).
                    translation.content_type = content_type
                elif isinstance(translation, (translate.Translation, translate.SoundTranslation)):
                    # The steps the build's entry draws at where the request names none (D327):
                    # this build's own, so a request sent again to another build draws at that one's.
                    translation.default_steps = state.steps_of(assignment.variant.tag)
                    if isinstance(translation, translate.SoundTranslation):
                        # The length a sound naming none is made at: the pool's (D346).
                        translation.default_seconds = state.config.pool.sounds.default_seconds
                source = body
                if own is not None and state.thinking_of(assignment.variant.tag) == "off":
                    # The build's default, said in the app's format where the app said nothing
                    # (D187): the engine's translation carries it (D232).
                    source = with_thinking("openai-api", path, body, "off")
                try:
                    # A request with pictures in it may be tens of megabytes, and a voice's sample is
                    # encoded with it: off the loop (D144).
                    send_body = (await asyncio.to_thread(translation.request, source)
                                 if len(source) > _READ_OFF_LOOP_BYTES or voice is not None
                                 else translation.request(source))
                except (translate.Unsupported, ValueError, TypeError, AttributeError) as exc:
                    await free(assignment, cost=0.0)
                    await record("rejected", status_code=400, reason="unsupported_feature")
                    return _error(400, "bad_request", "unsupported_feature",
                                  f"the request could not be carried to the other API format: {exc}")
                send_path, send_type = translation.target_path, "application/json"
            elif voice is not None:
                await free(assignment, cost=0.0)  # never reached: such a request goes to no native host
                await record("rejected", status_code=400, reason="voice_local_only")
                return _error(400, "bad_request", "voice_local_only",
                              "a registered voice, or one sent with the request, is spoken only by a build on the "
                              "pool's own machines")
            elif facts.read_as:
                await free(assignment, cost=0.0)  # never reached: such a request goes to no native host
                await record("rejected", status_code=400, reason="unsupported_feature")
                return _error(400, "bad_request", "unsupported_feature",
                              "how a text is read aloud is asked of a build on the pool's own machines alone")
            thinking = state.thinking_of(assignment.variant.tag)
            if thinking is not None and translation is not None and says_thinking(path, body):
                thinking = None  # the app said, in the format it sent; a dropped field still counts
            rewrite = (host_engine, send_path, send_type, send_body, assignment.variant.tag, thinking)
            if len(send_body) > _READ_OFF_LOOP_BYTES:
                forwarded_type, forwarded = await asyncio.to_thread(_prepared, *rewrite)
            else:
                forwarded_type, forwarded = _prepared(*rewrite)
            hosted = assignment.host.hosted
            app_asked_usage = True
            upstream_path = send_path
            if hosted:
                # The provider's path under its own base URL; a stream asked for its usage, which
                # the budget is settled from (D164, D166).
                upstream_path = host_engine.upstream_path(send_path, _provider_paths(state, assignment.host))
                if facts.kind not in (IMAGE, SPEECH) and host_engine.is_streaming(send_path, forwarded):
                    forwarded, app_asked_usage = host_engine.ask_for_usage(forwarded_type or send_type, forwarded)
                if translation is not None:
                    app_asked_usage = True  # the translation reads the usage, and says it in the app's format
                prepare = getattr(host_engine, "prepare", None)
                if prepare is not None:
                    # The prompt cache asked for, where the provider caches only when asked (S12);
                    # the output limit named as OpenAI's own API requires (D381). A body with
                    # pictures in it is read off the loop (D144).
                    host_config = state.registry.host_config(assignment.host.host_id)
                    forwarded = (await asyncio.to_thread(prepare, send_path, forwarded, host_config)
                                 if len(forwarded) > _READ_OFF_LOOP_BYTES
                                 else prepare(send_path, forwarded, host_config))
            headers = _upstream_headers(request)
            if translation is not None:
                # Headers of the app's format mean nothing to a host of the other.
                headers = {k: v for k, v in headers.items() if not k.lower().startswith("anthropic-")}
            add_headers = getattr(host_engine, "request_headers", None)
            if add_headers is not None:
                headers = add_headers(headers)
            if forwarded_type:
                headers["content-type"] = forwarded_type
            run_limit, wait = state.limits_on(who.workload, requested, assignment.host, assignment.variant.tag)
            if not hosted:
                # The build chosen, named for the machine's router in front of several engine
                # processes, so it routes an upload without reading it (D144). An app's own
                # X-GPM-* headers never reach a host, so this one is always the pool's — and it
                # never goes to a provider.
                headers["x-gpm-model"] = assignment.variant.tag
                # How long it may run there: the router's own end, by the rule its wait is read by,
                # and a little more (D324). An engine with a deadline of its own takes this in its
                # place, so a run the pool waits for as long as its model on this host needs is not
                # ended sooner there. The pool's, as the one above — never a provider's.
                headers[videos.RUN_LIMIT_HEADER] = _engine_run_limit(run_limit, wait, asks_stream)
            timeout: Any = httpx.USE_CLIENT_DEFAULT
            if not asks_stream:
                # An answer that comes back whole sends nothing until it is done: the read waits as
                # long as its wait on this host (D321). A limit set is the run's own end — a little
                # past it here, so the limit's own answer is the one given (D314). A stream keeps the
                # client's read time: the longest it may stay silent, never a total.
                held_to = assignment.host.client.timeout
                timeout = httpx.Timeout(
                    connect=held_to.connect, write=held_to.write, pool=held_to.pool,
                    read=run_limit + _PAST_THE_RUN_LIMIT_S if run_limit is not None else wait.seconds)
            upstream_request = assignment.host.client.build_request("POST", upstream_path, content=forwarded,
                                                                    headers=headers, timeout=timeout)
            # Latency runs from the moment the engine is asked. For a non-streaming call the
            # headers arrive only after the whole generation, so measuring from after `send`
            # would report a 46-second answer as under a millisecond (seen live).
            dispatched_at = time.monotonic()
            # Each run is measured from when its engine is sent it: one run again elsewhere, its
            # first host lost before any of it reached the app, has its own (D314).
            run_until = None if run_limit is None else dispatched_at + run_limit
            attempts += 1
            try:
                upstream = await _unless_gone(request, assignment.host.client.send(upstream_request, stream=True),
                                              run_until)
            except ClientGone:
                # Gone while the engine worked on a whole answer: closing the upstream request
                # stops the generation, and the worker is free now rather than when it ends.
                with anyio.CancelScope(shield=True):
                    await free(assignment, cost=None)
                    await record("cancelled", reason="client_disconnected", host_id=assignment.host.host_id,
                                 queue_wait_ms=wait_s * 1000)
                return Response(status_code=499)
            except RunLimitPassed:
                # Past its model's limit before its answer began (D314): ended as a caller that goes
                # ends it — the engine sees its connection close and stops within its step (D312) —
                # answered, and not run again elsewhere: it would take as long again.
                with anyio.CancelScope(shield=True):
                    await free(assignment, cost=None)
                    await record("failed", status_code=504, reason="run_limit_exceeded",
                                 host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                                 runtime_class=assignment.variant.runtime_class, queue_wait_ms=wait_s * 1000,
                                 latency_ms=(time.monotonic() - dispatched_at) * 1000)
                return past_its_limit(assignment.host.host_id)
            except httpx.ReadTimeout:
                # The whole request was sent and the engine was still working when the read time
                # ran out — long work, not a dead host (D144). Running it again elsewhere would
                # take as long again, so it is answered, not re-run, and not counted as a failure.
                # Which wait ran out is said: a whole answer's, and where it came from (D321), or
                # the silence a stream's first byte may take.
                host_id = assignment.host.host_id
                if asks_stream:
                    said = (f"the engine sent nothing for {state.config.pool.upstream_read_timeout_s:g} s, the longest "
                            "it may stay silent (pool.upstream_read_timeout_s)")
                else:
                    said = (f"{assignment.variant.tag!r} on {host_id!r} did not answer within {timeout.read:g} s, "
                            f"the wait for its whole answer there — {wait.words(requested, host_id, who.workload)}")
                with anyio.CancelScope(shield=True):
                    await free(assignment, cost=None)
                    await record("failed", status_code=504, reason="generation_timeout", host_id=host_id,
                                 model_served=assignment.variant.tag, queue_wait_ms=wait_s * 1000,
                                 latency_ms=(time.monotonic() - dispatched_at) * 1000,
                                 detail=None if asks_stream else wait.short())
                return _error(
                    504, "generation_timeout", "generation_timeout",
                    f"{said}; it was not run again — split long work into shorter requests",
                )
            except httpx.HTTPError as exc:
                # Failed before the first response byte: retry once, on the next eligible host
                # in priority order. Never for "no capacity" (docs/spec/app-contract.md §5).
                host_id = assignment.host.host_id
                assignment.host.failures += 1
                await free(assignment, cost=0.0)
                provider_said = said_meaning = no_quota_answer = None  # the more recent cause
                log.warning("host %s failed before first byte: %s", host_id, exc)
                excluded.add(host_id)
                state.affinity.forget(session_key, host_id)  # it failed this session: its host no longer (D244)
                if len(excluded) > 1:
                    await record("failed", status_code=503, reason="hosts_unreachable", host_id=host_id)
                    return _no_capacity("hosts_unreachable", f"two hosts failed before answering: {exc}")
                continue

            if hosted and upstream.status_code >= 400:
                # What the provider's refusal means (D164): busy — another host, after its
                # `retry-after`; out of money — never this host again in this router, never
                # retried as busy; otherwise the request's own, returned as the provider said it.
                said = await upstream.aread()
                await upstream.aclose()
                meaning = host_engine.refusal(upstream.status_code, said)
                if meaning == "no_quota":
                    # This key may never use this model as it stands (D229): not worth waiting for,
                    # and not the host's end — tried elsewhere, and the provider's own answer is the
                    # app's where nothing else can serve it.
                    host = assignment.host
                    provider_said = {"host": host.host_id, "status": upstream.status_code,
                                     "message": provider_words(said)}
                    said_meaning = meaning
                    no_quota_answer = (upstream.status_code, said, upstream)
                    await free(assignment, cost=0.0)
                    excluded.add(host.host_id)
                    state.affinity.forget(session_key, host.host_id)  # it failed this session: its host no longer (D244)
                    await record("redispatched", host_id=host.host_id, model_served=assignment.variant.tag,
                                 status_code=upstream.status_code, reason="provider_no_quota",
                                 queue_wait_ms=wait_s * 1000, cost_usd=0.0)
                    continue
                if meaning in ("busy", "out_of_funds"):
                    host = assignment.host
                    provider_said = {"host": host.host_id, "status": upstream.status_code,
                                     "message": provider_words(said)}
                    said_meaning = meaning
                    if meaning == "busy":
                        host.cooling_until = time.monotonic() + _retry_after(upstream.headers)
                    else:
                        host.out_of_funds = said[:300].decode("utf-8", "replace")
                        host.out_of_funds_at = time.time()
                        host.out_of_funds_by_balance = False  # the provider's own word now (D188)
                        log.warning("hosted API %s is out of money: %s", host.host_id, host.out_of_funds)
                    await free(assignment, cost=0.0)
                    if meaning == "out_of_funds":
                        excluded.add(host.host_id)
                        state.affinity.forget(session_key, host.host_id)  # it failed this session: its host no longer (D244)
                    await record("redispatched", host_id=host.host_id, model_served=assignment.variant.tag,
                                 status_code=upstream.status_code, reason=f"provider_{meaning}",
                                 queue_wait_ms=wait_s * 1000, cost_usd=0.0)
                    continue
                if meaning == "content_refused" and facts.kind == IMAGE:
                    # Its safety system would not make it (D383): the request's own, and final — not
                    # tried on another host or model, and nothing held against this one. Said in the
                    # pool's words, the provider's beside them. Nothing was made, nothing charged.
                    moderated = content_refusal.from_openai(said) or content_refusal.ContentRefusal(
                        code=content_refusal.REASON, message=provider_words(said))
                    await free(assignment, cost=0.0)
                    await record("rejected", host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                                 status_code=content_refusal.STATUS, reason=content_refusal.REASON,
                                 queue_wait_ms=wait_s * 1000, latency_ms=(time.monotonic() - dispatched_at) * 1000,
                                 cost_usd=0.0)
                    return _content_refused(moderated, assignment, upstream.status_code, 0.0)
                await free(assignment, cost=0.0)
                await record("failed", host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                             status_code=upstream.status_code, reason="provider_refused",
                             queue_wait_ms=wait_s * 1000, latency_ms=(time.monotonic() - dispatched_at) * 1000,
                             cost_usd=0.0)
                return Response(content=translation.error(said) if translation is not None else said,
                                status_code=upstream.status_code,
                                headers=_downstream_headers(upstream, assignment, wait_s, "stream", attempts,
                                                            translation=translation, route=logged["route"], affinity=stayed))

            delivery = _delivery_for(state, assignment.host.kind, request)
            if hosted:
                # A whole answer is held, so its cost is said with it; a stream goes as it comes,
                # its cost settled when it ends (D165).
                delivery = "stream" if asks_stream else "buffered"
            if facts.kind in (SOUND, ENHANCE, CUTOUT):
                # A sound is held whole (D346): what its build says of it — its length,
                # rate and seed — is said in the answer's headers, which go before its bytes. A
                # cleaned recording too (D358): its length, rate and one channel; and a cutout
                # (D386): its PNG, and the picture's width and height.
                delivery = "buffered"
            if delivery != "buffered" or upstream.status_code >= 400:
                # Streamed as the engine generates it, which is also how an error answer goes
                # back: there is nothing to gain by holding a 4xx the engine already decided.
                delivery = "stream"
                break

            # Held until whole (D62). Until the first byte reaches the client, a host lost
            # mid-generation costs a re-run rather than a broken stream.
            buffered = []
            raw = upstream.aiter_raw()

            # A picture answer is held whole up to its own limit (S21): its pictures are counted
            # for its cost, and any given by link fetched into it. A sound is held to the same limit
            # (D346): what its build says of it goes in headers, sent before its bytes.
            most_held = (int(state.config.pool.delivery.max_picture_mb * 1_000_000)
                         if facts.kind in (IMAGE, SOUND, ENHANCE, CUTOUT)
                         else max_buffer_bytes)

            async def fill(raw: Any = raw, buffered: list = buffered, most_held: int = most_held) -> bool:
                """Hold the answer until whole; True where it outgrew the pool's limit."""
                size = 0
                async for chunk in raw:
                    buffered.append(chunk)
                    size += len(chunk)
                    if size > most_held:
                        # Bigger than the pool will hold: stream the rest rather than fail it.
                        return True
                return False

            try:
                overflowed = await _unless_gone(request, fill(), run_until)
            except (asyncio.CancelledError, ClientGone) as gone:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    await free(assignment, cost=None)
                    await record("cancelled", reason="client_disconnected", host_id=assignment.host.host_id,
                                 queue_wait_ms=wait_s * 1000)
                if isinstance(gone, ClientGone):
                    return Response(status_code=499)
                raise
            except RunLimitPassed:
                # Past its limit while held (D314): nothing has reached the app, so it is answered
                # whole — and not run again, as a host lost here would be: it would take as long again.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    await free(assignment, cost=None)
                    await record("failed", status_code=504, reason="run_limit_exceeded",
                                 host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                                 runtime_class=assignment.variant.runtime_class, queue_wait_ms=wait_s * 1000,
                                 latency_ms=(time.monotonic() - dispatched_at) * 1000)
                return past_its_limit(assignment.host.host_id)
            except Exception as exc:  # noqa: BLE001 — every upstream failure means the same here
                host_id = assignment.host.host_id
                assignment.host.failures += 1
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    await free(assignment, cost=None)
                log.warning("host %s failed while buffering: %s", host_id, exc)
                provider_said = said_meaning = no_quota_answer = None  # the more recent cause
                excluded.add(host_id)
                state.affinity.forget(session_key, host_id)  # it failed this session: its host no longer (D244)
                await record(
                    "redispatched", host_id=host_id, worker_id=assignment.worker.worker_id,
                    model_served=assignment.variant.tag, runtime_class=assignment.variant.runtime_class,
                    queue_wait_ms=wait_s * 1000, latency_ms=(time.monotonic() - dispatched_at) * 1000,
                    reason="upstream_lost_while_buffering",
                )
                if redispatched >= state.config.pool.delivery.max_redispatch or (
                    request_deadline is not None and time.monotonic() >= request_deadline
                ):
                    await record("failed", status_code=503, reason="host_lost", host_id=host_id)
                    return _no_capacity(
                        "host_lost",
                        "the host serving this request was lost before any of it reached you; "
                        "nothing partial was sent",
                    )
                redispatched += 1
                # The client has received nothing, so the pool runs it again itself.
                queue_deadline = time.monotonic() + state.config.pool.queue_timeout_s
                if request_deadline is not None:
                    queue_deadline = min(queue_deadline, request_deadline)
                continue

            if overflowed and facts.kind in (SOUND, ENHANCE, CUTOUT):
                # A sound is answered whole or not at all (D346): streamed on, the app would
                # be sent its build's own answer with none of what is said of the sound. Said, not run again.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    await free(assignment, cost=0.0)
                    await record("failed", status_code=502, reason="answer_too_large",
                                 host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                                 runtime_class=assignment.variant.runtime_class, queue_wait_ms=wait_s * 1000,
                                 latency_ms=(time.monotonic() - dispatched_at) * 1000)
                what = {ENHANCE: "the cleaned recording", CUTOUT: "the cut-out picture"}.get(facts.kind, "the sound")
                ask = "send a smaller picture" if facts.kind == CUTOUT else "ask a shorter one, or a compressed format"
                return _error(502, "bad_gateway", "answer_too_large",
                              f"{what} is larger than this pool holds whole (delivery.max_picture_mb): {ask}")
            if overflowed:
                delivery = "stream-after-overflow"
            break

        assert assignment is not None and upstream is not None
        held = assignment
        prefix = b"".join(buffered)
        rest = raw if prefix else upstream.aiter_raw()
        if run_until is not None:
            # A stream runs to its limit too (D314): cut there, its engine's request ended.
            rest = _within(rest, run_until)

        if delivery == "buffered":
            # Whole, and byte-identical to what the engine sent: the frames are the engine's
            # own, in order, so a client that asked for a stream still parses a stream.
            blocked: Optional[content_refusal.ContentRefusal] = None
            read_refusal = getattr(translation, "content_refusal", None) if facts.kind == IMAGE else None
            if read_refusal is not None and upstream.status_code < 400:
                # A picture answer with none in it, for what was asked or made (D383): answered as
                # the pool's `422`, charged what the provider says it cost, as any answer is.
                blocked = (await asyncio.to_thread(read_refusal, prefix) if len(prefix) > _READ_OFF_LOOP_BYTES
                           else read_refusal(prefix))
            held.host.requests_served += 1
            cost_header: Optional[str] = None
            charged: dict[str, Any] = {}
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
                # Counted from what the host sent, before any translation back (S12).
                reader, read_path = (host_engine, send_path) if translation is not None else (engine, path)
                tokens_out, generate_ms = reader.usage(read_path, prefix[-_USAGE_TAIL_BYTES:])
                if held.hold is not None:
                    # A picture answer may be tens of megabytes: read in a worker thread (D144).
                    charged = (await asyncio.to_thread(_charge, state, held, prefix, send_path, facts, blocked is not None)
                               if len(prefix) > _READ_OFF_LOOP_BYTES
                               else _charge(state, held, prefix, send_path, facts, blocked is not None))
                    cost_header = f"X-GPM-Cost-USD={charged['cost_usd']:.6f}"
                await free(held, cost=charged.get("cost_usd") if held.hold is not None else 0.0)
                if blocked is not None:
                    await record("rejected", host_id=held.host.host_id, worker_id=held.worker.worker_id,
                                 model_served=held.variant.tag, runtime_class=held.variant.runtime_class,
                                 queue_wait_ms=wait_s * 1000, latency_ms=(time.monotonic() - dispatched_at) * 1000,
                                 status_code=content_refusal.STATUS, reason=content_refusal.REASON,
                                 borrowed=held.borrowed, **charged)
                else:
                    await record(
                        "ok",
                        host_id=held.host.host_id,
                        worker_id=held.worker.worker_id,
                        model_served=held.variant.tag,
                        runtime_class=held.variant.runtime_class,
                        queue_wait_ms=wait_s * 1000,
                        latency_ms=(time.monotonic() - dispatched_at) * 1000,
                        status_code=upstream.status_code,
                        tokens_out=tokens_out,
                        generate_ms=generate_ms,
                        borrowed=held.borrowed,
                        concurrency=concurrency,
                        model_concurrency=model_concurrency,
                        **charged,
                    )
            if blocked is not None:
                return _content_refused(blocked, held, upstream.status_code,
                                        charged.get("cost_usd") if held.hold is not None else 0.0)
            content = prefix
            links_left: Optional[str] = None
            if translation is not None:
                try:
                    carry = translation.response if upstream.status_code < 400 else translation.error
                    # A large answer — a picture, a sound, a cleaned recording, a cut-out picture,
                    # base64 in JSON — is read and decoded off the event loop, as a large body is.
                    content = (await asyncio.to_thread(carry, prefix) if len(prefix) > _READ_OFF_LOOP_BYTES
                               else carry(prefix))
                except (ValueError, TypeError, AttributeError):
                    # A build's answer the translation could not read: said, not passed on raw.
                    return _error(502, "bad_gateway", "untranslatable_answer",
                                  "the host's answer could not be carried back to the format asked in")
            elif facts.kind == IMAGE and held.host.hosted and upstream.status_code < 400:
                # Pictures given by link are fetched and put inside the answer (S21).
                content, links_left = await picture_links.inline_pictures(state.link_client, prefix)
            headers = _downstream_headers(upstream, assignment, wait_s, delivery, attempts, cost_header,
                                          translation=translation, route=logged["route"], affinity=stayed)
            if content is not prefix:
                headers.pop("content-length", None)
                headers.pop("Content-Length", None)
            if links_left is not None:
                headers["X-GPM-Picture-Links"] = links_left[:500]
            if slot is not None:
                headers["X-GPM-Cache"] = "miss"
                if upstream.status_code == 200 and links_left is None:
                    await keep(bytes(content), assignment, headers)
            return Response(content=content, status_code=upstream.status_code, headers=headers)

        strip = _UsageFrameFilter(state.engine_of(held.host).is_usage_frame) if (
            held.host.hosted and not app_asked_usage) else None

        # A translated stream is rewritten frame by frame as it comes; a translated whole answer
        # (one that outgrew the buffer, or an error) is translated once it is whole (S12).
        rewriter = translation.stream() if (translation is not None and upstream.status_code < 400
                                            and asks_stream) else None
        whole: Optional[bytearray] = bytearray() if (translation is not None and rewriter is None) else None
        # An engine's refusal, read for the request log's code and figures (D261): a few kilobytes.
        refusal_body: Optional[bytearray] = bytearray() if upstream.status_code >= 400 else None

        # A streamed chat answer a budget held for says what it cost in its last chunk (D372):
        # set as the stream ends well, read once it has.
        costed = _CostAtTheEnd() if (held.hold is not None and asks_stream and path == translate.CHAT_PATH
                                     and upstream.status_code == 200 and whole is None) else None
        settled: list[Optional[float]] = [None]

        async def stream() -> AsyncIterator[bytes]:
            outcome = "ok"
            # The counts live in the final frame, so a few kilobytes of tail is all it takes —
            # and nothing of what was generated is kept beyond the moment it is read (D67). The
            # head too: a stream of Anthropic's format says its input counts first.
            tail = bytearray()
            head = bytearray()
            try:
                for chunk in ([prefix] if prefix else []):
                    # What was buffered before the response outgrew the pool's limit; the rest
                    # continues from the same iterator, never a second pass over the stream.
                    head.extend(chunk[:_USAGE_TAIL_BYTES])
                    tail.extend(chunk)
                    del tail[:-_USAGE_TAIL_BYTES]
                    if refusal_body is not None:
                        refusal_body.extend(chunk[:_REFUSAL_BYTES + 1 - len(refusal_body)])
                    if whole is not None:
                        whole.extend(chunk)
                    elif rewriter is not None:
                        yield rewriter.feed(chunk)
                    else:
                        yield chunk
                async for chunk in rest:
                    if len(head) < _USAGE_TAIL_BYTES:
                        head.extend(chunk[:_USAGE_TAIL_BYTES - len(head)])
                    tail.extend(chunk)
                    del tail[:-_USAGE_TAIL_BYTES]
                    if refusal_body is not None and len(refusal_body) <= _REFUSAL_BYTES:
                        refusal_body.extend(chunk[:_REFUSAL_BYTES + 1 - len(refusal_body)])
                    if whole is not None:
                        whole.extend(chunk)
                    elif rewriter is not None:
                        rewritten = rewriter.feed(chunk)
                        if rewritten:
                            yield rewritten
                    elif strip is None:
                        yield chunk
                    else:
                        # The usage chunk the pool asked a provider for, removed where the app
                        # did not ask for it itself (D166); every other frame passes as it was.
                        passed = strip.feed(chunk)
                        if passed:
                            yield passed
                if strip is not None:
                    left = strip.flush()
                    if left:
                        yield left
                if rewriter is not None:
                    left = rewriter.finish_stream()
                    if left:
                        yield left
                    if getattr(rewriter, "errored", False):
                        outcome = "stream_error"  # the provider's error, passed on (D232)
                if whole is not None and translation is not None:
                    yield (translation.response(bytes(whole)) if upstream.status_code < 400
                           else translation.error(bytes(whole)))
            except asyncio.CancelledError:
                outcome = "cancelled"
                raise
            except RunLimitPassed:
                # Past its model's limit mid-stream (D314): the app's connection is closed before the
                # stream's own end — as a host lost mid-stream leaves it — and the engine's request
                # ended below. Not the host's failure.
                outcome = "run_limit"
                raise
            except Exception:
                outcome = "stream_error"
                raise
            finally:
                if outcome == "ok":
                    held.host.requests_served += 1
                elif outcome != "run_limit":
                    held.host.failures += 1
                # The client may already be gone; closing the upstream request frees the
                # worker and stops work nobody is listening to.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    # Head and tail may overlap on a short answer; counts read each field once.
                    counted = bytes(head) + b"\n\n" + bytes(tail)
                    final = getattr(rewriter, "final_tail", None)
                    if final is not None:
                        # A translation that read the stream's events whole says its last count
                        # itself (D231): a final frame larger than the tail is never misread.
                        counted = final()
                    reader, read_path = (host_engine, send_path) if translation is not None else (engine, path)
                    tokens_out, generate_ms = reader.usage(read_path, counted)
                    charged: dict[str, Any] = {}
                    if held.hold is not None:
                        # A stream cut before its usage came is charged what was held for it.
                        charged = _charge(state, held, counted, send_path, facts)
                    await free(held, cost=charged.get("cost_usd") if held.hold is not None else 0.0)
                    if outcome == "ok" and held.hold is not None:
                        settled[0] = charged.get("cost_usd")
                    said = engine_refusal(upstream.status_code, bytes(refusal_body)) if refusal_body is not None else {}
                    if outcome == "run_limit":
                        said = {"reason": "run_limit_exceeded"}
                    await record(
                        "failed" if outcome == "run_limit" else outcome,
                        host_id=held.host.host_id,
                        worker_id=held.worker.worker_id,
                        model_served=held.variant.tag,
                        runtime_class=held.variant.runtime_class,
                        queue_wait_ms=wait_s * 1000,
                        latency_ms=(time.monotonic() - dispatched_at) * 1000,
                        status_code=upstream.status_code,
                        tokens_out=tokens_out,
                        generate_ms=generate_ms,
                        borrowed=held.borrowed,
                        concurrency=concurrency,
                        model_concurrency=model_concurrency,
                        **charged,
                        **said,
                    )

        # Ahead of a stream only the most it may cost can be said; what it cost is in the request
        # log and the budget once it ends (D165) — and, for a chat answer, in its last chunk.
        most = f"X-GPM-Cost-Max-USD={held.hold.amount:.6f}" if held.hold is not None else None
        passed_on = _downstream_headers(upstream, assignment, wait_s, delivery, attempts, most,
                                        translation=translation, route=logged["route"], affinity=stayed)

        async def kept_as_it_passes() -> AsyncIterator[bytes]:
            """The answer as the app is sent it, kept once it has all passed and ended well (D245):
            never one cut short, and never more held than the largest answer kept."""
            most_kept = int(state.config.pool.answer_cache.max_entry_mb * 1_000_000)
            passing: Optional[bytearray] = bytearray()
            async for chunk in stream():
                if passing is not None:
                    if len(passing) + len(chunk) > most_kept:
                        passing = None  # larger than is kept: let go at once, and passed on as ever
                    else:
                        passing.extend(chunk)
                yield chunk
            if passing is not None:
                await keep(bytes(passing), assignment, passed_on)

        storing = slot is not None and upstream.status_code == 200
        if slot is not None:
            passed_on["X-GPM-Cache"] = "miss"
        body_out = kept_as_it_passes() if storing else stream()
        # A stream kept to be answered again is kept as it was before the cost: a hit costs nothing.
        return StreamingResponse(_with_its_cost(body_out, costed, settled) if costed is not None else body_out,
                                 status_code=upstream.status_code, headers=passed_on)

    return app
