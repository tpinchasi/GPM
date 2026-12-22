"""The pool transport: an httpx transport that waits and retries for capacity by default.

This is the SDK's core (docs/spec/app-contract.md §4) — a drop-in `httpx.BaseTransport` /
`httpx.AsyncBaseTransport`, so the retry behaviour sits underneath whatever client library an
app already uses, with no call-site changes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import re
import ssl
import time
from typing import Any, Optional

import httpx

from .errors import (
    ClientRefInUse,
    ContentRefused,
    PoolAuthError,
    PoolRequestError,
    PoolStreamInterrupted,
    PoolUnavailable,
)
from .localcache import STREAMED, LocalAnswers
from .retry import RetryPolicy

#: 503 reasons that no wait will change: the workload has ended (app contract §3); the request's
#: options leave it no source (D201).
FINAL_503 = frozenset({"workload_ended", "no_allowed_source"})

#: A request's extension that asks it be sent once, never waited for or retried: the SDK's own look
#: at the pool's status before an answer (D321), which must never add a wait of its own to the call's.
ONCE = "gpm_once"

#: A request's extension bounding the whole of it — its waits, its retries and each attempt's own
#: time — to this many seconds from when it is handed over: a look at a video job never outlasts
#: the deadline its caller gave by more than one short attempt (D325).
WITHIN = "gpm_within_s"

#: The least time an attempt under `WITHIN` is given — the one made as the bound runs out included,
#: so that a last look at the deadline is a look, not a timeout by construction.
ATTEMPT_FLOOR_S = 2.0

#: A request's extension asking it be sent again only where it never reached the pool — its
#: connection refused or never made — or the pool answered `503`, which takes nothing: one that
#: leaves something behind, a video job's start (D325), must never be done twice.
UNSENT_ONLY = "gpm_resend_unsent_only"

#: Transport errors raised before any of a request was written: it never reached the pool.
_NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


def _refuse_untrusted(exc: BaseException) -> None:
    """A pool whose certificate this client does not trust is said at once, never waited for:
    no wait makes it trusted, and a wrong CA file would otherwise read as a pool that is down
    for the whole of `max_wait_s`."""
    seen: BaseException | None = exc
    met: set[int] = set()
    while seen is not None and id(seen) not in met:
        met.add(id(seen))
        if isinstance(seen, ssl.SSLCertVerificationError):
            raise PoolUnavailable(
                reason="certificate_untrusted",
                detail=f"the pool's certificate is not trusted ({seen.verify_message or seen}): give the CA "
                       "file that signed it — verify='/path/to/ca.pem', or GPM_CA_FILE",
            ) from exc
        seen = seen.__cause__ or seen.__context__


def _policy_for(policy: RetryPolicy, request: httpx.Request) -> RetryPolicy:
    if request.extensions.get(ONCE):
        return dataclasses.replace(policy, max_wait_s=0.0)
    within = request.extensions.get(WITHIN)
    if within is not None and (policy.max_wait_s is None or within < policy.max_wait_s):
        return dataclasses.replace(policy, max_wait_s=max(0.0, float(within)))
    return policy


def _until(request: httpx.Request, start: float) -> Optional[float]:
    """When a request under `WITHIN` must be done by — its own bound, not the policy's `max_wait`,
    which bounds waiting for capacity and never an attempt's read."""
    within = request.extensions.get(WITHIN)
    return None if within is None else start + max(0.0, float(within))


def _fit_attempt(request: httpx.Request, until: Optional[float]) -> None:
    """Under `WITHIN`, the next attempt's every timeout cut to the time left — at least
    `ATTEMPT_FLOOR_S` — so that one attempt cannot outlast the bound where the client's own
    timeouts are longer."""
    if until is None:
        return
    left = max(until - time.monotonic(), ATTEMPT_FLOOR_S)
    timeout = request.extensions.get("timeout") or {"connect": None, "read": None, "write": None, "pool": None}
    request.extensions["timeout"] = {phase: left if seconds is None else min(seconds, left)
                                     for phase, seconds in timeout.items()}


def _lost_after_sent(request: httpx.Request, exc: Exception) -> PoolRequestError:
    """A request asked never to be done twice (`UNSENT_ONLY`), whose connection failed after it may
    have reached the pool: reported, not sent again."""
    return PoolRequestError(
        502,
        reason="connection_lost",
        detail=(
            f"the connection failed after {request.method} {request.url.path} may have reached the pool ({exc}); "
            "it was not sent again, since it could then be done twice. Look whether it was (a video job: "
            "list_videos())"
        ),
    )


def _said_final(response: httpx.Response) -> bool:
    """Whether a 503 says it is `final` (D378): that no wait within the request can change
    it, whatever its reason. A pool that says nothing of it is waited out, as before."""
    body = _json_object(response)
    return body is not None and body.get("final") is True


def _parse_503(response: httpx.Response) -> tuple[Optional[str], Optional[float], Optional[str]]:
    try:
        body = response.json()
    except ValueError:
        body = {}
    body = body if isinstance(body, dict) else {}
    reason = body.get("reason")
    retry_after = body.get("retry_after_s")
    if retry_after is None:
        header = response.headers.get("Retry-After")
        retry_after = float(header) if header else None
    detail = body.get("detail")
    said = body.get("error")
    if isinstance(said, dict):
        # An engine's own refusal, in the shape OpenAI's format gives an error: its type is the
        # reason and its message the words — a build that does not fit the machine now, say.
        reason = reason or (said.get("type") if isinstance(said.get("type"), str) else None)
        detail = detail or (said.get("message") if isinstance(said.get("message"), str) else None)
    return reason, retry_after, detail


def _parse_error(response: httpx.Response) -> tuple[Optional[str], Optional[str]]:
    body = _json_object(response)
    if body is None:
        return None, None
    said = body.get("error")
    if isinstance(said, dict):  # OpenAI's error shape, as an engine or a translated refusal gives it
        return (body.get("reason") or (said.get("type") if isinstance(said.get("type"), str) else None),
                body.get("detail") or (said.get("message") if isinstance(said.get("message"), str) else None))
    return body.get("reason"), body.get("detail") or said


def _request_error(response: httpx.Response) -> PoolRequestError:
    """The error a 4xx (but 401) or 504 answer is raised as: `ContentRefused` for a refusal on
    content grounds (D383), `ClientRefInUse` for a video job's reference in use (D387), else
    `PoolRequestError`."""
    reason, detail = _parse_error(response)
    body = _json_object(response)
    if response.status_code == 409 and reason == "client_ref_in_use":
        return ClientRefInUse(response.status_code, reason=reason, detail=detail, body=body)
    if response.status_code == 422 and reason == "content_refused":
        cost = response.headers.get("X-GPM-Cost-USD")
        try:
            cost_usd = float(cost) if cost is not None else None
        except ValueError:
            cost_usd = None
        return ContentRefused(response.status_code, reason=reason, detail=detail, body=body, cost_usd=cost_usd)
    return PoolRequestError(response.status_code, reason=reason, detail=detail, body=body)


def _json_object(response: httpx.Response) -> Optional[dict]:
    """An answer's body where it is one JSON object, else None: an error's `.body`."""
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _read_timed_out(request: httpx.Request) -> PoolRequestError:
    """A read timeout, raised rather than retried (D144).

    httpx raises `ReadTimeout` while waiting for the answer to a request it has written: the
    pool has it, and is queueing it or running it. Sending it again would run it twice — a long
    transcription re-uploaded until `max_wait` ran out — so it is reported, like the pool's own
    `504 generation_timeout`, for the caller to allow longer or send shorter work. Every other
    transport error — a refused connection, say — is retried as before.
    """
    read_s = (request.extensions.get("timeout") or {}).get("read")
    within = f"within {read_s:g} s " if isinstance(read_s, (int, float)) else ""
    return PoolRequestError(
        504,
        reason="read_timeout",
        detail=(
            f"no answer {within}after the request was sent; the pool may still be working on "
            "it, so it was not sent again. Allow a longer read timeout, or send shorter work"
        ),
    )


def _next_wait(policy: RetryPolicy, start: float, attempt: int, retry_after: Optional[float] = None) -> Optional[float]:
    """How long to wait before trying again, or None when the budget is spent.

    A `Retry-After` the pool asks for is honoured, but never past `max_wait`: the caller said
    how long the answer stays useful to it, and that bound wins.
    """
    wait_s = retry_after if retry_after is not None else policy.backoff_s(attempt)
    if policy.max_wait_s is None:
        return wait_s
    remaining = policy.max_wait_s - (time.monotonic() - start)
    if remaining <= 0:
        return None
    return min(wait_s, remaining)


#: The response extension a streamed answer's cost is put in once the stream has been read to its
#: end (D372): what the pool says in its last chunk, `gpm.cost_usd`. Read with `stream_cost`.
STREAM_COST = "gpm_cost_usd"
#: How much of a stream's end is kept to find its cost in: its last chunks are small.
_COST_TAIL_BYTES = 64 * 1024


def _cost_in(tail: bytes, ended: bool) -> Optional[float]:
    """The `gpm.cost_usd` the pool put on a stream's last chunk (D372), or None. Only that
    chunk is read: the last data line before `[DONE]`, or — the stream ended without one — the last
    data line of all; a `gpm` key on any earlier chunk is not the pool's word."""
    lines = [line[len(b"data:"):].strip() for line in tail.replace(b"\r", b"\n").split(b"\n")
             if line.startswith(b"data:")]
    if b"[DONE]" in lines:
        before = lines[:len(lines) - 1 - lines[::-1].index(b"[DONE]")]
    elif ended:
        before = lines
    else:
        return None  # its last chunk may be still to come
    if not before or b'"gpm"' not in before[-1]:
        return None
    try:
        said = json.loads(before[-1])
    except ValueError:
        return None
    gpm = said.get("gpm") if isinstance(said, dict) else None
    cost = gpm.get("cost_usd") if isinstance(gpm, dict) else None
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0:
        return float(cost)
    return None


class _CostTail:
    """The end of an event stream as it passes, read for its cost once `[DONE]` has passed — a
    client may stop reading there and close the stream (OpenAI's SDK does) — or the stream ended."""

    def __init__(self, response: Optional[httpx.Response]):
        kind = response.headers.get("content-type", "").split(";")[0].strip().lower() if response is not None else ""
        self._response = response if kind == "text/event-stream" else None
        self._tail = bytearray()
        self._saw_done = False
        self._done = False

    def saw(self, chunk: bytes) -> None:
        if self._response is None or self._done:
            return
        self._tail.extend(chunk)
        del self._tail[:-_COST_TAIL_BYTES]
        # `[DONE]` may be split across two reads, and its line not yet whole: read once it is.
        self._saw_done = self._saw_done or b"[DONE]" in self._tail[-(len(chunk) + 8):]
        if self._saw_done and self._read(ended=False):
            self._done = True

    def ended(self) -> None:
        if self._response is not None and not self._done:
            self._read(ended=True)
            self._done = True

    def _read(self, ended: bool) -> bool:
        """Whether the last chunk was found — with a cost or without one."""
        tail = bytes(self._tail)
        if not ended and not re.search(rb"data:\s*\[DONE\][ \t]*(?:\r\n|\n|\r)", tail):
            return False  # `[DONE]`'s line not yet whole
        cost = _cost_in(tail, ended)
        if cost is not None:
            self._response.extensions[STREAM_COST] = cost  # type: ignore[union-attr]
        return True


def stream_cost(answer: Any) -> Optional[float]:
    """What a streamed answer cost, in dollars, once it has been read to its end (D372):
    `answer` is the `httpx.Response`, or anything holding it as `.response` — the OpenAI SDK's
    `Stream` and `AsyncStream` do. None before its end, and for a stream the pool said no cost in (a
    machine's, or one cut short)."""
    response = getattr(answer, "response", answer)
    extensions = getattr(response, "extensions", None)
    cost = extensions.get(STREAM_COST) if isinstance(extensions, dict) else None
    return cost if isinstance(cost, float) else None


class _StreamInterruptWrapper(httpx.SyncByteStream):
    """Wraps the response body iterator: a failure after bytes were delivered becomes
    `PoolStreamInterrupted` rather than being silently retried — only the caller, who has
    already consumed partial output, can decide whether to redo the call. A stream read to its end
    leaves what the pool said it cost on its response (`stream_cost`)."""

    def __init__(self, inner, response: Optional[httpx.Response] = None):
        self._inner = inner
        self._started = False
        self._cost = _CostTail(response)

    def __iter__(self):
        try:
            for chunk in self._inner:
                self._started = True
                self._cost.saw(chunk)
                yield chunk
        except PoolStreamInterrupted:
            raise
        except Exception as exc:
            if self._started:
                raise PoolStreamInterrupted(str(exc)) from exc
            raise
        self._cost.ended()

    def close(self):
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()


class _AsyncStreamInterruptWrapper(httpx.AsyncByteStream):
    def __init__(self, inner, response: Optional[httpx.Response] = None):
        self._inner = inner
        self._started = False
        self._cost = _CostTail(response)

    async def __aiter__(self):
        try:
            async for chunk in self._inner:
                self._started = True
                self._cost.saw(chunk)
                yield chunk
        except PoolStreamInterrupted:
            raise
        except Exception as exc:
            if self._started:
                raise PoolStreamInterrupted(str(exc)) from exc
            raise
        self._cost.ended()

    async def aclose(self):
        aclose = getattr(self._inner, "aclose", None)
        if aclose is not None:
            await aclose()


class PoolTransport(httpx.BaseTransport):
    def __init__(self, policy: Optional[RetryPolicy] = None, transport: Optional[httpx.BaseTransport] = None):
        self._policy = policy or RetryPolicy()
        self._inner = transport or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        policy = _policy_for(self._policy, request)
        request.read()  # cache the body as bytes so it can be resent on retry
        start = time.monotonic()
        until = _until(request, start)
        attempt = 0
        while True:
            _fit_attempt(request, until)
            try:
                response = self._inner.handle_request(request)
            except httpx.ReadTimeout as exc:
                raise _read_timed_out(request) from exc
            except httpx.TransportError as exc:
                _refuse_untrusted(exc)
                if request.extensions.get(UNSENT_ONLY) and not isinstance(exc, _NEVER_SENT):
                    raise _lost_after_sent(request, exc) from exc
                wait_s = _next_wait(policy, start, attempt)
                if wait_s is None:
                    raise PoolUnavailable(reason="transport_error", detail=str(exc)) from exc
                self._wait(policy, wait_s, "transport_error", start)
                attempt += 1
                continue

            if response.status_code == 401:
                response.read()
                raise PoolAuthError("missing or invalid app key")

            if response.status_code == 503:
                response.read()
                reason, retry_after, detail = _parse_503(response)
                final = _said_final(response) or reason in FINAL_503
                if final or (reason == "no_lease" and not policy.wait_without_lease):
                    raise PoolUnavailable(reason=reason or "unavailable", detail=detail,
                                          retry_after=retry_after, final=final)
                wait_s = _next_wait(policy, start, attempt, retry_after)
                if wait_s is None:
                    raise PoolUnavailable(reason=reason or "queue_timeout", detail=detail, retry_after=retry_after)
                self._wait(policy, wait_s, reason or "unavailable", start)
                attempt += 1
                continue

            if response.status_code >= 400:
                response.read()
                raise _request_error(response)

            response.stream = _StreamInterruptWrapper(response.stream, response)
            return response

    def _wait(self, policy: RetryPolicy, wait_s: float, reason: str, start: float) -> None:
        if policy.on_wait:
            policy.on_wait(reason, time.monotonic() - start, wait_s)
        time.sleep(wait_s)

    def close(self) -> None:
        self._inner.close()


class AsyncPoolTransport(httpx.AsyncBaseTransport):
    def __init__(self, policy: Optional[RetryPolicy] = None, transport: Optional[httpx.AsyncBaseTransport] = None):
        self._policy = policy or RetryPolicy()
        self._inner = transport or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        policy = _policy_for(self._policy, request)
        await request.aread()
        start = time.monotonic()
        until = _until(request, start)
        attempt = 0
        while True:
            _fit_attempt(request, until)
            try:
                response = await self._inner.handle_async_request(request)
            except httpx.ReadTimeout as exc:
                raise _read_timed_out(request) from exc
            except httpx.TransportError as exc:
                _refuse_untrusted(exc)
                if request.extensions.get(UNSENT_ONLY) and not isinstance(exc, _NEVER_SENT):
                    raise _lost_after_sent(request, exc) from exc
                wait_s = _next_wait(policy, start, attempt)
                if wait_s is None:
                    raise PoolUnavailable(reason="transport_error", detail=str(exc)) from exc
                await self._wait(policy, wait_s, "transport_error", start)
                attempt += 1
                continue

            if response.status_code == 401:
                await response.aread()
                raise PoolAuthError("missing or invalid app key")

            if response.status_code == 503:
                await response.aread()
                reason, retry_after, detail = _parse_503(response)
                final = _said_final(response) or reason in FINAL_503
                if final or (reason == "no_lease" and not policy.wait_without_lease):
                    raise PoolUnavailable(reason=reason or "unavailable", detail=detail,
                                          retry_after=retry_after, final=final)
                wait_s = _next_wait(policy, start, attempt, retry_after)
                if wait_s is None:
                    raise PoolUnavailable(reason=reason or "queue_timeout", detail=detail, retry_after=retry_after)
                await self._wait(policy, wait_s, reason or "unavailable", start)
                attempt += 1
                continue

            if response.status_code >= 400:
                await response.aread()
                raise _request_error(response)

            response.stream = _AsyncStreamInterruptWrapper(response.stream, response)
            return response

    async def _wait(self, policy: RetryPolicy, wait_s: float, reason: str, start: float) -> None:
        if policy.on_wait:
            policy.on_wait(reason, time.monotonic() - start, wait_s)
        await asyncio.sleep(wait_s)

    async def aclose(self) -> None:
        await self._inner.aclose()


def pool_transport(policy: Optional[RetryPolicy] = None, transport: Optional[httpx.BaseTransport] = None,
                   *, cache_dir: Any = None, cache_ttl_s: float = 4 * 3600.0,
                   cache_max_mb: float = 512.0) -> httpx.BaseTransport:
    """The wait-and-retry transport, over `transport` where one is given — one that presents a
    client certificate, say (D117). With `cache_dir`, answers that are the same every time are
    kept in that directory, on this machine, and given again without asking the pool (D247)."""
    waiting = PoolTransport(policy=policy, transport=transport)
    local = _kept_locally(cache_dir, cache_ttl_s, cache_max_mb)
    return waiting if local is None else CachedTransport(waiting, local)


#: What the SDK says, in the place of the pool's own word, of an answer it gave from its own files.
LOCAL = "local"


def _name_for(local: LocalAnswers, request: httpx.Request) -> Optional[str]:
    """The name a request's answer is kept under, or None: not a POST, or not one to keep."""
    if request.method != "POST":
        return None
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    key = token if scheme.lower() == "bearer" and token else request.headers.get("x-api-key", "")
    pool = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
    return local.name(pool, key, request.url.path, request.headers, request.content, request.url.query)


def _keeps(response: httpx.Response) -> bool:
    """Whether an answer is one to keep: a 200 that is not, by its own word, a stream of events."""
    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
    return response.status_code == 200 and kind not in STREAMED


class _Given(httpx.SyncByteStream, httpx.AsyncByteStream):
    """An answer kept, as the body of a response not yet read: read by the client like any other."""

    def __init__(self, body: bytes):
        self._body = body

    def __iter__(self) -> Any:
        yield self._body

    async def __aiter__(self) -> Any:
        yield self._body


def _already_whole(response: httpx.Response) -> Optional[tuple[dict[str, str], bytes]]:
    """The headers and body of an answer that came already read — from a transport that hands one
    over whole — or None where its body is still to come. Read, it is decoded: said so no longer."""
    try:
        body = response.content
    except httpx.ResponseNotRead:
        return None
    return {k: v for k, v in response.headers.items() if k.lower() != "content-encoding"}, body


def _given_again(request: httpx.Request, kept: tuple[dict[str, str], bytes]) -> httpx.Response:
    headers, body = kept
    return httpx.Response(200, headers={**headers, "X-GPM-Cache": LOCAL}, stream=_Given(body), request=request)


class _Keeping(httpx.SyncByteStream):
    """An answer's body, passed on as it comes and kept once it has all passed: a caller that
    reads it as a stream still gets it as one, and one cut short is never kept."""

    def __init__(self, inner: Any, local: LocalAnswers, name: str, headers: Any):
        self._inner, self._local, self._name, self._headers = inner, local, name, headers

    def __iter__(self) -> Any:
        held: Optional[bytearray] = bytearray()
        for chunk in self._inner:
            if held is not None:
                if len(held) + len(chunk) > self._local.max_entry_bytes:
                    held = None
                else:
                    held.extend(chunk)
            yield chunk
        if held is not None:
            self._local.put(self._name, self._headers, bytes(held))

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()


class _AsyncKeeping(httpx.AsyncByteStream):
    def __init__(self, inner: Any, local: LocalAnswers, name: str, headers: Any):
        self._inner, self._local, self._name, self._headers = inner, local, name, headers

    async def __aiter__(self) -> Any:
        held: Optional[bytearray] = bytearray()
        async for chunk in self._inner:
            if held is not None:
                if len(held) + len(chunk) > self._local.max_entry_bytes:
                    held = None
                else:
                    held.extend(chunk)
            yield chunk
        if held is not None:
            await asyncio.to_thread(self._local.put, self._name, self._headers, bytes(held))

    async def aclose(self) -> None:
        aclose = getattr(self._inner, "aclose", None)
        if aclose is not None:
            await aclose()


class CachedTransport(httpx.BaseTransport):
    """A transport that gives again, from the app's own files, an answer it already fetched (D247).
    Over any transport: the pool's waiting one, or an app's own. An answer is kept as it passes —
    the bytes the pool sent, with what it said of their encoding — and the response the caller
    gets is the pool's own, unread."""

    def __init__(self, transport: httpx.BaseTransport, local: LocalAnswers):
        self._inner, self._local = transport, local

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            request.read()  # held whole, as the waiting transport holds it to send it again
        name = _name_for(self._local, request)
        if name is not None:
            kept = self._local.get(name)
            if kept is not None:
                return _given_again(request, kept)
        response = self._inner.handle_request(request)
        if name is not None and _keeps(response):
            whole = _already_whole(response)
            if whole is not None:
                self._local.put(name, *whole)
            else:
                response.stream = _Keeping(response.stream, self._local, name, response.headers)
        return response

    def close(self) -> None:
        self._inner.close()


class AsyncCachedTransport(httpx.AsyncBaseTransport):
    """`CachedTransport`, for an async client; the files are read and written off the event loop."""

    def __init__(self, transport: httpx.AsyncBaseTransport, local: LocalAnswers):
        self._inner, self._local = transport, local

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            await request.aread()
        name = _name_for(self._local, request)
        if name is not None:
            kept = await asyncio.to_thread(self._local.get, name)
            if kept is not None:
                return _given_again(request, kept)
        response = await self._inner.handle_async_request(request)
        if name is not None and _keeps(response):
            whole = _already_whole(response)
            if whole is not None:
                await asyncio.to_thread(self._local.put, name, *whole)
            else:
                response.stream = _AsyncKeeping(response.stream, self._local, name, response.headers)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


def _kept_locally(cache_dir: Any, cache_ttl_s: float, cache_max_mb: float) -> Optional[LocalAnswers]:
    return LocalAnswers(cache_dir, ttl_s=cache_ttl_s, max_mb=cache_max_mb) if cache_dir is not None else None


def async_pool_transport(policy: Optional[RetryPolicy] = None, transport: Optional[httpx.AsyncBaseTransport] = None,
                         *, cache_dir: Any = None, cache_ttl_s: float = 4 * 3600.0,
                         cache_max_mb: float = 512.0) -> httpx.AsyncBaseTransport:
    """See `pool_transport`."""
    waiting = AsyncPoolTransport(policy=policy, transport=transport)
    local = _kept_locally(cache_dir, cache_ttl_s, cache_max_mb)
    return waiting if local is None else AsyncCachedTransport(waiting, local)
