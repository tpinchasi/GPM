"""What a tool answers: its result, or the pool's refusal as a tool error the model can act on
(docs/spec/mcp-server.md §5). Every text that leaves the server passes `scrub` first."""

from __future__ import annotations

from typing import Any, Iterable, Optional

from gpm_client import (
    PoolAuthError,
    PoolError,
    PoolOptionNotHonoured,
    PoolRequestError,
    PoolUnavailable,
)
from mcp.types import CallToolResult, ContentBlock, TextContent

from .files import Refused

#: 503 reasons no wait helps: an operator must act (the SDK raises them at once, or never waits).
OPERATOR_503 = frozenset({"no_lease", "no_allowed_source", "workload_ended"})
#: 403 reasons an operator's setting decides.
OPERATOR_403 = frozenset({"speech_driven_off", "voices_off", "workload_key", "forbidden"})


def scrub(value: Any, secret: str) -> Any:
    """`value` with every occurrence of `secret` taken out, however deep: belt and braces — no text
    the server writes is built from the key, and none may carry it even so."""
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[the key]")
    if isinstance(value, dict):
        return {scrub(k, secret): scrub(v, secret) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(item, secret) for item in value]
    return value


def answer(text: str, facts: dict[str, Any], content: Iterable[ContentBlock] = ()) -> CallToolResult:
    """A tool's answer: its text first, then any pictures or links, and the facts as structured
    content."""
    return CallToolResult(content=[TextContent(type="text", text=text), *content], structured_content=facts)


def refusal(status: Optional[int], reason: str, detail: str, todo: str, **more: Any) -> CallToolResult:
    facts = {"status": status, "reason": reason, "detail": detail,
             **{name: value for name, value in more.items() if value is not None}}
    said = f"{status} {reason}" if status is not None else reason
    return CallToolResult(content=[TextContent(type="text", text=f"Refused ({said}): {detail}\n{todo}")],
                          structured_content=facts, is_error=True)


def from_error(exc: BaseException, *, url: str, max_wait_s: float, keep_on: Optional[str]) -> CallToolResult:
    """The pool's refusal (or the server's own) as a tool error: its reason and words as they came,
    and a line on what to do."""
    if isinstance(exc, Refused):
        return refusal(None, exc.reason, exc.detail, exc.todo)
    if isinstance(exc, PoolAuthError):
        return refusal(401, "unauthorized", "the pool refused this server's key",
                       "The person must fix GPM_API_KEY (or GPM_API_KEY_FILE) in this server's settings; the key "
                       "is never shown.")
    if isinstance(exc, PoolOptionNotHonoured):
        return refusal(400, "option_not_honoured",
                       f"this pool does not honour GPM_MCP_KEEP_ON={keep_on}: it lists no such option, so nothing "
                       "was sent", "The person must unset GPM_MCP_KEEP_ON, or the pool be upgraded.")
    if isinstance(exc, PoolUnavailable):
        reason = exc.reason or "unavailable"
        if reason in OPERATOR_503:
            return refusal(503, reason, exc.detail or reason,
                           "Waiting cannot help: an operator must act (the detail names what). Tell the person.")
        if reason == "transport_error":
            return refusal(503, "pool_unreachable", f"the pool at {url} did not answer within {max_wait_s:g} s",
                           "Try later; if it goes on, tell the person the pool may be down.")
        return refusal(503, reason, exc.detail or f"the pool had no room within {max_wait_s:g} s",
                       f"Waited up to {max_wait_s:g} s (GPM_MCP_MAX_WAIT_S), last told {reason}. Try later.")
    if isinstance(exc, PoolRequestError):
        body = exc.body if isinstance(exc.body, dict) else {}
        reason = exc.reason or "refused"
        detail = exc.detail or reason
        extra = {"limit": body.get("limit"), "retry_after_s": body.get("retry_after_s")}
        status = exc.status_code
        if reason == "content_refused":
            # A provider's safety system would not make it (D383): the request's own, and final.
            todo = ("Refused for what it asks or would show: change the prompt or the pictures. Do not send it again "
                    "as it is, nor try it on another model.")
            extra.update(stage=body.get("stage"), categories=body.get("categories"))
        elif reason == "not_a_status":
            todo = "What answered is not a pool: GPM_URL may not be the pool's address. Tell the person."
        elif status == 429 or reason == "app_voices_full":
            todo = "A limit of this key: wait, or delete a kept clip. The server does not send it again."
        elif status == 507:
            todo = "The pool's store is full: try later, once kept clips are fetched and removed, or expire."
        elif status == 504:
            todo = "It took too long, and was not sent again: it would take as long again. Send shorter work."
        elif status == 502 and reason == "connection_lost":
            todo = "The connection failed after the request may have reached the pool; it was not sent again."
        elif status == 403 and reason in OPERATOR_403:
            todo = "An operator must act: the detail names the setting."
        else:
            todo = "The call is wrong: change it — another value, or a smaller file."
        return refusal(status, reason, detail, todo, **extra)
    if isinstance(exc, PoolError):
        return refusal(None, "pool_error", str(exc) or type(exc).__name__, "Try again, or tell the person.")
    return refusal(None, "server_error", f"the server failed ({type(exc).__name__})",
                   "Try again; if it goes on, tell the person (the server's log says when it happened).")
