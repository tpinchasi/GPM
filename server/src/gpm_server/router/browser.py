"""A browser on the console's page may ask the router (D241).

The console's "Try a model" screen sends an app's request from the operator's browser straight
to the router, with an app key typed into the page: the request is an app's in every way — its
key checked, counted and charged as that app's — and the control API never sees an app key, nor
does the admin key ever ask for a completion.

A browser lets a page read an answer from another address only where that address says the
page's own may. So the router says so for the console's origins and for no other: the ones
`PoolConfig.try_models()` gives, read on every request, so a changed file is followed like every
other setting. Nothing here authenticates anybody — the key is still required and still checked
by the request itself — and a client that is not a browser never sends `Origin` and is answered
exactly as before. An engine's own `Access-Control-*` headers are never relayed: which browsers
may read an answer is said here, once. No cookie is ever read, so no `Access-Control-Allow-Credentials` is given.

Written against ASGI itself, not as a response-rewriting middleware: the router streams, and it
must go on hearing a client leave.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, MutableMapping

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

#: What an app's request is made with. Anything else is not a request this router serves.
METHODS = ("GET", "POST")
#: Request headers a page may send besides the ones a browser always may: the key, the body's
#: type, Anthropic's format's own, and the pool's options (`X-GPM-…`).
HEADERS = frozenset({"authorization", "content-type", "x-api-key", "anthropic-version", "anthropic-beta"})
#: How long a browser may remember the answer to its question before asking again.
REMEMBER_S = 600


def _may_send(name: str) -> bool:
    return name in HEADERS or name.startswith("x-gpm-")


class ConsoleOrigin:
    """Answers the console's origins as a browser needs, and changes nothing for anyone else."""

    def __init__(self, app: Any, origins: Callable[[], frozenset[str]]) -> None:
        self.app = app
        self.origins = origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {name.decode("latin-1").lower(): value.decode("latin-1") for name, value in scope.get("headers") or ()}
        origin = headers.get("origin")
        allowed = origin is not None and origin in self.origins()
        asked = headers.get("access-control-request-method")
        if allowed and scope["method"] == "OPTIONS" and asked is not None:
            # The browser's question before the request itself. It carries no key and reaches
            # nothing: it is answered here, and only says what the request may be.
            wanted = [name.strip().lower() for name in headers.get("access-control-request-headers", "").split(",") if name.strip()]
            if asked in METHODS and all(_may_send(name) for name in wanted):
                await send({"type": "http.response.start", "status": 204, "headers": [
                    (b"access-control-allow-origin", origin.encode("latin-1")),
                    (b"access-control-allow-methods", ", ".join(METHODS).encode()),
                    (b"access-control-allow-headers", ", ".join(wanted).encode("latin-1")),
                    (b"access-control-max-age", str(REMEMBER_S).encode()),
                    (b"vary", b"Origin"),
                    (b"content-length", b"0"),
                ]})
                return await send({"type": "http.response.body", "body": b""})
            allowed = False  # a question about a request this router does not serve: no word at all

        async def answering(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                # Which browsers may read an answer is the router's word alone: an engine that
                # answers browsers itself (one names every page on its own machine) is relayed
                # whole but for that — seen live, its header went out beside the router's.
                given = [(name, value) for name, value in message.get("headers") or ()
                         if not name.decode("latin-1").lower().startswith("access-control-")]
                if allowed:
                    # The page reads which host and build answered and what it cost: the pool's own
                    # response headers, which a browser hides unless they are named.
                    names = {name.decode("latin-1").lower() for name, _ in given}
                    shown = sorted({name for name in names if name.startswith("x-gpm-")} | {"retry-after"})
                    given += [
                        (b"access-control-allow-origin", origin.encode("latin-1")),
                        (b"access-control-expose-headers", ", ".join(shown).encode("latin-1")),
                    ]
                    if not any(name.decode("latin-1").lower() == "vary" and b"origin" in value.lower() for name, value in given):
                        given.append((b"vary", b"Origin"))
                message = {**message, "headers": given}
            await send(message)

        await self.app(scope, receive, answering)
