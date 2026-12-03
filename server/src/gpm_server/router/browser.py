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
exactly as before. No cookie is ever read, so no `Access-Control-Allow-Credentials` is given.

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
        if origin is None or origin not in self.origins():
            return await self.app(scope, receive, send)
        asked = headers.get("access-control-request-method")
        if scope["method"] == "OPTIONS" and asked is not None:
            # The browser's question before the request itself. It carries no key and reaches
            # nothing: it is answered here, and only says what the request may be.
            wanted = [name.strip().lower() for name in headers.get("access-control-request-headers", "").split(",") if name.strip()]
            if asked not in METHODS or not all(_may_send(name) for name in wanted):
                return await self.app(scope, receive, send)
            await send({"type": "http.response.start", "status": 204, "headers": [
                (b"access-control-allow-origin", origin.encode("latin-1")),
                (b"access-control-allow-methods", ", ".join(METHODS).encode()),
                (b"access-control-allow-headers", ", ".join(wanted).encode("latin-1")),
                (b"access-control-max-age", str(REMEMBER_S).encode()),
                (b"vary", b"Origin"),
                (b"content-length", b"0"),
            ]})
            return await send({"type": "http.response.body", "body": b""})

        async def answering(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                given = list(message.get("headers") or ())
                # The page reads which host and build answered and what it cost: the pool's own
                # response headers, which a browser hides unless they are named.
                shown = sorted({name.decode("latin-1").lower() for name, _ in given
                                if name.decode("latin-1").lower().startswith("x-gpm-")} | {"retry-after"})
                given += [
                    (b"access-control-allow-origin", origin.encode("latin-1")),
                    (b"access-control-expose-headers", ", ".join(shown).encode("latin-1")),
                    (b"vary", b"Origin"),
                ]
                message = {**message, "headers": given}
            await send(message)

        await self.app(scope, receive, answering)
