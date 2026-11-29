"""What every live check shares: the pool's addresses and keys from the environment, a check that
says what it saw, and the few calls the checks make.

    GPM_URL            the router, e.g. http://127.0.0.1:8080
    GPM_API_KEY        an app key (requests on the shared pool)
    GPM_CONTROL_URL    the control API, e.g. http://127.0.0.1:8081 — operator checks only
    GPM_ADMIN_KEY      an admin key — operator checks only; never give it to an app

Nothing here prints a key.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

ROUTER = os.environ.get("GPM_URL", "http://127.0.0.1:8080").rstrip("/")
CONTROL = os.environ.get("GPM_CONTROL_URL", "http://127.0.0.1:8081").rstrip("/")
#: Downloaded pictures and files are kept here, by their checksum, between runs.
CACHE = Path(os.environ.get("GPM_LIVE_CACHE", Path.home() / ".cache" / "gpm-live-checks"))


def _key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set")
    return value


def app_key() -> str:
    return _key("GPM_API_KEY")


def admin_key() -> str:
    return _key("GPM_ADMIN_KEY")


class Checks:
    """Each check printed as it is made, PASS or FAIL with what was seen; the exit code says
    whether all passed."""

    def __init__(self, title: str):
        self.title, self.passed, self.failed = title, 0, []
        print(f"== {title}")

    def check(self, what: str, ok: Any, seen: Any = "") -> bool:
        if ok:
            self.passed += 1
            print(f"PASS {what}")
        else:
            self.failed.append(what)
            print(f"FAIL {what}" + (f"  — seen: {seen}" if seen != "" else ""))
        return bool(ok)

    def note(self, text: str) -> None:
        print(f"     {text}")

    def done(self) -> int:
        print(f"== {self.title}: {self.passed} passed, {len(self.failed)} failed")
        for what in self.failed:
            print(f"   failed: {what}")
        return 1 if self.failed else 0


def control(method: str, path: str, body: Any = None, timeout: float = 120) -> httpx.Response:
    return httpx.request(method, f"{CONTROL}{path}", json=body, timeout=timeout,
                         headers={"Authorization": f"Bearer {admin_key()}"})


def ok_json(response: httpx.Response, *expected: int) -> Any:
    if response.status_code not in (expected or (200,)):
        raise SystemExit(f"{response.request.method} {response.request.url.path}: {response.status_code} {response.text[:500]}")
    return response.json()


def chat(model: str, text: str, *, key: Optional[str] = None, headers: Optional[dict[str, str]] = None,
         max_tokens: int = 32, timeout: float = 300) -> tuple[httpx.Response, float]:
    """One chat request, not streamed: the response and how long it took."""
    started = time.monotonic()
    response = httpx.post(f"{ROUTER}/v1/chat/completions", timeout=timeout,
                          headers={"Authorization": f"Bearer {key or app_key()}", **(headers or {})},
                          json={"model": model, "messages": [{"role": "user", "content": text}],
                                "max_tokens": max_tokens, "stream": False})
    return response, time.monotonic() - started


def route(response: httpx.Response) -> str:
    """Where the pool says a request went (`X-GPM-Route`), or its refusal's reason."""
    if response.status_code == 200:
        return response.headers.get("x-gpm-route", "?")
    try:
        return f"{response.status_code} {response.json().get('reason')}"
    except ValueError:
        return str(response.status_code)


def wait_until(test: Callable[[], Any], what: str, within: float, every: float = 5.0) -> Any:
    deadline = time.monotonic() + within
    while True:
        value = test()
        if value:
            return value
        if time.monotonic() > deadline:
            raise TimeoutError(f"{what}: not within {within:.0f}s")
        time.sleep(every)


def fetch(url: str, sha256: str) -> Path:
    """A public file by URL, checked against its sha256 and kept for the next run. A file whose
    bytes differ is refused: the check must run on the bytes it was written for."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / sha256
    if not path.exists():
        data = httpx.get(url, follow_redirects=True, timeout=120,
                         headers={"User-Agent": "gpm-live-checks (https://github.com/tpinchasi/GPM)"}).content
        if hashlib.sha256(data).hexdigest() != sha256:
            raise SystemExit(f"{url}: its sha256 is not {sha256}; the file changed upstream")
        path.write_bytes(data)
    return path


def fresh(name: str) -> str:
    """A workload name never used before: a pool never reuses one, even once it has ended, so
    its logs stay unambiguous. The time is added, to the second."""
    return f"{name}-{time.strftime('%m%d-%H%M%S')}"


def needs_a_cap(parser: Any) -> None:
    """A check that may spend money takes the most it may spend, always typed."""
    parser.add_argument("--spend-up-to", type=float, required=True, metavar="DOLLARS",
                        help="the most this check may spend, all in; it refuses to start without it")


def dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def run(main: Callable[[], int]) -> None:
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
