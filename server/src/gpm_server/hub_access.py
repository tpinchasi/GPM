"""Whether anyone can read a hub repository's files, or only an account it was opened to (D395) —
known before the pool decides whether a rented machine is given the hub's read-only token.

The hub is asked **without** a token, for each repository at the revision a build names:
`GET /api/models/<repo>/revision/<revision>`, its `gated` and `private` fields. Not the repository's
file listing, which the hub answers to anyone for a gated repository too, while each file of it
is refused (`401`, `GatedRepo`); and not a file, whose name would have to be known first.

- `gated: false` and `private: false`: anyone can read it;
- `gated` anything else (`auto`, `manual`), `private: true`, or a `401`/`403` — what the hub answers
  about a private repository, or one that does not exist: a token is needed;
- anything else — the hub away, a `404`, a `429`, a mirror that does not say — is not known.

Answers are kept in the database, so a restart asks nothing again, and asked again once
`ASK_AGAIN_S` old: a repository may be gated later. The last answer stands while the hub cannot be
asked. Each question is a task of its own: nothing here waits on the hub but `ask_now`, which only
a background task calls.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from typing import Any, Awaitable, Callable, Iterable, Optional, Sequence

import httpx

from . import hubbuilds

log = logging.getLogger("gpm.hub_access")

#: A repository and the revision its files are read at: a commit, or `main`.
Repository = tuple[str, str]

MAIN = "main"
#: The engines whose agent, on a rented machine, fetches builds from the hub and may be given its token.
GIVEN_TOKEN = frozenset({"onnx", "container", "pytorch"})
#: The words an answer is kept as. `PUBLIC` is the only one a machine without a token can fetch.
PUBLIC, GATED, PRIVATE = "public", "gated", "private or absent"
#: An answer is asked for again after this long.
ASK_AGAIN_S = 6 * 3600.0
#: One the hub did not give is asked for again after this long, not on every pass.
RETRY_S = 15 * 60.0
#: The longest one question may take once it is sent — its wait for its turn at the pool's pace not
#: included: past it, the answer is not known.
TIMEOUT_S = 60.0
#: The longest a machine waits for a first answer, the wait for a turn included: past it, it goes on as
#: where the hub did not say.
MACHINE_WAIT_S = 120.0
#: ...and the hub's own answer.
ANSWER_S = 20.0
#: The most the hub's answer may be: two fields of one repository.
MOST_BYTES = 2**20
#: Redirects followed — a renamed repository — and only to the hub's own scheme, host and port.
MOST_REDIRECTS = 3
#: The most answers kept: the latest asked.
MOST_KEPT = 500
#: Where the answers are kept, in `pool_meta`.
META_KEY = "hub_access"
#: ...and the models no machine is rented for while no read token is saved, for the router.
NOT_RENTED_KEY = "hub_access_not_rented"
#: ...and what an application is told of why.
NO_TOKEN_FOR_APPS = ("no machine is rented for it: one would have to fetch files from a gated or private repository, "
                     "and the pool holds no read-only hub token for them")
#: How the hub is reached where nothing else is said: the network. The test suite puts one
#: here that reaches nothing.
default_transport: Optional[httpx.AsyncBaseTransport] = None


async def _unpaced() -> None:
    return None


@dataclasses.dataclass(frozen=True)
class TokenNeed:
    """Whether a machine needs the hub's token for the repositories it fetches: `needed` None while
    the hub is still being asked. `repositories` are those it is needed for; `why`, in words."""

    needed: Optional[bool]
    why: str
    repositories: tuple[str, ...] = ()


def repositories(config: Any, tags: Iterable[str], engine: Optional[str] = None) -> list[Repository]:
    """Every hub repository the agent of a rented machine fetches for these builds, each once with
    its revision: an ONNX build's file's, a container build's `weights`, and each of a `pytorch`
    build's — of `engine`'s builds alone, where one is said. Nothing else is ever fetched: a pipeline
    whose index names a part in another repository never has it. An upload is the pool's to send, and
    an engine that is given no token (vLLM) has none here."""
    wanted, found = set(tags), {}
    for entry in config.catalog.values():
        for build in entry.variants:
            if build.tag not in wanted or build.engine not in GIVEN_TOKEN or (engine is not None and build.engine != engine):
                continue
            if build.engine == "onnx" and not build.tag.startswith("upload/"):
                found["/".join(build.tag.split("/")[:2]), MAIN] = None
            elif build.engine != "onnx":
                for weights in build.repositories():
                    found[weights.hub, getattr(weights, "revision", None) or MAIN] = None
    return list(found)


def publish_not_rented(db: Any, said: dict[str, str]) -> None:
    """The models no machine is rented for while no read token is saved, each with why: what the
    router answers a request for one with."""
    db.execute("INSERT OR REPLACE INTO pool_meta (key, value) VALUES (?, ?)", (NOT_RENTED_KEY, json.dumps(said)))


def read_not_rented(db: Any) -> dict[str, str]:
    rows = db.query("SELECT value FROM pool_meta WHERE key = ?", (NOT_RENTED_KEY,))
    try:
        said = json.loads(rows[0]["value"]) if rows else {}
    except ValueError:
        return {}
    return {str(model): str(why) for model, why in said.items()} if isinstance(said, dict) else {}


def read_answer(status: int, body: bytes) -> Optional[str]:
    """What the hub's answer about one repository says, or None where it does not say."""
    if status in (401, 403):
        return PRIVATE
    if status != 200:
        return None
    try:
        said = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(said, dict):
        return None
    if said.get("private") is True:
        return PRIVATE
    gated = said.get("gated")
    if gated is True or (isinstance(gated, str) and gated):
        return GATED
    return PUBLIC if gated is False and said.get("private") is False else None


class HubAccess:
    """What the hub said of each repository, kept; and the questions in flight."""

    def __init__(self, db: Any):
        self.db = db
        #: Set by the supervisor: the pool's pace for the hub, and a test's transport.
        self.pace: Callable[[], Awaitable[None]] = _unpaced
        self.transport: Callable[[], Optional[httpx.AsyncBaseTransport]] = lambda: None
        #: Repository → (what the hub said, when).
        self.known: dict[Repository, tuple[str, float]] = {}
        #: Repository → (why the hub did not say, when) — in memory: a restart asks again.
        self.failed: dict[Repository, tuple[str, float]] = {}
        self._asking: dict[Repository, asyncio.Task[None]] = {}
        #: Questions waiting for a turn at the pool's pace, in order; those a machine waits for, asked
        #: before the others, and since when; and what hands out the turns.
        self._queue: dict[Repository, asyncio.Event] = {}
        self._waited_for: dict[Repository, float] = {}
        self._turns: Optional[asyncio.Task[None]] = None
        self._load()

    # --- kept across a restart ---

    def _key(self, repository: Repository) -> str:
        # With the hub it was asked of: another hub's answer says nothing of this one's.
        return " ".join((hubbuilds.hub_url(), *repository))

    def _load(self) -> None:
        try:
            rows = self.db.query("SELECT value FROM pool_meta WHERE key = ?", (META_KEY,))
            kept = json.loads(rows[0]["value"]) if rows else {}
            for key, (said, at) in kept.items():
                hub, repo, revision = key.split(" ")
                if hub == hubbuilds.hub_url() and said in (PUBLIC, GATED, PRIVATE):
                    self.known[repo, revision] = (said, float(at))
        except Exception:  # noqa: BLE001 - what cannot be read is asked again
            log.warning("what the hub said of the pool's repositories could not be read; it is asked again")

    def _save(self) -> None:
        latest = sorted(self.known.items(), key=lambda item: item[1][1], reverse=True)[:MOST_KEPT]
        self.known = dict(latest)
        try:
            self.db.execute("INSERT OR REPLACE INTO pool_meta (key, value) VALUES (?, ?)",
                            (META_KEY, json.dumps({self._key(r): list(said) for r, said in latest})))
        except Exception:  # noqa: BLE001 - kept in memory; asked again after a restart
            log.warning("what the hub said of the pool's repositories could not be kept")

    # --- asking ---

    def ask(self, wanted: Iterable[Repository]) -> None:
        """Start asking about each of these that is due: no answer, or an old one, and not failed
        in the last `RETRY_S`. Never waits."""
        now = time.time()
        for repository in wanted:
            said, failed = self.known.get(repository), self.failed.get(repository)
            if (said is not None and now - said[1] < ASK_AGAIN_S) or (failed is not None and now - failed[1] < RETRY_S):
                continue
            self._start(repository)

    def _start(self, repository: Repository) -> asyncio.Task[None]:
        task = self._asking.get(repository)
        if task is None or task.done():
            turn = self._queue[repository] = asyncio.Event()
            task = asyncio.create_task(self._ask(repository, turn), name=f"gpm:hub-access:{repository[0]}")
            self._asking[repository] = task
            task.add_done_callback(lambda done: self._asking.pop(repository, None)
                                   if self._asking.get(repository) is done else None)
            if self._turns is None or self._turns.done():
                self._turns = asyncio.create_task(self._hand_out_turns(), name="gpm:hub-access")
        return task

    async def _hand_out_turns(self) -> None:
        """One question at a time through the pool's pace: which, is chosen once the pace allows one."""
        while self._queue:
            try:
                await self.pace()
            except Exception:  # noqa: BLE001 - a pace that cannot be kept is not a reason never to ask
                log.exception("the pool's pace for the hub could not be kept")
            waited_for = [r for r in self._queue if r in self._waited_for]
            for repository in (waited_for or list(self._queue))[:1]:
                self._queue.pop(repository).set()

    async def ask_now(self, wanted: Sequence[Repository]) -> None:
        """Ask about each of these whatever is kept, before any no machine waits for, and wait for
        the answers — at most `MACHINE_WAIT_S`. For a background task alone, never the supervisor's
        pass."""
        for repository in wanted:
            self._waited_for.setdefault(repository, time.time())
        if asked := [self._start(repository) for repository in wanted]:
            await asyncio.wait(asked, timeout=MACHINE_WAIT_S)

    async def _ask(self, repository: Repository, turn: asyncio.Event) -> None:
        await turn.wait()
        try:
            async with asyncio.timeout(TIMEOUT_S):
                status, body = await self._read(repository)
            said, why = read_answer(status, body), (f"it answered {status}" if status != 200 else
                                                    "its answer does not say whether it is gated or private")
        except Exception as exc:  # noqa: BLE001 - the hub away decides nothing by itself
            said, why = None, f"it could not be asked: {type(exc).__name__}"
        self._waited_for.pop(repository, None)
        if said is None:
            self.failed[repository] = (why, time.time())
            return
        self.failed.pop(repository, None)
        self.known[repository] = (said, time.time())
        self._save()

    async def _read(self, repository: Repository) -> tuple[int, bytes]:
        """The hub's answer about one repository, read without any credential."""
        repo, revision = repository
        hub = httpx.URL(hubbuilds.hub_url())
        url = httpx.URL(f"{hubbuilds.hub_url()}/api/models/{repo}/revision/{revision}",
                        params=[("expand[]", "gated"), ("expand[]", "private")])
        async with httpx.AsyncClient(transport=self.transport() or default_transport, timeout=ANSWER_S,
                                     follow_redirects=False) as client:
            for _ in range(MOST_REDIRECTS + 1):
                async with client.stream("GET", url) as response:
                    if not response.is_redirect:
                        body = bytearray()
                        async for chunk in response.aiter_bytes():
                            body += chunk
                            if len(body) > MOST_BYTES:
                                raise ValueError("the answer is larger than any it could be")
                        return response.status_code, bytes(body)
                    url = response.url.join(response.headers.get("location") or "")
                if (url.scheme, url.host, url.port) != (hub.scheme, hub.host, hub.port):
                    break
        raise ValueError("a redirect that is not followed")

    def cancel(self) -> None:
        for task in [*self._asking.values(), *([self._turns] if self._turns is not None else [])]:
            task.cancel()
        self._queue.clear()

    def doubt(self, wanted: Iterable[Repository], *, before: float) -> None:
        """Rely no more on what was kept of these before then: not known, until the hub says."""
        old = [r for r in wanted if r in self.known and self.known[r][1] < before]
        for repository in old:
            del self.known[repository]
            self.failed.setdefault(repository, ("it refused a file, and did not say why", time.time()))
        if old:
            self._save()

    # --- deciding ---

    def not_public(self, wanted: Iterable[Repository]) -> tuple[list[str], list[str]]:
        """Of these, those known to be gated or private, in words, and those nothing is known of.
        Asks nothing."""
        wanted = list(wanted)
        return ([f"{r[0]} ({self.known[r][0]})" for r in wanted if r in self.known and self.known[r][0] != PUBLIC],
                [r[0] for r in wanted if r not in self.known])

    def token_need(self, wanted: Sequence[Repository]) -> TokenNeed:
        """Whether a machine that fetches these needs the token, from what is kept — asking
        about what is not, without waiting. Needed where one of them is known to be gated or
        private; else, not yet known (`needed` None) while one never answered is being asked, for
        `MACHINE_WAIT_S` at most; else needed where the hub did not say of one — withheld then, a private file would waste a machine
        already paid for; else not."""
        closed, _ = self.not_public(wanted)
        self.ask(wanted)
        if closed:
            return TokenNeed(True, f"to fetch from {', '.join(closed)}", tuple(closed))
        unknown = [r for r in wanted if r not in self.known]
        now = time.time()
        waiting = [r for r in unknown if r in self._asking and now - self._waited_for.setdefault(r, now) < MACHINE_WAIT_S]
        if waiting:
            return TokenNeed(None, f"asking the hub whether anyone can read {', '.join(r for r, _ in unknown)}")
        if unknown:
            named = tuple(repo for repo, _ in unknown)
            why = "; ".join(f"{r[0]}: {self.failed[r][0] if r in self.failed else 'it has not answered yet'}"
                            for r in unknown)
            return TokenNeed(True, f"because the hub did not say whether anyone can read what it fetches ({why})", named)
        return TokenNeed(False, f"anyone can read what it fetches from the hub ({', '.join(r for r, _ in wanted)})")
