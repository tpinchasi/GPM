"""How long the router waits for a whole answer (D321).

An answer that comes back whole — a picture, speech, a chat answer not asked as a stream — sends
nothing until it is done, so the wait for its first byte is the wait for all of it. That wait is
set per model and per host, or learned:

1. **Set on the host** — `max_run_s` on the model's entry in the host's `models`
   (`{name, max_run_s}`): that model on that host, over every other word.
2. **Set on the model** — its workload's `max_run_s` for it; the shared workload's in the pool's
   file (`pool.max_run_s`, D314).
3. **Learned on this host** — 3× the slowest recent whole answer of the build on this host, never
   under `pool.upstream_read_timeout_s`.
4. **Learned elsewhere** — a build never run on this host: 3× its slowest recent whole answer on any
   host, never under the same floor.
5. **Its first run** — a build never run anywhere: `pool.first_run_wait_s` (an hour by default).

A limit set (1, 2) is a run limit too: past it the run is ended, streams included (D314). What is
learned (3–5) bounds a whole answer only; a stream already begun is bounded by how long it may stay
silent, `pool.upstream_read_timeout_s`, and never by a learned total.

The learning is the supervisor's, off the request path: it reads the request log every
`LEARN_EVERY_S` and publishes each build's slowest recent whole answer on each host to the
`whole_answer_runs` table, which the router reads with the host table. The router only reads a
number.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Iterable, Mapping, Optional

from .run_limits import Setting

#: How far back a run counts: a model's speed on a host moves with its engine's version, its build
#: and what else the machine does, so a run older than a month says little of the next one. The
#: request log itself keeps 30 days by default (`stats.keep_requests_days`), and no fewer than 7.
RECENT_S = 30 * 86400.0
#: And no more than each pair's newest this many: a pair answered thousands of times a day is judged
#: by what it did lately, and each pair's read stops there however busy the pool is.
RECENT_RUNS = 200
#: The wait is this many times the slowest recent run: room for a request three times the size of
#: the largest seen, or a machine three times as loaded.
FACTOR = 3.0
#: How often the supervisor reads the request log for it: a new slowest run is taken up within a
#: minute. The read is on an index of whole answers alone: which pairs answered in the window (one
#: pass over that index), then each pair's newest `RECENT_RUNS` from its end.
LEARN_EVERY_S = 60.0

#: Where a wait came from, as the control API and the console say it.
SET_ON_HOST = "host"
SET_ON_WORKLOAD = "workload"
SET_IN_POOL_FILE = "pool"
LEARNED = "learned"
LEARNED_ELSEWHERE = "learned_elsewhere"
FIRST_RUN = "first_run"


@dataclasses.dataclass(frozen=True)
class Runs:
    """A build's recent whole answers on a host, or on every host: the slowest, and how many."""

    slowest_s: float
    runs: int


class Learned:
    """What the supervisor published: each (build, host)'s slowest recent whole answer — and, from
    the same rows, each build's slowest on any host."""

    def __init__(self, pairs: Optional[Mapping[tuple[str, str], Runs]] = None):
        self.pairs: dict[tuple[str, str], Runs] = dict(pairs or {})
        self.anywhere: dict[str, Runs] = {}
        for (tag, _), runs in self.pairs.items():
            seen = self.anywhere.get(tag)
            self.anywhere[tag] = runs if seen is None else Runs(max(seen.slowest_s, runs.slowest_s),
                                                                 seen.runs + runs.runs)

    def here(self, tag: str, host_id: Optional[str]) -> Optional[Runs]:
        return self.pairs.get((tag, host_id)) if host_id is not None else None

    def elsewhere(self, tags: Iterable[str]) -> Optional[Runs]:
        """The slowest of these builds on any host — one build, or each a model has."""
        found = [self.anywhere[tag] for tag in tags if tag in self.anywhere]
        if not found:
            return None
        return Runs(max(r.slowest_s for r in found), sum(r.runs for r in found))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Learned) and other.pairs == self.pairs


@dataclasses.dataclass(frozen=True)
class Wait:
    """How long the router waits for a whole answer of one build on one host, and why."""

    seconds: float
    #: `host`, `workload`, `pool`, `learned`, `learned_elsewhere` or `first_run`.
    source: str
    #: The runs it was learned from, and the slowest of them; none where it was set or is a first run.
    runs: int = 0
    slowest_s: Optional[float] = None

    @property
    def is_set(self) -> bool:
        """Set by the operator or the workload, so a run limit too (D314): it ends a stream as well."""
        return self.source in (SET_ON_HOST, SET_ON_WORKLOAD, SET_IN_POOL_FILE)

    def words(self, model: str, host_id: Optional[str], workload: Optional[str] = None) -> str:
        """Where it came from, in a sentence's middle: what an operator reads in an error's detail."""
        if self.source == SET_ON_HOST:
            return f"set on host {host_id!r}'s entry for {model!r} (hosts[].models[].max_run_s)"
        if self.source == SET_ON_WORKLOAD:
            return f"set on {model!r} by workload {workload!r} (its max_run_s)"
        if self.source == SET_IN_POOL_FILE:
            return f"set on {model!r} for the shared workload (pool.max_run_s)"
        if self.source == LEARNED:
            return (f"learned: {FACTOR:g}× the slowest of its {self.runs} recent whole answer(s) on {host_id!r} "
                    f"({self.slowest_s:.1f} s), never under pool.upstream_read_timeout_s")
        if self.source == LEARNED_ELSEWHERE:
            return (f"learned on other hosts, as it has not answered whole on {host_id!r} yet: {FACTOR:g}× the "
                    f"slowest of its {self.runs} recent whole answer(s) there ({self.slowest_s:.1f} s), never "
                    "under pool.upstream_read_timeout_s")
        return "its first run: it has not answered whole anywhere yet (pool.first_run_wait_s)"

    def short(self) -> str:
        """For the request log's `detail`: figures and a word, nothing an app sent."""
        if self.source in (LEARNED, LEARNED_ELSEWHERE):
            return f"waited {self.seconds:g} s: {self.source}, {self.runs} run(s), slowest {self.slowest_s:.1f} s"
        return f"waited {self.seconds:g} s: {self.source}"

    def as_dict(self) -> dict[str, Any]:
        said: dict[str, Any] = {"seconds": round(self.seconds, 1), "source": self.source}
        if self.source in (LEARNED, LEARNED_ELSEWHERE):
            said.update(runs=self.runs, slowest_s=round(self.slowest_s or 0.0, 1))
        return said


def choose(*, host_limit: Optional[Setting], model_limit: Optional[float], model_source: str,
           here: Optional[Runs], elsewhere: Optional[Runs], floor_s: float, first_run_s: float) -> Wait:
    """The wait, by the rule's order. `host_limit` is the host's entry's setting — seconds, or
    `unlimited`, which lifts the model's limit on that host and leaves the wait to what is learned;
    `model_limit` the model's own in seconds (None: unset or `unlimited`)."""
    if isinstance(host_limit, float):
        return Wait(host_limit, SET_ON_HOST)
    if host_limit is None and model_limit is not None:
        return Wait(model_limit, model_source)
    if here is not None:
        return Wait(max(floor_s, FACTOR * here.slowest_s), LEARNED, here.runs, here.slowest_s)
    if elsewhere is not None:
        return Wait(max(floor_s, FACTOR * elsewhere.slowest_s), LEARNED_ELSEWHERE, elsewhere.runs, elsewhere.slowest_s)
    return Wait(max(floor_s, first_run_s), FIRST_RUN)


def wait_for(pool: Any, learned: Learned, *, host_id: Optional[str], tags: Iterable[str],
             host_limit: Optional[Setting], model_limit: Optional[float], model_source: str) -> Wait:
    """The wait for a whole answer of a model on a host — its build there (`tags`: one where a build
    was chosen; each of a model's where no host is named) — by `choose`'s order, with the pool's floor
    and first-run wait (`pool`: the `pool` section of the configuration)."""
    tags = list(tags)
    found = [runs for runs in (learned.here(tag, host_id) for tag in tags) if runs is not None]
    here = Runs(max(r.slowest_s for r in found), sum(r.runs for r in found)) if found else None
    return choose(host_limit=host_limit, model_limit=model_limit, model_source=model_source, here=here,
                  elsewhere=learned.elsewhere(tags), floor_s=pool.upstream_read_timeout_s,
                  first_run_s=pool.first_run_wait_s)


def model_on(variants: Mapping[str, Iterable[Any]], tag: str) -> Optional[str]:
    """The model a build is of on a host, by the name the host's `models` entry knows it by."""
    for name, builds in variants.items():
        if any(build.tag == tag for build in builds):
            return name
    return None


# --- the request log, read by the supervisor; the table it publishes, read by the router ---


def learn(db: Any, now: Optional[float] = None) -> dict[tuple[str, str], Runs]:
    """Each (build, host)'s slowest of its newest `RECENT_RUNS` whole answers in the last `RECENT_S`:
    `ok`, a status below 400, and an engine's — the router marks a request's row `whole` where the app
    did not ask for a stream and a host was given it. Its `latency_ms` is the engine's own time, from
    when the router sent it the request until its answer had all come back: never its queue wait,
    which is `queue_wait_ms`. Newest is by when the row was logged (`ts`), so each pair's read walks
    its index from the end and stops at `RECENT_RUNS` or at the window's start."""
    since = (time.time() if now is None else now) - RECENT_S
    pairs = db.query(
        "SELECT DISTINCT model_served AS tag, host_id FROM request_log INDEXED BY request_log_whole"
        " WHERE whole = 1 AND outcome = 'ok' AND model_served IS NOT NULL AND host_id IS NOT NULL AND ts >= ?",
        (since,))
    learned: dict[tuple[str, str], Runs] = {}
    for pair in pairs:
        row = db.query(
            "SELECT MAX(latency_ms) AS slowest_ms, COUNT(*) AS runs FROM ("
            " SELECT latency_ms FROM request_log INDEXED BY request_log_whole"
            " WHERE whole = 1 AND outcome = 'ok' AND model_served = ? AND host_id = ? AND ts >= ?"
            " AND latency_ms IS NOT NULL AND status_code >= 200 AND status_code < 400"
            " ORDER BY ts DESC LIMIT ?)",
            (pair["tag"], pair["host_id"], since, RECENT_RUNS))[0]
        if row["runs"]:
            learned[(str(pair["tag"]), str(pair["host_id"]))] = Runs(float(row["slowest_ms"]) / 1000.0,
                                                                      int(row["runs"]))
    return learned


def publish(db: Any, pairs: Mapping[tuple[str, str], Runs], now: Optional[float] = None) -> None:
    """Replace what the router reads, in one transaction: it never reads half of one learning."""
    at = time.time() if now is None else now
    with db.transaction() as conn:
        conn.execute("DELETE FROM whole_answer_runs")
        conn.executemany(
            "INSERT INTO whole_answer_runs (tag, host_id, slowest_ms, runs, learned_at) VALUES (?, ?, ?, ?, ?)",
            [(tag, host_id, runs.slowest_s * 1000.0, runs.runs, at) for (tag, host_id), runs in sorted(pairs.items())])


def revision(db: Any) -> float:
    """Moves whenever the supervisor publishes a different learning: the router's cheap look."""
    row = db.query("SELECT COUNT(*) AS n, MAX(learned_at) AS t FROM whole_answer_runs")[0]
    return float(row["t"] or 0.0) + float(row["n"] or 0)


def read(db: Any) -> Learned:
    return Learned({(str(r["tag"]), str(r["host_id"])): Runs(float(r["slowest_ms"]) / 1000.0, int(r["runs"]))
                    for r in db.query("SELECT tag, host_id, slowest_ms, runs FROM whole_answer_runs")})
