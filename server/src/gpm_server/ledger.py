"""Leases, decisions and money — the supervisor's records.

docs/spec/supervisor.md §2 (a lease is the only thing that can spend), §3 (every decision is
recorded with the numbers that produced it) and §4 (spend is reconciled, not just estimated).
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
import uuid
from typing import Any, Optional

from .db import Database


class LeaseRefused(Exception):
    """A lease that would spend without saying how much, or one that loosens a pool limit."""


def _finite(**limits: Any) -> None:
    """Every limit given is a real number. NaN passes every comparison a cap is checked with —
    `NaN <= 0` is false — and SQLite stores it as NULL: a lease that can rent with no cap."""
    for name, value in limits.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise LeaseRefused(f"{name} must be a finite number, not {value!r}")


@dataclasses.dataclass(frozen=True)
class Lease:
    lease_id: str
    workers: int
    max_hours: float
    max_spend: float
    allow_rent: bool
    state: str = "open"
    #: This lease's own all-in ceiling per host-hour, tightening the pool's (D108). Stored in the
    #: `bid_ceiling` column, which predates the ceiling being all-in.
    max_all_in_hourly: Optional[float] = None
    opened_at: float = dataclasses.field(default_factory=time.time)
    closed_at: Optional[float] = None
    closed_reason: Optional[str] = None
    #: The workload this lease belongs to (D115); None is the shared workload.
    workload: Optional[str] = None

    @property
    def is_open(self) -> bool:
        return self.state == "open"

    def hours_left(self, now: Optional[float] = None) -> float:
        """The hours it has left — a closed lease's, those it had left when it closed: its clock
        stops there, and a figure that went on falling after it read as a lease still running."""
        now = now if now is not None else time.time()
        if self.closed_at is not None:
            now = min(now, self.closed_at)
        return max(0.0, self.max_hours - (now - self.opened_at) / 3600)

    def expired(self, now: Optional[float] = None) -> bool:
        return self.hours_left(now) <= 0


class LeaseStore:
    def __init__(self, database: Database):
        self.db = database

    def open(
        self,
        *,
        workers: int,
        max_hours: float,
        max_spend: Optional[float],
        allow_rent: bool,
        max_all_in_hourly: Optional[float] = None,
        pool_max_all_in_hourly: Optional[float] = None,
        lease_id: Optional[str] = None,
        workload: Optional[str] = None,
    ) -> Lease:
        """A lease that can rent **must** carry a dollar cap, and may tighten the pool's
        configured limits, never loosen them (spec §2)."""
        _finite(workers=workers, max_hours=max_hours, max_spend=max_spend, max_all_in_hourly=max_all_in_hourly)
        if allow_rent and max_spend is None:
            raise LeaseRefused(
                "a lease that can rent must state a dollar cap: pass --max-spend"
            )
        if max_spend is not None and max_spend <= 0:
            raise LeaseRefused("a dollar cap must be above zero")
        if max_hours <= 0:
            raise LeaseRefused("a lease must have a time limit above zero")
        if (max_all_in_hourly is not None and pool_max_all_in_hourly is not None
                and max_all_in_hourly > pool_max_all_in_hourly):
            raise LeaseRefused(
                f"a lease may only tighten the all-in maximum: ${max_all_in_hourly:.3f}/h is "
                f"above the pool's ${pool_max_all_in_hourly:.3f}/h"
            )

        lease = Lease(
            lease_id=lease_id or f"lease-{uuid.uuid4().hex[:8]}",
            workers=workers,
            max_hours=max_hours,
            max_spend=max_spend if max_spend is not None else 0.0,
            allow_rent=allow_rent,
            max_all_in_hourly=max_all_in_hourly,
            workload=workload,
        )
        self.db.execute(
            """
            INSERT INTO leases (
                lease_id, workers, max_hours, max_spend, allow_rent, bid_ceiling,
                state, opened_at, workload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lease.lease_id,
                lease.workers,
                lease.max_hours,
                lease.max_spend,
                int(lease.allow_rent),
                lease.max_all_in_hourly,
                lease.state,
                lease.opened_at,
                lease.workload,
            ),
        )
        return lease

    def close(self, lease_id: str, reason: str = "closed by operator") -> None:
        self.db.execute(
            "UPDATE leases SET state = 'closed', closed_at = ?, closed_reason = ? "
            "WHERE lease_id = ? AND state = 'open'",
            (time.time(), reason, lease_id),
        )

    def tighten(
        self,
        lease_id: str,
        *,
        max_spend: Optional[float] = None,
        max_hours: Optional[float] = None,
        workers: Optional[int] = None,
        loosen: bool = False,
    ) -> Lease:
        """Change an open lease's limits.

        Tightening is always allowed. **Raising one requires `loosen`** — the caller saying it
        meant to, which the console and the CLI only do after the operator has typed the new
        value again (D49). Raising is permitted at all because the same operator can open a
        second lease with any cap they like; refusing it only made them do that, and lose the
        history of the first.
        """
        _finite(max_spend=max_spend, max_hours=max_hours, workers=workers)
        lease = self.get(lease_id)
        if lease is None:
            raise LeaseRefused(f"no lease {lease_id!r}")
        if not lease.is_open:
            raise LeaseRefused(f"lease {lease_id!r} is closed; open a new one")
        if max_hours is not None and max_hours <= 0:
            raise LeaseRefused("a lease must keep a time limit above zero")
        if workers is not None and workers <= 0:
            raise LeaseRefused("a lease must keep at least one worker")
        if not loosen:
            if max_spend is not None and max_spend > lease.max_spend:
                raise LeaseRefused("raising the dollar cap must be confirmed: type the new value again")
            if max_hours is not None and max_hours > lease.max_hours:
                raise LeaseRefused("raising the time limit must be confirmed: type the new value again")
            if workers is not None and workers > lease.workers:
                raise LeaseRefused("raising the worker count must be confirmed: type the new value again")
        if max_spend is not None and max_spend <= 0:
            raise LeaseRefused("a lease that may rent must keep a dollar cap above zero")
        self.db.execute(
            "UPDATE leases SET max_spend = ?, max_hours = ?, workers = ? WHERE lease_id = ?",
            (
                max_spend if max_spend is not None else lease.max_spend,
                max_hours if max_hours is not None else lease.max_hours,
                workers if workers is not None else lease.workers,
                lease_id,
            ),
        )
        return self.get(lease_id)  # type: ignore[return-value]

    def get(self, lease_id: str) -> Optional[Lease]:
        rows = self.db.query("SELECT * FROM leases WHERE lease_id = ?", (lease_id,))
        return _to_lease(rows[0]) if rows else None

    def open_leases(self) -> list[Lease]:
        return [
            _to_lease(row)
            for row in self.db.query("SELECT * FROM leases WHERE state = 'open' ORDER BY opened_at")
        ]

    def all(self) -> list[Lease]:
        return [_to_lease(row) for row in self.db.query("SELECT * FROM leases ORDER BY opened_at")]


def _to_lease(row: Any) -> Lease:
    return Lease(
        lease_id=row["lease_id"],
        workers=row["workers"],
        max_hours=row["max_hours"],
        max_spend=row["max_spend"],
        allow_rent=bool(row["allow_rent"]),
        max_all_in_hourly=row["bid_ceiling"],
        state=row["state"],
        opened_at=row["opened_at"],
        closed_at=row["closed_at"],
        closed_reason=row["closed_reason"],
        workload=row["workload"],
    )


class EventLog:
    """Every decision, with the numbers behind it, kept verbatim."""

    def __init__(self, database: Database):
        self.db = database

    def record(
        self,
        kind: str,
        summary: str,
        *,
        numbers: Optional[dict[str, Any]] = None,
        host_id: Optional[str] = None,
        lease_id: Optional[str] = None,
    ) -> None:
        self.db.execute(
            "INSERT INTO events (ts, kind, host_id, lease_id, summary, numbers) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (time.time(), kind, host_id, lease_id, summary, json.dumps(numbers or {})),
        )

    def since(self, after_id: int, limit: int = 200) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT * FROM events WHERE id > ? ORDER BY id ASC LIMIT ?", (after_id, limit)
        )
        return [{**dict(row), "numbers": json.loads(row["numbers"])} for row in rows]

    def recent(
        self, limit: int = 100, kind: Optional[str] = None, host_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        where, params = [], []
        if kind is not None:
            where.append("kind = ?")
            params.append(kind)
        if host_id is not None:
            where.append("host_id = ?")
            params.append(host_id)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        rows = self.db.query(
            f"SELECT * FROM events{clause} ORDER BY id DESC LIMIT ?", (*params, limit)
        )
        return [{**dict(row), "numbers": json.loads(row["numbers"])} for row in rows]


class SpendLedger:
    """Append-only cost events. The pool's own estimate and the provider's figure are both
    recorded, and caps are enforced on whichever is higher (spec §4)."""

    def __init__(self, database: Database):
        self.db = database

    def record(self, *, lease_id: Optional[str], host_id: Optional[str], source: str, amount: float,
               connection: Optional[str] = None) -> None:
        """`connection`: the provider connection the money went to (D129); None for a row from
        before connections, read as the pool's legacy connection."""
        self.db.execute(
            "INSERT INTO spend (ts, lease_id, host_id, source, amount, connection) VALUES (?, ?, ?, ?, ?, ?)",
            (time.time(), lease_id, host_id, source, amount, connection),
        )

    def reported_at_by_connection(self, since: float) -> dict[Optional[str], float]:
        """When a provider-reported figure was last read for each connection, of those at or after
        `since` (a Unix time) — None for rows from before connections (D318). A figure read after
        its machine's release counts from when it was read (D323)."""
        rows = self.db.query("SELECT connection, MAX(COALESCE(read_at, ts)) AS at FROM spend "
                             "WHERE source = 'reported' AND COALESCE(read_at, ts) >= ? GROUP BY connection", (since,))
        return {row["connection"]: float(row["at"]) for row in rows}

    def latest_by_host(self, lease_id: str) -> list[dict[str, Any]]:
        """Each host's (and volume's) newest figure per source on a lease, with the connection it
        was written under — `host_id`, `source`, `amount`, `connection` (D318) — and `read_at`,
        set where a provider's figure was read after its machine was released (D323)."""
        rows = self.db.query(
            """
            SELECT host_id, source, amount, connection, read_at FROM spend s
            WHERE lease_id = ? AND id = (
                SELECT MAX(id) FROM spend
                WHERE lease_id = s.lease_id AND host_id IS s.host_id AND source = s.source
            )
            """,
            (lease_id,),
        )
        return [dict(row) for row in rows]

    def spent_on(self, lease_id: str) -> tuple[float, bool]:
        """(what a lease has spent, whether that is settled) — for the router, which has no fleet
        (D397). The figure caps are enforced on, as `Fleet.lease_spend` counts it: each host's and
        volume's higher of the pool's estimate and the provider's report. Settled: no machine on the
        lease is recorded still, none released has its charge asked for still (D323), and no volume
        of it is left. Read before the figures, which are written before a charge stops being asked
        for: one called settled is never short of the last."""
        open_still = self.db.query(
            "SELECT EXISTS (SELECT 1 FROM hosts WHERE lease_id = ?) "
            "OR EXISTS (SELECT 1 FROM charges_awaited WHERE lease_id = ?) "
            "OR EXISTS (SELECT 1 FROM workload_volumes WHERE lease_id = ? AND deleted_at IS NULL) AS n",
            (lease_id, lease_id, lease_id))[0]["n"]
        # `latest_by_host`'s rows, found from the index alone: the router's requests share this lock.
        newest = self.db.query(
            "SELECT s.host_id, s.amount FROM spend s JOIN (SELECT MAX(id) AS id FROM spend WHERE lease_id = ? "
            "GROUP BY host_id, source) n ON n.id = s.id", (lease_id,))
        highest: dict[Any, float] = {}
        for row in newest:
            highest[row["host_id"]] = max(highest.get(row["host_id"], 0.0), float(row["amount"] or 0.0))
        return sum(highest.values()), not open_still

    def newest_of(self, lease_id: str, host_id: str) -> dict[str, float]:
        """One host's newest figure per source on a lease: `{source: amount}`."""
        rows = self.db.query(
            "SELECT source, amount FROM spend s WHERE lease_id = ? AND host_id = ? AND id = ("
            "SELECT MAX(id) FROM spend WHERE lease_id = s.lease_id AND host_id = s.host_id AND source = s.source)",
            (lease_id, host_id))
        return {row["source"]: float(row["amount"] or 0.0) for row in rows}

    def record_after_release(self, *, lease_id: str, host_id: str, connection: Optional[str], amount: float,
                             since: float, released_at: float, read_at: float) -> None:
        """A provider's figure for a machine, read after its release (D323), written as the running
        total it would have been read as while the machine ran: what it adds to the last figure read
        (`since`) is spread over the hours the pool's estimate rose in, in proportion — each hour's
        row at that hour's last estimate, the last row the figure itself. So an hour's or a day's
        spend, a burst's today among them, counts it when the machine ran, and the newest row is the
        figure. With no estimate to spread it by, or nothing added, one row at the release."""
        hours = [] if amount <= since else self.db.query(
            "SELECT MAX(ts) AS ts, MAX(amount) AS estimate FROM spend WHERE lease_id = ? AND host_id = ? "
            "AND source = 'estimate' GROUP BY CAST(ts / 3600 AS INTEGER) ORDER BY 1", (lease_id, host_id))
        whole = max((float(h["estimate"] or 0.0) for h in hours), default=0.0)
        rows: list[tuple[float, float]] = []
        if whole > 0:
            for hour in hours:
                share = since + (amount - since) * min(1.0, float(hour["estimate"] or 0.0) / whole)
                if not rows or share > rows[-1][1]:
                    rows.append((float(hour["ts"]), share))
        if rows and abs(rows[-1][1] - amount) < 1e-9:
            rows[-1] = (rows[-1][0], amount)  # the figure itself, not its float sum
        else:
            rows.append((rows[-1][0] if rows else released_at, amount))
        with self.db.transaction() as conn:
            conn.executemany(
                "INSERT INTO spend (ts, lease_id, host_id, source, amount, connection, read_at) "
                "VALUES (?, ?, ?, 'reported', ?, ?, ?)",
                [(ts, lease_id, host_id, share, connection, read_at) for ts, share in rows])

    # --- charges still read after a machine's release (D323) ---

    def await_charges(self, *, connection: str, instance_id: str, label: Optional[str], machine_id: Optional[str],
                      host_id: str, lease_id: str, released_at: float, charges_base: float = 0.0) -> None:
        """A released machine whose provider's charge for it is still to be read. Once: a machine
        released twice — its release verified, then found gone again at a restart before its record
        was dropped — keeps when it was first released, and its base."""
        self.db.execute(
            "INSERT OR IGNORE INTO charges_awaited (connection, instance_id, label, machine_id, host_id, lease_id, "
            "released_at, charges_base) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (connection, instance_id, label, machine_id, host_id, lease_id, released_at, charges_base))

    def awaited(self) -> list[dict[str, Any]]:
        """Every released machine whose charge is still read, oldest release first."""
        return [dict(row) for row in self.db.query("SELECT * FROM charges_awaited ORDER BY released_at, instance_id")]

    def awaited_by_lease(self) -> dict[str, int]:
        """How many of each lease's released machines are still awaited."""
        return {row["lease_id"]: int(row["n"]) for row in self.db.query(
            "SELECT lease_id, COUNT(*) AS n FROM charges_awaited GROUP BY lease_id")}

    def stop_awaiting(self, connection: str, instance_id: str) -> None:
        self.db.execute("DELETE FROM charges_awaited WHERE connection = ? AND instance_id = ?",
                        (connection, instance_id))

    def latest_for_lease(self, lease_id: str) -> dict[str, float]:
        """The most recent figure per host per source, summed — costs accumulate per host, so
        adding every sample would count the same dollars many times over."""
        rows = self.db.query(
            """
            SELECT source, host_id, amount FROM spend s
            WHERE lease_id = ? AND id = (
                SELECT MAX(id) FROM spend
                WHERE lease_id = s.lease_id AND host_id IS s.host_id AND source = s.source
            )
            """,
            (lease_id,),
        )
        totals = {"estimate": 0.0, "reported": 0.0}
        for row in rows:
            totals[row["source"]] = totals.get(row["source"], 0.0) + row["amount"]
        return totals
