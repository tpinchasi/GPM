"""Hosted APIs' budgets, held by the router before it spends (S11, D165, D166).

A request may go to a hosted API only if its **worst case** — its prompt's size and the most it
may generate, at the build's prices — fits every budget it counts towards: per request, what is
left today, what is left this month (UTC days and months). That amount is held while the request
runs, so requests in flight together can never take a budget past its limit; when the answer
ends the hold is replaced by what it really cost, from the answer's own token counts.

What was spent is written to the request log with each answer, and read back from it when the
router starts, so a restart forgets nothing it spent. Nothing here does I/O on the request path:
the log is read once, at start, off the event loop.
"""

from __future__ import annotations

import dataclasses
import datetime
import threading
import time
from typing import Any, Optional

from ..config import Budget


def day_and_month(when: Optional[float] = None) -> tuple[str, str]:
    """The UTC day and month a moment falls in — the periods a budget is counted in."""
    moment = datetime.datetime.fromtimestamp(when, datetime.timezone.utc) if when is not None else \
        datetime.datetime.now(datetime.timezone.utc)
    return moment.strftime("%Y-%m-%d"), moment.strftime("%Y-%m")


def period_starts(when: Optional[float] = None) -> tuple[float, float]:
    """The start of the UTC day and of the UTC month, as timestamps."""
    moment = datetime.datetime.fromtimestamp(when, datetime.timezone.utc) if when is not None else \
        datetime.datetime.now(datetime.timezone.utc)
    day = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return day.timestamp(), day.replace(day=1).timestamp()


def seconds_until_reset(limit: str, when: Optional[float] = None) -> Optional[float]:
    """Seconds from `when` until the period of a refusing limit starts again (DBUDGET-FINAL): the
    next UTC day for `per_day`, the next UTC month for `per_month` — a serving plan's source's
    `<source>/per_day` alike. None for any other limit (`per_request` never resets)."""
    period = limit.rsplit("/", 1)[-1]
    moment = datetime.datetime.fromtimestamp(when, datetime.timezone.utc) if when is not None else \
        datetime.datetime.now(datetime.timezone.utc)
    day = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "per_day":
        following = day + datetime.timedelta(days=1)
    elif period == "per_month":
        following = (day.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
    else:
        return None
    return (following - moment).total_seconds()


@dataclasses.dataclass
class Hold:
    """Dollars held for one request until its answer says what it cost — against one budget of
    its workload (`budget_id`; "" the one a workload without a serving plan has) and, always, the
    workload's hosted total. `route` is the role and source that paid (S19), where a plan says.
    `capped`: what it is charged is never more than it holds — for a charge the pool works out from
    what a provider sends back (a clip's length, D340), where the hold is the most the
    provider bills; a provider's own usage of tokens is charged as it says, past its hold or not."""

    workload: Optional[str]
    amount: float
    day: str
    month: str
    settled: bool = False
    budget_id: str = ""
    route: Optional[str] = None
    capped: bool = False


def days_in_month(when: Optional[float] = None) -> int:
    moment = datetime.datetime.fromtimestamp(when, datetime.timezone.utc) if when is not None else \
        datetime.datetime.now(datetime.timezone.utc)
    following = (moment.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
    return (following - datetime.timedelta(days=1)).day


class HostedBudgets:
    """What each workload has spent on hosted APIs, and holds for requests in flight.

    `None` is the shared workload. A workload with no budget never reaches a hosted API. Spending
    is kept per budget (S19, §14.2: a serving plan's sources each have one; `""` is the one budget
    of a workload without a plan, and every row recorded before budgets had ids) and per workload
    in total — the one hosted total a plan's sources share, which counts everything spent under
    any id, so renaming a budget gives nothing back."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spent: dict[tuple[Optional[str], Optional[str], str], float] = {}
        self._held: dict[tuple[Optional[str], Optional[str], str], float] = {}

    #: The key the workload's total is kept under: None, which no budget id can be.
    _TOTAL: Optional[str] = None

    # --- from the request log, once ---

    def load(self, rows: list[Any]) -> None:
        """Rows of (workload, ts, cost_usd[, budget]) for this month's hosted answers."""
        with self._lock:
            self._spent.clear()
            for row in rows:
                cost = row["cost_usd"]
                if not cost:
                    continue
                budget_id = (row["budget"] if "budget" in row.keys() else None) or ""
                day, month = day_and_month(row["ts"])
                for period in (day, month):
                    for key in ((row["workload"], budget_id, period), (row["workload"], self._TOTAL, period)):
                        self._spent[key] = self._spent.get(key, 0.0) + float(cost)

    # --- the request path ---

    def _used(self, workload: Optional[str], budget_id: Optional[str], period: str) -> float:
        key = (workload, budget_id, period)
        return self._spent.get(key, 0.0) + self._held.get(key, 0.0)

    def hold(self, workload: Optional[str], budget: Optional[Budget], amount: float,
             now: Optional[float] = None, *, budget_id: str = "",
             total: Optional[dict[str, float]] = None, route: Optional[str] = None,
             capped: bool = False, refused: Optional[list[str]] = None,
             fits_at: Optional[dict[str, Optional[float]]] = None) -> Optional[Hold]:
        """Hold `amount` against every limit of `budget` (kept as `budget_id`) and of the
        workload's hosted `total`, where it has one; or None where any would be passed — and then
        the limit that refused it left as the one item of `refused`, where given (D375; a
        request held again and again while it waits keeps only its latest):
        `per_request`, `per_day`, `per_month`, a serving plan's source's as `<source>/<limit>`.
        And, where `fits_at` is given, when this request could first fit this budget, kept under
        `budget_id` (DBUDGET-FINAL): the latest start of a UTC day or month among every limit it
        is over now — its own and the workload's total — or None where it can never fit, being
        larger than one of them by itself. What a request in flight may settle for less is not
        counted: this is the most it may have to wait, not a promise."""
        if budget is None:
            return None
        day, month = day_and_month(now)
        # A workload's one budget (no plan) bounds everything it spends, as it always did.
        counted = budget_id or self._TOTAL

        def when_it_fits() -> Optional[float]:
            moment = now if now is not None else time.time()
            limits = [(name, getattr(budget, name), counted, period) for name, period in
                      (("per_request", None), ("per_day", day), ("per_month", month))]
            if total is not None:
                limits += [(name, total.get(name), self._TOTAL, period)
                           for name, period in (("per_day", day), ("per_month", month))]
            latest = moment
            for name, limit, kept, period in limits:
                if limit is None:
                    continue
                used = 0.0 if period is None else self._used(workload, kept, period)
                if used + amount <= limit:
                    continue
                if amount > limit:
                    return None  # over this limit by itself: no period starting again helps
                latest = max(latest, moment + (seconds_until_reset(name, moment) or 0.0))
            return latest

        def no(limit: str) -> None:
            if refused is not None:
                refused[:] = [f"{budget_id}/{limit}" if budget_id else limit]
            if fits_at is not None:
                fits_at[budget_id] = when_it_fits()
            return None

        with self._lock:
            if budget.per_request is not None and amount > budget.per_request:
                return no("per_request")
            if budget.per_day is not None and self._used(workload, counted, day) + amount > budget.per_day:
                return no("per_day")
            if budget.per_month is not None and self._used(workload, counted, month) + amount > budget.per_month:
                return no("per_month")
            if total is not None:
                for period, name in ((day, "per_day"), (month, "per_month")):
                    limit = total.get(name)
                    if limit is not None and self._used(workload, self._TOTAL, period) + amount > limit:
                        # The workload's total over all its sources: its own limit, by its plain name.
                        if refused is not None:
                            refused[:] = [name]
                        if fits_at is not None:
                            fits_at[budget_id] = when_it_fits()
                        return None
            ids = {budget_id, self._TOTAL}
            for period in (day, month):
                for held_id in ids:
                    key = (workload, held_id, period)
                    self._held[key] = self._held.get(key, 0.0) + amount
        return Hold(workload, amount, day, month, budget_id=budget_id, route=route, capped=capped)

    def hold_again(self, workload: Optional[str], amount: float, now: Optional[float] = None, *,
                   budget_id: str = "", capped: bool = False) -> Hold:
        """Hold again what a hosted API's clip was held at when it was started (D340), by a
        router taking it over: the provider is making it whatever the budget says now, so nothing is
        checked — what it costs is charged when it ends, as every hold is settled."""
        day, month = day_and_month(now)
        with self._lock:
            for period in (day, month):
                for held_id in {budget_id, self._TOTAL}:
                    key = (workload, held_id, period)
                    self._held[key] = self._held.get(key, 0.0) + amount
        return Hold(workload, amount, day, month, budget_id=budget_id, capped=capped)

    def settle(self, hold: Hold, cost: Optional[float]) -> float:
        """Replace the hold with what the answer cost — the hold itself where it could not be
        read (a stream cut before its usage) — and return what was charged. `cost` of 0: refused
        by the provider, nothing spent. A `capped` hold is charged at most what it holds."""
        charged = hold.amount if cost is None else max(0.0, cost)
        if hold.capped:
            charged = min(charged, hold.amount)
        with self._lock:
            if hold.settled:
                return 0.0
            hold.settled = True
            for period in (hold.day, hold.month):
                for held_id in {hold.budget_id, self._TOTAL}:
                    key = (hold.workload, held_id, period)
                    self._held[key] = max(0.0, self._held.get(key, 0.0) - hold.amount)
                    self._spent[key] = self._spent.get(key, 0.0) + charged
        return charged

    def left(self, workload: Optional[str], budget: Optional[Any], now: Optional[float] = None,
             budget_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        """What a budget allows and what is left of it, for `GET /pool/status`: the workload's
        total (`budget_id` None), or one budget's. `budget` has `per_day` / `per_month` (and
        optionally `per_request`), as a Budget or a dict."""
        if budget is None:
            return None
        limits = budget if isinstance(budget, dict) else budget.model_dump(exclude_none=True)
        day, month = day_and_month(now)
        kept = self._TOTAL if budget_id is None else budget_id
        with self._lock:
            spent_day = self._spent.get((workload, kept, day), 0.0)
            spent_month = self._spent.get((workload, kept, month), 0.0)
        answer: dict[str, Any] = {"spent_today_usd": round(spent_day, 6), "spent_this_month_usd": round(spent_month, 6)}
        if limits.get("per_request") is not None:
            answer["per_request_usd"] = limits["per_request"]
        if limits.get("per_day") is not None:
            answer["per_day_usd"] = limits["per_day"]
            answer["left_today_usd"] = round(max(0.0, limits["per_day"] - spent_day), 6)
        if limits.get("per_month") is not None:
            answer["per_month_usd"] = limits["per_month"]
            answer["left_this_month_usd"] = round(max(0.0, limits["per_month"] - spent_month), 6)
        return answer
