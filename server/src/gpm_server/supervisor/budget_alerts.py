"""A hosted budget nearly spent, and spent, said in the event log (DBUDGET-THRESHOLD).

Each supervisor pass reads what every hosted budget's workload has spent this UTC day and month
from the request log — the shared one (`pool.bursts.hosted`) and each running workload's own —
and, for each of its day's and month's limits, records one event when what it spent first
reaches the budget's `alert_at` share of the limit (`hosted_budget_alert`), and one when it
reaches the limit itself (`hosted_budget_reached`). The router holds each request's worst case,
so it refuses (`hosted_budget_spent`) before what was spent reaches a limit exactly: a limit is
also taken as reached once the router has refused a request of that workload by that very limit
in its period — the request log's row says which limit refused it (`budget_limit`). A refusal by
`per_request` is a request's own size and never counts; a refusal recorded before rows said their
limit counts for nothing. Each is recorded once a period for each
limit: the event log is what says it was, so a restarted supervisor says nothing twice. A level
passed together with a higher one is said once, by the higher.

Nothing here spends, refuses or calls out: the router enforces the budgets (router/budgets.py),
and the pool never calls into an app — an operator or an app reads these from the control API's
event list, filtered by kind.
"""

from __future__ import annotations

import datetime
import json
import logging
import time
from typing import Any, Optional

from ..config import Budget

log = logging.getLogger(__name__)

ALERT = "hosted_budget_alert"
REACHED = "hosted_budget_reached"
KINDS = (ALERT, REACHED)


def periods(now: float) -> dict[str, tuple[str, float]]:
    """Each limit's period now: its name (`2026-12-17`, `2026-12`) and when it began, UTC."""
    moment = datetime.datetime.fromtimestamp(now, datetime.timezone.utc)
    day = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return {"per_day": (day.strftime("%Y-%m-%d"), day.timestamp()),
            "per_month": (day.strftime("%Y-%m"), day.replace(day=1).timestamp())}


class BudgetAlerts:
    def __init__(self, supervisor: Any):
        self.supervisor = supervisor

    def budgets(self) -> list[tuple[Optional[str], Budget]]:
        """Every hosted budget in force: the shared workload's (None), then each running workload's."""
        found: list[tuple[Optional[str], Budget]] = []
        shared = self.supervisor.config.pool.bursts.hosted
        if shared is not None:
            found.append((None, shared.budget))
        for workload in self.supervisor.workloads.store.active():
            if workload.state not in ("preparing", "serving"):
                continue
            hosted = (workload.policy or {}).get("hosted")
            raw = hosted.get("budget") if isinstance(hosted, dict) else None
            if not isinstance(raw, dict):
                continue
            try:
                found.append((workload.name, Budget.model_validate(raw)))
            except Exception:  # noqa: BLE001 - a budget written before a rule changed is not this check's to refuse
                log.warning("workload %s's hosted budget could not be read for its alerts", workload.name)
        return found

    def _read(self, workload: Optional[str], limit: str, since: float) -> tuple[float, int]:
        """(dollars spent, requests refused by this very limit) of one workload since a moment —
        each from its own partial index (db.py), so a pass never reads the whole log."""
        spent = self.supervisor.db.query(
            "SELECT SUM(cost_usd) AS spent FROM request_log WHERE workload IS ? AND ts >= ? AND cost_usd > 0",
            (workload, since))[0]["spent"]
        refused = self.supervisor.db.query(
            "SELECT COUNT(*) AS n FROM request_log WHERE workload IS ? AND budget_limit = ? AND ts >= ? "
            "AND reason = 'hosted_budget_spent'", (workload, limit, since))[0]["n"]
        return float(spent or 0.0), int(refused or 0)

    def _said(self, since: float) -> set[tuple[str, Optional[str], str, str]]:
        """(kind, workload, limit, period) of every such event recorded since a moment."""
        marks = ",".join("?" for _ in KINDS)
        rows = self.supervisor.db.query(
            f"SELECT kind, numbers FROM events WHERE kind IN ({marks}) AND ts >= ?", (*KINDS, since))
        said = set()
        for row in rows:
            try:
                numbers = json.loads(row["numbers"])
            except ValueError:
                continue
            said.add((row["kind"], numbers.get("workload"), numbers.get("limit"), numbers.get("period")))
        return said

    def pass_once(self, now: Optional[float] = None) -> int:
        """Record what is due; how many events were recorded."""
        budgets = self.budgets()
        if not budgets:
            return 0
        now = time.time() if now is None else now
        spans = periods(now)
        month_start = spans["per_month"][1]
        said = self._said(month_start)
        recorded = 0
        for workload, budget in budgets:
            for limit, (period, start) in spans.items():
                most = getattr(budget, limit)
                if most is None:
                    continue
                used, refused = self._read(workload, limit, start)
                share = used / most
                kind = REACHED if share >= 1.0 or refused else ALERT if share >= budget.alert_share else None
                if kind is None:
                    continue
                if (kind, workload, limit, period) in said or (REACHED, workload, limit, period) in said:
                    continue
                whose = f"workload {workload!r}'s" if workload is not None else "the pool's shared"
                words = "a day" if limit == "per_day" else "a month"
                if kind == REACHED:
                    why = (f"; {refused} request(s) refused by it" if refused else "") + \
                        "; requests that find no machine wait for one until the next period"
                else:
                    why = f", past its alert at {budget.alert_share:.0%}"
                summary = f"{whose} hosted budget has spent ${used:.2f} of ${most:.2f} {words} ({share:.0%}) in {period}{why}"
                numbers = {"workload": workload, "limit": limit, "period": period, "limit_usd": most,
                           "spent_usd": round(used, 6), "share": round(share, 4), "alert_at": budget.alert_share}
                if kind == REACHED:
                    numbers |= {"refused": refused, "by_refusal": share < 1.0}
                self.supervisor.events.record(kind, summary, numbers=numbers)
                said.add((kind, workload, limit, period))
                recorded += 1
        return recorded
