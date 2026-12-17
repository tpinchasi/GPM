"""A hosted budget nearly spent, and spent, said in the event log (DBUDGET-THRESHOLD).

Each supervisor pass reads what every hosted budget's workload has spent this UTC day and month
from the request log — the shared one (`pool.bursts.hosted`) and each running workload's own —
and, for each of its day's and month's limits, records one event when what it spent first
reaches the budget's `alert_at` share of the limit (`hosted_budget_alert`), and one when it
reaches the limit itself (`hosted_budget_reached`). Each is recorded once a period for each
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

    def _spent(self, since: float) -> dict[Optional[str], float]:
        rows = self.supervisor.db.query(
            "SELECT workload, SUM(cost_usd) AS spent FROM request_log WHERE ts >= ? AND cost_usd > 0 GROUP BY workload",
            (since,))
        return {row["workload"]: float(row["spent"] or 0.0) for row in rows}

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
        spent = {limit: self._spent(start) for limit, (_, start) in spans.items()}
        said = self._said(month_start)
        recorded = 0
        for workload, budget in budgets:
            for limit, (period, _) in spans.items():
                most = getattr(budget, limit)
                if most is None:
                    continue
                used = spent[limit].get(workload, 0.0)
                share = used / most
                kind = REACHED if share >= 1.0 else ALERT if share >= budget.alert_share else None
                if kind is None:
                    continue
                if (kind, workload, limit, period) in said or (REACHED, workload, limit, period) in said:
                    continue
                whose = f"workload {workload!r}'s" if workload is not None else "the pool's shared"
                words = "a day" if limit == "per_day" else "a month"
                summary = (f"{whose} hosted budget has spent ${used:.2f} of ${most:.2f} {words} ({share:.0%}) in {period}"
                           + ("; requests that find no machine wait for one until the next period"
                              if kind == REACHED else f", past its alert at {budget.alert_share:.0%}"))
                self.supervisor.events.record(kind, summary, numbers={
                    "workload": workload, "limit": limit, "period": period, "limit_usd": most,
                    "spent_usd": round(used, 6), "share": round(share, 4), "alert_at": budget.alert_share})
                said.add((kind, workload, limit, period))
                recorded += 1
        return recorded
