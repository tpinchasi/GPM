"""A hosted budget nearly spent, and spent, recorded once a period in the event log
(DBUDGET-THRESHOLD): through a real supervisor pass and the control API's event list, and the
rule itself against a supervisor's parts with the clock given.
"""

import datetime
import json
import types
import uuid

import httpx
import pytest
from fakes.harness import EngineSpec, ServerHandle, pool_harness
from gpm_server.config import AuthConfig, Budget, PoolConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog
from gpm_server.supervisor.budget_alerts import ALERT, REACHED, BudgetAlerts, periods
from gpm_server.supervisor.control import create_control_app

ADMIN_KEY = "gpmx_budget_alerts_admin"
UTC = datetime.timezone.utc
#: Mid-month, mid-day: yesterday and last month are clear of today.
NOW = datetime.datetime(2026, 12, 17, 12, 0, tzinfo=UTC).timestamp()


def spend(db: Database, dollars: float, *, workload=None, ts=None) -> None:
    db.execute("INSERT INTO request_log (ts, request_id, outcome, workload, cost_usd) VALUES (?, ?, 'ok', ?, ?)",
               (ts if ts is not None else NOW, uuid.uuid4().hex, workload, dollars))


def refuse(db: Database, *, workload=None, ts=None) -> None:
    """A request the router refused for the budget, as it records one."""
    db.execute("INSERT INTO request_log (ts, request_id, outcome, workload, reason) "
               "VALUES (?, ?, 'rejected', ?, 'hosted_budget_spent')", (ts if ts is not None else NOW, uuid.uuid4().hex, workload))


def events(db: Database, kind=None):
    return [e for e in EventLog(db).recent(limit=100) if (kind is None and e["kind"] in (ALERT, REACHED))
            or e["kind"] == kind]


# --- the rule, with the clock given ---


def parts(tmp_path, budget=None, workloads=()):
    db = Database(tmp_path / "gpm.sqlite3")
    pool = {"model_set": ["m"]}
    if budget is not None:
        pool["bursts"] = {"hosted": {"budget": budget}}
    config = PoolConfig.model_validate({"pool": pool, "auth": {"app_keys": ["k"]},
                                         "hosts": [{"id": "h", "kind": "local",
                                                    "transport": {"type": "http", "base_url": "http://127.0.0.1:9"}}]})
    supervisor = types.SimpleNamespace(config=config, db=db, events=EventLog(db),
                                       workloads=types.SimpleNamespace(store=types.SimpleNamespace(active=lambda: list(workloads))))
    return BudgetAlerts(supervisor), db


def test_nothing_is_said_below_the_share_and_the_alert_once_a_period_past_it(tmp_path):
    alerts, db = parts(tmp_path, {"per_day": 1.0, "per_month": 10.0})
    spend(db, 0.79)
    assert alerts.pass_once(NOW) == 0
    spend(db, 0.02)
    assert alerts.pass_once(NOW) == 1
    (said,) = events(db)
    assert said["kind"] == ALERT
    assert said["numbers"] == {"workload": None, "limit": "per_day", "period": "2026-12-17", "limit_usd": 1.0,
                               "spent_usd": pytest.approx(0.81), "share": pytest.approx(0.81), "alert_at": 0.8}
    assert "$0.81 of $1.00 a day" in said["summary"]
    assert alerts.pass_once(NOW) == 0 and alerts.pass_once(NOW + 3600) == 0, "once a period"


def test_the_limit_reached_is_said_once_and_a_level_passed_with_it_is_not_said_apart(tmp_path):
    alerts, db = parts(tmp_path, {"per_day": 1.0})
    spend(db, 0.9)
    alerts.pass_once(NOW)
    spend(db, 0.1)
    assert alerts.pass_once(NOW) == 1 and alerts.pass_once(NOW) == 0
    assert [e["kind"] for e in events(db)] == [REACHED, ALERT]
    assert "wait for one until the next period" in events(db, REACHED)[0]["summary"]
    # The next day starts again: straight past the limit, only the limit is said.
    tomorrow = NOW + 86400
    spend(db, 1.5, ts=tomorrow)
    assert alerts.pass_once(tomorrow) == 1
    latest = events(db)[0]
    assert latest["kind"] == REACHED and latest["numbers"]["period"] == "2026-12-18"


def test_a_refusal_for_the_budget_past_the_alert_share_is_the_limit_reached(tmp_path):
    alerts, db = parts(tmp_path, {"per_day": 1.0, "per_month": 10.0})
    spend(db, 0.85)
    refuse(db)
    refuse(db)
    assert alerts.pass_once(NOW) == 1, "the day's: the month's is far from its limit, and the day accounts for it"
    (said,) = events(db)
    assert said["kind"] == REACHED and said["numbers"]["limit"] == "per_day"
    assert said["numbers"]["refused"] == 2 and said["numbers"]["by_refusal"] is True
    assert said["numbers"]["spent_usd"] == pytest.approx(0.85) and said["numbers"]["limit_usd"] == 1.0
    assert said["numbers"]["share"] == pytest.approx(0.85) and "2 request(s) refused" in said["summary"]
    refuse(db)
    assert alerts.pass_once(NOW) == 0, "once a period"


def test_a_refusal_far_below_the_limits_is_a_requests_own_size_and_says_nothing(tmp_path):
    alerts, db = parts(tmp_path, {"per_request": 0.1, "per_day": 1.0})
    spend(db, 0.2)
    refuse(db)
    assert alerts.pass_once(NOW) == 0


def test_a_refusal_the_day_cannot_account_for_is_the_months(tmp_path):
    alerts, db = parts(tmp_path, {"per_day": 100.0, "per_month": 10.0})
    spend(db, 8.5, ts=datetime.datetime(2026, 12, 3, tzinfo=UTC).timestamp())
    refuse(db)
    assert alerts.pass_once(NOW) == 1
    (said,) = events(db)
    assert said["kind"] == REACHED and said["numbers"]["limit"] == "per_month" and said["numbers"]["refused"] == 1


def test_the_reads_use_their_own_indexes(tmp_path):
    _, db = parts(tmp_path, {"per_day": 1.0})
    for query, index in (("SELECT SUM(cost_usd) FROM request_log WHERE workload IS ? AND ts >= ? AND cost_usd > 0",
                          "request_log_costed"),
                         ("SELECT COUNT(*) FROM request_log WHERE workload IS ? AND ts >= ? "
                          "AND reason = 'hosted_budget_spent'", "request_log_budget_spent")):
        plan = " ".join(str(tuple(row)) for row in db.query("EXPLAIN QUERY PLAN " + query, (None, NOW)))
        assert index in plan, plan


def test_a_months_limit_is_counted_over_the_month_and_said_for_the_month(tmp_path):
    alerts, db = parts(tmp_path, {"per_day": 100.0, "per_month": 10.0})
    last_month = datetime.datetime(2026, 11, 30, 12, tzinfo=UTC).timestamp()
    spend(db, 50.0, ts=last_month)  # another month's: counts for nothing now
    for day in (1, 5, 16):
        spend(db, 3.0, ts=datetime.datetime(2026, 12, day, 9, tzinfo=UTC).timestamp())
    assert alerts.pass_once(NOW) == 1
    (said,) = events(db)
    assert said["numbers"]["limit"] == "per_month" and said["numbers"]["period"] == "2026-12"
    assert said["numbers"]["spent_usd"] == pytest.approx(9.0)


def test_a_budgets_own_share_is_used(tmp_path):
    alerts, db = parts(tmp_path, {"per_day": 2.0, "alert_at": 0.5})
    spend(db, 1.0)
    assert alerts.pass_once(NOW) == 1 and events(db)[0]["numbers"]["alert_at"] == 0.5
    only_the_limit, db2 = parts(tmp_path / "x", {"per_day": 2.0, "alert_at": 1})
    spend(db2, 1.9)
    assert only_the_limit.pass_once(NOW) == 0


def test_a_running_workloads_own_budget_is_watched_by_its_own_spending(tmp_path):
    running = types.SimpleNamespace(name="research", state="serving",
                                    policy={"hosted": {"after_s": 0, "budget": {"per_day": 1.0}}})
    ended = types.SimpleNamespace(name="old", state="ended", policy={"hosted": {"budget": {"per_day": 1.0}}})
    alerts, db = parts(tmp_path, None, workloads=[running, ended])
    spend(db, 5.0)  # the shared workload's, which has no budget here
    spend(db, 5.0, workload="old")
    spend(db, 0.85, workload="research")
    assert alerts.pass_once(NOW) == 1
    (said,) = events(db)
    assert said["numbers"]["workload"] == "research" and "workload 'research'" in said["summary"]


def test_periods_are_utc_days_and_months():
    spans = periods(NOW)
    assert spans["per_day"] == ("2026-12-17", datetime.datetime(2026, 12, 17, tzinfo=UTC).timestamp())
    assert spans["per_month"] == ("2026-12", datetime.datetime(2026, 12, 1, tzinfo=UTC).timestamp())


# --- the configuration ---


@pytest.mark.parametrize("share", [0, -0.1, 1.01])
def test_a_share_outside_what_a_limit_has_is_refused(share):
    with pytest.raises(ValueError, match="alert_at"):
        Budget.model_validate({"per_day": 1.0, "alert_at": share})


def test_a_rented_burst_takes_no_alert_share():
    from gpm_server.config import RentedBurst

    with pytest.raises(ValueError, match="alert_at is a hosted budget's"):
        RentedBurst.model_validate({"max_hosts": 1, "budget": {"per_day": 5.0, "alert_at": 0.5}})
    assert Budget.model_validate({"per_day": 1.0}).alert_share == Budget.ALERT_AT == 0.8


# --- through the pool: a supervisor pass, and the control API's event list ---


def test_a_pass_records_the_alert_and_the_control_api_lists_it_by_kind(monkeypatch):
    with pool_harness([EngineSpec(id="box", resident={"llama:7b"})], model_set=["llama:7b"],
                      pool_settings={"bursts": {"hosted": {"budget": {"per_day": 1.0, "per_month": 20.0}}}}) as pool:
        import time

        spend(pool.database, 0.9, ts=time.time())
        pool.reprobe()
        pool.reprobe()
        config = pool.supervisor.config.model_copy(update={"auth": AuthConfig(app_keys=["k"], admin_keys=[ADMIN_KEY])})
        server = ServerHandle(create_control_app(pool.supervisor, config), pool.loop)
        try:
            with httpx.Client(base_url=server.base_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}) as admin:
                listed = admin.get("/pool/events", params={"kind": ALERT}).json()["events"]
                assert len(listed) == 1 and listed[0]["numbers"]["limit"] == "per_day"
                assert admin.get("/pool/events", params={"kind": REACHED}).json()["events"] == []
                shared = admin.get("/pool/spending").json()["hosted"]["budgets"][0]
                assert shared["workload"] is None and shared["alert_at"] == 0.8
        finally:
            server.stop()
        assert json.dumps(listed)  # what the console reads is plain JSON
