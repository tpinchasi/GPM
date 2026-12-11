"""The `pool` command, driven through `main()` — every verb, not only the two that serve.

A verb that crashes before making its call is a verb nobody can use, and unit tests of the
functions behind it would never notice.
"""

import json

import pytest
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server.cli import main
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app

ADMIN_KEY = "gpmx_cli_admin"
APP_KEY = "gpma_cli_app"


@pytest.fixture
def control(tmp_path, monkeypatch):
    config = PoolConfig.model_validate(
        {
            "pool": {"name": "cli", "model_set": ["m1"], "probe_interval_s": 3600},
            "auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]},
            "hosts": [],
            "rented": {
                "provider": "fake", "engine": "ollama",
                "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 0.60},
                "scale": {"scale_up_after_s": 0},
            },
        }
    )
    loop = BackgroundLoop()
    database = Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(config, database)
    server = ServerHandle(create_control_app(supervisor, config), loop)
    monkeypatch.setenv("GPM_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("GPM_CONTROL_URL", server.base_url)
    supervisor.test_loop = loop  # for a test that rents a host on the fake provider first
    try:
        yield supervisor
    finally:
        server.stop()
        loop.stop()
        database.close()


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_every_read_only_verb_answers(control, capsys):
    for verb in (["account"], ["market"], ["plan"], ["events"], ["lease", "list"]):
        code, out, err = run(capsys, *verb)
        assert code == 0, f"{verb}: {err}"
        json.loads(out)  # the answer is the API's JSON, printed


def test_a_lease_can_be_opened_and_closed_from_the_command_line(control, capsys):
    code, out, _ = run(capsys, "lease", "open", "--workers", "2", "--max-spend", "1.5", "--allow-rent")
    assert code == 0
    lease_id = json.loads(out)["lease_id"]
    assert json.loads(out)["worst_case"]["dollars"] == 1.5
    assert json.loads(out)["stop_line"].startswith("Of its $1.50 cap, the lease stops at $1.12 on fake"), "D318"

    code, out, _ = run(capsys, "lease", "close", lease_id)
    assert code == 0
    assert control.leases.get(lease_id).state == "closed"


def test_a_lease_that_can_rent_needs_its_dollars_stated(control, capsys):
    code, out, err = run(capsys, "lease", "open", "--workers", "2", "--allow-rent")
    assert code == 1
    assert "dollar cap" in err


def test_the_app_key_is_refused_by_every_control_verb(control, capsys, monkeypatch):
    monkeypatch.setenv("GPM_ADMIN_KEY", APP_KEY)
    code, out, err = run(capsys, "account")
    assert code == 1
    assert "app key" in err


def test_a_missing_admin_key_is_said_plainly(control, capsys, monkeypatch):
    monkeypatch.delenv("GPM_ADMIN_KEY")
    code, out, err = run(capsys, "market")
    assert code == 2
    assert "GPM_ADMIN_KEY" in err


def test_an_unreachable_control_api_is_an_error_not_a_traceback(capsys, monkeypatch):
    monkeypatch.setenv("GPM_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("GPM_CONTROL_URL", "http://127.0.0.1:9")
    code, out, err = run(capsys, "plan")
    assert code == 1
    assert "could not reach" in err


def test_down_all_requires_saying_all(capsys):
    with pytest.raises(SystemExit):
        main(["down"])


def test_named_app_keys_and_stats_from_the_command_line(control, capsys):
    """D193, D196: `gpm app` makes, lists and revokes a named app key; `gpm stats` reads the stats."""
    code, out, err = run(capsys, "app", "create", "shop")
    assert code == 0, err
    key_id, key = out.split("\n")[0].split()[0], out.split("\n")[1]
    assert key.startswith("gpma_") and "only time the key is shown" in err
    code, out, _ = run(capsys, "app", "list")
    assert code == 0 and json.loads(out)["apps"][0]["app"] == "shop" and key not in out
    code, out, _ = run(capsys, "app", "revoke", "shop", "--key-id", key_id)
    assert code == 0 and json.loads(out)["revoked"] == [key_id]
    assert run(capsys, "app", "create", "Not A Name")[0] == 1
    code, out, err = run(capsys, "stats", "--range", "7d", "--by", "app")
    assert code == 0, err
    assert json.loads(out)["by"] == "app"


def test_an_app_name_is_sent_as_one_path_part(control, capsys):
    """Found in review: a name carrying `?` or `/` must not reach another app's keys."""
    assert run(capsys, "app", "create", "shop")[0] == 0
    code, _, _ = run(capsys, "app", "revoke", "shop?all=1")
    assert code == 1, "no app is named that"
    code, out, _ = run(capsys, "app", "list")
    assert json.loads(out)["apps"][0]["usable"] is True, "shop's key is untouched"


def test_resizing_a_host_prints_the_answer_and_says_a_refusal(control, capsys):
    """Found live 2026-12-11: `gpm host resize` resized the host, then crashed printing the answer
    (`'int' object has no attribute 'get'`). It prints the API's answer and exits 0 on success, 1 on
    a refusal, like every other verb."""
    supervisor = control
    supervisor.fleet.run_on_host = lambda *a: (0, "")
    supervisor.fleet.open_lease(workers=2, max_hours=2, max_spend=2.0, allow_rent=True)
    host = supervisor.test_loop.run(supervisor.fleet.rent_one(supervisor.leases.open_leases()[0], ["for the test"]))
    host.state = "ready"
    host.workers = 3

    code, out, err = run(capsys, "host", "resize", host.host_id, "--workers", "1")
    assert code == 0, err
    answer = json.loads(out)
    assert answer["workers"] == 1 and host.workers == 1 and answer["detail"]

    # A raise without the host id typed again is refused: said on standard error, exit code 1.
    code, out, err = run(capsys, "host", "resize", host.host_id, "--workers", "5")
    assert code == 1 and out == ""
    assert json.loads(err)["error"] == "not_confirmed" and host.workers == 1
