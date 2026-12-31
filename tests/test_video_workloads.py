"""Video jobs of a workload (D394): a program creates a workload for a model that only makes clips,
sends its jobs all at once with that workload's key, collects the clips and ends it. The jobs run on
that workload's own machines alone, wait for as long as it lives, say what they wait for, and fail
with why where it is over before them; the clips it finished are fetched afterwards with its key.

The real supervisor, router, control API and SDK over one database; the fake provider; the fake
predict server for the machines' engines and a stand-in for their agents. Nothing here spends money.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
from fakes.fake_predict_server import FAKE_CLIP
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_client import VideoFailed, WorkloadProvisioner, WorkloadRefused
from gpm_server import sealing, video_jobs
from gpm_server.config import VideoJobsConfig
from gpm_server.db import Database
from gpm_server.providers import default_offer
from gpm_server.router import videos
from gpm_server.supervisor import hostagent
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.service import Supervisor
from gpm_server.workload_store import WorkloadStore

ADMIN = "gpmx_clips_admin"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
CLIPPER = {"tag": "clipper", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16", "size_gb": 10.0,
           "memory_in_turns_gb": 30.0, "weights": {"hub": "owner/clip-model", "revision": COMMIT}}
OTHER = {**CLIPPER, "tag": "other-clipper", "weights": {"hub": "owner/other-model", "revision": COMMIT}}
SPEC = {"parallel": 1, "hours": 2, "max_spend": 3.0}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(videos, "RETRY_AFTER_LOST_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_NO_MACHINE_S", 0.1)
    monkeypatch.setattr(videos, "WORKLOAD_RETRY_AFTER_LOST_S", 0.3)
    monkeypatch.setattr(videos, "RUN_MARGIN_S", 0.0)
    monkeypatch.setattr(Supervisor, "AGENT_SPACING_S", 0.05)


class Agents:
    """The agents of every machine, the operator's and the rented, each by its own address: a rented
    one's holds nothing until `downloaded` is set — its machine starting and fetching."""

    def __init__(self):
        self.downloaded = threading.Event()
        self.downloaded.set()
        self.engines: dict[str, object] = {}
        self.loaded: dict[str, list[str]] = {}
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        body = json.loads(request.content) if request.content else {}
        at, path = request.url.host, request.url.path
        loaded = self.loaded.setdefault(at, [])
        if path.endswith("/facts"):
            return httpx.Response(200, json={
                "agent": {"version": "t", "protocol": "1"}, "os": "Linux", "arch": "x86_64", "capabilities": ["cuda"],
                "engine": {"name": "pytorch", "answers": bool(loaded), "models_loaded": loaded}})
        if path.endswith("/engine/version"):
            return httpx.Response(200, json={"allowed": True, "running": "2.15.0.3"})
        if path.endswith("/models"):
            here = self.downloaded.is_set() or at not in self.engines
            if here and at in self.engines:
                self.engines[at].start(body["tags"])
                loaded[:] = body["tags"]
            return httpx.Response(200, json={"engine_answers": here, "surplus": [], "models": [
                {"tag": t, "on_disk": here, "loaded": here, "size_bytes": 1000} for t in body.get("tags") or ["clipper"]]})
        return httpx.Response(404)


def machine(offer_id, **said):
    return default_offer(offer_id, f"m-{offer_id}", **{
        "gpu_memory_gb": 48.0, "disk_gb": 300.0, "driver_version": "580.95.05", "compute_capability": "8.6",
        "ram_gb": 128.0, "min_bid_hourly": 0.2, **said})


@contextmanager
def clips(monkeypatch, *, videos_settings=None, offers=2, extra=None):
    """A pool whose own machine `mac` makes clips with the same build a workload would rent for, a
    market of two machines, and a control API an operator reaches."""
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    with pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch"), EngineSpec(id="box", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": ["clips"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["chatter"]}},
        rentable=[EngineSpec(id=f"market-{n}", resident=set(), engine="pytorch") for n in (1, 2)],
        model_set=["clips", "chatter"],
        catalog={"clips": {"variants": [CLIPPER]}, "other-clips": {"variants": [OTHER], "workloads_only": True},
                 "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        rented={"provider": "fake", "engine": "pytorch", "workers": 4, "models": ["clips"],
                "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0}, "bidding": {"premium": 0.02},
                "scale": {"scale_up_after_s": 0}, "teardown": {"idle_minutes": 10}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05, **(videos_settings or {})}},
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN]}, "limits": {"max_rented_hosts": 4},
                      "workloads": {"min_reliability": 0.0},
                      "provisioning": {"enabled": True, "max_spend_per_day": 50.0, "request_poll_s": 0.05}, **(extra or {})},
    ) as pool:
        pool.agents = Agents()
        monkeypatch.setattr(pool.supervisor, "_agent_transport", pool.agents.transport)
        pool.wire = lambda: wire(pool, monkeypatch)
        pool.wire()
        pool.supervisor.fleet.provider.offers = [machine(f"o-{n}") for n in range(1, offers + 1)]
        control = ServerHandle(create_control_app(pool.supervisor, pool.config), pool.loop)
        pool.control = httpx.Client(base_url=control.base_url, headers={"Authorization": f"Bearer {ADMIN}"}, timeout=30)
        try:
            yield pool
        finally:
            for engine in (*pool.rentable.values(), pool.engines["mac"]):
                engine.fake.video_gate.set()
            pool.control.close()
            control.stop()


def wire(pool, monkeypatch):
    """The supervisor's fleet, its machines' agents answered by the stand-in: again after a restart."""
    fleet = pool.supervisor.fleet
    by_url = {engine.server.base_url: engine.fake for engine in pool.rentable.values()}
    pool.supervisor._agent_transport = fleet._agent_transport = pool.agents.transport
    fleet.agent_hold_retry_s = 0.01
    fleet.offer_reuse_s = 0.0  # each pass asks the market as a test has just left it

    async def installed(host):
        if host.agent is None:
            at = f"agent-{host.instance.instance_id}"
            pool.agents.engines[at] = by_url[fleet.provider.instances[host.instance.instance_id].engine_url]
            host.agent = hostagent.RentedAgent(url=f"http://{at}", secret="gpmg_not_a_real_agent_key")

    monkeypatch.setattr(fleet, "install_agent", installed)


@contextmanager
def program(pool, **grant):
    body = {"name": "clips", "models": ["clips", "other-clips", "chatter"], "max_open": 3, "max_spend": 5.0,
            "max_spend_per_day": 20.0, "max_hours": 10, **grant}
    made = pool.control.post("/pool/provisioners", json=body)
    assert made.status_code == 201, made.text
    pool.loop.run(pool.state.registry.refresh())
    with WorkloadProvisioner(pool.url, made.json()["key"], poll_s=0.05) as side:
        yield side


def passes(pool, condition, within_s=30.0):
    """Supervisor passes until `condition()` holds; its value."""
    deadline = time.monotonic() + within_s
    while True:
        found = condition()
        if found:
            return found
        if time.monotonic() > deadline:
            fleet = pool.supervisor.fleet
            raise AssertionError(f"never happened: {[(h.host_id, h.state) for h in fleet.hosts.values()]}; "
                                 f"{fleet.last_refusal}; {[e['summary'] for e in pool.supervisor.events.recent(12)]}; "
                                 f"{[dict(r) for r in rows(pool)]}")
        pool.reprobe()
        time.sleep(0.03)


def rows(pool):
    return pool.database.query("SELECT id, status, attempts, host_id, error_code, error_message, claimed_by, workload "
                               "FROM video_jobs ORDER BY created_at, rowid")


def machines_of(pool, name):
    return pool.supervisor.fleet.hosts_of(name)


def ready(pool, w, count=1):
    passes(pool, lambda: sum(h.state == "ready" for h in machines_of(pool, w.name)) == count)
    pool.loop.run(pool.state.registry.refresh())
    return machines_of(pool, w.name)


def send(w, count=1, model="clips"):
    return [w.client.create_video(model, f"clip {n}", seconds=1, size="480x832") for n in range(count)]


def engine_of(pool, host):
    return pool.agents.engines[f"agent-{host.instance.instance_id}"]


def hold(pool):
    for engine in pool.rentable.values():
        engine.fake.video_gate.clear()


def drained(pool):
    return pool.supervisor.events.recent(200, kind="draining")


def refresh(pool):
    pool.loop.run(pool.state.registry.refresh())


# --- the whole of it ---


@pytest.mark.timeout(180)
def test_thirty_clips_are_sent_at_once_made_collected_and_the_machine_destroyed_at_the_next_pass(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side:
        pool.agents.downloaded.clear()  # its machine will start and fetch for a while
        plan = side.plan_workload("clips", **SPEC)
        assert plan["hosts_at_start"] == 1 and plan["workers_per_host"] == 1, "one clip at a time on a machine of four"
        w = side.workload("clips", **SPEC)
        jobs = send(w, 30)
        assert all(job.status == "queued" for job in jobs)
        assert jobs[0].waiting_code == "machine_starting" and jobs[0].waiting["since"] <= time.time()

        passes(pool, lambda: machines_of(pool, w.name))
        for _ in range(5):
            pool.reprobe()
        assert {j.waiting_code for j in w.client.list_videos()} == {"machine_starting"}
        assert [m["code"] for m in side._get(f"/pool/provisioning/workloads/{w.name}")["machines"]] == ["machine_starting"]
        assert all(r["attempts"] == 0 for r in rows(pool)), "waiting uses up no try"

        pool.agents.downloaded.set()
        (host,) = ready(pool, w)
        done = [w.client.wait_for_video(job, timeout_s=60, poll_s=0.05, max_poll_s=0.2) for job in jobs]
        assert all(job.status == "completed" and job.waiting is None for job in done)
        assert {r["host_id"] for r in rows(pool)} == {host.host_id}, "on its own machine, never the shared one"
        assert pool.engines["mac"].fake.video_asked == 0
        assert w.state()["machines"][0]["code"] == "ready" and w.state()["ending"] is None

        w.end(keep_client=True)
        passes(pool, lambda: pool.supervisor.workloads.get(w.name).state != "serving")
        pool.reprobe()
        assert not pool.supervisor.fleet.provider.instances and not drained(pool)
        refresh(pool)
        assert w.state()["ending"]["code"] == "workload_ended"
        # Its key reads and removes what it finished, and starts nothing.
        assert all(w.client.video_content(job).content == FAKE_CLIP for job in jobs)
        assert w.client.delete_video(jobs[0]) and len(w.client.list_videos()) == 29
        with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {w.key}"}) as raw:
            for path, body in (("/v1/videos", {"model": "clips", "prompt": "one more"}),
                               ("/v1/chat/completions", {"model": "clips", "messages": []})):
                refused = raw.post(path, json=body)
                assert (refused.status_code, refused.json()["error"]) == (503, "workload_ended"), path
        w.close()
        with pytest.raises(RuntimeError):
            w.client.list_videos()  # closed now


# --- over before them: each cause its own code ---


@pytest.mark.timeout(120)
def test_ended_during_a_running_clip_it_and_the_queued_fail_and_the_machine_goes(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        ready(pool, w)
        hold(pool)
        jobs = send(w, 3)
        passes(pool, lambda: [r["status"] for r in rows(pool)] == ["in_progress", "queued", "queued"])
        assert w.client.video_status(jobs[1]).waiting_code == "waiting_turn"
        w.end(keep_client=True)
        passes(pool, lambda: {r["status"] for r in rows(pool)} == {"failed"})
        pool.reprobe()
        assert not pool.supervisor.fleet.provider.instances and not drained(pool), "the clip under way is not waited for"
        for engine in pool.rentable.values():
            engine.fake.video_gate.set()
        time.sleep(0.3)
        for job in jobs:
            with pytest.raises(VideoFailed) as failed:
                w.client.wait_for_video(job)
            assert failed.value.job.error_code == "workload_ended"


@pytest.mark.timeout(120)
def test_at_its_cap_the_unfinished_jobs_say_so_and_the_machine_goes_at_once(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        (host,) = ready(pool, w)
        first = w.client.wait_for_video(send(w)[0], timeout_s=20, poll_s=0.05)
        hold(pool)
        cut, waiting = send(w, 2)
        passes(pool, lambda: [r["status"] for r in rows(pool)] == ["completed", "in_progress", "queued"])
        lease = pool.supervisor.leases.get(pool.supervisor.workloads.get(w.name).lease_id)
        # Charged just past the cap less this provider's margin: closed before the cap itself is reached.
        margin = pool.supervisor.fleet.margin(host.connection_name)
        assert margin > 0
        spent = lease.max_spend * (1 - margin / 2)
        found = pool.supervisor.fleet.provider.instances[host.instance.instance_id]
        pool.supervisor.fleet.provider.set_reported_charges(
            host.instance.instance_id, spent / ((time.time() - found.created_at) / 3600 * found.bid_hourly))
        passes(pool, lambda: not pool.supervisor.fleet.provider.instances)
        assert pool.supervisor.leases.get(lease.lease_id).closed_reason == "dollar cap reached"
        assert not drained(pool)
        refresh(pool)
        for job in (cut, waiting):
            assert w.client.video_status(job).error_code == "workload_cap_reached"
        assert w.state()["ending"]["code"] == "workload_cap_reached"
        assert w.client.video_content(first).content == FAKE_CLIP


@pytest.mark.timeout(120)
def test_when_its_time_runs_out_the_unfinished_jobs_say_so_even_with_no_supervisor(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        ready(pool, w)
        hold(pool)
        jobs = send(w, 2)
        passes(pool, lambda: [r["status"] for r in rows(pool)] == ["in_progress", "queued"])
        pool.stop_supervisor()
        pool.database.execute("UPDATE workloads SET ends_at = ?, updated_at = ? WHERE name = ?",
                              (time.time() - 1, time.time(), w.name))
        deadline = time.monotonic() + 10
        while {r["status"] for r in rows(pool)} != {"failed"} and time.monotonic() < deadline:
            time.sleep(0.05)
        assert {r["error_code"] for r in rows(pool)} == {"workload_time_up"}, "by the router's own clock"
        with pytest.raises(Exception, match="workload_ended|has ended"):
            send(w)
        # The supervisor, back, closes its lease at its hours and lets the machine go.
        pool.restart_supervisor()
        pool.wire()
        pool.database.execute("UPDATE leases SET opened_at = opened_at - 7200 WHERE workload = ?", (w.name,))
        passes(pool, lambda: not pool.supervisor.fleet.provider.instances)
        refresh(pool)
        assert w.state()["ending"]["code"] == "workload_time_up"
        assert {w.client.video_status(job).error_code for job in jobs} == {"workload_time_up"}


# --- waiting: nothing to rent, a machine taken away, restarts ---


@pytest.mark.timeout(120)
def test_with_nothing_to_rent_the_jobs_say_so_since_when_and_go_on_waiting(monkeypatch):
    with clips(monkeypatch, videos_settings={"max_queued_s": 0.2}) as pool, program(pool) as side:
        w = side.workload("clips", **SPEC)
        ready(pool, w)
        provider = pool.supervisor.fleet.provider
        provider.offers = []
        for held in list(provider.instances):
            provider.end(held)  # its machine goes, and the market has no other
        passes(pool, lambda: not machines_of(pool, w.name))
        pool.reprobe()
        (job,) = send(w)
        passes(pool, lambda: w.client.video_status(job).waiting_code == "no_machine_available")
        since = w.client.video_status(job).waiting["since"]
        time.sleep(1.1)
        pool.reprobe()
        still = w.client.video_status(job)
        assert (still.status, still.waiting["since"]) == ("queued", since), "since it began, and past max_queued_s"
        (said,) = w.state()["machines"]
        assert (said["model"], said["code"], said["since"]) == ("clips", "no_machine_available", since)
        assert "fake" not in json.dumps(said).lower(), "never where the pool rents"
        pool.supervisor.fleet.provider.offers = [machine("o-9")]
        ready(pool, w)
        assert w.client.wait_for_video(job, timeout_s=20, poll_s=0.05).status == "completed"
        w.end()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("how", ["outbid", "gone", "taking it back"])
def test_a_machine_taken_away_costs_the_job_no_try_and_the_next_one_makes_it(monkeypatch, how):
    with clips(monkeypatch, videos_settings={"max_attempts": 1}) as pool, program(pool) as side, \
            side.workload("clips", machines="interruptible", **SPEC) as w:
        (host,) = ready(pool, w)
        hold(pool)
        (job,) = send(w)
        passes(pool, lambda: rows(pool)[0]["status"] == "in_progress")
        engine = engine_of(pool, host)
        provider = pool.supervisor.fleet.provider
        provider.offers = [machine("o-2")]
        if how == "outbid":
            provider.held_by_others = []
            provider.evict(host.instance.instance_id)
        elif how == "gone":
            provider.end(host.instance.instance_id)
        else:  # warned: drained, and the clip not done by the time the drain is over
            pool.loop.run(pool.supervisor.fleet.drain(host, "the provider is taking it back"))
            host.drain_until = 0.0
        engine.running = False
        pool.reprobe()
        (row,) = rows(pool)
        assert (row["status"], row["attempts"], row["claimed_by"]) == ("queued", 0, None)
        for each in pool.rentable.values():
            each.fake.video_gate.set()
        done = passes(pool, lambda: (lambda j: j if j.done else None)(w.client.video_status(job)))
        assert done.status == "completed", done
        (row,) = rows(pool)
        assert row["attempts"] == 1 and row["host_id"] != host.host_id


@pytest.mark.timeout(120)
def test_a_supervisor_restarted_keeps_the_jobs_and_what_they_wait_for(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        pool.agents.downloaded.clear()
        jobs = send(w, 3)
        passes(pool, lambda: machines_of(pool, w.name))
        before = w.client.video_status(jobs[0]).waiting
        pool.restart_supervisor()
        pool.wire()
        pool.reprobe()
        assert w.client.video_status(jobs[0]).waiting == before
        pool.agents.downloaded.set()
        passes(pool, lambda: {r["status"] for r in rows(pool)} == {"completed"})
        assert [r["attempts"] for r in rows(pool)] == [1, 1, 1]


@pytest.mark.timeout(120)
def test_a_router_restarted_during_a_clip_runs_it_again(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        ready(pool, w)
        hold(pool)
        (job,) = send(w)
        passes(pool, lambda: rows(pool)[0]["status"] == "in_progress")
        runner = pool.app.state.videos

        async def nothing():
            """The router has stopped: its runner, still looking in this test, claims nothing."""

        with monkeypatch.context() as stopped:
            stopped.setattr(runner, "_start_workloads_jobs", nothing)
            pool.loop.run(runner.aclose())  # what the router's shutdown does
            (row,) = rows(pool)
        assert row["claimed_by"] is None and row["status"] == "queued"
        for engine in pool.rentable.values():
            engine.fake.video_gate.set()
        passes(pool, lambda: rows(pool)[0]["status"] == "completed")
        assert w.client.video_content(job).content == FAKE_CLIP


@pytest.mark.timeout(120)
def test_a_job_its_engine_keeps_losing_fails_as_lost_and_not_for_ever(monkeypatch):
    with clips(monkeypatch, videos_settings={"max_attempts": 2}) as pool, program(pool) as side, \
            side.workload("clips", **SPEC) as w:
        ready(pool, w)
        for engine in pool.rentable.values():
            engine.fake.video_mode = "drop"
        (job,) = send(w)
        done = passes(pool, lambda: (lambda j: j if j.done else None)(w.client.video_status(job)))
        assert (done.status, done.error_code) == ("failed", "host_lost") and "2 times" in done.error_message
        for engine in pool.rentable.values():
            engine.fake.video_mode = "error"
        (job,) = send(w)
        done = passes(pool, lambda: (lambda j: j if j.done else None)(w.client.video_status(job)))
        assert done.error_code == "engine_failed", "the clip itself failed"


# --- whose jobs, and where ---


@pytest.mark.timeout(120)
def test_a_workloads_jobs_and_the_shared_pools_never_meet(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as one, \
            side.workload("other-clips", **SPEC) as two:
        pool.agents.downloaded.clear()
        passes(pool, lambda: any(r["state"] == "ready" for r in pool.database.query(
            "SELECT state FROM hosts WHERE host_id = 'mac'")))
        refresh(pool)
        (mine,) = send(one)
        with pool.client() as app:
            shared = app.post("/v1/videos", json={"model": "clips", "prompt": "shared", "seconds": "1"}).json()
            passes(pool, lambda: app.get(f"/v1/videos/{shared['id']}").json()["status"] == "completed")
            assert shared["waiting"] is None
            assert one.client.video_status(mine).status == "queued", "a free shared machine holds its build, and is not lent"
            assert app.get(f"/v1/videos/{mine.id}").status_code == 404
            assert [j["id"] for j in app.get("/v1/videos").json()["data"]] == [shared["id"]]
            assert app.get(f"/w/{one.name}/v1/videos").json()["reason"] == "wrong_workload"
        assert [j.id for j in one.client.list_videos()] == [mine.id] and two.client.list_videos() == []
        with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {two.key}"}) as raw:
            assert raw.get(f"/v1/videos/{mine.id}").status_code == 404
            assert raw.get(f"/v1/videos/{mine.id}/content").status_code == 404
            assert raw.delete(f"/v1/videos/{mine.id}").status_code == 404
            assert raw.get(f"/w/{one.name}/v1/videos/{mine.id}").status_code == 403
            assert raw.get(f"/w/{two.name}/v1/videos").json()["data"] == []
            foreign = raw.post(f"/w/{two.name}/v1/videos", json={"model": "clips", "prompt": "a"})
            assert (foreign.status_code, foreign.json()["reason"]) == (404, "model_not_in_pool")
        # The shared lease rents nothing for a workload's queued job, and its demand is not the shared pool's.
        assert pool.supervisor._asked_unserved(frozenset({"clips"})) == {}
        pool.agents.downloaded.set()
        passes(pool, lambda: one.client.video_status(mine).status == "completed")
        assert next(r for r in rows(pool) if r["id"] == mine.id)["host_id"] in {
            h.host_id for h in machines_of(pool, one.name)}


@pytest.mark.timeout(120)
def test_two_at_once_are_two_machines_each_making_one(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **{**SPEC, "parallel": 2}) as w:
        hosts = ready(pool, w, 2)
        assert [h.workers for h in hosts] == [1, 1]
        hold(pool)
        send(w, 5)
        passes(pool, lambda: sum(r["status"] == "in_progress" for r in rows(pool)) == 2)
        for _ in range(5):
            pool.reprobe()
        assert sum(r["status"] == "in_progress" for r in rows(pool)) == 2
        assert {r["host_id"] for r in rows(pool) if r["status"] == "in_progress"} == {h.host_id for h in hosts}
        assert sorted(engine_of(pool, h).video_asked for h in hosts) == [1, 1]


# --- creating, holding and idling ---


def test_what_a_clip_model_must_be_given_and_what_any_other_must(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side:
        with pytest.raises(WorkloadRefused, match="chatter: latency_s is required where parallel is above 0"):
            side.plan_workload("chatter", **SPEC)
        given = side.plan_workload("clips", latency_s=20, **{**SPEC, "parallel": 2})
        assert given["hosts_at_start"] == 2, "a target given says nothing of how many a machine makes"
        both = side.plan_workload(models={"clips": {"parallel": 1}, "other-clips": {"parallel": 1}}, hours=1, max_spend=4)
        assert both["placement"] == "apart" and both["hosts_at_start"] == 2, both


@pytest.mark.timeout(120)
def test_a_workload_with_work_in_it_is_not_idle(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", idle_end_minutes=1, **SPEC) as w:
        ready(pool, w)
        passes(pool, lambda: pool.supervisor.workloads.get(w.name).state == "serving")
        hold(pool)
        send(w, 2)
        passes(pool, lambda: [r["status"] for r in rows(pool)] == ["in_progress", "queued"])
        pool.stop_supervisor()  # its own passes would end it as soon as it reads as idle
        an_hour_ago = time.time() - 3600
        pool.database.execute("UPDATE workloads SET serving_at = ? WHERE name = ?", (an_hour_ago, w.name))
        pool.database.execute("UPDATE video_jobs SET created_at = ?", (an_hour_ago,))
        workloads = pool.supervisor.workloads
        assert workloads._idle_past(workloads.get(w.name), time.time()) is None
        # Finished a moment ago is use too; an hour ago is not.
        pool.database.execute("UPDATE video_jobs SET status = 'failed', claimed_by = NULL, finished_at = ?", (time.time(),))
        assert video_jobs.VideoJobs(pool.database).used_at(w.name)[0] is False
        deadline = time.monotonic() + 10
        while pool.app.state.videos.running and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)  # the run cut off is logged, and its worker given back
        pool.database.execute("DELETE FROM request_log")
        assert workloads._idle_past(workloads.get(w.name), time.time()) is None
        pool.database.execute("UPDATE video_jobs SET finished_at = ?", (an_hour_ago,))
        pool.database.execute("UPDATE host_counters SET busy = 0, last_request_at = NULL")
        assert workloads._idle_past(workloads.get(w.name), time.time()) > 50


def test_a_clip_workloads_certificate_lasts_as_long_as_its_clips(monkeypatch, tmp_path):
    from cryptography import x509
    from gpm_client.workloads import _certificate_request
    from gpm_server.certs import ClientCA, make_ca
    from gpm_server.supervisor.workloads import WorkloadRequest
    from gpm_server.workload_store import ModelTarget

    ca = ClientCA(*make_ca(tmp_path / "ca"))
    with clips(monkeypatch) as pool:
        async def create():
            return await pool.supervisor.workloads.create(
                WorkloadRequest.of("signed", [ModelTarget("clips", 0.0, 1)], 2, max_spend=3.0),
                csr=_certificate_request()[1], ca=ca)
        *_, certificate = pool.loop.run(create())
    until = x509.load_pem_x509_certificate(certificate.encode()).not_valid_after_utc.timestamp()
    assert until - time.time() == pytest.approx((2 + 24 + 1) * 3600, abs=60)


# --- its keys ---


@pytest.mark.timeout(120)
def test_a_key_minted_later_finds_the_jobs_and_opens_what_finishes_after_it(monkeypatch):
    with clips(monkeypatch) as pool:
        made = pool.control.post("/pool/workloads", json={"name": "team", "model": "clips", "parallel": 1, "hours": 2,
                                                          "max_spend": 3.0})
        assert made.status_code == 201, made.text
        old = made.json()["connection"]["api_key"]
        refresh(pool)
        body = {"model": "clips", "prompt": "a", "seconds": "1", "size": "480x832"}
        with pool.client(key=old) as app:
            before = app.post("/v1/videos", json=body).json()["id"]
            passes(pool, lambda: app.get(f"/v1/videos/{before}").json()["status"] == "completed")
            hold(pool)
            during = app.post("/v1/videos", json=body).json()["id"]
            passes(pool, lambda: app.get(f"/v1/videos/{during}").json()["status"] == "in_progress")
        new = pool.control.post("/pool/workloads/team/keys").json()["connection"]["api_key"]
        for engine in pool.rentable.values():
            engine.fake.video_gate.set()
        refresh(pool)
        with pool.client(key=new) as app:
            assert {j["id"] for j in app.get("/v1/videos").json()["data"]} == {before, during}
            passes(pool, lambda: app.get(f"/v1/videos/{during}").json()["status"] == "completed")
            assert app.get(f"/v1/videos/{during}/content").content == FAKE_CLIP, "sealed to both"
            shut = app.get(f"/v1/videos/{before}/content")
            assert (shut.status_code, shut.json()["reason"]) == (409, "video_sealed_to_earlier_key")
        with pool.client(key=old) as app:
            assert app.get(f"/v1/videos/{before}/content").content == FAKE_CLIP, "kept for the key it opens with"
            assert app.get(f"/v1/videos/{during}/content").content == FAKE_CLIP
        with pool.client() as app:
            assert app.get(f"/v1/videos/{during}/content").status_code == 404


def test_a_result_sealed_to_several_opens_with_each_and_no_other():
    first, second, stranger = "gpmw_first", "gpmw_second", "gpmw_stranger"
    sealed = sealing.seal_to_each([sealing.public_key(first, "video_1"), sealing.standing_public_key(second)], b"clip", "video_1")
    assert sealing.open_any(first, "video_1", sealed) == sealing.open_any(second, "video_1", sealed) == b"clip"
    for token, job in ((stranger, "video_1"), (first, "video_2"), (second, "video_2")):
        with pytest.raises(sealing.Unsealable):
            sealing.open_any(token, job, sealed)
    for broken in (sealed[:-1], sealed[:40], sealed[:5], sealed[:5] + b"\xff" + sealed[6:]):
        with pytest.raises(sealing.Unsealable):
            sealing.open_any(first, "video_1", broken)
    alone = sealing.seal_to_each([sealing.public_key(first, "video_1")], b"clip", "video_1")
    assert sealing.open_sealed(first, "video_1", alone) == b"clip", "to one key, as any job's"


# --- the table's own rules ---


@pytest.fixture
def table(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    now = time.time()
    for name in ("a", "b"):
        database.execute(
            "INSERT INTO workloads (name, model, builds, latency_s, parallel, kind, lease_id, state, workers_per_host, "
            "hosts_at_start, plan, created_at, updated_at, ends_at) VALUES (?, 'clips', '{}', 0, 1, 'roi', ?, 'serving', 1, "
            "1, '{}', ?, ?, ?)", (name, f"lease-{name}", now, now, now + 3600))
    return video_jobs.VideoJobs(database)


def write(jobs, workload="a", settings=None, model="clips", now=None):
    settings = settings or VideoJobsConfig()
    asked = video_jobs.VideoRequest(model=model, seconds=1, size="480x832", inputs={"prompt": "x", "frames": 24})
    owner = video_jobs.owner_of_workload(f"lease-{workload}") if workload else video_jobs.owner_of("a-key")
    return jobs.create(video_jobs.new_id(), owner, None, asked, b"k" * 32, settings, now, workload=workload)["id"]


def test_a_workloads_limits_are_its_own(table):
    settings = VideoJobsConfig(max_jobs_per_key=1, max_jobs_per_workload=3)
    for _ in range(3):
        write(table, settings=settings)
    with pytest.raises(video_jobs.JobsFull) as full:
        write(table, settings=settings)
    assert full.value.limit == "jobs_per_workload"
    write(table, workload="b", settings=settings)
    write(table, workload=None, settings=settings)
    with pytest.raises(video_jobs.JobsFull) as full:
        write(table, workload=None, settings=settings)
    assert full.value.limit == "jobs_per_key"
    assert VideoJobsConfig().max_jobs_per_workload >= 30 and VideoJobsConfig().max_clips_per_workload >= 30


def test_a_clip_is_completed_before_the_ending_or_never(table):
    settings = VideoJobsConfig()
    whole, late = write(table), write(table)
    for _ in range(2):
        row = table.claim_for("a", frozenset({"clips"}), "r1")
        assert table.dispatched(row["id"], "r1", "h1", "clipper")
    assert complete(table, whole, settings) == "kept"
    assert table.end_workload("a", video_jobs.WORKLOAD_CAP_REACHED, "its lease closed", settings) == 1
    assert complete(table, late, settings) == "gone", "whole a moment too late: it stays failed"
    states = {r["id"]: (r["status"], r["error_code"]) for r in table.db.query("SELECT * FROM video_jobs")}
    assert states == {whole: ("completed", None), late: ("failed", "workload_cap_reached")}
    with pytest.raises(video_jobs.WorkloadOver):
        write(table)
    _, ending = WorkloadStore(table.db).told("a")
    assert ending["code"] == "workload_cap_reached"


def complete(jobs, job_id, settings):
    return jobs.complete(job_id, "r1", 10, "video/mp4", settings, lambda: None)


def test_no_job_outlives_its_workload_whatever_stopped(table):
    settings = VideoJobsConfig()
    job = write(table)
    kept = write(table, workload="b")
    assert table.fail_left_behind(settings) == []
    assert table.fail_left_behind(settings, now=time.time() + 7200) == [job, kept], "past their hours"
    assert {r["error_code"] for r in table.db.query("SELECT error_code FROM video_jobs")} == {"workload_time_up"}
    table.db.execute("UPDATE workloads SET ends_at = NULL")
    job = write(table)
    table.db.execute("UPDATE workloads SET state = 'ended' WHERE name = 'a'")  # by a version before this
    assert table.fail_left_behind(settings) == [job]


def test_runs_lost_with_a_machine_taken_away_are_given_back_and_others_are_not(table):
    settings = VideoJobsConfig(max_attempts=2)
    job = write(table)

    def run(host):
        row = table.claim_for("a", frozenset({"clips"}), "r1")
        assert row["id"] == job and table.dispatched(job, "r1", host, "clipper")

    def attempts():
        return table.db.query("SELECT attempts, status FROM video_jobs WHERE id = ?", (job,))[0]

    run("h1")
    table.lost(job, "r1", "its machine stopped answering", settings, 0.0)
    run("h2")
    table.lost(job, "r1", "its machine stopped answering", settings, 0.0)
    assert (attempts()["attempts"], attempts()["status"]) == (2, "queued"), "its verdict waits for the supervisor's word"
    assert table.machine_taken("a", "h1") == 0, "only the last machine's runs"
    assert table.machine_taken("a", "h2") == 1 and attempts()["attempts"] == 1
    assert table.machine_taken("a", "h2") == 0, "once"
    assert table.claim("r1") is None, "never taken as a shared job"
