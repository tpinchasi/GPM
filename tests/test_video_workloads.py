"""Video jobs of a workload (D394): a program creates a workload for a model that only makes clips,
sends its jobs all at once with that workload's key, collects the clips and ends it. The jobs run on
that workload's own machines alone, wait for as long as it lives, say what they wait for, and fail
with why where it is over before them; the clips it finished are fetched afterwards with its key.

The real supervisor, router, control API and SDK over one database; the fake provider; the fake
predict server for the machines' engines and a stand-in for their agents. Nothing here spends money.
"""

from __future__ import annotations

import json
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fakes.browser import a_browser, open_page
from fakes.fake_predict_server import FAKE_CLIP
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness, unused_port
from gpm_client import PoolRequestError, VideoFailed, WorkloadProvisioner, WorkloadRefused
from gpm_server import cli, sealing, video_jobs
from gpm_server.cli import listener_options
from gpm_server.config import CatalogEntry, VideoJobsConfig
from gpm_server.db import Database, HostRow, HostTable
from gpm_server.providers import default_offer
from gpm_server.providers.base import InstanceState, ProviderUnavailable
from gpm_server.router import videos
from gpm_server.router.app import create_app
from gpm_server.supervisor import hostagent
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.service import Supervisor
from gpm_server.supervisor.workloads import _machines_said
from gpm_server.workload_store import WorkloadStore, fingerprint
from test_console_workloads import HELPERS
from test_provisioning import _server_certificate, make_ca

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
        #: What a build's running server says it takes besides text, by its tag: said only by a server
        #: that was already running when asked, as a real one's is.
        self.inputs: dict[str, list[str]] = {}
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
            here, ran = self.downloaded.is_set() or at not in self.engines, list(loaded)
            if here and at in self.engines:
                self.engines[at].start(body["tags"])
                loaded[:] = body["tags"]
            return httpx.Response(200, json={"engine_answers": here, "surplus": [], "models": [
                {"tag": t, "on_disk": here, "loaded": here, "size_bytes": 1000,
                 **({"inputs": self.inputs[t]} if t in self.inputs and t in ran else {})}
                for t in body.get("tags") or ["clipper"]]})
        return httpx.Response(404)


def machine(offer_id, **said):
    return default_offer(offer_id, f"m-{offer_id}", **{
        "gpu_memory_gb": 48.0, "disk_gb": 300.0, "driver_version": "580.95.05", "compute_capability": "8.6",
        "ram_gb": 128.0, "min_bid_hourly": 0.2, **said})


@contextmanager
def clips(monkeypatch, *, videos_settings=None, offers=2, extra=None, builds=(CLIPPER,)):
    """A pool whose own machine `mac` makes clips with the same build a workload would rent for, a
    market of machines, and a control API an operator reaches."""
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    with pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch"), EngineSpec(id="box", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": ["clips"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["chatter"]}},
        rentable=[EngineSpec(id=f"market-{n}", resident=set(), engine="pytorch") for n in range(1, max(offers, 3) + 1)],
        model_set=["clips", "chatter"],
        catalog={"clips": {"variants": list(builds)}, "other-clips": {"variants": [OTHER], "workloads_only": True},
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
        pool.control_url = control.base_url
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
    return pool.database.query("SELECT id, status, attempts, host_id, error_code, error_message, claimed_by, workload, "
                               "given_back FROM video_jobs ORDER BY created_at, rowid")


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
        assert [r["given_back"] for r in rows(pool)] == [0, 0, 0], "its machine destroyed queues none of them again"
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
        published, publish = [], pool.supervisor._publish_rented

        def publishing():
            published.append(rows(pool)[0]["given_back"])
            publish()

        monkeypatch.setattr(pool.supervisor, "_publish_rented", publishing)
        pool.reprobe()
        (row,) = rows(pool)
        assert (row["status"], row["attempts"], row["claimed_by"], row["given_back"]) == ("queued", 0, None, 1)
        assert published == [0], "given back only once the host table says its machine is gone"
        assert host.host_id not in {r.host_id for r in pool.supervisor.table.all() if r.state == "ready"}
        for each in pool.rentable.values():
            each.fake.video_gate.set()
        done = passes(pool, lambda: (lambda j: j if j.done else None)(w.client.video_status(job)))
        assert done.status == "completed", done
        (row,) = rows(pool)
        assert row["attempts"] == 1 and row["host_id"] != host.host_id


@pytest.mark.timeout(120)
@pytest.mark.parametrize("how", ["operator", "ended now", "ended at the second try"])
def test_a_machine_the_pool_destroys_costs_the_job_no_try_either(monkeypatch, how):
    with clips(monkeypatch, videos_settings={"max_attempts": 1}) as pool, program(pool) as side, \
            side.workload("clips", **SPEC) as w:
        (host,) = ready(pool, w)
        hold(pool)
        (job,) = send(w)
        passes(pool, lambda: rows(pool)[0]["status"] == "in_progress")
        engine = engine_of(pool, host)
        fleet, provider = pool.supervisor.fleet, pool.supervisor.fleet.provider
        provider.offers = [machine("o-2")]
        if how == "operator":
            provider.destroy_failures = 1
            assert pool.control.post(f"/pool/hosts/{host.host_id}/release").status_code == 200
            assert host.state == "ready" and not fleet.taken, "its destroy failed: it serves on, and keeps its clip"
            assert pool.control.post(f"/pool/hosts/{host.host_id}/release").status_code == 200
        else:
            provider.destroy_failures = 1 if how == "ended at the second try" else 0
            pool.loop.run(fleet.end_now(host, "its country is not one its search allows"))
        engine.running = False
        passes(pool, lambda: host.released and rows(pool)[0]["status"] == "queued")
        (row,) = rows(pool)
        assert (row["attempts"], row["given_back"]) == (0, 1), "one try is all it has: still to be used"
        for each in pool.rentable.values():
            each.fake.video_gate.set()
        done = passes(pool, lambda: (lambda j: j if j.done else None)(w.client.video_status(job)))
        assert done.status == "completed" and rows(pool)[0]["host_id"] != host.host_id


@pytest.mark.timeout(120)
def test_a_machine_that_reads_stopped_is_sent_nothing_though_its_re_bid_fails(monkeypatch):
    with clips(monkeypatch, videos_settings={"max_attempts": 1}) as pool, program(pool) as side, \
            side.workload("clips", machines="interruptible", **SPEC) as w:
        (host,) = ready(pool, w)
        hold(pool)
        send(w)
        passes(pool, lambda: rows(pool)[0]["status"] == "in_progress")
        provider = pool.supervisor.fleet.provider
        provider.offers = [host.offer]  # its own machine alone: bid for again

        async def refused(instance, bid):
            raise ProviderUnavailable("busy")

        monkeypatch.setattr(provider, "set_bid", refused)
        provider.evict(host.instance.instance_id)  # and its engine still answers, a moment longer
        for _ in range(3):
            pool.reprobe()
            assert "ready" not in {r.state for r in pool.supervisor.table.all() if r.host_id == host.host_id}
            time.sleep(0.2)
        assert not host.released
        (row,) = rows(pool)
        assert (row["status"], row["attempts"], row["claimed_by"], row["given_back"]) == ("queued", 0, None, 1)


@pytest.mark.timeout(120)
def test_a_router_that_has_not_yet_read_that_a_machine_is_gone_sends_it_nothing(monkeypatch):
    with clips(monkeypatch, videos_settings={"max_attempts": 1}) as pool, program(pool) as side, \
            side.workload("clips", machines="interruptible", **SPEC) as w:
        (host,) = ready(pool, w)
        hold(pool)
        send(w, 3)
        passes(pool, lambda: rows(pool)[0]["status"] == "in_progress")

        async def stale(*asked, **named):
            """This router reads the host table no more."""

        with monkeypatch.context() as behind:
            behind.setattr(pool.state.registry, "refresh", stale)
            pool.supervisor.fleet.provider.offers = []
            pool.supervisor.fleet.provider.end(host.instance.instance_id)
            pool.reprobe()
            pool.app.state.videos.passed_over.clear()
            time.sleep(1.0)
            assert any(h.host_id == host.host_id and h.state.value == "ready" for h in pool.state.hosts), "as it still reads"
            assert [(r["status"], r["attempts"], r["claimed_by"]) for r in rows(pool)] == [("queued", 0, None)] * 3
        for engine in pool.rentable.values():
            engine.fake.video_gate.set()
        pool.supervisor.fleet.provider.offers = [machine("o-9")]
        passes(pool, lambda: {r["status"] for r in rows(pool)} == {"completed"})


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
            assert (shut.status_code, shut.json()["reason"]) == (409, "video_sealed_to_another_key")
            assert "before this key was made" in shut.json()["detail"]
        with pool.client(key=old) as app:
            assert app.get(f"/v1/videos/{before}/content").content == FAKE_CLIP, "kept for the key it opens with"
            assert app.get(f"/v1/videos/{during}/content").content == FAKE_CLIP
        with pool.client() as app:
            assert app.get(f"/v1/videos/{during}/content").status_code == 404
        kept = videos.store_for(pool.app.state.pool).path(during)
        kept.write_bytes(kept.read_bytes()[:-1] + b"?")
        with pool.client(key=new) as app:  # not the key that started it, and sealed to all the same
            assert app.get(f"/v1/videos/{during}/content").json()["reason"] == "video_gone"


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


# --- a job its workload's own build does not make ---

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (512).to_bytes(4, "big") * 2 + b"\x08\x02\x00\x00\x00" + b"\x00" * 64
#: The build a workload rents for (named first), beside one of the same model that takes everything.
PLAIN = {**CLIPPER, "inputs": [], "unguided": True}
TAKES_ALL = {**CLIPPER, "tag": "pictured", "inputs": ["image"], "size_gb": 12.0,
             "weights": {"hub": "owner/pictured-model", "revision": COMMIT}}


@pytest.mark.timeout(120)
@pytest.mark.parametrize("carried", [{"input_reference": PNG}, {"guidance": 6.0}, {"negative_prompt": "blur"}])
def test_what_another_build_takes_is_refused_by_the_build_the_workload_runs(monkeypatch, carried):
    with clips(monkeypatch, builds=(PLAIN, TAKES_ALL)) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        assert pool.supervisor.workloads.get(w.name).builds == {"clips": "clipper"}
        refresh(pool)
        for name in ("clips", "clipper"):
            with pytest.raises(PoolRequestError) as refused:
                w.client.create_video(name, "a", seconds=1, size="480x832", **carried)
            assert (refused.value.status_code, refused.value.body["reason"]) == (400, "input_not_accepted")
        assert rows(pool) == []


@pytest.mark.timeout(120)
@pytest.mark.parametrize("carried", [{"input_reference": PNG}, {"guidance": 6.0}])
def test_a_queued_job_its_build_does_not_take_fails_when_its_machine_is_ready(monkeypatch, carried):
    """Queued while its build was not known to refuse it: failed once claimed, and the next is made."""
    with clips(monkeypatch, builds=(CLIPPER, TAKES_ALL)) as pool, program(pool) as side, \
            side.workload("clips", **SPEC) as w:
        pool.agents.downloaded.clear()
        refresh(pool)
        job = w.client.create_video("clips", "a", seconds=1, size="480x832", **carried)
        (after,) = send(w)
        build = pool.app.state.pool.config.catalog["clips"].variants[0]
        monkeypatch.setattr(build, "inputs", [])
        monkeypatch.setattr(build, "unguided", True)
        pool.app.state.pool.apply(pool.app.state.pool.config)
        pool.agents.downloaded.set()
        passes(pool, lambda: w.client.video_status(after).status == "completed")
        failed = w.client.video_status(job)
        assert (failed.status, failed.error_code) == ("failed", "input_not_accepted")
        assert rows(pool)[0]["attempts"] == 0, "never sent to a machine"


@pytest.mark.timeout(120)
def test_what_the_machines_own_engine_says_it_does_not_take_fails_a_job_too(monkeypatch):
    """The catalog says nothing of pictures: the build's running server does, once it is here."""
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        pool.agents.downloaded.clear()
        pool.agents.inputs = {"clipper": []}
        refresh(pool)
        job = w.client.create_video("clips", "a", seconds=1, size="480x832", input_reference=PNG)
        (after,) = send(w)
        pool.agents.downloaded.set()
        passes(pool, lambda: w.client.video_status(after).status == "completed")
        failed = w.client.video_status(job)
        assert (failed.status, failed.error_code) == ("failed", "input_not_accepted"), failed
        assert rows(pool)[0]["attempts"] == 0 and "this workload's machines" in failed.error_message
        with pytest.raises(PoolRequestError) as refused:
            w.client.create_video("clips", "a", seconds=1, size="480x832", input_reference=PNG)
        assert refused.value.body["reason"] == "input_not_accepted"
        # Known again after the supervisor starts anew, whatever it had been told before.
        pool.restart_supervisor()
        pool.wire()
        passes(pool, lambda: [h.state for h in machines_of(pool, w.name)] == ["ready"])
        assert [r.observed for r in pool.supervisor.table.all() if r.workload] == [{"clipper": ()}]


@pytest.mark.timeout(120)
def test_a_job_named_by_its_builds_tag_says_what_it_waits_for(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        ready(pool, w)
        hold(pool)
        send(w, 1)
        passes(pool, lambda: rows(pool)[0]["status"] == "in_progress")
        (by_tag,) = send(w, 1, model="clipper")
        assert w.client.video_status(by_tag).waiting_code == "waiting_turn"


# --- a job that takes its machine down ---


@pytest.mark.timeout(120)
@pytest.mark.parametrize("draining", [False, True])
def test_an_on_demand_machine_that_stops_counts_against_the_job_it_was_making(monkeypatch, draining):
    with clips(monkeypatch, videos_settings={"max_attempts": 2}, offers=4) as pool, program(pool) as side:
        pool.supervisor.fleet.provider.offers = [machine(f"o-{n}", interruptible=False) for n in range(4)]
        w = side.workload("clips", machines="on_demand", **SPEC)
        ready(pool, w)
        hold(pool)
        (job,) = send(w)
        used = []
        for _ in range(2):
            passes(pool, lambda: rows(pool)[0]["status"] == "in_progress")
            host = next(h for h in machines_of(pool, w.name) if h.host_id == rows(pool)[0]["host_id"])
            assert not host.interruptible
            used.append(host.host_id)
            if draining:
                pool.loop.run(pool.supervisor.fleet.drain(host, "given up, its clip still to finish"))
            pool.supervisor.fleet.provider.evict(host.instance.instance_id)  # it reads stopped
            if draining:  # read so before its drain is over, and destroyed for it
                pool.loop.run(pool.supervisor.fleet.handle_evictions())
                assert host.released
            engine_of(pool, host).running = False
            passes(pool, lambda: rows(pool)[0]["status"] != "in_progress")
        done = passes(pool, lambda: (lambda j: j if j.done else None)(w.client.video_status(job)))
        assert done.error_code == "host_lost" and len(set(used)) == 2
        (row,) = rows(pool)
        assert (row["attempts"], row["given_back"]) == (2, 0)
        w.end()


@pytest.mark.timeout(120)
def test_two_routers_make_one_clip_at_a_time_on_one_machine(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        (host,) = ready(pool, w)
        second = ServerHandle(create_app(pool.config, database=pool.database), pool.loop)
        try:
            hold(pool)
            send(w, 6)
            passes(pool, lambda: any(r["status"] == "in_progress" for r in rows(pool)))
            for _ in range(10):
                pool.reprobe()
                time.sleep(0.05)
            assert sum(r["claimed_by"] is not None for r in rows(pool)) == 1
            assert engine_of(pool, host).video_asked == 1
            engine_of(pool, host).video_gate.set()
            passes(pool, lambda: {r["status"] for r in rows(pool)} == {"completed"})
        finally:
            second.stop()


@pytest.mark.timeout(120)
def test_the_ready_replacement_takes_the_next_job_while_the_old_machine_finishes(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", machines="interruptible", **SPEC) as w:
        (old,) = ready(pool, w)
        hold(pool)
        send(w, 2)
        passes(pool, lambda: [r["status"] for r in rows(pool)] == ["in_progress", "queued"] and pool.database.query(
            "SELECT busy FROM host_counters WHERE host_id = ? AND busy = 1", (old.host_id,)))
        pool.loop.run(pool.supervisor.fleet.drain(old, "the provider is taking it back"))
        passes(pool, lambda: [r["status"] for r in rows(pool)] == ["in_progress", "in_progress"])
        assert rows(pool)[0]["host_id"] == old.host_id != rows(pool)[1]["host_id"] and old.state == "draining"


# --- machines that cannot be ready in time ---


def without_a_machine(pool, w, offers):
    """The workload's machine goes, and the market now has `offers`."""
    provider = pool.supervisor.fleet.provider
    provider.offers = offers
    for held in list(provider.instances):
        provider.end(held)
    passes(pool, lambda: not machines_of(pool, w.name))
    (job,) = send(w)
    for _ in range(4):
        pool.reprobe()
    return w.client.video_status(job)


@pytest.mark.timeout(120)
def test_a_machine_too_slow_to_be_ready_in_time_is_not_rented_and_the_plan_says_so(monkeypatch):
    slow = [machine("o-7", download_mbps=20.0), machine("o-8", download_mbps=30.0)]
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        ready(pool, w)
        waiting = without_a_machine(pool, w, slow).waiting
        assert not pool.supervisor.fleet.provider.instances
        assert waiting["code"] == "no_machine_available" and "longer to fetch the model" in waiting["message"]
        assert w.state()["machines"][0]["message"] == waiting["message"]
        why = pool.supervisor.fleet.not_in_time(slow[0], 10.0)
        assert "rented.teardown.max_preparing_minutes" in why and "20Mbps" in why and "would need 49Mbps" in why, why
        with pytest.raises(WorkloadRefused, match="ready in time") as refused:
            side.plan_workload("clips", **SPEC)
            side.workload("clips", **SPEC)
        assert "30Mbps" in str(refused.value) and "max_preparing_minutes" in str(refused.value), "the quickest, and the setting"


def test_a_size_or_speed_not_known_is_not_judged_and_the_shared_lease_is(monkeypatch):
    with clips(monkeypatch) as pool:
        fleet = pool.supervisor.fleet
        quick, slow, unsaid = machine("o-1"), machine("o-2", download_mbps=20.0), machine("o-3", download_mbps=None)
        rejected = {}
        kept = fleet.in_time([(o, 1.0) for o in (quick, slow, unsaid)], rejected, 10.0)
        assert [o.offer_id for o, _ in kept] == ["o-1", "o-3"] and "max_preparing_minutes" in rejected["o-2"][0]
        assert [o.offer_id for o, _ in fleet.in_time([(slow, 1.0)], {}, 0.0)] == ["o-2"], "no size: as before"
        assert fleet.in_time([(slow, 1.0)], {}, 10.0, 2.0, lambda offer: True), "copied, not downloaded"
        fleet.provider.offers = [slow]
        opened = pool.control.post("/pool/leases", json={"workers": 1, "max_spend": 2.0, "allow_rent": True})
        assert opened.status_code in (200, 201), opened.text
        (lease,) = pool.supervisor.leases.open_leases()

        async def rent():
            async with pool.supervisor.pass_lock:
                return await fleet.rent_one(lease, ["asked for by the test"])

        assert pool.loop.run(rent()) is None and not fleet.provider.instances
        assert fleet.last_refusal.startswith("1 offers seen, none passed the policy; most often (1 of 1): time to be ready")
        fleet.provider.offers = [quick]
        assert pool.loop.run(rent()) is not None


@pytest.mark.timeout(120)
@pytest.mark.parametrize("started", [True, False])
def test_machines_never_ready_in_time_stop_its_renting_and_the_job_says_how_many(monkeypatch, started):
    with clips(monkeypatch, offers=4) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        pool.agents.downloaded.clear()
        (job,) = send(w)
        first = w.client.video_status(job).waiting
        for given_up in range(2):
            (host,) = passes(pool, lambda: [h for h in machines_of(pool, w.name) if h.state == "preparing"])
            said = w.client.video_status(job).waiting
            assert said["code"] == "machine_starting"
            if given_up:
                assert "the one after 1 that was given up" in said["message"] and said["since"] > first["since"]
            time.sleep(1.1)  # its moments are whole seconds
            host.preparing_since = time.time() - 31 * 60
            host.engine_seen_at = time.time() if started else None
            if not started:  # judged before its agent, which this pool's always has, is asked again
                fleet = pool.supervisor.fleet
                pool.loop.run(fleet.tear_down(pool.supervisor.leases.open_leases(), {}, workload=w.name))
            passes(pool, lambda gone=host: gone.released)
        passes(pool, lambda: w.client.video_status(job).waiting_code == "renting_stopped")
        for _ in range(3):
            pool.reprobe()
        assert not pool.supervisor.fleet.provider.instances and w.client.video_status(job).status == "queued"
        (stop,) = pool.supervisor.fleet.stops_of(workload=w.name)
        assert "max_preparing_minutes" in stop["words"] and "max_starting_minutes" in stop["words"]
        kinds = {e["kind"] for e in pool.supervisor.events.recent(200)}
        assert ("host_stuck_starting" in kinds) is not started


def test_an_image_download_that_never_ends_counts_as_a_machine_not_ready_in_time(monkeypatch):
    with clips(monkeypatch, offers=4) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        pool.agents.downloaded.clear()
        fleet = pool.supervisor.fleet
        fleet.rented.teardown.max_pull_retrying_minutes = 1
        send(w)
        for _ in range(2):
            (host,) = passes(pool, lambda: [h for h in machines_of(pool, w.name) if h.state == "preparing"])
            found = fleet.provider.instances[host.instance.instance_id]
            found.state, found.reported = InstanceState.SCHEDULING, "aa: Retrying in 1 second"
            host.agent, host.engine_seen_at, host.pull_retrying_since = None, None, time.time() - 120
            pool.loop.run(fleet.handle_evictions())
            assert host.released
        (stop,) = fleet.stops_of(workload=w.name)
        assert "max_pull_retrying_minutes" in stop["words"]


def test_a_machine_that_serves_without_a_model_is_not_ready_for_that_models_jobs(monkeypatch):
    """D395 beside D394: set aside there, the model is on its way while the first tries for its token go
    on; once they are spent, no machine is there for it."""
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        passes(pool, lambda: any(h.state == "ready" for h in machines_of(pool, w.name)))
        fleet, workloads = pool.supervisor.fleet, pool.supervisor.workloads
        (host,), (model,) = machines_of(pool, w.name), workloads.store.get(w.name).models
        aside, short = {model}, [False]
        monkeypatch.setattr(fleet, "models_aside", lambda _host: frozenset(aside))
        monkeypatch.setattr(fleet, "short_of_a_model", lambda _host: short[0])

        def said():
            workloads.note_machines()
            return workloads.store.told(w.name)[0][model]["code"]

        assert host.state == "ready" and said() == "machine_starting"
        short[0] = True
        assert said() == "no_machine_available"
        aside.clear()
        assert said() == "ready"


def test_only_a_workloads_machines_count_as_failed_for_not_being_ready_in_time(monkeypatch):
    with clips(monkeypatch) as pool:
        fleet = pool.supervisor.fleet
        assert fleet.given_up_unready(SimpleNamespace(workload=None)) is None
        assert "max_preparing_minutes" in fleet.given_up_unready(SimpleNamespace(workload="a"))


@pytest.mark.timeout(120)
def test_nothing_is_rented_that_could_not_be_ready_before_the_workload_is_over(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        ready(pool, w)
        # Four minutes left; this build takes over five from an offer: ten gigabytes, and its engine's load.
        pool.database.execute("UPDATE leases SET opened_at = ? WHERE workload = ?", (time.time() - 7200 + 240, w.name))
        waiting = without_a_machine(pool, w, [machine("o-5")]).waiting
        assert not pool.supervisor.fleet.provider.instances
        assert waiting["code"] == "no_machine_available" and "what is left of this workload's hours" in waiting["message"]


@pytest.mark.timeout(120)
def test_what_a_download_costs_is_part_of_what_a_machine_costs(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        def proposed():
            asked = {"name": "other", "model": "clips", "parallel": 1, "hours": 2}
            return pool.control.post("/pool/workloads/plan", json=asked).json()["plan"]["max_spend"]

        cheap = proposed()
        pool.supervisor.fleet.provider.offers = [machine(f"o-{n}", download_per_gb=0.10) for n in (1, 2)]
        assert proposed() == pytest.approx(cheap + 2 * 0.90, abs=0.03), \
            "ten gigabytes at $0.10 rather than $0.01, on its machine and on one in its place"
        ready(pool, w)
        waiting = without_a_machine(pool, w, [machine("o-6", download_per_gb=0.30)]).waiting
        assert not pool.supervisor.fleet.provider.instances, "$3.00 of its $3.00 to download"
        assert waiting["code"] == "no_machine_available" and "dollars" in waiting["message"]
        assert "to download its models" in pool.supervisor.fleet.last_refusal


PAID = dict(min_bid_hourly=0.2, download_per_gb=0.02)


def on_the_plans_money(pool, side, spare):
    """A workload on the plan's own proposed figure — or, `spare` False, on what it was without the
    spare download: its first machine downloaded its ten gigabytes, and is then taken away."""
    provider = pool.supervisor.fleet.provider
    provider.offers = [machine("o-1", **PAID)]
    plan = pool.control.post("/pool/workloads/plan", json={"name": "p", "model": "clips", "parallel": 1, "hours": 2}).json()["plan"]
    assert plan["budget_derived"] and plan["spare_download"] == 0.20
    assert any("$0.20 to download its models once more" in line for line in plan["reasons"])
    w = side.workload("clips", parallel=1, hours=2, max_spend=plan["max_spend"] - (0 if spare else plan["spare_download"]))
    (host,) = ready(pool, w)
    host.download_cost = 0.20
    provider.offers = []
    provider.end(host.instance.instance_id)
    passes(pool, lambda: not machines_of(pool, w.name))
    provider.offers = [machine("o-2", **PAID)]
    return w, host


@pytest.mark.timeout(120)
def test_a_machine_lost_is_replaced_within_the_plans_own_figure(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side:
        w, lost = on_the_plans_money(pool, side, True)
        (job,) = send(w)
        done = passes(pool, lambda: (lambda j: j if j.done else None)(w.client.video_status(job)))
        assert done.status == "completed" and rows(pool)[0]["host_id"] != lost.host_id
        w.end()


@pytest.mark.timeout(120)
def test_a_cap_too_small_for_a_replacement_rents_none_until_one_costs_less(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side:
        w, _ = on_the_plans_money(pool, side, False)
        fleet, provider = pool.supervisor.fleet, pool.supervisor.fleet.provider
        (job,) = send(w)

        def bound():
            return [e for e in pool.supervisor.events.recent(200, kind="workload_budget_bound")]

        passes(pool, bound)
        assert "looks again every 10 minutes" in bound()[0]["summary"]
        provider.offers = [machine("o-3", min_bid_hourly=0.05, download_per_gb=0.0)]  # one it could pay for
        asked = len(provider.queries)
        for _ in range(5):
            pool.reprobe()
        assert len(provider.queries) == asked and not provider.instances, "no search on every pass"
        waiting = w.client.video_status(job).waiting
        assert waiting["code"] == "no_machine_available" and "dollars" in waiting["message"]

        unit = fleet.unit(w.name)
        provider.offers = [machine("o-2", **PAID)]
        unit.budget_bound_at -= fleet.BUDGET_LOOK_AGAIN_S
        for _ in range(5):
            pool.reprobe()
        assert len(provider.queries) == asked + 1 and not provider.instances, "looked once more, and held to the cap as before"
        assert len(bound()) == 1, "said once"

        provider.offers = [machine("o-3", min_bid_hourly=0.05, download_per_gb=0.0)]
        unit.budget_bound_at -= fleet.BUDGET_LOOK_AGAIN_S
        passes(pool, lambda: w.client.video_status(job).status == "completed")
        w.end()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("held_by", ["its limit of machines", "a machine not ended", "its image"])
def test_what_holds_the_pool_back_is_said_in_place_of_what_did_before(monkeypatch, held_by):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        ready(pool, w)
        slow = without_a_machine(pool, w, [machine("o-7", download_mbps=20.0)])
        assert "longer to fetch the model" in slow.waiting["message"]
        fleet = pool.supervisor.fleet
        if held_by == "its limit of machines":
            monkeypatch.setattr(fleet.config.limits, "max_rented_hosts", 0)
        elif held_by == "its image":  # refused before any market is asked, and no words of its own for it
            monkeypatch.setattr(fleet, "failed_image_refusal", lambda models, builds: "its image failed")
        else:
            monkeypatch.setattr(fleet, "unended_refusal", lambda name: f"{name} has not ended 1 machine(s)")
        pool.reprobe()
        waiting = w.client.video_status(slow).waiting
        assert waiting["code"] == "no_machine_available" and "longer to fetch" not in waiting["message"]
        assert ("a limit of its own" in waiting["message"]) is (held_by != "its image")
        assert "fake" not in waiting["message"]


# --- what its key may ask, and what its clips say ---


@pytest.mark.timeout(120)
def test_a_clip_model_answers_no_predict_to_a_workloads_key(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        (host,) = ready(pool, w)
        body = {"model": "clips", "inputs": {"prompt": "a", "frames": 24, "width": 480, "height": 832}}
        with pool.client(key=w.key) as app:
            refused = app.post("/v1/predict", json=body)
            assert (refused.status_code, refused.json()["reason"]) == (400, "kind_not_served"), refused.text
            assert "/v1/videos" in refused.json()["detail"]
        assert engine_of(pool, host).video_asked == 0


@pytest.mark.timeout(120)
def test_a_clip_that_does_not_open_says_the_true_reason(monkeypatch):
    with clips(monkeypatch) as pool:
        made = pool.control.post("/pool/workloads", json={"name": "team", "model": "clips", "parallel": 1, "hours": 2,
                                                          "max_spend": 3.0})
        first = made.json()["connection"]["api_key"]
        # As a key minted before the pool kept anything to seal a clip to.
        pool.database.execute("UPDATE workload_keys SET clip_key = NULL")
        second = pool.control.post("/pool/workloads/team/keys").json()["connection"]["api_key"]
        refresh(pool)
        with pool.client(key=second) as app:
            job = app.post("/v1/videos", json={"model": "clips", "prompt": "a", "seconds": "1", "size": "480x832"}).json()["id"]
            passes(pool, lambda: app.get(f"/v1/videos/{job}").json()["status"] == "completed")
            assert app.get(f"/v1/videos/{job}/content").content == FAKE_CLIP
        with pool.client(key=first) as app:
            shut = app.get(f"/v1/videos/{job}/content")
            assert (shut.status_code, shut.json()["reason"]) == (409, "video_sealed_to_another_key")
            assert "only with the key that started it" in shut.json()["detail"]
        kept = videos.store_for(pool.app.state.pool).path(job)
        kept.write_bytes(kept.read_bytes()[:-1] + b"?")
        with pool.client(key=second) as app:
            gone = app.get(f"/v1/videos/{job}/content")
            assert (gone.status_code, gone.json()["reason"]) == (404, "video_gone") and "damaged" in gone.json()["detail"]
        assert kept.exists(), "never removed for it"


@pytest.mark.timeout(120)
def test_a_workloads_clip_is_given_sound_with_any_key_that_opens_it(monkeypatch):
    """`source_video` with a workload's key: opened with the key presented, judged by the clip's own size
    whatever its seal adds. One engine runs on a workload's machines, so no plan holds both models yet:
    the second is written into this workload's row."""
    from test_source_video import FOLEY, FOLEY_IMAGE

    with clips(monkeypatch) as pool:
        made = pool.control.post("/pool/workloads", json={"name": "team", "model": "clips", "parallel": 1, "hours": 2,
                                                          "max_spend": 3.0})
        first = made.json()["connection"]["api_key"]
        pool.control.post("/pool/workloads/team/keys")  # sealed to two
        refresh(pool)
        body = {"model": "clips", "prompt": "a", "seconds": "1", "size": "480x832"}
        with pool.client(key=first) as app, pool.client() as shared:
            job = app.post("/v1/videos", json=body).json()["id"]
            passes(pool, lambda: app.get(f"/v1/videos/{job}").json()["status"] == "completed")
            later = pool.control.post("/pool/workloads/team/keys").json()["connection"]["api_key"]
            state = pool.app.state.pool
            monkeypatch.setitem(state.config.catalog, "sounds", CatalogEntry.model_validate({"variants": [FOLEY]}))
            monkeypatch.setattr(state, "refusal_for", lambda *asked: None)  # no host of this pool holds it
            (row,) = pool.database.query("SELECT builds, targets, groups FROM workloads")
            targets, groups = json.loads(row["targets"]), json.loads(row["groups"])
            groups[0]["models"].append("sounds")
            groups[0]["builds"]["sounds"] = FOLEY_IMAGE
            pool.database.execute("UPDATE workloads SET builds = ?, targets = ?, groups = ?, updated_at = ?", (
                json.dumps({**json.loads(row["builds"]), "sounds": FOLEY_IMAGE}),
                json.dumps([*targets, {**targets[0], "model": "sounds"}]), json.dumps(groups), time.time()))
            refresh(pool)
            foley = state.config.pool.videos.foley
            monkeypatch.setattr(foley, "max_mb", len(FAKE_CLIP) / 1e6)  # the clip's own size, to the byte
            sound = {"model": "sounds", "source_video": job}
            started = app.post("/v1/videos", json=sound)
            assert started.status_code == 202, started.text
            assert (started.json()["seconds"], started.json()["size"]) == ("1", "480x832")
            assert shared.post("/v1/videos", json=sound).json()["reason"] == "source_video_not_found"
            with pool.client(key=later) as newer:
                assert newer.post("/v1/videos", json=sound).json()["reason"] == "video_sealed_to_another_key"
            kept = videos.store_for(state).path(job)
            kept.write_bytes(kept.read_bytes()[:-1] + b"?")
            gone = app.post("/v1/videos", json=sound)
            assert (gone.status_code, gone.json()["reason"]) == (410, "source_video_gone")
            monkeypatch.setattr(foley, "max_mb", (len(FAKE_CLIP) - 1) / 1e6)
            assert app.post("/v1/videos", json=sound).json()["reason"] == "invalid_field"


def test_what_a_seal_adds_is_known_from_its_first_bytes():
    clip = b"c" * 100
    for count in (1, 2, 5):
        keys = [sealing.public_key(f"gpmw_{n}", "video_1") for n in range(count)]
        sealed = sealing.seal_to_each(keys, clip, "video_1")
        assert len(sealed) - sealing.overhead_of(sealed[:16]) == len(clip), count


@pytest.mark.timeout(120)
def test_a_list_cut_short_says_there_is_more(monkeypatch):
    monkeypatch.setattr(videos, "WORKLOAD_LIST_LIMIT", 2)
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        refresh(pool)
        with pool.client(key=w.key) as app:
            for count, more in ((2, False), (3, True)):
                while len(rows(pool)) < count:
                    send(w)
                said = app.get("/v1/videos").json()
                assert (len(said["data"]), said["has_more"]) == (2, more)


@pytest.mark.timeout(120)
def test_an_expired_key_reads_and_starts_nothing_and_clips_are_not_sealed_to_it(monkeypatch):
    with clips(monkeypatch) as pool:
        made = pool.control.post("/pool/workloads", json={"name": "team", "model": "clips", "parallel": 1, "hours": 2,
                                                          "max_spend": 3.0})
        old = made.json()["connection"]["api_key"]
        new = pool.control.post("/pool/workloads/team/keys").json()["connection"]["api_key"]
        refresh(pool)
        body = {"model": "clips", "prompt": "a", "seconds": "1", "size": "480x832"}
        with pool.client(key=old) as app:
            job = app.post("/v1/videos", json=body).json()["id"]
        now = time.time()
        pool.database.execute("UPDATE workload_keys SET not_after = ?, updated_at = ? WHERE hashed = ?",
                              (now - 1, now, fingerprint(old)))
        refresh(pool)
        with pool.client(key=old) as app:
            for answer in (app.post("/v1/videos", json=body), app.get("/v1/videos"), app.get(f"/v1/videos/{job}"),
                           app.get(f"/v1/videos/{job}/content"), app.delete(f"/v1/videos/{job}")):
                assert answer.status_code == 401, answer.text
        assert len(WorkloadStore(pool.database).clip_keys("team")) == 1
        with pool.client(key=new) as app:
            passes(pool, lambda: app.get(f"/v1/videos/{job}").json()["status"] == "completed")
            assert app.get(f"/v1/videos/{job}/content").content == FAKE_CLIP


@pytest.mark.timeout(120)
def test_one_reference_is_one_job_across_a_workloads_keys(monkeypatch):
    with clips(monkeypatch) as pool:
        made = pool.control.post("/pool/workloads", json={"name": "team", "model": "clips", "parallel": 1, "hours": 2,
                                                          "max_spend": 3.0})
        keys = [made.json()["connection"]["api_key"],
                pool.control.post("/pool/workloads/team/keys").json()["connection"]["api_key"]]
        refresh(pool)
        body = {"model": "clips", "prompt": "a", "seconds": "1", "size": "480x832", "client_ref": "scene:1"}
        answers = []
        for key in keys:
            with pool.client(key=key) as app:
                answers.append(app.post("/v1/videos", json=body))
                assert [j["client_ref"] for j in app.get("/v1/videos", params={"client_ref": "scene:1"}).json()["data"]] == [
                    "scene:1"]
        assert [a.status_code for a in answers] == [202, 409] and answers[1].json()["reason"] == "client_ref_in_use"
        with pool.client() as app:
            assert app.post("/v1/videos", json=body).status_code == 202, "another owner's is its own"


@pytest.mark.timeout(120)
def test_starts_side_by_side_never_pass_the_limit(monkeypatch):
    with clips(monkeypatch, videos_settings={"max_jobs_per_workload": 5}) as pool, program(pool) as side, \
            side.workload("clips", **SPEC) as w:
        refresh(pool)
        body = {"model": "clips", "prompt": "a", "seconds": "1", "size": "480x832"}
        with pool.client(key=w.key) as app, ThreadPoolExecutor(8) as threads:
            answers = list(threads.map(lambda _: app.post("/v1/videos", json=body), range(16)))
        assert sorted(a.status_code for a in answers) == [202] * 5 + [429] * 11
        assert {a.json()["limit"] for a in answers if a.status_code == 429} == {"jobs_per_workload"} and len(rows(pool)) == 5


@pytest.mark.timeout(120)
def test_a_clip_workload_that_requires_a_certificate_is_reached_only_with_it(monkeypatch, tmp_path):
    server_ca = _server_certificate(tmp_path)
    client_ca, client_key = make_ca(tmp_path / "client-ca")
    listen = {"host": "127.0.0.1", "port": unused_port(), "tls_certfile": str(tmp_path / "server.pem"),
              "tls_keyfile": str(tmp_path / "server.key"), "client_ca_certfile": str(client_ca)}
    extra = {"listen": listen, "provisioning": {
        "enabled": True, "max_spend_per_day": 50.0, "request_poll_s": 0.05,
        "client_ca_certfile": str(client_ca), "client_ca_keyfile": str(client_key)}}
    with clips(monkeypatch, extra=extra) as pool:
        app = create_app(pool.config, database=pool.database)
        server = uvicorn.Server(uvicorn.Config(app, **listener_options(pool.config), log_level="warning"))
        running = pool.loop.spawn(server.serve())
        while not server.started:
            time.sleep(0.01)
        url = f"https://127.0.0.1:{listen['port']}"
        try:
            made = pool.control.post("/pool/provisioners", json={
                "name": "secure", "models": ["clips"], "max_spend": 5.0, "max_spend_per_day": 8.0, "certs": "required"})
            assert made.status_code == 201, made.text
            pool.loop.run(app.state.pool.registry.refresh())
            with WorkloadProvisioner(url, made.json()["key"], verify=str(server_ca), poll_s=0.05) as side, \
                    side.workload("clips", certs=True, **SPEC) as w:
                pool.loop.run(app.state.pool.registry.refresh())
                (job,) = send(w)
                passes(pool, lambda: w.client.video_status(job).status == "completed")
                assert w.client.video_content(job).content == FAKE_CLIP
                with httpx.Client(base_url=url, verify=ssl.create_default_context(cafile=str(server_ca)),
                                  headers={"Authorization": f"Bearer {w.key}"}) as bare:
                    for method, path in (("POST", "/v1/videos"), ("GET", "/v1/videos"), ("GET", f"/v1/videos/{job.id}"),
                                         ("GET", f"/v1/videos/{job.id}/content"), ("DELETE", f"/v1/videos/{job.id}")):
                        refused = bare.request(method, path, **({"json": {"model": "clips", "prompt": "a"}}
                                                                if method == "POST" else {}))
                        assert (refused.status_code, refused.json()["reason"]) == (403, "client_certificate_required"), path
                assert w.client.video_status(job).status == "completed", "nothing done to it"
        finally:
            server.should_exit = True
            running.result(timeout=10)


# --- what the supervisor keeps from other rules ---


@pytest.mark.timeout(120)
def test_a_clip_machine_is_one_clip_wide_whatever_its_card_and_never_has_its_workers_moved(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        (host,) = ready(pool, w)
        fleet, spec = pool.supervisor.fleet, pool.supervisor.workloads.get(w.name)
        assert fleet._workers_for_card(host.offer)[0] > 1
        assert fleet.per_model_on(host.offer, spec, ["clips"], spec.builds) == {"clips": 1}
        pool.supervisor.config.rented.workers_auto.enabled = True
        assert pool.supervisor._worker_readings() == []
        monkeypatch.setattr(fleet, "makes_only_clips", lambda host: False)
        assert [r.host_id for r in pool.supervisor._worker_readings()] == [host.host_id], "that rule alone keeps it out"


@pytest.mark.timeout(120)
def test_a_machine_held_back_at_a_restart_is_still_on_its_way(monkeypatch):
    with clips(monkeypatch) as pool, program(pool) as side, side.workload("clips", **SPEC) as w:
        (host,) = ready(pool, w)
        fleet, workloads = pool.supervisor.fleet, pool.supervisor.workloads
        (row,) = [r for r in pool.supervisor.table.all() if r.host_id == host.host_id]
        with monkeypatch.context() as restarted:
            restarted.setattr(fleet, "hosts", {})
            workloads.note_machines()
            assert w.state()["machines"][0]["code"] == "no_machine_available"
            restarted.setattr(fleet, "pending_adoption", {"fake": [row]})
            workloads.note_machines()
            assert w.state()["machines"][0]["code"] == "machine_starting"


def test_what_is_said_of_a_models_machines_from_pass_to_pass():
    said = lambda was, code, coming=(), here=(), now=0.0: _machines_said(  # noqa: E731
        was, code, None, coming, here or coming, 100.0, now)
    starting, none = video_jobs.MACHINE_STARTING, video_jobs.NO_MACHINE_AVAILABLE
    first = said(None, starting, ["h1"], now=105.0)
    assert first == {"code": starting, "since": 100.0, "coming": ["h1"]}, "on its way since the workload was made"
    assert said(first, starting, ["h1"], now=110.0) == first
    second = said(first, starting, ["h2"], now=120.0)
    assert (second["since"], second["given_up"]) == (120.0, 1) and "after 1 that was given up" in second["message"]
    between = said(second, none, now=130.0)
    assert (between["code"], between["given_up"]) == (none, 2)
    third = said(between, starting, ["h3"], now=140.0)
    assert (third["since"], third["given_up"]) == (140.0, 2) and "after 2 that were given up" in third["message"]
    assert said(third, video_jobs.READY, here=["h3"], now=150.0) == {"code": "ready", "since": 150.0}


# --- the command line and the console ---


@pytest.mark.parametrize("latencies, body", [
    ([], [None, None]), (["chatter"], [None, 30.0]), (["clips"], [30.0, None]), (["clips", "chatter"], [30.0, 30.0])])
def test_the_command_line_leaves_a_clip_models_latency_out(monkeypatch, latencies, body):
    sent = []
    monkeypatch.setattr(cli, "_control_json", lambda args, method, path, body: (
        sent.append(body) or (400, {"detail": "seen"})))
    typed = [part for model in ("clips", "chatter") for part in (
        "--model", model, "--parallel", "1", *(["--latency", "30"] if model in latencies else []))]
    assert cli.main(["workload", "plan", "mixed", *typed, "--hours", "2"]) == 1
    assert [m.get("latency_s") for m in sent[0]["models"]] == body


@pytest.mark.timeout(180)
@pytest.mark.skipif(a_browser() is None, reason="no browser here")
def test_the_console_asks_no_latency_of_a_clip_model_and_hands_over_none(monkeypatch):
    with clips(monkeypatch) as pool, open_page(f"{pool.control_url}/ui/#workloads") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.until("__text().includes('New workload')", within=30, what="the workloads screen")
        page.js("__set('Name', 'scenes')")
        page.js("__set('Model', 'chatter')")
        assert page.js("__field('Answer latency (p95, s)').value") == "30"
        page.js("__set('Model', 'clips')")
        assert page.js("__field('Answer latency (p95, s)').value") == ""
        page.js("__set('Answers at once', '1')")
        page.js("__set('Hours', '2')")
        page.js("__set('Budget ($)', '3')")
        page.js("__click('Plan')")
        page.until("__text().includes('starts on')", within=30, what="the plan")
        page.js("__click('Create — up to')")
        page.until("document.getElementById('confirm-dialog').open", within=10, what="the confirmation")
        page.js("__confirm('')")
        page.until("__text().includes('The key is shown this once')", within=30, what="the key")
        assert "0 s" not in page.js("document.querySelector('.key-panel').textContent")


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
    for n in range(1, 8):
        HostTable(database).publish(HostRow(host_id=f"h{n}", kind="rented-interruptible", transport_type="http", priority=20,
                                            dial_url="http://127.0.0.1:9", state="ready", workers=1, capabilities=(), variants={}, resident=frozenset(),
                                            workload="a"))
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
        row = table.claim_for("a", frozenset({"clips"}), ["h1", "h2"], "r1")
        assert table.dispatched(row["id"], "r1", row["host_id"], "clipper")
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
        row = table.claim_for("a", frozenset({"clips"}), [host], "r1")
        assert row["id"] == job and row["host_id"] == host and table.dispatched(job, "r1", host, "clipper")

    def row():
        return table.db.query("SELECT * FROM video_jobs WHERE id = ?", (job,))[0]

    run("h1")
    table.lost(job, "r1", "its machine stopped answering", settings, 0.0)
    run("h2")
    table.lost(job, "r1", "its machine stopped answering", settings, 0.0)
    assert (row()["attempts"], row()["status"]) == (2, "queued"), "its verdict waits for the supervisor's word"
    assert table.machine_taken("a", "h1", settings) == 0, "only the last machine's runs"
    HostTable(table.db).remove("h2")
    assert table.machine_taken("a", "h2", settings) == 1 and row()["attempts"] == 1
    assert table.machine_taken("a", "h2", settings) == 0, "once"
    assert table.claim_for("a", frozenset({"clips"}), ["h2"], "r1") is None, "gone, whatever its router still reads"
    run("h3")
    assert table.machine_taken("a", "h3", settings, counted=True) == 0 and row()["status"] == "queued"
    assert (row()["attempts"], row()["given_back"]) == (2, 1), "stopped by nothing its provider did: it counts"
    row_ = table.claim_for("a", frozenset({"clips"}), ["h4"], "r1")
    assert table.machine_taken("a", "h4", settings) == 0 and not table.dispatched(job, "r1", "h4", "clipper"), \
        "claimed for a machine that went before it was sent: let go, untried"
    assert row_["id"] == job and (row()["claimed_by"], row()["attempts"]) == (None, 2)
    assert table.claim("r1") is None, "never taken as a shared job"


def test_a_job_whose_machines_keep_going_waits_behind_the_others_and_then_fails(table):
    settings = VideoJobsConfig(max_attempts=2)
    bad = write(table, now=time.time() - 9)
    others = [write(table) for _ in range(2)]
    order = []
    for n in range(1, 8):
        row = table.claim_for("a", frozenset({"clips"}), [f"h{n}"], "r1")
        if row is None:
            break
        order.append(row["id"])
        assert table.dispatched(row["id"], "r1", f"h{n}", "clipper")
        if row["id"] == bad:
            table.machine_taken("a", f"h{n}", settings)
        else:
            assert complete(table, row["id"], settings) == "kept"
    assert order == [bad, *others, bad, bad, bad], "behind those not yet tried; and no machine after the fourth"
    (end,) = table.db.query("SELECT * FROM video_jobs WHERE id = ?", (bad,))
    assert (end["status"], end["error_code"], end["given_back"]) == ("failed", "host_lost", video_jobs.MOST_GIVEN_BACK)
    assert "4 times" in end["error_message"]


@pytest.mark.parametrize("how", ["taken", "lost", "stopped"])
def test_a_job_run_again_is_never_passed_over_for_ones_that_keep_coming(table, how):
    settings = VideoJobsConfig(max_attempts=9)
    begun = time.time() - 100
    bad = write(table, now=begun)
    write(table, now=begun + 1)
    order = []
    for n in range(8):
        now = begun + 2 + n
        row = table.claim_for("a", frozenset({"clips"}), ["h1"], "r1", now)
        order.append(row["id"] == bad)
        assert table.dispatched(row["id"], "r1", "h1", "clipper", now)
        if row["id"] != bad:
            assert complete(table, row["id"], settings) == "kept"
            write(table, now=now + 0.5)  # another comes for each that is made
        elif how == "lost":
            table.lost(bad, "r1", "its machine stopped answering", settings, 0.0, now)
        else:
            table.machine_taken("a", "h1", settings, now, counted=how == "stopped")
    assert order == [True, False, True, False, True, False, True, False], "its turn, behind those before it alone"


def test_a_job_put_back_untried_keeps_its_place(table):
    first, _second = write(table, now=time.time() - 5), write(table)
    assert table.claim_for("a", frozenset({"clips"}), ["h1"], "r1")["id"] == first
    table.unclaim(first, "r1", 0.0)
    assert table.claim_for("a", frozenset({"clips"}), ["h1"], "r1")["id"] == first


def test_a_workload_over_queues_none_of_its_jobs_again_with_its_machine(table):
    settings = VideoJobsConfig()
    job = write(table)
    row = table.claim_for("a", frozenset({"clips"}), ["h1"], "r1")
    assert table.dispatched(job, "r1", row["host_id"], "clipper")
    table.end_workload("a", video_jobs.WORKLOAD_ENDED, "ended by its program", settings)
    assert table.machine_taken("a", "h1", settings) == 0
    (left,) = table.db.query("SELECT status, error_code, given_back FROM video_jobs")
    assert tuple(left) == ("failed", "workload_ended", 0)


def test_a_machine_has_one_job_whichever_router_asks(table):
    for _ in range(3):
        write(table)
    mine = table.claim_for("a", frozenset({"clips"}), ["h1"], "r1")
    assert table.claim_for("a", frozenset({"clips"}), ["h1"], "r2") is None
    theirs = table.claim_for("a", frozenset({"clips"}), ["h1", "h2"], "r2")
    assert (mine["host_id"], theirs["host_id"]) == ("h1", "h2")
    assert table.claim_for("a", frozenset({"clips"}), ["h1", "h2"], "r1") is None
    table.unclaim(mine["id"], "r1", 0.0)
    assert table.claim_for("a", frozenset({"clips"}), ["h1", "h2"], "r2")["host_id"] == "h1", "free again"
