"""A host serves the models it has ready while another of its models is still coming (D277).

Seen live: a Mac holding a picture model, a voice and a video model, the third just added and
downloading (34 GB). The whole host was held `preparing` — "model set not on disk: missing [...]"
— and the voice and the pictures, both on disk, could not be served. Now a host is ready while any
of its models can be served under that model's own residency, and the router sends each model only
where *that* model can be served. A host with none ready stays `preparing`; one whose engine takes a
model only by restarting keeps the whole-set rule. A host the pool rents keeps it too, on a path this
change does not touch (`Supervisor._probe_rented`, covered by the renting and preparing tests).

Everything runs against fake engines in-process: no GPU, no network, no model.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fakes.fake_ollama import inference_seen
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_server.models import Host, HostState
from gpm_server.supervisor import agents
from gpm_server.supervisor.agents import AgentView
from gpm_server.supervisor.control import create_control_app

ADMIN = "gpmx_partly_admin"
GB = 10**9


def declared(models: dict[str, list]) -> dict:
    """Each host names its own models (`models_per_host: declared`)."""
    return {"pool_settings": {"models_per_host": "declared"},
            "host_overrides": {host: {"models": names} for host, names in models.items()}}


def chat(pool, model):
    with pool.client() as http:
        return http.post("/api/chat", json={"model": model, "messages": [{"role": "user", "content": "hi"}],
                                            "stream": False})


def models_seen(fake) -> list[str]:
    return [json.loads(body).get("model") for _, body, _ in inference_seen(fake)]


# --- readiness and routing, per model ---


def test_a_host_serves_its_ready_models_while_another_is_not_on_disk_and_never_fetches_it():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice", "picture"}, residency="on_demand")],
        model_set=["voice", "picture", "video"], **declared({"mac": ["voice", "picture", "video"]}),
    ) as pool:
        host = pool.supervisor.hosts["mac"]
        assert host.state.value == "ready", host.last_error
        assert host.last_error is None, "a model still coming must not make the host look broken"
        assert host.not_ready == {"video"}
        # What the supervisor's own per-model checks read (a workload's steady, borrowing).
        assert host.serves("voice") and not host.serves("video")

        assert chat(pool, "voice").status_code == 200
        assert chat(pool, "picture").status_code == 200
        refused = chat(pool, "video")
        assert refused.status_code == 503
        body = refused.json()
        assert body["reason"] == "no_eligible_host"
        assert "'video' is not ready yet on mac" in body["detail"]

        fake = pool.engines["mac"].fake
        assert models_seen(fake) == ["voice", "picture"], "the model still coming never reached the engine"
        assert fake.pulls == 0, "no request ever fetches a model (D39)"


def test_a_model_not_ready_on_one_host_is_served_by_another_that_has_it():
    with pool_harness(
        [EngineSpec(id="mac", resident={"voice"}, kind="local"),
         EngineSpec(id="box", resident={"video"}, kind="fixed-remote")],
        model_set=["voice", "video"], **declared({"mac": ["voice", "video"], "box": ["video"]}),
    ) as pool:
        assert pool.supervisor.hosts["mac"].state.value == "ready"
        response = chat(pool, "video")
        assert response.status_code == 200, response.text
        assert response.headers["X-GPM-Host"] == "box", "the local host is first in line, but not for video"


def test_a_pinned_model_on_disk_but_not_loaded_is_not_routed_while_the_loaded_one_is():
    """A pinned build serves only while loaded: the host serves its loaded model, and a request for
    the other never makes the engine load it (D39, D272)."""
    with pool_harness(
        [EngineSpec(id="box", resident={"a"}, available={"b"})],
        model_set=["a", "b"], **declared({"box": ["a", "b"]}),
    ) as pool:
        host = pool.supervisor.hosts["box"]
        assert host.state.value == "ready" and host.not_ready == {"b"}
        assert chat(pool, "a").status_code == 200
        assert chat(pool, "b").status_code == 503
        fake = pool.engines["box"].fake
        assert "b" not in fake.resident and models_seen(fake) == ["a"]


def test_a_host_with_no_model_ready_stays_preparing_and_says_why():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available=set(), residency="on_demand")],
        model_set=["voice", "video"], **declared({"mac": ["voice", "video"]}),
    ) as pool:
        host = pool.supervisor.hosts["mac"]
        assert host.state.value == "preparing"
        assert "not on disk" in host.last_error and "voice" in host.last_error
        assert chat(pool, "voice").status_code == 503


def test_a_model_arriving_joins_routing_and_one_leaving_drops_out_with_an_event_for_each():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice"}, residency="on_demand")],
        model_set=["voice", "video"], **declared({"mac": ["voice", "video"]}),
    ) as pool:
        events = pool.supervisor.events
        (said,) = events.recent(kind="model_not_servable", host_id="mac")
        assert "video cannot be served there now (not on disk)" in said["summary"]
        assert "serves its other models" in said["summary"]

        fake = pool.engines["mac"].fake
        fake.available.add("video")  # its download finished
        pool.reprobe()
        assert pool.supervisor.hosts["mac"].not_ready == frozenset()
        (back,) = events.recent(kind="model_servable", host_id="mac")
        assert "video can be served there now" in back["summary"]
        assert chat(pool, "video").status_code == 200

        fake.available.discard("voice")  # taken off the disk by hand
        fake.resident.discard("voice")
        pool.reprobe()
        host = pool.supervisor.hosts["mac"]
        assert host.state.value == "ready" and host.not_ready == {"voice"}
        assert len(events.recent(kind="model_not_servable", host_id="mac")) == 2
        pool.reprobe()
        assert len(events.recent(kind="model_not_servable", host_id="mac")) == 2, "said once, not every pass"

        fake.healthy = False  # one missed health check: out of routing, its models unchanged
        pool.reprobe()
        assert pool.supervisor.hosts["mac"].state.value != "ready"
        fake.healthy = True
        pool.reprobe()
        assert pool.supervisor.hosts["mac"].state.value == "ready"
        assert len(events.recent(kind="model_not_servable", host_id="mac")) == 2, \
            "a model missing for days is not said again after each blip (found in review)"


# --- where the whole set is still the rule ---


def test_an_engine_that_takes_a_model_only_by_restarting_keeps_the_whole_set_rule(monkeypatch):
    """vLLM serves what it was started with; the model still missing comes in only by restarting
    it, which would cut off the others' requests (D160). Such a host stays out until it serves all.
    The engine's own declaration decides (`loads_by_restart`), so it is set here on a fake one."""
    with pool_harness(
        [EngineSpec(id="gpu", resident={"chat"})],
        model_set=["chat", "embed"], **declared({"gpu": ["chat", "embed"]}),
    ) as pool:
        host = pool.supervisor.hosts["gpu"]
        assert host.state.value == "ready", "an engine that loads without restarting serves what it has"
        monkeypatch.setattr(pool.supervisor.engine_for(host), "loads_by_restart", True, raising=False)
        pool.reprobe()
        assert host.state.value == "preparing"
        assert "embed" in host.last_error
        assert chat(pool, "chat").status_code == 503


# --- the router's own view ---


def test_the_router_serves_a_model_only_where_one_of_its_builds_is_servable():
    variant = type("V", (), {})
    a, b = variant(), variant()
    a.tag, b.tag = "a:1", "b:1"
    host = Host(host_id="mac", kind="local", priority=0, capabilities=frozenset(), client=None, workers=[],
                variants={"a": (a,), "b": (b,)}, literal_variants={"a:1": a, "b:1": b},
                resident=frozenset(), available=frozenset({"a:1"}), residency="on_demand")
    assert host.serves("a") and host.serves("a:1")
    assert not host.serves("b") and host.holds_unready("b")
    assert not host.holds_unready("a") and not host.holds_unready("not-held")


# --- what the host shows ---


def test_the_words_for_a_model_not_ready_come_from_its_agent_first():
    pulling = {"models": [{"tag": "video", "pulling": {"completed_bytes": 7 * GB, "total_bytes": 34_200_000_000}}]}
    assert agents.model_not_ready_words(pulling, "video", on_disk=False, on_demand=True) == "downloading 7.0 of 34.2 GB"
    failed = {"models": [{"tag": "video", "error": "the hub refused it", "attempts": 3}]}
    assert agents.model_not_ready_words(failed, "video", on_disk=False, on_demand=True).startswith(
        "failed — the hub refused it (tried 3 times")
    assert agents.model_not_ready_words(None, "video", on_disk=False, on_demand=True) == "not on disk"
    assert agents.model_not_ready_words(None, "video", on_disk=True, on_demand=False) == "on disk, not loaded yet"


@pytest.fixture
def mac_with_a_download():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice"}, residency="on_demand")],
        model_set=["voice", "video"], **declared({"mac": ["voice", "video"]}),
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN]}},
    ) as pool:
        # What its agent says: the video model downloading. The host has no agent configured, so
        # the pass leaves this view as it is.
        pool.supervisor.hosts["mac"].agent = AgentView(True, models={"models": [
            {"tag": "voice", "on_disk": True},
            {"tag": "video", "pulling": {"completed_bytes": 7 * GB, "total_bytes": 34_200_000_000}}]})
        control = ServerHandle(create_control_app(pool.supervisor, pool.config), pool.loop)
        try:
            yield pool, httpx.Client(base_url=control.base_url, headers={"Authorization": f"Bearer {ADMIN}"},
                                     timeout=30)
        finally:
            control.stop()


def test_the_status_says_each_model_not_ready_and_leaves_the_hosts_error_clear(mac_with_a_download):
    pool, admin = mac_with_a_download
    status = admin.get("/pool/status").json()
    (mac,) = [h for h in status["hosts"] if h["host_id"] == "mac"]
    assert mac["state"] == "ready" and mac["last_error"] is None
    (waiting,) = mac["models_not_ready"]
    assert waiting["tag"] == "video" and waiting["models"] == ["video"]
    assert waiting["state"] == "downloading" and waiting["detail"].startswith("7.0 of 34.2 GB")


def test_the_host_view_says_it_serves_part_of_its_set(mac_with_a_download):
    pool, admin = mac_with_a_download
    detail = admin.get("/pool/hosts/mac").json()
    assert detail["state"] == "ready" and detail["not_ready"] == ["video"]
    assert detail["stage_detail"].startswith("ready — serving 1 of 2 models; video not yet: downloading — 7.0 of 34.2 GB")
    by_tag = {m["tag"]: m["state"] for m in detail["models"]}
    assert by_tag == {"voice": "on disk", "video": "downloading"}


# --- found in review ---


class _Upgrading:
    def reason(self, engine: str) -> str:
        return f"upgrading {engine}"


def test_a_model_not_ready_is_said_once_not_again_on_every_probe_of_an_engine_upgrade():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice"}, residency="on_demand")],
        model_set=["voice", "video"], **declared({"mac": ["voice", "video"]}),
    ) as pool:
        events, host = pool.supervisor.events, pool.supervisor.hosts["mac"]
        assert len(events.recent(kind="model_not_servable", host_id="mac")) == 1
        pool.supervisor.upgrades.active["mac"] = _Upgrading()
        for _ in range(3):
            pool.loop.run(pool.supervisor._probe(host))
        assert host.state.value == "preparing"
        pool.supervisor.upgrades.active.pop("mac")
        pool.loop.run(pool.supervisor._probe(host))
        assert host.state.value == "ready"
        assert len(events.recent(kind="model_not_servable", host_id="mac")) == 1, "the upgrade changed no model"


def test_onnx_whose_one_server_restarts_for_a_new_build_keeps_the_whole_set_rule():
    from gpm_server.engines import get_engine, takes_models_by_restart

    assert takes_models_by_restart(get_engine("onnx")), "a build joining restarts the server the others run in"
    assert takes_models_by_restart(get_engine("vllm"))
    assert not takes_models_by_restart(get_engine("ollama"))
    assert not takes_models_by_restart(get_engine("pytorch")), "its server takes a new plan without restarting"


def test_capacity_counts_a_host_only_while_it_serves_its_whole_set():
    """A laptop fetching a model must not count as covering it: a rented host serving it could be
    torn down as surplus against capacity that does not serve it."""
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice"}, residency="on_demand", workers=3)],
        model_set=["voice", "video"], **declared({"mac": ["voice", "video"]}),
    ) as pool:
        supervisor = pool.supervisor
        assert supervisor.hosts["mac"].state.value == "ready"
        assert supervisor._ready_workers() == 0
        assert supervisor._load().ready_workers == 0
        pool.engines["mac"].fake.available.add("video")
        pool.reprobe()
        assert supervisor._ready_workers() == 3


def test_a_host_taken_out_of_service_forgets_what_it_was_waiting_for():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice"}, residency="on_demand")],
        model_set=["voice", "video"], **declared({"mac": ["voice", "video"]}),
    ) as pool:
        host = pool.supervisor.hosts["mac"]
        assert host.not_ready == {"video"}
        host.state = HostState.DISABLED
        pool.loop.run(pool.supervisor._probe(host))
        assert host.not_ready == frozenset()
