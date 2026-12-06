"""A pinned build its agent is still loading is served meanwhile, where the engine loads on first use (D283).

Seen live: an operator pinned a model from the console. The model was on disk and had been released
by its engine's keep-alive; the agent loaded it within two seconds, but the pool counted a pinned
build as servable only once loaded, so for one probe interval (about 16 s) the model was "not
servable" and its requests had nowhere to go. Now a pinned build on disk, not loaded, with no
failure from the agent, on an engine that loads a model on first use, is routed as an on-demand one
until it is loaded; the agent is still told to pin it.

Everything runs against fake engines in-process: no GPU, no network, no model.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
from fakes.fake_ollama import inference_seen
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_server.supervisor.agents import AgentView
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.service import Supervisor


def declared(models: dict[str, list]) -> dict:
    return {"pool_settings": {"models_per_host": "declared"},
            "host_overrides": {host: {"models": names} for host, names in models.items()}}


def chat(pool, model):
    with pool.client() as http:
        return http.post("/api/chat", json={"model": model, "messages": [{"role": "user", "content": "hi"}],
                                            "stream": False})


def agent_says(*models: dict) -> AgentView:
    return AgentView(True, models={"models": list(models)})


def test_a_pinned_build_its_agent_is_loading_is_served_and_still_pinned_for_the_agent():
    with pool_harness(
        [EngineSpec(id="box", resident={"a"}, available={"b"})],
        model_set=["a", "b"], **declared({"box": ["a", "b"]}),
    ) as pool:
        host = pool.supervisor.hosts["box"]
        host.agent = agent_says({"tag": "a", "on_disk": True, "loaded": True, "residency": "pinned"},
                                {"tag": "b", "on_disk": True, "residency": "pinned"})
        pool.reprobe()
        assert host.pinned_loading == {"b"}
        assert host.not_ready == frozenset() and host.serves("b")
        assert host.model_residency == {}, "the agent is still told to pin it"
        assert pool.state.registry.by_id["box"].model_residency == {"b": "on_demand"}, "routed as on demand"
        # The harness's first pass had no agent: b was not servable then; it is now.
        (back,) = pool.supervisor.events.recent(kind="model_servable", host_id="box")
        assert "b can be served there now" in back["summary"]

        response = chat(pool, "b")
        assert response.status_code == 200, response.text
        fake = pool.engines["box"].fake
        assert [json.loads(body).get("model") for _, body, _ in inference_seen(fake)] == ["b"]
        assert fake.pulls == 0, "a request never fetches a model (D39)"

        # Loaded now: routed as the pinned build it is.
        pool.reprobe()
        assert "b" in fake.resident and host.pinned_loading == frozenset()
        assert pool.state.registry.by_id["box"].model_residency == {}


def test_a_pinned_build_its_agent_failed_to_load_is_not_served():
    with pool_harness(
        [EngineSpec(id="box", resident={"a"}, available={"b"})],
        model_set=["a", "b"], **declared({"box": ["a", "b"]}),
    ) as pool:
        host = pool.supervisor.hosts["box"]
        host.agent = agent_says({"tag": "a", "on_disk": True, "residency": "pinned"},
                                {"tag": "b", "on_disk": True, "residency": "pinned", "error": "does not fit",
                                 "attempts": 2})
        pool.reprobe()
        assert host.pinned_loading == frozenset() and host.not_ready == {"b"}
        assert chat(pool, "b").status_code == 503
        assert "b" not in pool.engines["box"].fake.resident


def test_a_pinned_build_is_not_served_before_it_loads_where_no_agent_is_loading_it():
    with pool_harness(
        [EngineSpec(id="box", resident={"a"}, available={"b"})],
        model_set=["a", "b"], **declared({"box": ["a", "b"]}),
    ) as pool:
        host = pool.supervisor.hosts["box"]
        host.agent = AgentView(False, "agent unreachable: refused")
        pool.reprobe()
        assert host.pinned_loading == frozenset() and host.not_ready == {"b"}
        assert chat(pool, "b").status_code == 503


def _engine(**flags):
    return SimpleNamespace(**flags)


def test_only_an_engine_that_loads_a_model_on_first_use_serves_a_pinned_build_while_it_loads():
    host = SimpleNamespace(agent=agent_says(*({"tag": t, "on_disk": True, "residency": "pinned"} for t in "abc")))
    pinned, resident, available = frozenset({"a", "b", "c"}), frozenset({"a"}), frozenset({"a", "b"})

    def loading(engine):
        return Supervisor._pinned_loading(host, engine, pinned, resident, available)

    # Ollama: loads on first use. Not loaded, on disk: b; c is not on disk.
    assert loading(_engine(loads_by_restart=False)) == {"b"}
    # PyTorch's server: its agent says what it holds, and it loads on request (D216).
    assert loading(_engine(residency_from_agent=True, loads_on_request=True)) == {"b"}
    # vLLM serves what it was started with; ONNX's one server is restarted to add a model.
    assert loading(_engine(loads_by_restart=True)) == frozenset()
    assert loading(_engine(residency_from_agent=True, adds_model_by_restart=True)) == frozenset()
    # whisper.cpp or a container: the one model its server was started with.
    assert loading(_engine(residency_from_agent=True)) == frozenset()
    # No agent: nothing is loading it.
    assert Supervisor._pinned_loading(SimpleNamespace(agent=None), _engine(), pinned, resident, available) == frozenset()


def test_a_pinned_build_waits_to_be_loaded_where_the_agent_does_not_say_it_holds_it_pinned():
    """No report on its models (the agent does not manage them, or this pass's report did not
    come), or one that says the build is held on demand (an agent older than 0.43.0 holds every
    model as the host says): no agent is loading it, so it is not served before it is loaded."""
    for view in (AgentView(True, facts={}),
                 agent_says({"tag": "a", "on_disk": True, "residency": "pinned"},
                            {"tag": "b", "on_disk": True, "residency": "on_demand"}),
                 agent_says({"tag": "a", "on_disk": True})):
        with pool_harness(
            [EngineSpec(id="box", resident={"a"}, available={"b"})],
            model_set=["a", "b"], **declared({"box": ["a", "b"]}),
        ) as pool:
            host = pool.supervisor.hosts["box"]
            host.agent = view
            pool.reprobe()
            assert host.pinned_loading == frozenset() and host.not_ready == {"b"}, view
            assert chat(pool, "b").status_code == 503


def test_on_an_on_demand_host_a_model_held_pinned_is_served_while_its_agent_loads_it():
    with pool_harness(
        [EngineSpec(id="mac", resident={"a"}, available={"b"}, residency="on_demand")],
        model_set=["a", "b"],
        pool_settings={"models_per_host": "declared"},
        host_overrides={"mac": {"models": ["a", {"name": "b", "residency": "pinned"}]}},
    ) as pool:
        host = pool.supervisor.hosts["mac"]
        host.agent = agent_says({"tag": "a", "on_disk": True, "residency": "on_demand"},
                                {"tag": "b", "on_disk": True, "residency": "pinned"})
        pool.reprobe()
        assert host.model_residency == {"b": "pinned"}, "the agent is told to pin it"
        assert host.pinned_loading == {"b"} and host.not_ready == frozenset()
        assert pool.state.registry.by_id["mac"].model_residency == {}, "routed as the host's on-demand ones"
        assert chat(pool, "b").status_code == 200


def test_the_status_marks_a_build_served_while_its_agent_loads_it():
    admin_key = "gpmx_loading_admin"
    with pool_harness(
        [EngineSpec(id="box", resident={"a"}, available={"b"})],
        model_set=["a", "b"], **declared({"box": ["a", "b"]}),
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [admin_key]}},
    ) as pool:
        pool.supervisor.hosts["box"].agent = agent_says({"tag": "a", "on_disk": True, "residency": "pinned"},
                                                        {"tag": "b", "on_disk": True, "residency": "pinned"})
        pool.reprobe()
        control = ServerHandle(create_control_app(pool.supervisor, pool.config), pool.loop)
        try:
            with httpx.Client(base_url=control.base_url, headers={"Authorization": f"Bearer {admin_key}"}) as admin:
                (box,) = [h for h in admin.get("/pool/status").json()["hosts"] if h["host_id"] == "box"]
        finally:
            control.stop()
        assert box["served"]["b"]["served_while_loading"] is True and box["served"]["b"]["resident"] is False
        assert box["served"]["a"]["served_while_loading"] is False
        assert box["models_not_ready"] == []
