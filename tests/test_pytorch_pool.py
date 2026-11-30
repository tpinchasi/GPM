"""The pool's side of the `pytorch` engine on a machine (D215 (2), (4); S20 stage 2): the memory each
build needs, sent as a number in the *set models* body, and a build that does not fit said as the
host's reason and an event. No agent, no hub: the supervisor's own pieces, with a database of its own.
"""

from __future__ import annotations

import types

import pytest
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.directory import record_measurements
from gpm_server.sizing import memory_estimate_bytes
from gpm_server.supervisor import agents
from gpm_server.supervisor.service import Supervisor

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba9876543210fedcba98"
DRAWER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
          "weights": {"hub": "owner/drawing-model", "revision": COMMIT}}
ONNX = {"tag": "owner/pets/model.onnx", "engine": "onnx",
        "spec": {"inputs": {"a": {"as": "tensor", "input": "a"}}, "outputs": {"b": {"as": "vector", "output": "b"}}}}
GB = 10**9


def config(*builds):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["drawing"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"drawing": {"variants": [builds[0] if builds else DRAWER]},
                    "pets": {"variants": [ONNX], "workloads_only": True}},
        "hosts": [{"id": "mac", "kind": "local", "engine": "pytorch", "models": ["drawing"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:8192"},
                   "agent": {"url": "http://127.0.0.1:8095", "bearer_env": "AGENT_KEY"}}],
    })


@pytest.fixture
def database(tmp_path):
    return Database(tmp_path / "gpm.sqlite3")


def figures(database, loaded):
    """What the supervisor sends for the host's builds: its own method, on a stand-in for itself."""
    supervisor = types.SimpleNamespace(config=loaded, db=database)
    specs = loaded.trained_build_specs(["drawer", "owner/pets/model.onnx"])
    return Supervisor.with_memory_figures(supervisor, specs)


def measured(database, digest, *, memory_bytes=None, disk_bytes=6_500_000_000):
    engine = {"name": "pytorch", "answers": True,
              "models_on_disk": [{"tag": "drawer", "size_bytes": disk_bytes, "digest": digest}],
              "models_loaded_sizes": ([{"tag": "drawer", "digest": digest, "size_bytes": memory_bytes}]
                                      if memory_bytes else [])}
    record_measurements(database, engine, "mac")


def test_a_build_nothing_has_sized_is_sent_with_no_figure_and_the_agent_estimates(database):
    said = figures(database, config())
    assert "memory_bytes" not in said["drawer"]


def test_the_catalogs_size_gives_d207s_estimate(database):
    said = figures(database, config({**DRAWER, "size_gb": 6.5}))
    assert said["drawer"]["memory_bytes"] == memory_estimate_bytes(6.5e9) == int(6.5e9 * 1.1) + 3 * 2**30


def test_a_hosts_measurement_of_that_very_commit_is_sent_in_place_of_the_estimate(database):
    measured(database, COMMIT)
    assert figures(database, config())["drawer"]["memory_bytes"] == memory_estimate_bytes(6.5e9), \
        "its files measured on a machine: the estimate from their size"
    measured(database, COMMIT, memory_bytes=8_200_000_000)
    assert figures(database, config({**DRAWER, "size_gb": 6.5}))["drawer"]["memory_bytes"] == 8_200_000_000


def test_another_commits_measurement_is_not_this_builds(database):
    measured(database, OTHER, memory_bytes=8_200_000_000)
    assert "memory_bytes" not in figures(database, config())["drawer"]


def test_the_figure_is_a_number_beside_the_declarations_and_other_builds_bodies_are_unchanged(database):
    said = figures(database, config({**DRAWER, "size_gb": 6.5}))
    assert isinstance(said["drawer"]["memory_bytes"], int)
    assert said["owner/pets/model.onnx"] == config().trained_build_specs(["owner/pets/model.onnx"])["owner/pets/model.onnx"]
    assert "memory_bytes" not in said["owner/pets/model.onnx"], "an ONNX agent is told what it always was"


def test_the_agent_accepts_what_the_pool_sends(database):
    from gpm_agent.pytorch_engine import checked_spec

    said = figures(database, config({**DRAWER, "size_gb": 6.5}))["drawer"]
    assert checked_spec("drawer", said)["memory_bytes"] == memory_estimate_bytes(6.5e9)


def test_a_build_that_does_not_fit_is_the_hosts_reason_and_an_event_of_its_own():
    error = "does_not_fit: needs 38.0 GB; the budget has 36.0 GB left (36.0 GB, less 0.0 GB this server's builds hold)"
    before = {"models": [{"tag": "drawer", "error": None}]}
    after = {"models": [{"tag": "drawer", "error": error, "attempts": 1}]}
    events = agents.model_events(before, after)
    assert events == [("agent_model_does_not_fit", f"drawer: {error}", {"attempts": 1})]
    assert agents.model_trouble(after, ["drawer"]) == f"drawer: {error}"
    other = {"models": [{"tag": "drawer", "error": "the hub refused", "attempts": 1}]}
    assert agents.model_events(before, other)[0][0] == "agent_model_failed"
