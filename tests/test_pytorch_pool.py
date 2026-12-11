"""The pool's side of the `pytorch` engine on a machine (D215 (2), (4); S20 stage 2): the memory each
build needs, sent as a number in the *set models* body, and a build that does not fit said as the
host's reason and an event. No agent, no hub: the supervisor's own pieces, with a database of its own.
"""

from __future__ import annotations

import types

import pytest
from gpm_server.config import PoolConfig
from gpm_server.configplan import MachineNow, plan_changes
from gpm_server.db import Database
from gpm_server.directory import build_memory_bytes, record_measurements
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


MAC = "macos-aarch64-mps"
CUDA = "linux-x86_64-cuda"


def figures(database, loaded, platform=MAC):
    """What the supervisor sends for the host's builds: its own method, on a stand-in for itself."""
    supervisor = types.SimpleNamespace(config=loaded, db=database)
    specs = loaded.trained_build_specs(["drawer", "owner/pets/model.onnx"])
    return Supervisor.with_memory_figures(supervisor, specs, platform)


def measured(database, digest, *, memory_bytes=None, disk_bytes=6_500_000_000, platform=MAC):
    engine = {"name": "pytorch", "answers": True,
              "models_on_disk": [{"tag": "drawer", "size_bytes": disk_bytes, "digest": digest}],
              "models_loaded_sizes": ([{"tag": "drawer", "digest": digest, "size_bytes": memory_bytes}]
                                      if memory_bytes else [])}
    record_measurements(database, engine, "mac", platform)


def test_a_build_nothing_has_sized_is_sent_with_no_figure_and_the_agent_estimates(database):
    said = figures(database, config())
    assert "memory_bytes" not in said["drawer"]


def test_the_catalogs_size_gives_d207s_estimate(database):
    said = figures(database, config({**DRAWER, "size_gb": 6.5}))
    assert said["drawer"]["memory_bytes"] == memory_estimate_bytes(6.5e9) == int(6.5e9 * 1.1) + 3 * 2**30


def test_a_hosts_measurement_of_that_very_commit_is_sent_in_place_of_the_estimate(database):
    measured(database, COMMIT)
    assert "memory_bytes" not in figures(database, config())["drawer"], \
        "D238: its files' stored size is not sent; the agent counts them as they load"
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


# --- the plan says a build can never load on a machine before it is downloaded (D220) ---


def mac_now(budget=40_200_000_000, reserve=10_300_000_000, platform=MAC):
    return MachineNow(capabilities=frozenset({"apple-silicon"}), on_disk=frozenset(), free_disk_bytes=63 * GB,
                      memory_budget_bytes=budget, memory_reserve_bytes=reserve, platform=platform)


def download_line(candidate, machine, **more):
    changes = plan_changes(config(), candidate, machines={"mac": machine}, **more)
    return next(c.detail for c in changes if c.kind == "agent_download")


def test_the_plan_says_a_build_that_can_never_load_on_the_machine_before_it_is_downloaded():
    """The 2026-11-30 check: a 33.7 GB build, about 40.3 GB loaded, on a Mac whose Metal working set
    is 40.2 GB and whose reserve is 10.3 GB."""
    line = download_line(config({**DRAWER, "size_gb": 33.7}), mac_now())
    assert line == ("host 'mac': its agent will download ['drawer'] (about 33.7 GB; 63 GB free there) — drawer can "
                    "never load there: it needs 40.3 GB, the machine's budget less its reserve is 29.9 GB (its agent "
                    "refuses it before downloading it)")
    changes = plan_changes(config(), config({**DRAWER, "size_gb": 33.7}), machines={"mac": mac_now()})
    assert not [c for c in changes if c.refused], "information in the plan, not a refusal of the apply"


def test_a_build_that_fits_or_a_machine_whose_agent_says_no_budget_gets_no_such_word():
    assert "never load" not in download_line(config({**DRAWER, "size_gb": 6.9}), mac_now())
    assert "never load" not in download_line(config({**DRAWER, "size_gb": 33.7}), mac_now(budget=None))
    assert "never load" not in download_line(config(), mac_now()), "nothing knows its size: nothing to say"


def test_the_plan_uses_the_pools_own_figure_where_a_host_measured_that_commit(database):
    measured(database, COMMIT, memory_bytes=31_000_000_000)
    line = download_line(config({**DRAWER, "size_gb": 6.9}), mac_now(),
                         memory_figure=lambda *build: build_memory_bytes(database, *build))
    assert "drawer can never load there: it needs 31.0 GB" in line, "measured by its commit, not estimated"


# --- a figure is kept and read by the platform it was measured on (D299) ---


def test_a_macs_figure_is_never_sent_to_an_nvidia_machine_nor_the_reverse(database):
    measured(database, COMMIT, memory_bytes=8_200_000_000)
    sized = config({**DRAWER, "size_gb": 6.5})
    assert figures(database, sized, MAC)["drawer"]["memory_bytes"] == 8_200_000_000
    assert figures(database, sized, CUDA)["drawer"]["memory_bytes"] == memory_estimate_bytes(6.5e9), \
        "no figure measured on a card: D207's estimate"
    assert figures(database, sized, None)["drawer"]["memory_bytes"] == memory_estimate_bytes(6.5e9), \
        "a machine whose platform is not known reads no measured figure"
    measured(database, COMMIT, memory_bytes=7_100_000_000, platform=CUDA)
    assert figures(database, sized, CUDA)["drawer"]["memory_bytes"] == 7_100_000_000
    assert figures(database, sized, MAC)["drawer"]["memory_bytes"] == 8_200_000_000, "each platform its own"


def test_a_figure_from_a_machine_whose_platform_is_not_known_is_not_kept(database):
    engine = {"name": "pytorch", "answers": True,
              "models_on_disk": [{"tag": "drawer", "size_bytes": 6_500_000_000, "digest": COMMIT}],
              "models_loaded_sizes": [{"tag": "drawer", "digest": COMMIT, "size_bytes": 8_200_000_000}]}
    assert record_measurements(database, engine, "box", None) == 0
    assert database.query("SELECT * FROM build_measurements") == []


def test_the_plan_reads_the_figure_of_the_machines_own_platform(database):
    measured(database, COMMIT, memory_bytes=31_000_000_000)
    figure = {"memory_figure": lambda *build: build_memory_bytes(database, *build)}
    on_a_card = download_line(config({**DRAWER, "size_gb": 6.9}), mac_now(platform=CUDA), **figure)
    assert "never load" not in on_a_card, "the Mac's 31 GB is not the card's: D207's estimate fits"
    assert "never load" in download_line(config({**DRAWER, "size_gb": 6.9}), mac_now(), **figure)


def test_the_platform_is_read_from_the_agents_facts():
    from gpm_server.directory import RENTED_PLATFORM, machine_platform

    assert machine_platform({"os": "Darwin", "arch": "arm64"}) == MAC
    assert machine_platform({"os": "Linux", "arch": "x86_64"}) == CUDA == RENTED_PLATFORM
    assert machine_platform({"os": "Linux", "arch": "aarch64"}) == "linux-aarch64-cuda"
    for unknown in ({"os": "Darwin", "arch": "x86_64"}, {"os": "Windows", "arch": "AMD64"}, {"os": "Linux"}, {}, None,
                    {"os": 3, "arch": "x86_64"}):
        assert machine_platform(unknown) is None, unknown


def test_the_platforms_are_the_agents_set_targets():
    """A figure's platform names the set the machine's agent runs the engine from (D294): system,
    processor and accelerator, as the set files say them."""
    import json
    from pathlib import Path

    import gpm_agent
    from gpm_server.directory import _PLATFORMS, RENTED_PLATFORMS

    sets = Path(gpm_agent.__file__).parent / "pytorch_sets"
    targets = {f"{s['system']}-{s['platform']}-{s['accelerator']}"
               for s in (json.loads(p.read_text()) for p in sets.glob("*.json"))}
    # An AMD card's (D-AMD-PYTORCH) is told from the facts' cards, not their system and processor.
    assert set(_PLATFORMS.values()) == targets - {RENTED_PLATFORMS["rocm"]}


# --- the memory a build needs loaded in turns, as its entry states it (D290) ---

#: The owner's Wan 2.1 VACE 14B as a catalog entry: 46.6 GB of files, its image half 35.2 GB as stored.
VACE = {**DRAWER, "task": "text-to-video", "dtype": "bfloat16", "size_gb": 46.6}


def test_a_figure_stated_in_turns_is_sent_beside_the_pools_whole_figure_and_the_agent_takes_it(database):
    from gpm_agent.pytorch_engine import checked_spec

    said = figures(database, config({**VACE, "memory_in_turns_gb": 37.5}))["drawer"]
    assert said["memory_in_turns_bytes"] == 37_500_000_000
    assert said["memory_bytes"] == memory_estimate_bytes(46.6e9), "the pool's figure is still the whole build's"
    agent = checked_spec("drawer", said)
    assert agent["memory_in_turns_bytes"] == 37_500_000_000 and agent["memory_bytes"] == said["memory_bytes"]


def test_the_plan_says_a_build_can_never_load_by_its_figure_in_turns_where_its_entry_states_one():
    """The owner's Mac: Metal's 40.2 GB working set, the pytorch agent's 2 GB reserve. Whole, the 14B
    is about 54.5 GB; in turns, what its entry states."""
    mac = mac_now(reserve=2_000_000_000)
    line = download_line(config(VACE), mac)
    assert "drawer can never load there: it needs 54.5 GB, the machine's budget less its reserve is 38.2 GB" in line
    assert "never load" not in download_line(config({**VACE, "memory_in_turns_gb": 37.5}), mac), \
        "it may load in turns: nothing to say"
    line = download_line(config({**VACE, "memory_in_turns_gb": 38.5}), mac)
    assert ("drawer can never load there: it needs 38.5 GB loaded in turns (its `memory_in_turns_gb`), the "
            "machine's budget less its reserve is 38.2 GB") in line
    line = download_line(config({**VACE, "size_gb": 24.2, "memory_in_turns_gb": 39}), mac)
    assert "drawer can never load there: it needs 39.0 GB loaded in turns" in line, \
        "a clip's build is always loaded in turns: its stated figure counts even where its whole one fits"
    line = download_line(config({**DRAWER, "size_gb": 6.9, "memory_in_turns_gb": 28}), mac_now())
    assert "never load" not in line, "a picture's build that fits whole is said as before"
    line = download_line(config({**DRAWER, "memory_in_turns_gb": 31}), mac_now())
    assert "drawer can never load there: it needs 31.0 GB loaded in turns" in line, \
        "nothing knows its size, but its entry states what it needs in turns"
