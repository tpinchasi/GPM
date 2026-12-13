"""A workload created naming a model profile is rented as that profile's machine is (D366,
DPH-WORKLOAD-PROFILE-IMAGE): from the profile's own image, with its engine's options, and refused
before any market is asked where every image it could start from is known not to load a build's
architecture — through the same functions as the shared lease's machine of the profile, so the two
never disagree. A workload naming no profile keeps the engine's image and options. Its machine is
still the workload's own: no shared-lease profile is recorded on it.

The real supervisor's workloads over the fake provider: no network, no account, nothing rented.
"""

from __future__ import annotations

import pytest
from gpm_server.db import Database
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.workloads import ModelTarget, WorkloadRequest
from test_profile_image import BIG, NEW_ARCH, OWN, SHIPPED, SMALL, knows, pool
from test_rented_maker_match import card


@pytest.fixture
def supervisor(tmp_path):
    held = []

    def start(cfg):
        database = Database(tmp_path / f"gpm{len(held)}.sqlite3")
        made = Supervisor(cfg, database)
        made.fleet.provider.offers = [card("n")]
        held.append(database)
        return made

    yield start
    for database in held:
        database.close()


async def create(supervisor, model, profile=None, name="w"):
    req = WorkloadRequest.of(name, [ModelTarget(model, 30.0, 1)], 1.0, max_spend=2.0, profile=profile)
    workload, _, plan, _ = await supervisor.workloads.create(req)
    supervisor.fleet.workloads = {workload.name: workload}
    return workload, plan


async def rent(supervisor, workload):
    fleet = supervisor.fleet
    lease = supervisor.leases.get(workload.lease_id)
    reasons: list[str] = []
    host = await fleet.rent_one(lease, reasons, workload=workload.name, group=workload.groups[0].key)
    return host, reasons


def onstart_of(supervisor, host):
    return supervisor.fleet.provider.instances[host.instance.instance_id].spec.onstart


ONE_PROFILE = {"profile_images": {"big": {"image": OWN}}, "profile_engine_options": {"big": ["expert_parallel"]}}


async def test_a_workload_naming_a_profile_rents_from_its_image_with_its_options(supervisor):
    sup = supervisor(pool(**ONE_PROFILE))
    knows(sup.fleet)  # the engine's own release is known not to list the big model's architecture
    workload, plan = await create(sup, BIG, profile="big")
    assert plan["refused"] is None and plan["profile"] == "big", "the plan asks as the rental will"
    assert sup.fleet.workload_profile(workload) == "big", "kept with the workload"
    host, reasons = await rent(sup, workload)
    assert host is not None, reasons
    assert host.image == OWN, "the profile's own image, not the engine's"
    assert "--option expert_parallel" in onstart_of(sup, host), "the profile's engine options"
    assert host.workload == workload.name and host.profile is None, "the workload's machine, not the shared lease's"


async def test_a_workload_naming_no_profile_keeps_the_engines_image_and_options(supervisor):
    sup = supervisor(pool(**ONE_PROFILE))
    knows(sup.fleet, builds={})  # nothing known of the builds: no image is refused
    # The small model's catalog build runs on rented.engine (vllm): no profile is needed for it.
    workload, plan = await create(sup, SMALL)
    assert plan["profile"] is None and sup.fleet.workload_profile(workload) is None
    host, reasons = await rent(sup, workload)
    assert host is not None, reasons
    assert host.image == SHIPPED
    assert "--option" not in onstart_of(sup, host)


async def test_a_workload_naming_another_profile_keeps_the_engines_image(supervisor):
    sup = supervisor(pool(**ONE_PROFILE))
    knows(sup.fleet)
    workload, _ = await create(sup, SMALL, profile="small")
    host, reasons = await rent(sup, workload)
    assert host is not None, reasons
    assert host.image == SHIPPED and "--option" not in onstart_of(sup, host), "each profile's own setup alone"


async def test_the_architecture_refusal_applies_to_a_workload_naming_a_profile(supervisor):
    sup = supervisor(pool())  # no image of the profile's own
    knows(sup.fleet)
    req = WorkloadRequest.of("w", [ModelTarget(BIG, 30.0, 1)], 1.0, max_spend=2.0, profile="big")
    plan = await sup.workloads.plan(req)
    assert plan["refused"] is not None and NEW_ARCH in plan["refused"]
    assert "rented.profile_images.big" in plan["refused"], "says how: an image for the profile it named"
    assert sup.fleet.provider.queries == [], "no market asked"


async def test_a_workloads_rental_is_refused_before_any_market_where_its_profile_cannot_load_it(supervisor):
    """Made while an image could load it, then every image known not to: its next machine is not rented."""
    sup = supervisor(pool(**ONE_PROFILE))
    knows(sup.fleet)
    workload, _ = await create(sup, BIG, profile="big")
    sup.config.rented.profile_images.pop("big")  # the operator takes the profile's image away
    sup.fleet.provider.queries.clear()
    host, reasons = await rent(sup, workload)
    assert host is None and sup.fleet.provider.queries == []
    assert reasons[-1].startswith(f"no machine is rented for {BIG}") and "rented.profile_images.big" in reasons[-1]


def test_a_profile_no_longer_in_the_file_shapes_nothing(supervisor):
    sup = supervisor(pool(**ONE_PROFILE))

    class Spec:
        plan = {"profile": "gone"}

    assert sup.fleet.workload_profile(Spec()) is None
    Spec.plan = {}
    assert sup.fleet.workload_profile(Spec()) is None
    assert sup.fleet.workload_profile(object()) is None, "no plan at all"


def test_a_profile_edited_to_another_engine_shapes_nothing_for_the_workloads_old_builds(supervisor, monkeypatch):
    """The profile's image and options are for its engine now: a workload's machine of the builds
    it was created with, for another engine, starts from that engine's own image and options."""
    sup = supervisor(pool(**ONE_PROFILE))

    class Spec:
        plan = {"profile": "big"}

    engine = sup.config.profile_engine("big")
    monkeypatch.setattr(sup.fleet, "engine_name_for", lambda builds=None: engine)
    assert sup.fleet.workload_profile(Spec(), {"m": "t"}) == "big"
    monkeypatch.setattr(sup.fleet, "engine_name_for", lambda builds=None: engine + "-other")
    assert sup.fleet.workload_profile(Spec(), {"m": "t"}) is None
