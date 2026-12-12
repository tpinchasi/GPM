"""A rented machine for a container build, as found by a live rented check (2026-12-12): the card it
is searched for (D364), and what its host's detail says it holds once it serves.

The real supervisor, fake provider and router; the image's server is the fake predict server."""

import httpx
from fakes.harness import ServerHandle
from gpm_server.supervisor.control import create_control_app
from test_image_check_in_the_pool import ADMIN, ready, rented_pool, until
from test_rented_container_host import BUILD
from test_trained_models import DETECTOR, IMAGE

BUILDS = {DETECTOR: IMAGE}


# --- the card searched for ---


def test_a_card_builds_stated_memory_is_the_least_card_it_is_rented_on():
    """`needs: {memory_gb: 24, card: true}` and no `size_gb`: the search once asked for any card
    (`card_memory_gb: 0`), only the operator's own minimum keeping small ones out."""
    with rented_pool({**BUILD, "needs": {"memory_gb": 24, "card": True}}) as rig:
        fleet = rig.supervisor.fleet
        needs = fleet.needs_of((DETECTOR,), BUILDS)
        assert needs.card_memory_gb == 24
        assert fleet.policy_for((DETECTOR,), BUILDS).min_gpu_memory_gb == 24

        # A figure from its size that is more stands: the stated memory is a floor, never a ceiling.
        fleet.config.catalog[DETECTOR].variants[0].size_gb = 30.0
        assert fleet.needs_of((DETECTOR,), BUILDS).card_memory_gb > 30

        # An operator's higher minimum stands too.
        fleet.config.catalog[DETECTOR].variants[0].size_gb = None
        base = fleet.rented.policy_in_force.model_copy(update={"min_gpu_memory_gb": 48})
        assert fleet.policy_for((DETECTOR,), BUILDS, base=base).min_gpu_memory_gb == 48


def test_a_build_without_a_card_is_rented_on_no_card_its_memory_names():
    """Without a card, `memory_gb` is the container's own memory limit (D180), nothing of a card's."""
    with rented_pool({**BUILD, "needs": {"memory_gb": 24, "card": False}}) as rig:
        fleet = rig.supervisor.fleet
        assert fleet.needs_of((DETECTOR,), BUILDS).card_memory_gb == 0
        assert fleet.policy_for((DETECTOR,), BUILDS).min_gpu_memory_gb == fleet.rented.policy_in_force.min_gpu_memory_gb


# --- the host's detail ---


def test_a_ready_container_host_shows_its_build_held_and_serving():
    """Found live: a rented container host, ready and serving, listed its build under
    `missing_from_disk` and `not_loaded`. Its image is the machine, and its server serves it."""
    with rented_pool(BUILD) as rig:
        supervisor, fleet, server = rig.supervisor, rig.supervisor.fleet, rig.rentable["market-1"].fake
        server.start([IMAGE])
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        until(rig, lambda: ready(fleet), what="it serves")
        (host,) = [h for h in fleet.hosts.values() if not h.released]
        control = ServerHandle(create_control_app(supervisor, supervisor.config), rig.loop)
        try:
            api = httpx.Client(base_url=control.base_url, headers={"Authorization": f"Bearer {ADMIN}"})
            detail = api.get(f"/pool/hosts/{host.host_id}").json()
            # Its server gone: no longer ready, and no longer said to hold its build, whatever its
            # record last held.
            host.state = "preparing"
            gone = api.get(f"/pool/hosts/{host.host_id}").json()
        finally:
            control.stop()
        assert host.resident, "the record still holds what it last held"
        assert gone["engine"]["loaded"] == [] and gone["engine"]["not_loaded"] == [IMAGE]
        assert [m["state"] for m in gone["models"]] != ["loaded"]

    assert detail["state"] == "ready"
    engine = detail["engine"]
    assert engine["missing_from_disk"] == [] and engine["not_loaded"] == []
    assert engine["loaded"] == [IMAGE] and engine["on_disk"] == [IMAGE]
    assert [(m["tag"], m["state"]) for m in detail["models"]] == [(IMAGE, "loaded")]
    assert detail["stage_detail"] == "ready — serving requests"
