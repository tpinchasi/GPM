"""The plan's generic lines say a setting added or removed in words, not "from None".

Found on a live pool (2026-11-29): moving from `rented.models` to two profiles was planned as
"rented.model_profiles changes from {} to None" and "…chat.big:26b changes from None to …".
"""

import copy

from gpm_server.config import PoolConfig
from gpm_server.configplan import plan_changes

PAINTER = "registry.example/me/painter@sha256:" + "b" * 64

BEFORE = {
    "pool": {"name": "wording", "model_set": ["painter"], "models_per_host": "declared"},
    "auth": {"admin_keys": ["gpmx_wording"], "app_keys": ["gpma_wording"]},
    "catalog": {
        "painter": {"variants": [{"tag": PAINTER, "engine": "container", "port": 8080,
                                "start": ["python", "-m", "server"]}]},
    },
    "containers": {"enabled": True},
    "hosts": [],
    "limits": {"max_rented_hosts": 2, "max_hourly_burn": 2.0},
    "rented": {
        "provider": "fake", "engine": "container", "models": ["painter"],
        "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60},
    },
}


def _profiles() -> dict:
    after = copy.deepcopy(BEFORE)
    after["pool"]["model_set"] = ["big:26b", "painter"]
    after["catalog"]["big:26b"] = {"variants": [{"tag": "big:26b", "engine": "ollama", "size_gb": 17.0}]}
    rented = after["rented"]
    del rented["models"]
    rented["engine"] = "ollama"
    rented["model_profiles"] = {"chat": ["big:26b"], "images": ["painter"]}
    rented["rent_profiles"] = ["chat", "images"]
    return after


def _said(before: dict, after: dict) -> list[str]:
    changes = plan_changes(PoolConfig.model_validate(before), PoolConfig.model_validate(after))
    return [c.detail for c in changes if c.kind == "setting"]


def test_profiles_added_are_said_as_set_and_the_list_they_replace_as_removed():
    said = _said(BEFORE, _profiles())
    assert "rented.model_profiles.chat.big:26b is set to 'big:26b'" in said
    assert f"rented.model_profiles.images.painter is set to {PAINTER!r}" in said
    assert "rented.models is removed (it was ['painter'])" in said
    assert "rented.rent_profiles is set to ['chat', 'images']" in said
    assert "rented.engine changes from 'container' to 'ollama'" in said
    assert not [line for line in said if "None" in line or "{}" in line], said


def test_profiles_removed_are_said_as_removed_and_the_empty_section_is_not_its_own_line():
    said = _said(_profiles(), BEFORE)
    assert "rented.model_profiles.chat.big:26b is removed (it was 'big:26b')" in said
    assert "rented.models is set to ['painter']" in said
    assert not [line for line in said if line.startswith("rented.model_profiles ")], said
    assert not [line for line in said if "None" in line or "{}" in line], said


def test_an_empty_section_that_comes_or_goes_with_its_parent_is_not_its_own_line():
    """From review: adding a provider connection said "…two.settings changes from None to {}"."""
    one = copy.deepcopy(BEFORE)
    rented = one["rented"]
    del rented["provider"]
    rented["providers"] = {"one": {"type": "fake"}}
    two = copy.deepcopy(one)
    two["rented"]["providers"]["two"] = {"type": "vast"}
    for before, after in ((one, two), (two, one)):
        said = _said(before, after)
        assert not [line for line in said if "None" in line or "{}" in line], said
    assert "rented.providers.two.type is set to 'vast'" in _said(one, two)
    assert "rented.providers.two.type is removed (it was 'vast')" in _said(two, one)
