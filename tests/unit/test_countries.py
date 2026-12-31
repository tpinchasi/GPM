"""The country a machine is in (D392): how a configuration names countries, how a provider's words
are read, what an offer policy refuses by them — and an offer policy per profile (D393), as the file
loads it. Pure functions and the configuration: no provider, no database.
"""

import pytest
import yaml
from gpm_server.config import OfferPolicy, PoolConfig
from gpm_server.countries import CODES, EU_MEMBERS, country_code, country_of_place, expanded, listed
from gpm_server.providers import default_offer
from gpm_server.strategies import country_refusal, filter_name, reject_reasons


def policy(**said):
    return OfferPolicy(min_disk_gb=10, max_all_in_hourly=1.0, **said)


def pool(rented=None, **offer_policy):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["m1", "m2"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"m1": {"variants": [{"tag": "m1", "engine": "ollama", "size_gb": 4}]},
                    "m2": {"variants": [{"tag": "m2", "engine": "ollama", "size_gb": 4}]}},
        "hosts": [], "limits": {"max_rented_hosts": 3},
        "rented": {"provider": "fake", "engine": "ollama",
                   "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.0, **offer_policy},
                   "model_profiles": {"small": {"m1": "m1"}, "large": {"m2": "m2"}},
                   "rent_profiles": ["small", "large"], **(rented or {})},
    })


# --- the codes ---


def test_the_codes_are_the_standards_and_the_union_has_its_member_states():
    assert len(CODES) == 249 and len(EU_MEMBERS) == 27 and EU_MEMBERS < CODES
    assert "UK" not in CODES and "EU" not in CODES
    assert not {"GB", "NO", "CH", "IS"} & EU_MEMBERS


@pytest.mark.parametrize("said, code", [
    ("US", "US"), ("us", "US"), (" de ", "DE"), ("UK", "GB"), ("GB", "GB"),
    ("USA", None), ("Germany", None), ("EU", None), ("XX", None), ("", None), (None, None), (7, None),
])
def test_a_providers_code_is_read_strictly(said, code):
    assert country_code(said) == code


@pytest.mark.parametrize("said, code", [
    ("California, US", "US"), ("Quebec, CA", "CA"), ("Atlantis, AT", "AT"), ("US", "US"), (", SE", "SE"),
    ("London, UK", "GB"), ("California", None), ("US, somewhere", None), ("", None), (None, None),
    # A place whose own name is a code is not its country.
    ("CA, US", "US"), ("DE, Delaware", None),
])
def test_a_place_is_its_last_part_or_no_country(said, code):
    assert country_of_place(said) == code


def test_a_list_is_kept_in_one_spelling_and_the_union_expands_to_its_members():
    assert listed(["us", "UK", "GB", "eu"]) == ["US", "GB", "EU"]
    assert set(expanded(["EU", "US"])) == EU_MEMBERS | {"US"}


# --- the policy ---


@pytest.mark.parametrize("said, words", [
    ({"allowed_countries": ["US"], "excluded_countries": ["DE"]}, "keep one"),
    ({"allowed_countries": ["Germany"]}, "'Germany' is not a country"),
    ({"allowed_countries": ["XX"]}, "'XX' is not a country"),
    ({"excluded_countries": ["EMEA"]}, "'EMEA' is not a country"),
    ({"allowed_countries": []}, "at least 1 item"),
    ({"allowed_countries": "US"}, "valid list"),
])
def test_what_the_policy_refuses_to_load(said, words):
    with pytest.raises(ValueError, match=words):
        policy(**said)


def test_an_unquoted_no_is_refused_in_words_that_say_the_way_out():
    said = yaml.safe_load("allowed_countries: [SE, NO]")
    assert said == {"allowed_countries": ["SE", False]}, "YAML 1.1's false"
    with pytest.raises(ValueError, match='in quotes, "NO"'):
        policy(**said)
    assert policy(**yaml.safe_load('allowed_countries: [SE, "NO"]')).allowed_countries == ["SE", "NO"]


@pytest.mark.parametrize("said, country, refused", [
    ({}, None, False), ({}, "US", False),
    ({"allowed_countries": ["US", "EU"]}, "US", False), ({"allowed_countries": ["US", "EU"]}, "FR", False),
    ({"allowed_countries": ["EU"]}, "GB", True), ({"allowed_countries": ["EU"]}, "NO", True),
    ({"allowed_countries": ["UK"]}, "GB", False),
    ({"excluded_countries": ["EU"]}, "FR", True), ({"excluded_countries": ["EU"]}, "US", False),
    # Fails closed: not said is not allowed, whichever list is set.
    ({"allowed_countries": ["US"]}, None, True), ({"excluded_countries": ["DE"]}, None, True),
])
def test_an_offer_is_refused_by_its_country(said, country, refused):
    reasons = reject_reasons(default_offer(country=country), policy(**said))
    assert [filter_name(r) for r in reasons] == (["country"] if refused else [])


def test_the_reason_says_the_country_and_the_limit():
    assert country_refusal("DE", policy(allowed_countries=["US", "GB"])) == "country: DE, and only US, GB are allowed"
    assert country_refusal("FR", policy(excluded_countries=["EU"])) == "country: FR, and EU is excluded"
    assert "the provider does not say which country this machine is in" in country_refusal(
        None, policy(excluded_countries=["EU"]))


# --- a profile's own values (D393) ---


def test_a_profile_replaces_what_it_names_and_inherits_the_rest():
    rented = pool({"profile_offer_policy": {"large": {"max_all_in_hourly": 4.0, "min_gpu_memory_gb": 80}}},
                  min_reliability=0.9, min_gpu_memory_gb=24).rented
    large, small = rented.policy_of("large"), rented.policy_of("small")
    assert (large.max_all_in_hourly, large.min_gpu_memory_gb) == (4.0, 80)
    assert (large.min_reliability, large.min_disk_gb) == (0.9, 20), "inherited"
    assert small == rented.policy_of(None) == rented.policy_of("gone") == rented.offer_policy
    assert rented.max_all_in_hourly == 1.0 and rented.highest_all_in_hourly == 4.0


def test_a_profiles_value_may_be_lower_and_may_take_an_optional_limit_away():
    rented = pool({"profile_offer_policy": {"small": {"max_all_in_hourly": 0.3, "min_reliability": 0.5,
                                                      "max_download_per_gb": None}}},
                  min_reliability=0.9, max_download_per_gb=0.01).rented
    small = rented.policy_of("small")
    assert (small.max_all_in_hourly, small.min_reliability, small.max_download_per_gb) == (0.3, 0.5, None)
    assert rented.highest_all_in_hourly == 1.0


@pytest.mark.parametrize("search, own, allowed, excluded", [
    ({}, {"allowed_countries": ["DE"]}, ["DE"], None),
    ({}, {"excluded_countries": ["DE"]}, None, ["DE"]),
    # Both allow: what both allow, in the words of the one that already says it.
    ({"allowed_countries": ["EU"]}, {"allowed_countries": ["DE", "FR"]}, ["DE", "FR"], None),
    ({"allowed_countries": ["DE", "FR"]}, {"allowed_countries": ["EU"]}, ["DE", "FR"], None),
    ({"allowed_countries": ["DE", "FR"]}, {"allowed_countries": ["US", "FR"]}, ["FR"], None),
    # Both exclude: whatever either does.
    ({"excluded_countries": ["CN"]}, {"excluded_countries": ["RU", "CN"]}, None, ["CN", "RU"]),
    # One of each: the allowed less the excluded.
    ({"allowed_countries": ["DE", "FR"]}, {"excluded_countries": ["FR"]}, ["DE"], None),
    ({"allowed_countries": ["DE"]}, {"excluded_countries": ["FR"]}, ["DE"], None),
    ({"excluded_countries": ["FR"]}, {"allowed_countries": ["DE", "FR"]}, ["DE"], None),
    # None is nothing of its own, never no limit.
    ({"allowed_countries": ["DE"]}, {"allowed_countries": None}, ["DE"], None),
    ({"allowed_countries": ["DE"]}, {"excluded_countries": None}, ["DE"], None),
    ({"excluded_countries": ["CN"]}, {"allowed_countries": None, "excluded_countries": None}, None, ["CN"]),
])
def test_a_profile_only_narrows_where_a_machine_may_be(search, own, allowed, excluded):
    rented = pool({"profile_offer_policy": {"large": own}}, **search).rented
    held = rented.policy_of("large")
    assert (held.allowed_countries, held.excluded_countries) == (allowed, excluded)
    for country in (None, *CODES):
        assert not held.allows_country(country) or rented.offer_policy.allows_country(country), country
    assert held.limits_countries and not held.allows_country(None)


def test_no_list_of_countries_is_nothing_stated_and_the_rest_still_replaces():
    rented = pool({"profile_offer_policy": {"large": {"allowed_countries": None, "max_all_in_hourly": 4.0},
                                            "small": {"allowed_countries": None}}}, allowed_countries=["DE"]).rented
    assert rented.profile_offer_policy == {"large": {"max_all_in_hourly": 4.0}}
    assert rented.policy_of("large").max_all_in_hourly == 4.0


@pytest.mark.parametrize("search, own, words", [
    ({"allowed_countries": ["DE"]}, {"allowed_countries": ["CN"]}, "in DE only, and this profile's in CN only"),
    ({"allowed_countries": ["DE"]}, {"excluded_countries": ["EU"]}, "in DE only, and this profile's anywhere but EU"),
    ({"excluded_countries": ["EU"]}, {"allowed_countries": ["DE"]}, "anywhere but EU, and this profile's in DE only"),
    ({"excluded_countries": sorted(CODES)[:100]}, {"excluded_countries": sorted(CODES)[100:]}, "no country is left"),
])
def test_two_limits_that_leave_no_country_are_refused_naming_both(search, own, words):
    with pytest.raises(ValueError, match=f"large over rented.offer_policy: no country is left.*{words}"
                       if "no country" not in words else words):
        pool({"profile_offer_policy": {"large": own}}, **search)


def test_it_applies_over_whichever_search_is_in_force_and_survives_a_round_trip():
    cfg = pool({"profile_offer_policy": {"large": {"max_all_in_hourly": 4.0}},
                "search_profiles": {"night": {"min_disk_gb": 50, "max_all_in_hourly": 0.5}}, "search_profile": "night"})
    assert (cfg.rented.policy_of("large").min_disk_gb, cfg.rented.policy_of("large").max_all_in_hourly) == (50, 4.0)
    again = PoolConfig.model_validate(cfg.model_dump())
    assert again.rented.profile_offer_policy == {"large": {"max_all_in_hourly": 4.0}}, "only what was stated"


@pytest.mark.parametrize("own, words", [
    ({"huge": {"max_all_in_hourly": 4}}, "profile_offer_policy names 'huge', which is not among the model_profiles"),
    ({"large": {}}, "states nothing"),
    ({"large": {"max_hourly": 4}}, "max_hourly: Extra inputs"),
    ({"large": {"accelerators": ["cuda"]}}, "rented.profile_accelerators.large"),
    ({"large": {"max_all_in_hourly": None}}, "nothing bids without a ceiling"),
    ({"large": {"max_all_in_hourly": 0}}, "greater than 0"),
    ({"large": {"min_disk_gb": 0}}, "must be above zero"),
    ({"large": {"min_gpu_memory_gb": None}}, "min_gpu_memory_gb: Input should be a valid number"),
    ({"large": {"allowed_countries": ["Mars"]}}, "'Mars' is not a country"),
    ({"large": {"max_gpus": 1}}, "large over rented.offer_policy: max_gpus \\(1\\) is below gpus_multiple_of"),
])
def test_what_a_profiles_own_policy_refuses_to_load(own, words):
    with pytest.raises(ValueError, match=words):
        pool({"profile_offer_policy": own}, gpus_multiple_of=2)
