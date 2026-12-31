"""A workload that names a model profile, from every door (D211): the SDK's provisioning key, the
console's New workload form, and the operator's control API — and the refusal that names the
profile where a workload names none and `rented.engine` has no build of its model.

The pool rents Ollama machines by default (`rented.engine: ollama`); one of its models has a vLLM
build alone, held by the profile `speech-vllm`. The real supervisor, router, control API and
SDK over one database; the fake provider; fake engines. Nothing here spends money. The browser test
is skipped without a browser.
"""

import json

import httpx
import pytest
from fakes.browser import a_browser, open_page
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_client import WorkloadProvisioner, WorkloadRefused
from gpm_server.providers import default_offer
from gpm_server.supervisor.control import create_control_app
from gpm_server.supervisor.workloads import ModelTarget, WorkloadRequest
from gpm_server.supervisor.workloads import WorkloadRefused as WorkloadRefused_

ADMIN = "gpmx_workload_profiles_test"
SHARED, BIG, SPEECH = "m1", "big", "speech"
SPEECH_BUILD = "org/speech-1"
VLLM_IMAGE = "vastai/vllm:v0.29.0-cuda-12.9"
CATALOG = {
    BIG: {"variants": [{"tag": BIG, "size_gb": 4}]},
    SPEECH: {"variants": [{"tag": SPEECH_BUILD, "engine": "vllm", "size_gb": 3}]},
}
PROFILES = {"chat": {BIG: BIG}, "speech-vllm": {SPEECH: SPEECH_BUILD}}
SPEC = {"latency_s": 30, "parallel": 2, "hours": 1, "max_spend": 2.0}


@pytest.fixture
def pool():
    extra = {
        "auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN]},
        "limits": {"max_rented_hosts": 4},
        "workloads": {"min_reliability": 0.0},
        "provisioning": {"enabled": True, "max_spend_per_day": 10.0, "request_poll_s": 0.05},
    }
    with pool_harness(
        [EngineSpec(id="laptop", resident={SHARED, BIG}, workers=4)],
        model_set=[SHARED, BIG, SPEECH], catalog=CATALOG, pool_settings={"models_per_host": "declared"},
        host_overrides={"laptop": {"models": [SHARED, BIG]}},
        rentable=[EngineSpec(id="market-1", resident={BIG}, workers=4)],
        rented={"provider": "fake", "engine": "ollama", "workers": 2,
                "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 1.0},
                "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
                "engine_setup": {"vllm": {"image": VLLM_IMAGE}},
                "model_profiles": PROFILES, "rent_profiles": ["chat", "speech-vllm"]},
        extra_config=extra,
    ) as h:
        h.supervisor.fleet.provider.offers = [default_offer("o-1", "m-1", min_bid_hourly=0.2),
                                              default_offer("o-2", "m-2", min_bid_hourly=0.2)]
        control = ServerHandle(create_control_app(h.supervisor, h.config), h.loop)
        h.control_url = control.base_url
        try:
            yield h
        finally:
            control.stop()


def admin(pool):
    return httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN}"}, timeout=30)


def grant(pool, models=(SPEECH, BIG), **overrides):
    body = {"name": "speech-app", "models": list(models), "max_open": 2, "max_spend": 5.0, "max_spend_per_day": 8.0,
            "max_hours": 4, **overrides}
    with admin(pool) as control:
        answer = control.post("/pool/provisioners", json=body)
    assert answer.status_code == 201, answer.text
    pool.loop.run(pool.state.registry.refresh())
    return answer.json()["key"]


def provisioner(pool, key):
    return WorkloadProvisioner(pool.url, key, poll_s=0.05)


def asked_bodies(pool):
    rows = pool.database.query("SELECT body FROM provisioning_requests WHERE kind IN ('plan', 'create') "
                               "ORDER BY created_at")
    return [json.loads(row["body"]) for row in rows]


# --- the SDK, through a provisioning key ---


def test_the_sdk_sends_a_profile_and_the_workload_takes_its_builds(pool):
    key = grant(pool)
    with provisioner(pool, key) as side:
        plan = side.plan_workload(SPEECH, profile="speech-vllm", **SPEC)
        assert plan["builds"] == {SPEECH: SPEECH_BUILD} and plan["within_grant"]
        with side.workload(SPEECH, profile="speech-vllm", **SPEC) as w:
            made = pool.supervisor.workloads.get(w.name)
            assert made.builds == {SPEECH: SPEECH_BUILD}, "the profile's build, on its engine"
            assert pool.supervisor.config.builds_engine(made.builds) == "vllm"
            lease = pool.supervisor.leases.get(made.lease_id)
            assert lease.max_spend == 2.0, "its budget is the one sent, as without a profile"
            pool.loop.run(pool.state.registry.refresh())  # the router learns of it, for the end
    assert [b.get("profile") for b in asked_bodies(pool)] == ["speech-vllm", "speech-vllm"]


def test_a_program_naming_a_profile_is_held_to_what_the_operator_states_for_it(pool):
    """D393: the profile's own offer policy, never sent and never answered as something to set."""
    key = grant(pool)
    pool.supervisor.config.rented.profile_offer_policy = {"chat": {"max_all_in_hourly": 0.05}}
    with provisioner(pool, key) as side:
        assert side.plan_workload(BIG, **SPEC)["refused"] is None, "no profile named: the pool-wide ceiling"
        assert "no machine on the market passes" in side.plan_workload(BIG, profile="chat", **SPEC)["refused"]
    with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {key}"}) as http:
        asked = http.post("/pool/provisioning/requests", json={
            "kind": "plan", "model": BIG, "profile": "chat", "offer_policy": {"max_all_in_hourly": 1.0}, **SPEC})
        pool.loop.run(pool.supervisor.provisioning.answer_pending())
        answered = http.get(f"/pool/provisioning/requests/{asked.json()['request_id']}").json()
    assert "no machine on the market passes" in answered["answer"]["plan"]["refused"], "values it sends are not taken"


def test_without_a_profile_the_refusal_names_the_profile_that_holds_the_model(pool):
    key = grant(pool)
    with provisioner(pool, key) as side, pytest.raises(WorkloadRefused) as refused:
        side.plan_workload(SPEECH, **SPEC)
    assert "has no build rented hosts can serve" in refused.value.detail
    assert "name a profile that holds it: speech-vllm" in refused.value.detail
    assert "profile" not in asked_bodies(pool)[0], "nothing is sent where none is named"


def test_a_profile_not_holding_the_model_is_refused_in_the_servers_words(pool):
    key = grant(pool)
    with provisioner(pool, key) as side:
        with pytest.raises(WorkloadRefused, match="profile 'chat' does not hold 'speech'"):
            side.workload(SPEECH, profile="chat", **SPEC)
        with pytest.raises(WorkloadRefused, match="no model profile 'nope'") as unknown:
            side.plan_workload(SPEECH, profile="nope", **SPEC)
        assert "profiles holding speech: speech-vllm" in unknown.value.detail
        assert "chat" not in unknown.value.detail, "only the profiles holding a model it names"
    assert pool.supervisor.leases.open_leases() == []


def test_a_profile_is_a_name_and_never_widens_the_grant(pool):
    key = grant(pool, models=(BIG,))
    with provisioner(pool, key) as side:
        with pytest.raises(WorkloadRefused, match="may create workloads for"):
            side.workload(SPEECH, profile="speech-vllm", **SPEC)
        with pytest.raises(WorkloadRefused, match=r"at most \$5.00 per workload"):
            side.workload(BIG, profile="chat", **{**SPEC, "max_spend": 9.0})
        with pytest.raises(WorkloadRefused, match="profile is the name"):
            side.workload(BIG, profile="", **SPEC)
    with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {key}"}) as http:
        asked = http.post("/pool/provisioning/requests",
                          json={"kind": "plan", "model": BIG, "profile": ["chat"], **SPEC}).json()
    pool.loop.run(pool.supervisor.provisioning.answer_pending())
    with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {key}"}) as http:
        answered = http.get(f"/pool/provisioning/requests/{asked['request_id']}").json()
    assert answered["state"] == "refused" and "profile is the name" in answered["answer"]["detail"]
    assert pool.supervisor.leases.open_leases() == []


# --- the operator's side: the refusal ---


def test_the_control_api_refusal_names_the_profile_too(pool):
    with admin(pool) as control:
        refused = control.post("/pool/workloads/plan", json={"name": "talk", "model": SPEECH, **SPEC})
        assert refused.status_code == 400 and "name a profile that holds it: speech-vllm" in refused.json()["detail"]
        planned = control.post("/pool/workloads/plan", json={"name": "talk", "model": SPEECH, "profile": "speech-vllm",
                                                             **SPEC})
        assert planned.status_code == 200 and planned.json()["plan"]["builds"] == {SPEECH: SPEECH_BUILD}


def test_with_several_models_the_refusal_says_no_profile_holds_them_all(pool):
    request = WorkloadRequest.of("both", [ModelTarget(BIG, 30, 2), ModelTarget(SPEECH, 30, 2)], 1, max_spend=2.0)
    with pytest.raises(WorkloadRefused_, match="profile speech-vllm holds it, but none holds every model of this workload"):
        pool.loop.run(pool.supervisor.workloads.plan(request))


def test_the_status_says_each_profiles_models_and_engine_for_the_form(pool):
    with admin(pool) as control:
        engine = control.get("/pool/status").json()["engine"]
    profiles = {p["name"]: (p["engine"], [m["model"] for m in p["models"]]) for p in engine["profiles"]}
    assert profiles == {"chat": ("ollama", [BIG]), "speech-vllm": ("vllm", [SPEECH])}
    assert {"ollama", "vllm"} <= set(engine["rentable"]) and engine["rented"] == "ollama"


# --- the console's New workload form ---

HELPERS = r"""
window.__field = (label) => [...document.querySelectorAll(".field")].find((f) => f.firstElementChild.textContent === label)
  .querySelector("input, select");
window.__set = (label, value) => { const f = __field(label); f.value = value;
  f.dispatchEvent(new Event(f.tagName === "SELECT" ? "change" : "input")); return true; };
window.__click = (text, scope) => { const b = [...(scope || document).querySelectorAll("button")].find((b) => b.textContent.startsWith(text));
  if (!b) throw new Error("no button " + text); b.click(); return true; };
window.__text = () => document.getElementById("screen").textContent;
window.__options = (label) => [...__field(label).options].map((o) => [o.value, o.textContent, o.disabled]);
window.__sent = [];
const __fetch = window.fetch;
window.fetch = (url, init) => { if (String(url).includes("/pool/workloads")) __sent.push([String(url), init && init.body]);
  return __fetch(url, init); };
true;
"""


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(180)
def test_the_new_workload_form_offers_the_profiles_holding_the_models_and_sends_the_one_picked(pool):
    with open_page(f"{pool.control_url}/ui/#workloads") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.until("__text().includes('New workload')", within=30, what="the workloads screen")

        # The model picker judges by any profile as well as rented.engine: speech is rentable.
        models = {value: text for value, text, _ in page.js("__options('Model')")}
        assert "no build for rented hosts" not in models[SPEECH], models

        page.js("__set('Name', 'talk')")
        page.js(f"__set('Model', {json.dumps(BIG)})")
        assert [o[0] for o in page.js("__options('Profile')")] == ["", "chat"], "the profiles holding big, and none"
        assert page.js("__field('Profile').value") == "", "Ollama runs big: no profile unless picked"

        page.js(f"__set('Model', {json.dumps(SPEECH)})")
        options = page.js("__options('Profile')")
        assert [o[0] for o in options] == ["", "speech-vllm"]
        assert "cannot run speech" in options[0][1] and "runs vllm" in options[1][1]
        assert page.js("__field('Profile').value") == "speech-vllm", "where rented.engine cannot, the profile that can"

        page.js("__set('Answers at once', '2')")
        page.js("__set('Hours', '1')")
        page.js("__click('Plan')")
        page.until("__text().includes('starts on') || __text().includes('Cannot start')", within=30, what="the plan")
        url, body = page.js("__sent[__sent.length - 1]")
        assert url.endswith("/pool/workloads/plan") and json.loads(body)["profile"] == "speech-vllm"

        # Picking none sends none, and the server's refusal names the profile.
        page.js("__set('Profile', '')")
        page.js("__click('Plan')")
        page.until("__text().includes('name a profile that holds it')", within=30, what="the refusal")
        assert "profile" not in json.loads(page.js("__sent[__sent.length - 1]")[1])

        # Picked again, it creates with the profile's build.
        page.js("__set('Profile', 'speech-vllm')")
        page.js("__click('Plan')")
        page.until("__text().includes('starts on')", within=30, what="the plan")
        page.js("__click('Create — up to')")
        page.until("document.getElementById('confirm-dialog').open", within=10, what="the confirmation")
        budget = page.js("document.getElementById('confirm-retype-label').textContent").split()[1]
        page.js(f"const i = document.getElementById('confirm-input'); i.value = {json.dumps(budget)};"
                "i.dispatchEvent(new Event('input')); document.getElementById('confirm-ok').click(); true")
        page.until("__text().includes('The key is shown this once')", within=30, what="the key")
        url, body = page.js("__sent.filter(([u, b]) => u.endsWith('/pool/workloads') && b).pop()")
        assert json.loads(body)["profile"] == "speech-vllm"
    assert pool.supervisor.workloads.get("talk").builds == {SPEECH: SPEECH_BUILD}
