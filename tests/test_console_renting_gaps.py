"""Four console places a pool that rents several engines needed (D211; docs/several-engines.md §2).

- *Add a trained model* gives a build only rented machines will run a model profile of its own,
  rented, in the same write (`POST /pool/models/trained` with `profile`);
- the pool's SSH key (`rented.ssh_key`, D210) is set on the Providers screen through
  `PATCH /pool/config/rented`, with the plan saying what it changes or why it is refused;
- the model hub's tokens are typed in on the Models screen; `GET /pool/models/hub-credential` says
  whether each is saved, never the token;
- the Profiles screen shows its plan (`PATCH /pool/config/engine` with `plan_only`) before it writes.

Against the fake provider and a fake hub; nothing here rents or spends. The browser tests are
skipped without a browser.
"""

import json

import httpx
import pytest
import yaml
from fakes.browser import a_browser, open_page
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server.config import load_config
from gpm_server.db import Database
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app
from test_pool_key_required import _install_keyless_plugin, _with_connection, a_key
from test_provider_credentials import AUTH, pool  # noqa: F401 - the fixture

ADMIN_KEY = "gpmx_console_test"
HEADERS = {"Authorization": f"Bearer {ADMIN_KEY}"}
PAINTER = "registry.example/me/painter@sha256:" + "c" * 64
BUILD = {"tag": PAINTER, "engine": "container", "port": 8080, "start": ["python", "-m", "server"]}

#: A pool that rents by profiles, with the operator's comments where an edit lands.
RENTING = f"""# the operator's own file
pool: {{name: gaps, model_set: [chatter], models_per_host: declared, probe_interval_s: 3600}}
auth: {{admin_keys: [{ADMIN_KEY}], app_keys: [gpma_console_test]}}
containers: {{enabled: true}}
hosts: []
limits: {{max_rented_hosts: 2, max_hourly_burn: 2.0}}
rented:
  provider: fake
  engine: ollama
  offer_policy: {{min_disk_gb: 20, max_all_in_hourly: 0.60}}
  model_profiles:
    # machines for chat
    chat: [chatter]   # the chat model
  rent_profiles: [chat]   # what the pool rents as
"""


def _serve(tmp_path, text):
    path = tmp_path / "pool.yaml"
    path.write_text(text + f"request_log: {tmp_path / 'gpm.sqlite3'}\n")
    loop, database = BackgroundLoop(), Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(load_config(path), database, config_path=str(path))
    server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
    api = httpx.Client(base_url=server.base_url, timeout=30, headers=HEADERS)

    def stop():
        api.close()
        server.stop()
        loop.stop()
        database.close()
    return (supervisor, api, path, server.base_url), stop


@pytest.fixture
def renting(tmp_path):
    served, stop = _serve(tmp_path, RENTING)
    try:
        yield served
    finally:
        stop()


@pytest.fixture
def make_pool(tmp_path):
    stops = []

    def make(text):
        place = tmp_path / f"pool-{len(stops)}"
        place.mkdir()
        served, stop = _serve(place, text)
        stops.append(stop)
        return served
    yield make
    for stop in stops:
        stop()


# --- 1. a model only rented machines run, from Add a trained model ---


def test_a_build_only_rented_machines_run_is_added_with_a_profile_of_its_own_in_one_write(renting):
    supervisor, api, path, _ = renting
    before = path.read_text()
    alone = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD})
    assert alone.status_code == 400 and "would be held by none" in alone.json()["detail"], "unchanged without a profile"

    asked = {"name": "painter", "build": BUILD, "profile": {"name": "painter", "rent": True}}
    plan = api.post("/pool/models/trained", json={**asked, "plan_only": True})
    assert plan.status_code == 200, plan.text
    said = [c["detail"] for c in plan.json()["changes"]]
    assert any("rented.rent_profiles changes from ['chat'] to ['chat', 'painter']" in d for d in said), said
    assert any(d.startswith("the model set changes") for d in said)
    assert path.read_text() == before, "a plan writes nothing"

    added = api.post("/pool/models/trained", json=asked)
    assert added.status_code == 200, added.text
    text = path.read_text()
    # One write, comments kept: the profile in the list shorthand after the ones already there.
    assert "# the operator's own file" in text and "# machines for chat" in text
    assert "chat: [chatter]   # the chat model" in text
    assert '    painter: ["painter"]\n' in text
    assert 'rent_profiles: ["chat", "painter"]   # what the pool rents as' in text
    written = yaml.safe_load(text)
    assert written["rented"]["model_profiles"] == {"chat": ["chatter"], "painter": ["painter"]}
    assert written["catalog"]["painter"]["variants"][0]["tag"] == PAINTER
    assert written["pool"]["model_set"] == ["chatter", "painter"]
    assert supervisor.config.rented.rent_profiles == ["chat", "painter"]
    assert supervisor.config.profile_engine("painter") == "container", "the machine runs the build's engine (D211)"
    assert {p["name"]: p["engine"] for p in api.get("/pool/status").json()["engine"]["profiles"]}["painter"] == "container"


def test_a_profile_not_rented_holds_nothing_and_the_file_says_so(renting):
    """The same validated path as every write: a profile the pool does not rent as holds nothing."""
    _, api, path, _ = renting
    before = path.read_text()
    refused = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD, "profile": {"name": "pictures", "rent": False}})
    assert refused.status_code == 400 and "would be held by none" in refused.json()["detail"]
    assert path.read_text() == before


@pytest.mark.parametrize("profile, status, code", [
    ({"name": "chat", "rent": True}, 409, "profile_exists"),
    ({"name": "yes", "rent": True}, 400, "bad_profile"),
    ({"name": "12", "rent": True}, 400, "bad_profile"),
    ({"name": "a/b", "rent": True}, 400, "bad_profile"),
    ({"name": "pictures", "rent": "yes"}, 400, "bad_profile"),
    ("pictures", 400, "bad_profile"),
])
def test_a_profile_name_in_use_or_not_a_name_is_refused(renting, profile, status, code):
    _, api, path, _ = renting
    before = path.read_text()
    refused = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD, "profile": profile})
    assert (refused.status_code, refused.json()["error"]) == (status, code), refused.text
    assert path.read_text() == before


def test_a_profile_needs_renting_and_a_pool_that_rents_by_profiles(make_pool):
    own = "hosts:\n  - {id: desk, kind: local, models: [chatter], transport: {type: http, base_url: 'http://127.0.0.1:1'}}\n"
    _, api, path, _ = make_pool(RENTING.split("rented:")[0].replace("hosts: []\n", own))
    refused = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD, "profile": {"name": "painter", "rent": True}})
    assert refused.status_code == 400 and refused.json()["error"] == "cannot_rent"

    # Renting the first profile would make rented machines hold this model alone, and stop renting
    # for the rest: a change to the whole pool, made on the Profiles screen.
    _, api, path, _ = make_pool(RENTING.replace("  rent_profiles: [chat]   # what the pool rents as\n", ""))
    before = path.read_text()
    refused = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD, "profile": {"name": "painter", "rent": True}})
    assert refused.status_code == 409 and refused.json()["error"] == "rents_without_profiles"
    assert "Profiles" in refused.json()["detail"] and path.read_text() == before


def test_a_build_no_rented_machine_runs_is_refused_a_profile(renting, monkeypatch):
    from gpm_server.config import PoolConfig

    _, api, _, _ = renting
    monkeypatch.setattr(PoolConfig, "_why_not_rented", lambda self, engine: "its server is started by an agent")
    refused = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD, "profile": {"name": "painter", "rent": True}})
    assert refused.status_code == 400 and refused.json()["error"] == "not_rentable"
    assert "its server is started by an agent" in refused.json()["detail"]


def test_a_first_profile_in_a_pool_with_none_written_is_added_whole(make_pool, monkeypatch):
    """No `model_profiles` in the file: the section is added, once, with the new profile. Not rented,
    a profile is how the operator makes it ready to rent later; a host of the operator's holds the model."""
    monkeypatch.setenv("BOX_AGENT_KEY", "test-agent-key")
    text = RENTING.replace("  model_profiles:\n    # machines for chat\n    chat: [chatter]   # the chat model\n", "") \
        .replace("  rent_profiles: [chat]   # what the pool rents as\n", "  models: [chatter]   # what rented machines hold\n") \
        .replace("hosts: []\n", "hosts:\n  - id: box\n    kind: local\n    engine: container\n"
                 "    transport: {type: http, base_url: 'http://127.0.0.1:8190'}\n"
                 "    agent: {url: 'http://127.0.0.1:8096', bearer_env: BOX_AGENT_KEY}\n")
    supervisor, api, path, _ = make_pool(text)
    added = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD, "hosts": ["box"],
                                                   "profile": {"name": "pictures", "rent": False}})
    assert added.status_code == 200, added.text
    written = path.read_text()
    assert 'model_profiles: { pictures: ["painter"] }' in written and "# what rented machines hold" in written
    assert supervisor.config.rented.model_profiles == {"pictures": {"painter": PAINTER}}
    assert supervisor.config.rented.rent_profiles == [], "not rented: the pool rents as it did"


def test_a_save_whose_file_changed_after_its_plan_is_refused(renting):
    """What is written is what was shown: a plan's version sent back is held to the file."""
    supervisor, api, path, _ = renting
    body = {"name": "painter", "build": BUILD, "profile": {"name": "painter", "rent": True}}
    plan = api.post("/pool/models/trained", json={**body, "plan_only": True}).json()
    assert plan["version"] == supervisor.store.read()[1]
    # Meanwhile, another change: a ceiling lowered elsewhere.
    assert api.patch("/pool/config/rented", json={"offer_policy": {"max_all_in_hourly": 0.5}}).status_code == 200
    before = path.read_text()
    stale = api.post("/pool/models/trained", json={**body, "plan_version": plan["version"]})
    assert stale.status_code == 409 and stale.json()["error"] == "stale_plan", stale.text
    assert path.read_text() == before
    for asked in (lambda extra: api.patch("/pool/config/rented", json={"ssh_key": "~/.ssh/k", **extra}),
                  lambda extra: api.patch("/pool/config/engine", json={"rented_engine": "ollama", "profiles": {"chat": {"chatter": "chatter"}},
                                                                       "rent": ["chat"], **extra})):
        assert asked({"plan_version": plan["version"]}).json()["error"] == "stale_plan"
        fresh = asked({"plan_only": True}).json()["version"]
        assert asked({"plan_version": fresh}).status_code == 200


# --- 2. the pool's SSH key, on the Providers screen ---


def test_the_pools_ssh_key_is_shown_set_and_removed_through_the_plan_never_its_contents(pool, monkeypatch, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_keyless_plugin(monkeypatch, supervisor, market)
    shown = httpx.get(f"{base}/pool/providers", headers=AUTH).json()["pool_ssh_key"]
    assert shown == {"path": None, "problem": "rented.ssh_key is not set", "needed_by": [], "needed_by_off": []}

    key = a_key(tmp_path)
    before = path.read_text()
    plan = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": key, "plan_only": True})
    assert plan.status_code == 200, plan.text
    assert [c["detail"] for c in plan.json()["changes"]] == [f"rented.ssh_key is set to {key!r}"]
    assert path.read_text() == before, "a plan writes nothing"

    saved = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": key})
    assert saved.status_code == 200, saved.text
    assert yaml.safe_load(path.read_text())["rented"]["ssh_key"] == key
    assert "# the old shape" in path.read_text(), "the operator's comment is kept"
    assert supervisor.config.rented.ssh_key == key

    # A connection that needs it, turned on: the screen says so, and removing the key is refused (D210).
    plain, version = supervisor.store.read()
    on = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": _with_connection(plain), "version": version})
    assert on.status_code == 200, on.text
    shown = httpx.get(f"{base}/pool/providers", headers=AUTH)
    assert shown.json()["pool_ssh_key"] == {"path": key, "problem": None, "needed_by": ["nokeys"], "needed_by_off": []}
    for answer in (shown, plan, saved):
        assert "not a real key" not in answer.text and "AAAAnotarealkey" not in answer.text, "never the key itself"

    preview = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": None, "plan_only": True})
    refused = [c["refused"] for c in preview.json()["changes"] if c["refused"]]
    assert refused and "rented.ssh_key" in refused[0] and "D210" in refused[0]
    removed = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": ""})
    assert removed.status_code == 409 and removed.json()["error"] == "change_refused", removed.text
    assert supervisor.config.rented.ssh_key == key, "nothing written"

    # Turned off, it is still listed, as off: nothing needs the key now.
    plain, version = supervisor.store.read()
    off = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": plain.replace("{ type: nokeys }", "{ type: nokeys, enabled: false }"),
                                                               "version": version})
    assert off.status_code == 200, off.text
    shown = httpx.get(f"{base}/pool/providers", headers=AUTH).json()["pool_ssh_key"]
    assert (shown["needed_by"], shown["needed_by_off"]) == ([], ["nokeys"])

    # A key whose .pub went missing is said, with what the pool cannot do.
    (tmp_path / "pool_key.pub").unlink()
    assert ".pub is not there" in httpx.get(f"{base}/pool/providers", headers=AUTH).json()["pool_ssh_key"]["problem"]


def test_the_pools_ssh_key_is_removed_from_the_file_where_nothing_needs_it(pool, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    key = a_key(tmp_path)
    assert httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": key}).status_code == 200
    removed = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": None})
    assert removed.status_code == 200, removed.text
    assert "ssh_key:" not in path.read_text() and supervisor.config.rented.ssh_key is None


@pytest.mark.parametrize("value", [42, ["~/.ssh/key"], "~/.ssh/key #x", "~/.ssh/a\nkey: b", "x" * 1025])
def test_an_ssh_key_that_is_not_one_plain_path_is_refused(pool, value):  # noqa: F811
    supervisor, market, base, path, database = pool
    before = path.read_text()
    refused = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": value})
    assert refused.status_code == 400 and refused.json()["error"] == "bad_ssh_key", refused.text
    assert path.read_text() == before


# --- 3. the model hub's tokens ---


READ_TOKEN, WRITE_TOKEN = "hf_test_read_token", "hf_test_write_token"


def fake_hub() -> httpx.MockTransport:
    """The hub's whoami, as the pool asks it: a read token that cannot write and a write token."""

    async def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/whoami-v2":
            return httpx.Response(404)
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if token not in (READ_TOKEN, WRITE_TOKEN):
            return httpx.Response(401, json={"error": "Invalid credentials"})
        return httpx.Response(200, json={"name": "operator", "auth": {"accessToken": {"role": token.split("_")[2]}}})
    return httpx.MockTransport(answer)


def test_the_hub_tokens_are_said_saved_or_not_and_never_answered_back(renting):
    supervisor, api, path, _ = renting
    supervisor._hub_transport = fake_hub()
    none = api.get("/pool/models/hub-credential").json()
    assert none["read"] == {"saved": False, "set_at": None, "for_this_hub": False}
    assert none["write"] == {"saved": False, "set_at": None, "for_this_hub": False}
    assert none["secure_transport"] is True, "the test client is on the pool's own machine"

    assert api.put("/pool/models/hub-credential", json={"read_token": READ_TOKEN}).status_code == 200
    said = api.get("/pool/models/hub-credential")
    assert said.json()["read"]["saved"] and said.json()["read"]["for_this_hub"]
    assert not said.json()["write"]["saved"]
    assert api.put("/pool/models/hub-credential", json={"write_token": WRITE_TOKEN}).status_code == 200
    assert api.get("/pool/models/hub-credential").json()["write"]["saved"]

    # One removed, by its role; the other kept.
    assert api.delete("/pool/models/hub-credential", params={"role": "read"}).json() == {"removed": ["read"]}
    after = api.get("/pool/models/hub-credential")
    assert not after.json()["read"]["saved"] and after.json()["write"]["saved"]
    assert api.delete("/pool/models/hub-credential", params={"role": "both"}).status_code == 400
    assert api.delete("/pool/models/hub-credential").json() == {"removed": ["write"]}

    events = json.dumps(supervisor.events.recent(50))
    assert "hub_credential_removed" in events
    for seen in (said.text, after.text, events, path.read_text()):
        assert READ_TOKEN not in seen and WRITE_TOKEN not in seen


def test_a_hub_token_is_refused_over_plain_http_from_another_machine_and_never_echoed(renting):
    import asyncio

    supervisor, api, path, _ = renting
    supervisor._hub_transport = fake_hub()
    transport = httpx.ASGITransport(app=create_control_app(supervisor, supervisor.config), client=("203.0.113.9", 40000))

    async def ask(method, body=None):
        async with httpx.AsyncClient(transport=transport, base_url="http://pool.example") as client:
            return await client.request(method, "/pool/models/hub-credential", headers=HEADERS, json=body)

    refused = asyncio.run(ask("PUT", {"read_token": READ_TOKEN}))
    assert refused.status_code == 403 and refused.json()["error"] == "insecure_transport"
    assert READ_TOKEN not in refused.text
    assert asyncio.run(ask("GET")).json()["secure_transport"] is False, "what the console disables its fields by"
    assert not api.get("/pool/models/hub-credential").json()["read"]["saved"]


# --- 4. the Profiles screen's plan ---


def test_the_profiles_save_answers_its_plan_first_and_writes_nothing(renting):
    supervisor, api, path, _ = renting
    before = path.read_text()
    body = {"rented_engine": "ollama", "profiles": {"chat": {"chatter": "chatter"}, "spare": {"chatter": "chatter"}},
            "rent": ["chat", "spare"]}
    plan = api.patch("/pool/config/engine", json={**body, "plan_only": True})
    assert plan.status_code == 200, plan.text
    said = [c["detail"] for c in plan.json()["changes"]]
    assert any("rented.rent_profiles" in d for d in said), said
    assert path.read_text() == before and supervisor.config.rented.rent_profiles == ["chat"]
    saved = api.patch("/pool/config/engine", json=body)
    assert saved.status_code == 200 and [c["detail"] for c in saved.json()["changes"]] == said, "the plan is what saving does"
    assert supervisor.config.rented.rent_profiles == ["chat", "spare"]

    # What the file refuses is said as it is on a save: in words, nothing written.
    refused = api.patch("/pool/config/engine", json={**body, "rent": ["chat"], "plan_only": True,
                                                     "profiles": {"chat": {"chatter": "chatter"}, "lonely": {"nothing": "nothing"}}})
    assert refused.status_code == 400 and refused.json()["error"] == "invalid_config"


def test_a_loosening_change_is_marked_in_the_plan_for_the_console_to_ask_it_typed_again(renting):
    supervisor, api, path, _ = renting
    plan = api.patch("/pool/config/rented", json={"offer_policy": {"max_all_in_hourly": 0.9}, "plan_only": True}).json()["changes"]
    loosening = [c for c in plan if c["requires_retype"]]
    assert loosening and float(loosening[0]["value"]) == 0.9
    assert supervisor.config.rented.offer_policy.max_all_in_hourly == 0.60


# --- the console, in a real browser ---


def _sign_in(page, admin_key=ADMIN_KEY):
    page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
    page.js(f"document.getElementById('key-input').value = {json.dumps(admin_key)};"
            "document.getElementById('key-form').requestSubmit(); true")


PAGE = r"""
window.__panel = (title) => [...document.querySelectorAll(".panel")].find((p) => (p.querySelector("h2") || {}).textContent === title);
window.__button = (scope, text) => [...scope.querySelectorAll("button")].find((b) => b.textContent === text);
window.__field = (label) => [...__panel("Add a trained model").querySelectorAll("label.field")].find((l) => l.querySelector(".k").textContent === label);
window.__type = (node, value) => { node.value = value; node.dispatchEvent(new Event("input")); return true; };
window.__pick = (node, value) => { node.value = value; node.dispatchEvent(new Event("change")); return true; };
window.__confirm = () => document.getElementById("confirm-dialog");
true;
"""


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_models_screen_adds_a_model_for_rented_machines_and_takes_the_hub_tokens(renting):
    supervisor, api, path, url = renting
    supervisor._hub_transport = fake_hub()
    with open_page(f"{url}/ui/#models") as page:
        _sign_in(page)
        page.js(PAGE)
        page.until("!!__panel('Add a trained model') && !!__panel('Model hub tokens')", within=30, what="the Models screen")

        # A container build that no host of the operator's runs, rented as a profile of its own.
        page.js("__pick(__field('Comes as').querySelector('select'), 'container')")
        page.until("!!__field('Image, by digest')", within=30, what="the container form")
        page.js(f"__type(__field('Image, by digest').querySelector('input'), {json.dumps(PAINTER)});"
                "__type(__field('Start on a rented machine').querySelector('textarea'), 'python\\n-m\\nserver'); render(); true")
        page.until("!!__field('Apps ask for it as')", within=30, what="the model's name field")
        page.js("__type(__field('Apps ask for it as').querySelector('input'), 'painter'); true")
        row = page.js("__panel('Add a trained model').querySelector('.rent-profile').innerText")
        assert "Rented machines: as profile" in row and "Profiles already in the pool: chat." in row
        assert page.js("document.getElementById('rent-profile-name').placeholder") == "painter", "named after the model"
        page.js("__panel('Add a trained model').querySelector('.rent-profile input[type=checkbox]').click(); true")
        page.js("__button(__panel('Add a trained model'), 'Add').click(); true")
        page.until("__confirm().open", within=30, what="the plan")
        plan = page.js("__confirm().querySelector('.plan').innerText")
        assert plan.startswith("Saving it will:") and "rented.rent_profiles changes from ['chat'] to ['chat', 'painter']" in plan
        assert "painter" not in path.read_text(), "nothing written before it is confirmed"
        page.js("document.getElementById('confirm-ok').click(); true")
        page.until("!__panel('Add a trained model').querySelector('.rent-profile')", within=30, what="the draft cleared once added")
        written = yaml.safe_load(path.read_text())["rented"]
        assert written["model_profiles"]["painter"] == ["painter"] and written["rent_profiles"] == ["chat", "painter"]

        # The hub's read-only token: typed into its dialog, saved, said as saved — never shown again.
        page.until("!!__button(__panel('Model hub tokens'), 'Type in')", within=30, what="the tokens' state")
        page.js("__button(__panel('Model hub tokens').querySelector('[data-hub-token=read]'), 'Type in').click(); true")
        page.until("(document.getElementById('provider-dialog') || {}).open === true", within=10, what="the token dialog")
        page.js(f"const i = document.querySelector('#provider-dialog input[data-secret]'); i.value = {json.dumps(READ_TOKEN)};"
                "i.dispatchEvent(new Event('input')); document.querySelector('#provider-dialog button[type=submit]').click(); true")
        page.until("!document.getElementById('provider-dialog').open", within=30, what="the token saved")
        page.until("__panel('Model hub tokens').querySelector('[data-hub-token=read]').innerText.includes('saved')",
                   within=30, what="the read token said as saved")
        assert "not saved" in page.js("__panel('Model hub tokens').querySelector('[data-hub-token=write]').innerText")
        assert READ_TOKEN not in page.js("document.documentElement.outerHTML")
        assert supervisor.hub_read_token() == READ_TOKEN

        # Removed, after a confirmation.
        page.js("__button(__panel('Model hub tokens').querySelector('[data-hub-token=read]'), 'Remove').click(); true")
        page.until("__confirm().open", within=10, what="the confirmation")
        page.js("document.getElementById('confirm-ok').click(); true")
        page.until("__panel('Model hub tokens').querySelector('[data-hub-token=read]').innerText.includes('not saved')",
                   within=30, what="the token removed")
        assert supervisor.hub_read_token() is None


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_providers_screen_sets_the_pools_ssh_key_after_showing_its_plan(pool, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    key = a_key(tmp_path)
    with open_page(f"{base}/ui/#providers") as page:
        _sign_in(page, AUTH["Authorization"].removeprefix("Bearer "))
        page.js(PAGE)
        page.until("!!__panel(\"The pool's SSH key\")", within=30, what="the SSH key panel")
        panel = "__panel(\"The pool's SSH key\")"
        assert "not set" in page.js(f"{panel}.innerText")
        page.js(f"__type(document.getElementById('pool-ssh-key'), {json.dumps(key)}); __button({panel}, 'Save key path').click(); true")
        page.until("__confirm().open", within=30, what="the plan")
        assert f"rented.ssh_key is set to '{key}'" in page.js("__confirm().querySelector('.plan').innerText")
        assert "ssh_key:" not in path.read_text()
        page.js("document.getElementById('confirm-ok').click(); true")
        page.until(f"{panel}.innerText.includes('the key and its .pub are there')", within=30, what="the key shown usable")
    assert yaml.safe_load(path.read_text())["rented"]["ssh_key"] == key


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_a_profiles_save_cancelled_at_its_plan_writes_nothing(renting):
    from test_console_engine_editor import HELPERS

    supervisor, api, path, url = renting
    before = path.read_text()
    with open_page(f"{url}/ui/#rented/engine") as page:
        _sign_in(page)
        page.js(HELPERS)
        page.js(PAGE)
        page.until("!!__editor()", within=30, what="the Profiles tab")
        page.js("__click('Save to configuration')")
        page.until("__confirm().open", within=30, what="the plan")
        assert page.js("__plan()").startswith("Saving it will:")
        page.js("__button(__confirm(), 'Cancel').click(); true")
        page.until("__note().includes('not saved: cancelled')", within=30, what="the cancel said")
    assert path.read_text() == before


def test_profiles_written_on_one_line_take_the_new_one_on_that_line(make_pool):
    text = RENTING.replace("  model_profiles:\n    # machines for chat\n    chat: [chatter]   # the chat model\n",
                           "  model_profiles: {chat: [chatter]}   # one line\n")
    supervisor, api, path, _ = make_pool(text)
    added = api.post("/pool/models/trained", json={"name": "painter", "build": BUILD, "profile": {"name": "painter", "rent": True}})
    assert added.status_code == 200, added.text
    assert "# one line" in path.read_text()
    assert supervisor.config.rented.model_profiles["painter"] == {"painter": PAINTER}
    assert supervisor.config.rented.rent_profiles == ["chat", "painter"]


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_a_plan_that_loosens_a_limit_is_confirmed_by_typing_its_value_in_the_same_dialog(renting):
    """The plan and the retype in one dialog; the save carries the typed value and the plan's version."""
    supervisor, api, path, url = renting
    with open_page(f"{url}/ui/#models") as page:
        _sign_in(page)
        page.js(PAGE)
        page.until("!!__panel('Add a trained model')", within=30, what="the page")
        page.js("""window.__sent = []; window.__done = undefined;
            planThenSave(async (extra) => { __sent.push(extra); return extra.plan_only
                ? { version: "v1", changes: [{ detail: "the ceiling goes from $0.60/h to $0.90/h", requires_retype: true, value: "0.90" }] }
                : { version: "v2", changes: [] }; }, "Raise it?").then((d) => { window.__done = d; }); true""")
        page.until("__confirm().open", within=10, what="the plan")
        assert "the ceiling goes from $0.60/h to $0.90/h" in page.js("__confirm().querySelector('.plan').innerText")
        assert page.js("document.getElementById('confirm-ok').disabled") is True, "nothing typed yet"
        page.js("const i = document.getElementById('confirm-input'); i.value = '0.9'; i.dispatchEvent(new Event('input'));"
                "document.getElementById('confirm-ok').click(); true")
        page.until("window.__done !== undefined", within=10, what="the save")
        assert page.js("JSON.stringify(__sent)") == '[{"plan_only":true},{"plan_version":"v1","confirm":"0.90"}]'


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_models_screen_is_not_drawn_again_under_a_field_being_typed_into(renting):
    """From review: the screen was drawn again on every status update, taking the field's focus."""
    supervisor, api, path, url = renting
    with open_page(f"{url}/ui/#models") as page:
        _sign_in(page)
        page.js(PAGE)
        page.until("!!__panel('Add a trained model') && !!__field('Comes as')", within=30, what="the page")
        # The container form asks for the saved registry logins as it is first drawn, and their
        # answer drew the screen again — under a field the operator had begun to type into, when
        # it came late. Found in CI, about one run in several. Here it is held, and given only
        # once the field is in use.
        page.js("window.__logins = null; api.registryLogins = () => new Promise((answer) => {"
                " window.__logins = () => answer({ logins: [{ registry: 'ghcr.io', username: 'me' }] }); }); true")
        page.js("__pick(__field('Comes as').querySelector('select'), 'container')")
        page.until("!!__field('Image, by digest') && !!window.__logins", within=30, what="the container form")
        # A headless page is not always the focused one, and a field in an unfocused page does not
        # become the active element reliably. The browser is told to treat the page as focused,
        # and the field is asked again until it has the focus.
        page.call("Emulation.setFocusEmulationEnabled", enabled=True)
        page.until("(() => { const field = __field('Image, by digest'); const input = field && field.querySelector('input');"
                   " if (!input) return false; input.focus(); return document.activeElement === input; })()", within=30,
                   what="the field to take the focus")
        page.js("window.__typed = __field('Image, by digest').querySelector('input'); window.__logins(); true")
        page.until("Array.isArray(trained.logins) && trained.logins.length === 1", within=10, what="the logins' answer")
        page.js("handleFrame('event: status\\ndata: ' + JSON.stringify(state.status)); true")
        assert page.js("document.activeElement === window.__typed && window.__typed.isConnected"), \
            "the field being typed into was drawn over"
        page.js("document.activeElement.blur(); window.__before = __panel('Add a trained model');"
                "handleFrame('event: status\\ndata: ' + JSON.stringify(state.status)); true")
        page.until("__panel('Add a trained model') !== window.__before", within=10, what="drawn again once nothing is typed")
        assert "ghcr.io" in page.js("__panel('Add a trained model').innerText"), "the logins are shown once it is drawn again"
