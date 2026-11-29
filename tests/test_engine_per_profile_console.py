"""A rented machine runs its profile's engine (D211), stage 3: the console.

The status says each profile's engine and how each engine's machines start; the engine editor
writes each engine's setup, and moves setups when rented.engine switches, in one validated write;
and the Profiles screen shows a mixed pool as it is — each profile's engine, one Machine setup tab
per engine a profile runs, a variant of another engine refused in a profile that holds one engine's.
Against the fake provider; nothing here spends money. The browser test is skipped without a browser.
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
from test_console_engine_editor import HELPERS

ADMIN_KEY = "gpmx_d211_console"
BIG, PAINTER_MODEL = "big:26b", "painter"
BIG_FP4 = "org/Big-26B-NVFP4"
PAINTER = "registry.example/me/painter@sha256:" + "b" * 64
OLLAMA_IMAGE, VLLM_IMAGE = "ollama/ollama:0.40.15", "vastai/vllm:v0.29.0-cuda-12.9"

POOL = {
    "pool": {"name": "mixed", "model_set": [BIG, PAINTER_MODEL], "models_per_host": "declared", "probe_interval_s": 3600},
    "auth": {"admin_keys": [ADMIN_KEY], "app_keys": ["gpma_d211_console"]},
    "catalog": {
        BIG: {"variants": [{"tag": BIG, "engine": "ollama", "size_gb": 17.0},
                           {"tag": BIG_FP4, "engine": "vllm", "size_gb": 17.0}]},
        PAINTER_MODEL: {"variants": [{"tag": PAINTER, "engine": "container", "port": 8080,
                                      "start": ["python", "-m", "server", "--port", "8080"],
                                      "weights": {"hub": "org/painter-weights", "include": ["unet/*", "vae/*"]}}]},
    },
    "containers": {"enabled": True},
    "hosts": [],
    "limits": {"max_rented_hosts": 2, "max_hourly_burn": 2.0},
    "rented": {
        "provider": "fake", "engine": "vllm", "image": VLLM_IMAGE, "workers": 2,
        "bidding": {"premium": 0.02},
        "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 0.60},
        "engine_setup": {"ollama": {"image": OLLAMA_IMAGE}},
        "model_profiles": {"chat-vllm": {BIG: BIG_FP4}, "chat": {BIG: BIG}, "images": {PAINTER_MODEL: PAINTER}},
        "rent_profiles": ["chat-vllm", "chat", "images"],
    },
}


class _Indented(yaml.SafeDumper):
    """Lists indented under their key, as an operator writes them and the file editor expects."""

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def _served(tmp_path, data, text_edit=None):
    tmp_path = tmp_path / f"pool-{len(list(tmp_path.glob('pool-*')))}"
    tmp_path.mkdir()
    path = tmp_path / "pool.yaml"
    text = yaml.dump({**data, "request_log": str(tmp_path / "gpm.sqlite3")}, Dumper=_Indented, sort_keys=False)
    path.write_text(text_edit(text) if text_edit else text)
    loop, database = BackgroundLoop(), Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(load_config(path), database, config_path=str(path))
    server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
    api = httpx.Client(base_url=server.base_url, timeout=30, headers={"Authorization": f"Bearer {ADMIN_KEY}"})

    def stop():
        api.close()
        server.stop()
        loop.stop()
        database.close()
    return (supervisor, api, path, server.base_url), stop


@pytest.fixture
def pool(tmp_path):
    served, stop = _served(tmp_path, POOL)
    try:
        yield served
    finally:
        stop()


@pytest.fixture
def make_pool(tmp_path):
    stops = []

    def make(data, text_edit=None):
        served, stop = _served(tmp_path, data, text_edit)
        stops.append(stop)
        return served
    yield make
    for stop in stops:
        stop()


def with_rented(data, **rented):
    return {**data, "rented": {**data["rented"], **rented}}


#: rented.engine Ollama, vLLM's setup under engine_setup with its own port; a profile of an
#: uncatalogued model (its build names no engine, so it runs rented.engine); and a configured host
#: holding the chat models, so a profile of them may be unticked.
CHAT_TAG = "chat:7b"
OLLAMA_POOL = {
    **POOL,
    "pool": {**POOL["pool"], "model_set": [BIG, PAINTER_MODEL, CHAT_TAG]},
    "hosts": [{"id": "desk", "kind": "local", "models": [BIG, CHAT_TAG],
               "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
    "rented": {
        **POOL["rented"], "engine": "ollama", "image": OLLAMA_IMAGE, "engine_port": 11500,
        "engine_setup": {"vllm": {"image": VLLM_IMAGE, "engine_port": 9000}},
        "model_profiles": {"chat-vllm": {BIG: BIG_FP4}, "small": {CHAT_TAG: CHAT_TAG}, "images": {PAINTER_MODEL: PAINTER}},
        "rent_profiles": ["chat-vllm", "small", "images"],
    },
}
#: The same without the profile of a build naming no engine, which switching rented.engine to vLLM
#: would hand to vLLM — a switch the file rightly refuses.
SWITCHABLE = {
    **OLLAMA_POOL,
    "pool": {**OLLAMA_POOL["pool"], "model_set": [BIG, PAINTER_MODEL]},
    "hosts": [],
    "rented": {**OLLAMA_POOL["rented"],
               "model_profiles": {k: v for k, v in OLLAMA_POOL["rented"]["model_profiles"].items() if k != "small"},
               "rent_profiles": ["chat-vllm", "images"]},
}


def test_the_status_says_each_profiles_engine_and_how_each_engines_machines_start(pool):
    supervisor, api, _, _ = pool
    engine = api.get("/pool/status").json()["engine"]
    assert {p["name"]: p["engine"] for p in engine["profiles"]} == {"chat-vllm": "vllm", "chat": "ollama", "images": "container"}
    assert {"ollama", "vllm", "container"} <= set(engine["rentable"])
    assert not {"openai-api", "anthropic-api", "whisper-cpp"} & set(engine["rentable"]), "no rented machine runs these"
    assert list(engine["setups"]) == ["vllm", "ollama"], "rented.engine's first; a container build carries its own"
    assert engine["setups"]["vllm"]["default"] and engine["setups"]["vllm"]["image"] == VLLM_IMAGE
    assert engine["setups"]["ollama"]["image"] == OLLAMA_IMAGE and not engine["setups"]["ollama"]["default"]
    assert engine["setups"]["ollama"]["port"] == 11434 and engine["setups"]["vllm"]["port"] == 8000
    # The fields older consoles read are rented.engine's, as before.
    assert engine["rented"] == "vllm" and engine["image"] == VLLM_IMAGE
    painter = next(v for v in engine["pool_variants"] if v["tag"] == PAINTER)
    assert painter["weights"] == {"hub": "org/painter-weights", "include": ["unet/*", "vae/*"]} and painter["marked"]
    images = api.get("/pool/status").json()["renting"]["images_by_engine"]
    assert list(images) == ["vllm", "ollama"] and images["ollama"]["pinned"] == [OLLAMA_IMAGE]


def save(api, **body):
    return api.patch("/pool/config/engine", json={"rented_engine": "vllm", **body})


def test_another_engines_setup_is_written_under_engine_setup(pool):
    supervisor, api, path, _ = pool
    answer = save(api, engine_setup={"ollama": {"image": "ollama/ollama:0.40.16", "engine_start": "  ollama serve  "}})
    assert answer.status_code == 200, answer.text
    written = yaml.safe_load(path.read_text())["rented"]
    assert written["engine_setup"] == {"ollama": {"image": "ollama/ollama:0.40.16", "engine_start": "ollama serve"}}
    assert written["image"] == VLLM_IMAGE, "rented.engine's own setup is untouched"
    assert supervisor.config.rented_setup("ollama").image == "ollama/ollama:0.40.16"


def test_a_setup_for_rented_engine_or_an_option_its_engine_lacks_is_refused(pool):
    _, api, path, _ = pool
    before = path.read_text()
    twice = save(api, engine_setup={"vllm": {"image": VLLM_IMAGE}})
    assert twice.status_code == 400 and "top-level" in twice.json()["detail"]
    option = save(api, engine_setup={"ollama": {"engine_options": ["no_such_option"]}})
    assert option.status_code == 400 and "no option" in option.json()["detail"]
    unknown = save(api, engine_setup={"nonsense": {}})
    assert unknown.status_code == 400 and unknown.json()["error"] == "bad_engine"
    assert path.read_text() == before


def test_switching_rented_engine_moves_each_engines_setup_in_one_write(pool):
    """Known from stage 1: an engine said both as rented.engine and under engine_setup is refused.
    A switch moves the new engine's setup to the top level and the old one's under its name."""
    supervisor, api, path, _ = pool
    answer = api.patch("/pool/config/engine", json={"rented_engine": "ollama"})
    assert answer.status_code == 200, answer.text
    written = yaml.safe_load(path.read_text())["rented"]
    assert written["engine"] == "ollama" and written["image"] == OLLAMA_IMAGE
    assert written["engine_setup"] == {"vllm": {"image": VLLM_IMAGE}}
    assert supervisor.config.rented_setup("vllm").image == VLLM_IMAGE
    assert supervisor.config.rented_image("ollama") == OLLAMA_IMAGE
    # And back: each engine keeps its own image.
    assert api.patch("/pool/config/engine", json={"rented_engine": "vllm"}).status_code == 200
    written = yaml.safe_load(path.read_text())["rented"]
    assert written["image"] == VLLM_IMAGE and written["engine_setup"] == {"ollama": {"image": OLLAMA_IMAGE}}


def test_a_switch_moves_every_field_of_both_setups_ports_included(make_pool):
    """From review: the old top-level port was cleared on a switch. Every field moves intact."""
    supervisor, api, path, _ = make_pool(SWITCHABLE)
    refused = make_pool(OLLAMA_POOL)[1].patch("/pool/config/engine", json={"rented_engine": "vllm"})
    assert refused.status_code == 400 and "chat:7b" in refused.text, "a switch that hands a build to an engine that cannot fetch it"
    assert api.patch("/pool/config/engine", json={"rented_engine": "vllm"}).status_code == 200
    written = yaml.safe_load(path.read_text())["rented"]
    assert (written["engine"], written["image"], written["engine_port"]) == ("vllm", VLLM_IMAGE, 9000)
    assert written["engine_setup"] == {"ollama": {"image": OLLAMA_IMAGE, "engine_port": 11500}}
    assert supervisor.config.engine_port("ollama") == 11500 and supervisor.config.engine_port("vllm") == 9000


def test_a_change_to_one_engines_setup_keeps_what_the_file_says_about_another(make_pool):
    """engine_setup is written engine by engine: a comment inside an engine left alone survives."""
    data = with_rented(POOL, engine_setup={"ollama": {"image": OLLAMA_IMAGE}, "onnx": {"engine_port": 8190}})
    supervisor, api, path, _ = make_pool(data, lambda t: t.replace("    onnx:\n", "    onnx:\n      # the operator's note\n"))
    assert "# the operator's note" in path.read_text()
    answer = save(api, engine_setup={"ollama": {"image": "ollama/ollama:0.40.16"}, "onnx": {"engine_port": 8190}})
    assert answer.status_code == 200, answer.text
    assert "# the operator's note" in path.read_text()
    assert supervisor.config.rented_setup("ollama").image == "ollama/ollama:0.40.16"


def test_the_plan_says_each_engines_setup_change(pool):
    supervisor, api, path, _ = pool
    text = path.read_text().replace(f"image: {OLLAMA_IMAGE}", "image: ollama/ollama:0.40.16\n      engine_port: 11500")
    changes = api.post("/pool/config/plan", json={"text": text}).json()["changes"]
    said = [c["detail"] for c in changes if c["kind"] == "engine_setup"]
    assert said == ["ollama's rented machines: its image changes from ollama/ollama:0.40.15 to ollama/ollama:0.40.16; "
                    "its port becomes 11500; it applies to hosts rented from now on"]


def test_each_engines_setup_sent_as_it_is_leaves_the_file_as_it_is(pool):
    """What the console sends on a save that changed nothing — every engine's setup as the status
    gave it — writes nothing new."""
    supervisor, api, path, _ = pool
    before = yaml.safe_load(path.read_text())
    answer = save(api, engine_setup={"ollama": {"image": OLLAMA_IMAGE}}, image=VLLM_IMAGE)
    assert answer.status_code == 200, answer.text
    assert yaml.safe_load(path.read_text()) == before


# --- the screen ---

MIXED_HELPERS = r"""
window.__setupTabs = () => [...document.querySelectorAll(".machine-setup .setup-tabs button")].map((b) => b.textContent);
window.__card = (name) => [...__editor().querySelectorAll(".profile")].find((p) => p.querySelector("input.profile-name").value === name);
true;
"""


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_profiles_screen_shows_a_mixed_pool_and_refuses_a_variant_of_another_engine(pool):
    supervisor, api, path, url = pool
    with open_page(f"{url}/ui/#rented/engine") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.js(MIXED_HELPERS)
        page.until("!!__editor()", within=30, what="the Profiles tab")

        cards = {c: page.js(f"__card({json.dumps(c)}).innerText").replace("\n", " ") for c in ("chat-vllm", "chat", "images")}
        assert "runs vllm" in cards["chat-vllm"] and "runs ollama" in cards["chat"] and "runs container" in cards["images"]
        assert PAINTER in cards["images"] and "org/painter-weights" in cards["images"], "a container profile shows its image and weights"

        # One Machine setup tab per engine a ticked profile runs; the container has none.
        assert page.js("__setupTabs()") == ["vllm", "ollama"]
        page.js("[...document.querySelectorAll('.machine-setup .setup-tabs button')].find((b) => b.textContent === 'ollama').click(); true")
        assert page.js("document.querySelector('.machine-setup input[type=text]').value") == OLLAMA_IMAGE

        # A variant of another engine in a profile of several that holds one engine's is refused.
        # (Another variant of the same model replaces it, and the profile takes its engine.)
        page.js("const c = __card('chat'); const r = [...c.querySelectorAll('input[type=radio]')]"
                ".find((x) => x.parentElement.textContent === 'several models'); r.checked = true; r.dispatchEvent(new Event('change')); true")
        page.js("__click('+ Add a model…', __card('chat'))")
        rows = page.js("__poolRows()")
        assert [BIG, BIG_FP4] in rows, "the finder offers every rentable engine's variants"
        page.js(f"""const t = __section("In the pool").nextElementSibling;
            const tr = [...t.querySelectorAll(":scope > tbody > tr")].find((tr) => tr.querySelectorAll("td")[1].textContent === {json.dumps(PAINTER)});
            const b = tr.querySelectorAll("button"); b[b.length - 1].click(); true""")
        assert "split it into two profiles" in page.js("__editing().textContent")
        assert page.js("__held(__card('chat'))") == [[BIG, BIG]], "nothing added"

        # Saved untouched, the file keeps every engine's setup and each profile's builds.
        page.js("__click('Close', __editing()); __click('Save to configuration')")
        page.until("__confirmPlan() || __note().includes('not saved')", within=30, what="the plan")
        page.until("__note().includes(' saved ·') || __note().includes('not saved')", within=30, what="the save")
        assert " saved ·" in page.js("__note()"), page.js("__note()")
    written = yaml.safe_load(path.read_text())["rented"]
    assert written["engine"] == "vllm" and written["image"] == VLLM_IMAGE
    assert written["engine_setup"] == {"ollama": {"image": OLLAMA_IMAGE}}
    assert written["model_profiles"] == {"chat-vllm": {BIG: BIG_FP4}, "chat": {BIG: BIG}, "images": {PAINTER_MODEL: PAINTER}}


def _open(page, url):
    page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
    page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
            "document.getElementById('key-form').requestSubmit(); true")
    page.js(HELPERS)
    page.js(MIXED_HELPERS)
    page.until("!!__editor()", within=30, what="the Profiles tab")


def _saved(page):
    page.js("__click('Save to configuration')")
    page.until("__confirmPlan() || __note().includes('not saved')", within=30, what="the plan")
    page.until("__note().includes(' saved ·') || __note().includes('not saved')", within=30, what="the save")
    return page.js("__note()")


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_a_save_of_an_untouched_pool_keeps_every_engines_setup(make_pool):
    """From review: a save dropped an engine's port and a vLLM entry's single image."""
    supervisor, api, path, url = make_pool(OLLAMA_POOL)
    before = yaml.safe_load(path.read_text())
    with open_page(f"{url}/ui/#rented/engine") as page:
        _open(page, url)
        assert " saved ·" in _saved(page)
    assert yaml.safe_load(path.read_text()) == before


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_operator_switches_rented_engine_and_each_setup_moves_whole(make_pool):
    supervisor, api, path, url = make_pool(SWITCHABLE)
    with open_page(f"{url}/ui/#rented/engine") as page:
        _open(page, url)
        page.js("const s = __editor().querySelector('.default-engine select'); s.value = 'vllm'; s.dispatchEvent(new Event('change')); true")
        assert " saved ·" in _saved(page)
    written = yaml.safe_load(path.read_text())["rented"]
    assert (written["engine"], written["image"], written["engine_port"]) == ("vllm", VLLM_IMAGE, 9000)
    assert written["engine_setup"] == {"ollama": {"image": OLLAMA_IMAGE, "engine_port": 11500}}


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_ticking_only_a_container_profile_leaves_rented_engine_alone(make_pool):
    """From review: the console derived rented.engine from the ticked profiles — so an unticked
    profile of a build naming no engine changed meaning, and no-profile workloads moved."""
    supervisor, api, path, url = make_pool(OLLAMA_POOL)
    with open_page(f"{url}/ui/#rented/engine") as page:
        _open(page, url)
        for name in ("chat-vllm", "small"):
            page.js(f"{{const b = __card({json.dumps(name)}).querySelector('input[type=checkbox]'); b.checked = false; b.dispatchEvent(new Event('change'));}} true")
        assert "none to make" in page.js("document.querySelector('.machine-setup').textContent")
        note = _saved(page)
        assert " saved ·" in note, note
    written = yaml.safe_load(path.read_text())["rented"]
    assert written["engine"] == "ollama" and written["rent_profiles"] == ["images"]
    assert supervisor.config.profile_engine("small") == "ollama"


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_a_build_naming_no_engine_holds_its_profile_to_engines_that_fetch_it(make_pool):
    """From review: a profile holding an Ollama tag that names no engine accepted a vLLM variant,
    then the save was refused. The finder holds it to the file's rule, from what the server says."""
    supervisor, api, path, url = make_pool(OLLAMA_POOL)
    with open_page(f"{url}/ui/#rented/engine") as page:
        _open(page, url)
        engine = page.js("JSON.stringify(engineEdit.status.engine.offers.vllm.fetch_pattern)")
        assert engine and "/" in json.loads(engine), "the server says what vLLM fetches"
        page.js("{const c = __card('small'); const r = [...c.querySelectorAll('input[type=radio]')]"
                ".find((x) => x.parentElement.textContent === 'several models'); r.checked = true; r.dispatchEvent(new Event('change'));} true")
        page.js("__click('+ Add a model…', __card('small'))")
        page.js(f"""{{const t = __section("In the pool").nextElementSibling;
            const tr = [...t.querySelectorAll(":scope > tbody > tr")].find((tr) => tr.querySelectorAll("td")[1].textContent === {json.dumps(BIG_FP4)});
            const b = tr.querySelectorAll("button"); b[b.length - 1].click();}} true""")
        said = page.js("__editing().textContent")
        assert f'"{CHAT_TAG}" names no engine' in said and "cannot fetch it as written" in said
        assert page.js("__held(__card('small'))") == [[CHAT_TAG, CHAT_TAG]], "nothing added"
        # A build of an engine that fetches it as written is taken: Ollama's own build of the model.
        page.js(f"""{{const t = __section("In the pool").nextElementSibling;
            const tr = [...t.querySelectorAll(":scope > tbody > tr")].find((tr) => tr.querySelectorAll("td")[1].textContent === {json.dumps(BIG)});
            const b = tr.querySelectorAll("button"); b[b.length - 1].click();}} true""")
        assert page.js("__held(__card('small'))") == [[CHAT_TAG, CHAT_TAG], [BIG, BIG]]


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_a_profile_of_one_model_is_offered_every_source(make_pool):
    supervisor, api, path, url = make_pool(OLLAMA_POOL)
    with open_page(f"{url}/ui/#rented/engine") as page:
        _open(page, url)
        page.js("__click('Replace the model…', __card('images'))")
        text = page.js("__editing().textContent")
        assert "on the model hub and in Ollama's library" in text, "a container profile of one model is not held to its engine"
        assert [BIG, BIG_FP4] in page.js("__poolRows()") and [BIG, BIG] in page.js("__poolRows()")


def test_the_plan_says_which_image_changed_and_how(make_pool):
    """From review: an image's least driver changed and the plan said "its images changes from A to A"."""
    data = with_rented(POOL, engine_setup={"ollama": {"images": [{"image": OLLAMA_IMAGE, "min_driver": "550"}]}})
    supervisor, api, path, _ = make_pool(data)
    text = path.read_text().replace("min_driver: '550'", "min_driver: '580'").replace('min_driver: "550"', 'min_driver: "580"')
    assert "580" in text
    said = [c["detail"] for c in api.post("/pool/config/plan", json={"text": text}).json()["changes"] if c["kind"] == "engine_setup"]
    assert said == [f"ollama's rented machines: image {OLLAMA_IMAGE}'s least driver changes from 550 to 580; "
                    "it applies to hosts rented from now on"]


def test_each_engines_fetch_hint_is_said_alike_by_the_file_and_the_console(pool):
    """whisper.cpp's builds are one .bin file of a hub repository, not a repository."""
    supervisor, api, _, _ = pool
    offers = api.get("/pool/status").json()["engine"]["offers"]
    assert offers["whisper-cpp"]["fetch_hint"] == supervisor.config._fetch_hint("whisper-cpp")
    assert "owner/repo/file.bin" in offers["whisper-cpp"]["fetch_hint"]
    assert offers["vllm"]["fetch_hint"] == supervisor.config._fetch_hint("vllm")


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_default_engine_warns_of_builds_it_cannot_fetch_and_a_profile_of_one_is_held_to_it(make_pool):
    """From review: choosing an engine for builds that name none said nothing until the save was
    refused; and a profile of one model took such a build the engine cannot fetch."""
    supervisor, api, path, url = make_pool(OLLAMA_POOL)
    with open_page(f"{url}/ui/#rented/engine") as page:
        _open(page, url)
        assert not page.js("!!__editor().querySelector('.default-engine-warning')")
        page.js("{const s = __editor().querySelector('.default-engine select'); s.value = 'vllm'; s.dispatchEvent(new Event('change'));} true")
        warning = page.js("__editor().querySelector('.default-engine-warning').textContent")
        assert f'"{CHAT_TAG}" in small' in warning and "cannot fetch" in warning
        page.js("__click('Replace the model…', __card('images'))")
        page.js(f"""{{const t = __section("In the pool").nextElementSibling;
            const tr = [...t.querySelectorAll(":scope > tbody > tr")].find((tr) => tr.querySelectorAll("td")[1].textContent === {json.dumps(CHAT_TAG)});
            const b = tr.querySelectorAll("button"); b[b.length - 1].click();}} true""")
        assert "cannot fetch it as written" in page.js("__editing().textContent")
        assert page.js("__held(__card('images'))") == [[PAINTER_MODEL, PAINTER]], "nothing replaced"
