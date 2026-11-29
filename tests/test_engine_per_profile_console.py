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


@pytest.fixture
def pool(tmp_path):
    path = tmp_path / "pool.yaml"
    path.write_text(yaml.dump({**POOL, "request_log": str(tmp_path / "gpm.sqlite3")}, Dumper=_Indented, sort_keys=False))
    loop, database = BackgroundLoop(), Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(load_config(path), database, config_path=str(path))
    server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
    api = httpx.Client(base_url=server.base_url, timeout=30, headers={"Authorization": f"Bearer {ADMIN_KEY}"})
    try:
        yield supervisor, api, path, server.base_url
    finally:
        api.close()
        server.stop()
        loop.stop()
        database.close()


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
        page.until("__note().includes(' saved ·') || __note().includes('not saved')", within=30, what="the save")
        assert " saved ·" in page.js("__note()"), page.js("__note()")
    written = yaml.safe_load(path.read_text())["rented"]
    assert written["engine"] == "vllm" and written["image"] == VLLM_IMAGE
    assert written["engine_setup"] == {"ollama": {"image": OLLAMA_IMAGE}}
    assert written["model_profiles"] == {"chat-vllm": {BIG: BIG_FP4}, "chat": {BIG: BIG}, "images": {PAINTER_MODEL: PAINTER}}
