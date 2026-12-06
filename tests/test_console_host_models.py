"""Models on this machine, clicked in a real browser (D260).

The API behind the panel is covered in test_host_models.py; this proves the panel draws, that
"Add a model…" opens its dialog and adds a catalog model after showing the plan, that a model is
taken off again, and that residency is toggled, the machine's and one model's — each written to the file. Skipped where no
browser is installed.
"""

import json

import pytest
import yaml
from fakes.browser import a_browser, open_page
from test_host_models import ADMIN_KEY, pool_file, serve

pytestmark = pytest.mark.skipif(a_browser() is None, reason="no browser here")

HELPERS = r"""
window.__panel = (id) => document.querySelector(`[data-machine-models="${id}"]`);
window.__inPanel = (id, text) => [...(__panel(id) || document.createElement("div")).querySelectorAll("button")].find((b) => b.textContent === text);
window.__rowOf = (id, model) => [...(__panel(id) || document.createElement("div")).querySelectorAll("tbody tr")].find((tr) => tr.children[0].textContent === model);
window.__dialogButton = (model) => {
  const d = document.getElementById("host-models-dialog");
  const row = d && [...d.querySelectorAll("tbody tr")].find((tr) => tr.children[0].textContent === model);
  return row && [...row.querySelectorAll("button")].find((b) => b.textContent === "Add");
};
window.__confirm = () => document.getElementById("confirm-ok").click();
true;
"""


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setenv("GPM_TEST_HOSTED_KEY", "not-a-real-key")
    supervisor, server, loop, database, path = serve(tmp_path, pool_file())
    try:
        yield supervisor, server.base_url, path
    finally:
        server.stop()
        loop.stop()
        database.close()


def hosts_in(path):
    return {h["id"]: h for h in yaml.safe_load(path.read_text())["hosts"]}


@pytest.mark.timeout(240)
def test_a_model_is_added_from_the_catalog_taken_off_and_residency_toggled(served):
    supervisor, url, path = served
    with open_page(f"{url}/ui/#hosts") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.until("!!__rowOf('laptop', 'chat-small')", within=30, what="the laptop's models")
        assert "chat-small:8b" in page.js("__rowOf('laptop', 'chat-small').textContent")
        assert page.js("!!__panel('gpu-box') && !__panel('provider')"), "a panel per machine, none for a hosted API"
        assert page.js("!!document.querySelector('[data-machine-models=\"laptop\"]').textContent.includes('Pinned:')")

        # Added from the catalog: the dialog, then the plan, then the file.
        page.js("__inPanel('laptop', 'Add a model…').click(); true")
        page.until("!!__dialogButton('big-chat')", what="the catalog's models in the dialog")
        told = page.js("document.getElementById('host-models-dialog').textContent")
        assert "embedder" in told and "provider-chat" not in told, told
        page.js("__dialogButton('big-chat').click(); true")
        page.until("document.getElementById('confirm-dialog').open", within=30, what="the plan")
        plan = page.js("document.getElementById('confirm-body').textContent")
        assert "Saving it will:" in plan and "big-chat" in plan, plan
        page.js("__confirm(); true")
        page.until("!!__rowOf('laptop', 'big-chat')", within=30, what="the model on the laptop")
        assert hosts_in(path)["laptop"]["models"] == ["chat-small", "big-chat"]
        assert page.js("!(document.getElementById('host-models-dialog') || {}).open")

        # Taken off again.
        page.js("[...__rowOf('laptop', 'big-chat').querySelectorAll('button')].find((b) => b.textContent === 'Take off').click(); true")
        page.until("document.getElementById('confirm-dialog').open", within=30, what="the plan to take it off")
        page.js("__confirm(); true")
        page.until("!__rowOf('laptop', 'big-chat')", within=30, what="the model gone from the panel")
        assert hosts_in(path)["laptop"]["models"] == ["chat-small"]

        # Residency.
        page.js("__inPanel('laptop', 'Make it on demand').click(); true")
        page.until("document.getElementById('confirm-dialog').open", within=30, what="the residency plan")
        assert "on-demand" in page.js("document.getElementById('confirm-body').textContent")
        page.js("__confirm(); true")
        page.until("!!__inPanel('laptop', 'Make it pinned')", within=30, what="the laptop on demand")
        assert hosts_in(path)["laptop"]["residency"] == "on_demand"

        # One model pinned on its own, the machine left on demand (D278).
        held = "__rowOf('laptop', 'chat-small').querySelector('[data-model-residency]')"
        page.until(f"{held}.textContent.startsWith('on demand · as the machine')", within=30, what="the model as the machine")
        page.js(f"[...{held}.querySelectorAll('button')].find((b) => b.textContent === 'Pin it').click(); true")
        page.until("document.getElementById('confirm-dialog').open", within=30, what="the model's residency plan")
        assert "chat-small" in page.js("document.getElementById('confirm-body').textContent")
        page.js("__confirm(); true")
        page.until(f"{held}.textContent.startsWith('pinned') && !!__inPanel('laptop', 'Hold on demand')",
                   within=30, what="the model pinned")
    assert hosts_in(path)["laptop"]["models"] == [{"name": "chat-small", "residency": "pinned"}]
    assert hosts_in(path)["laptop"]["residency"] == "on_demand"


@pytest.mark.timeout(240)
def test_a_model_found_in_the_library_is_added_with_its_build(served, monkeypatch):
    """The search asks the hub live and reads the library from the directory's cache: both stood in
    for here, so nothing leaves the machine."""
    supervisor, url, path = served
    from gpm_server.supervisor import control

    async def no_hub(term):
        return []

    monkeypatch.setattr(supervisor.directory, "search_hub", no_hub)
    monkeypatch.setattr(control, "read_directory", lambda *a, **k: {
        "refreshed": {"ollama": 1.0},
        "models": [{"name": "coder", "capabilities": ["tools"], "description": "writes code",
                    "tags": [{"name": "coder:14b", "size_gb": 9.0, "runtime": "gguf"},
                             {"name": "coder:480b-cloud", "size_gb": None, "runtime": "cloud"}]}]})
    with open_page(f"{url}/ui/#hosts") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.until("!!__inPanel('laptop', 'Add a model…')", within=30, what="the laptop's panel")
        page.js("__inPanel('laptop', 'Add a model…').click(); true")
        page.until("!!document.querySelector('#host-models-dialog input[type=search]')", what="the search box")
        page.js("const box = document.querySelector('#host-models-dialog input[type=search]');"
                "box.value = 'coder'; box.dispatchEvent(new Event('input'));"
                "[...document.querySelectorAll('#host-models-dialog button')].find((b) => b.textContent === 'Search').click(); true")
        page.until("!!__dialogButton('coder:14b')", within=30, what="the library's result")
        assert page.js("!__dialogButton('coder:480b-cloud')"), "a cloud tag is never offered"
        page.js("__dialogButton('coder:14b').click(); true")
        page.until("document.getElementById('confirm-dialog').open", within=30, what="the plan")
        page.js("__confirm(); true")
        page.until("!!__rowOf('laptop', 'coder:14b')", within=30, what="the model on the laptop")
    file = yaml.safe_load(path.read_text())
    assert file["catalog"]["coder:14b"] == {"variants": [{"tag": "coder:14b", "engine": "ollama", "size_gb": 9.0}]}
    assert "coder:14b" in file["pool"]["model_set"]
    assert hosts_in(path)["laptop"]["models"] == ["chat-small", "coder:14b"]
