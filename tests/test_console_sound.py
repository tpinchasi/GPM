"""The console's sound (S29 stage 1): "Try a model" for a sound build (docs/spec/console-and-control-api.md).

Against the real router, control API and the agent's real PyTorch server with a sound build of a
stand-in pipeline (through `test_local_sound`'s pool), driven in a real headless browser where one
is installed. No model, no GPU, no network beyond loopback.
"""

import json

import httpx
import pytest
from fakes.browser import a_browser, open_page
from fakes.harness import APP_KEY
from gpm_server.config import TryModelsConfig
from test_console_speech import HELPERS
from test_local_sound import ADMIN_KEY, pool, written  # noqa: F401 - the fixtures

needs_a_browser = pytest.mark.skipif(a_browser() is None, reason="no browser here; CI has one")


def test_status_says_a_sound_build_serves_sound_alone(pool):  # noqa: F811
    with httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30) as admin:
        status = admin.get("/pool/status").json()
    (build,) = status["catalog"]["noise"]
    assert build["kinds"] == ["sound"]


@needs_a_browser
@pytest.mark.timeout(240)
def test_a_sound_is_asked_from_the_page_with_the_app_key_and_played_with_a_download(pool):  # noqa: F811
    pool.config.console.try_models = TryModelsConfig(router_url=pool.url, console_origins=[pool.control_url])
    with open_page(f"{pool.control_url}/ui/#try") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.until("location.hash === '#try' && !!document.querySelector('#screen h1')", within=30, what="try")
        page.until("!!__field('What to hear')", what="the sound form")
        assert page.js("[...__field('Format').options].map((o) => o.value).join()") == "wav,flac,mp3,opus"
        page.js(f"window.__bodies = []; const real = window.fetch; const router = {json.dumps(pool.url)};"
                "window.fetch = (url, init) => { if (String(url).startsWith(router) && init.body) __bodies.push(JSON.parse(init.body));"
                " return real(url, init); }; true")
        page.js(f"__set('App key', {json.dumps(APP_KEY)}); __set('What to hear', 'rain on a tin roof');"
                "__set('Seconds (optional)', '2'); __send()")
        page.until("!!__answer().querySelector('h2')", within=60, what="the answer")
        assert page.js("__answer().querySelector('h2').textContent") == "Answered", page.js("__answer().textContent")
        assert page.js("__answer().querySelector('audio').src.startsWith('blob:')")
        link = page.js("(() => { const a = __answer().querySelector('a.try-download'); return [a.download, a.href.slice(0, 5)]; })()")
        assert link == ["sound.wav", "blob:"]
        assert page.js("__bodies[0]") == {"model": "noise", "prompt": "rain on a tin roof", "response_format": "wav",
                                          "seconds": 2}
        assert pool.machine.pipeline.calls[-1]["seconds"] == 2.0
