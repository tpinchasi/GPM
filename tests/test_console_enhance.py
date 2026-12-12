"""The console's "Try a model" for an enhancement build (S29 (c); docs/spec/console-and-control-api.md).

Against the real router, control API and the agent's real PyTorch server with an enhancement build of
a stand-in network (through `test_local_enhance`'s pool), driven in a real headless browser where one
is installed. No model, no GPU, no network beyond loopback.
"""

import base64
import json

import httpx
import pytest
from fakes.browser import a_browser, open_page
from fakes.harness import APP_KEY
from gpm_server.config import TryModelsConfig
from test_console_speech import HELPERS
from test_enhance_engine import wav
from test_local_enhance import ADMIN_KEY, pool, written  # noqa: F401 - the fixtures

needs_a_browser = pytest.mark.skipif(a_browser() is None, reason="no browser here; CI has one")


def test_status_says_an_enhancement_build_serves_enhance_alone(pool):  # noqa: F811
    with httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30) as admin:
        status = admin.get("/pool/status").json()
    (build,) = status["catalog"]["clean"]
    assert build["kinds"] == ["enhance"]


@needs_a_browser
@pytest.mark.timeout(240)
def test_a_recording_is_cleaned_from_the_page_with_the_app_key_and_played_with_a_download(pool):  # noqa: F811
    pool.config.console.try_models = TryModelsConfig(router_url=pool.url, console_origins=[pool.control_url])
    recording = base64.b64encode(wav(1.0, 16_000, 2)).decode()
    with open_page(f"{pool.control_url}/ui/#try") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.until("location.hash === '#try' && !!document.querySelector('#screen h1')", within=30, what="try")
        page.js("__set('Model', 'clean', 'change')")
        page.until("!!__field('A recording (WAV, FLAC or MP3)')", what="the enhancement form")
        assert page.js("[...__field('Format').options].map((o) => o.value).join()") == "wav,flac,mp3,opus"
        page.js(f"const bytes = Uint8Array.from(atob({json.dumps(recording)}), (c) => c.charCodeAt(0));"
                "const chosen = new DataTransfer(); chosen.items.add(new File([bytes], 'note.wav', { type: 'audio/wav' }));"
                "__field('A recording (WAV, FLAC or MP3)').files = chosen.files;"
                f"__set('App key', {json.dumps(APP_KEY)}); __send()")
        page.until("!!__answer().querySelector('h2')", within=60, what="the answer")
        assert page.js("__answer().querySelector('h2').textContent") == "Answered", page.js("__answer().textContent")
        assert page.js("__answer().querySelector('audio').src.startsWith('blob:')")
        link = page.js("(() => { const a = __answer().querySelector('a.try-download'); return [a.download, a.href.slice(0, 5)]; })()")
        assert link == ["cleaned.wav", "blob:"]
        assert pool.machine.network.calls[-1]["rate"] == 16_000 and len(pool.machine.network.calls) == 2
