"""The console's speech (S24 stage 6): "Try a model" for a speech build, and the operator's Voices
screen (docs/spec/console-and-control-api.md).

Against the real router, control API and the agent's real PyTorch server with a speech build of
stand-ins (`fakes.speech`, through `test_local_speech`'s pool), driven in a real headless browser
where one is installed. No model, no GPU, no network beyond loopback.
"""

import json

import httpx
import pytest
from fakes.browser import a_browser, open_page
from fakes.harness import APP_KEY
from gpm_agent import pytorch_server
from gpm_server.config import TryModelsConfig
from test_console import client, console  # noqa: F401 - the fixture
from test_local_speech import ADMIN_KEY, named_key, pool, register, written  # noqa: F401 - the fixtures

needs_a_browser = pytest.mark.skipif(a_browser() is None, reason="no browser here; CI has one")

HELPERS = r"""
window.__field = (label) => {
  const found = [...document.querySelectorAll('#screen label.field')].find((l) => l.querySelector('span')?.textContent === label);
  return found && found.querySelector('input, select, textarea');
};
window.__set = (label, value, event = 'input') => { const f = __field(label); f.value = value; f.dispatchEvent(new Event(event)); return true; };
window.__button = (text) => [...document.querySelectorAll('#screen button')].find((b) => b.textContent === text);
window.__send = () => { document.querySelector('.try-answer').replaceChildren(); __button('Send').click(); return true; };
window.__answer = () => document.querySelector('.try-answer');
window.__row = (id) => document.querySelector(`tr[data-voice="${id}"]`);
true;
"""


def signed_in(page, screen):
    page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
    page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
            "document.getElementById('key-form').requestSubmit(); true")
    page.js(HELPERS)
    page.until(f"location.hash === '#{screen}' && !!document.querySelector('#screen h1')", within=30, what=screen)


# --- what the status tells the page ---

@pytest.mark.parametrize("pool", [{"hosted": True}], indirect=True)
def test_status_names_each_speech_builds_voices_and_whether_voices_are_on(pool):  # noqa: F811
    with httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30) as admin:
        status = admin.get("/pool/status").json()
    (local,) = status["catalog"]["voice"]
    (hosted,) = status["catalog"]["far-voice"]
    assert local["engine"] == "pytorch" and local["kinds"] == ["speech"]
    assert local["voices"] == ["default"], "the build's task packages name its voices"
    assert hosted["engine"] == "openai-api" and {"alloy", "cedar"} <= set(hosted["voices"])
    assert status["voices"] == {"enabled": True, "shared": True, "workloads": []}


def test_a_build_that_does_not_speak_names_no_voices(console):  # noqa: F811
    _, url, _, _ = console
    with client(url) as admin:
        status = admin.get("/pool/status").json()
    assert all(build["voices"] is None for builds in status["catalog"].values() for build in builds)
    assert status["voices"] == {"enabled": False, "shared": False, "workloads": []}


# --- Try a model speaks ---

@needs_a_browser
@pytest.mark.timeout(240)
def test_speech_is_asked_from_the_page_with_the_app_key_and_played_with_a_download(pool, monkeypatch):  # noqa: F811
    """A built-in voice, a format and a speed; then a voice the key registered, found with that key;
    then a refusal, shown as the pool's name for it and its words."""
    stretched = []
    monkeypatch.setattr(pytorch_server, "stretch", lambda samples, speed: stretched.append(speed) or samples)
    # The console's page on the control API's address, the router on its own: as a pool on two
    # loopback listeners has them.
    pool.config.console.try_models = TryModelsConfig(router_url=pool.url, console_origins=[pool.control_url])
    voice = register(pool, transcript="Good evening.")
    with open_page(f"{pool.control_url}/ui/#try") as page:
        signed_in(page, "try")
        page.until("!!__field('What to say')", what="the speech form")
        assert page.js("__field('Voice').value") == "default", "the build's own voice, named"
        assert page.js("[...__field('Format').options].map((o) => o.value).join()") == "mp3,opus,wav,flac"
        page.js(f"window.__bodies = []; const real = window.fetch; const router = {json.dumps(pool.url)};"
                "window.fetch = (url, init) => { if (String(url).startsWith(router) && init.body) __bodies.push(JSON.parse(init.body));"
                " return real(url, init); }; true")
        page.js(f"__set('App key', {json.dumps(APP_KEY)}); __set('What to say', 'Hello from the console');"
                "__set('Format', 'wav', 'change'); __set('Speed', '1.5'); __send()")
        page.until("!!__answer().querySelector('h2')", within=60, what="the answer")
        assert page.js("__answer().querySelector('h2').textContent") == "Answered", page.js("__answer().textContent")
        assert page.js("__answer().querySelector('audio').src.startsWith('blob:')")
        link = page.js("(() => { const a = __answer().querySelector('a.try-download'); return [a.download, a.href.slice(0, 5)]; })()")
        assert link == ["speech.wav", "blob:"]
        assert "audio/wav" in page.js("__answer().textContent")
        call = pool.machine.speaking.model.calls[-1]
        assert call["text"] == "Hello from the console" and call["sample"] is None
        assert stretched == [1.5]
        assert page.js("__bodies[0]") == {"model": "voice", "input": "Hello from the console", "response_format": "wav",
                                          "voice": "default", "speed": 1.5}

        # A voice this key registered: listed from the router with the typed key, then spoken in.
        page.js("__set('Voice from', 'registered', 'change'); __button(\"Find this key's voices\").click(); true")
        page.until(f"!!document.querySelector('#screen option[value=\"{voice}\"]')", what="the key's voice listed")
        assert "Narrator" in page.js(f"document.querySelector('#screen option[value=\"{voice}\"]').textContent")
        page.js(f"const s = document.querySelector('#screen option[value=\"{voice}\"]').parentElement;"
                f"s.value = {json.dumps(voice)}; s.dispatchEvent(new Event('change')); true")
        assert page.js("__field('Registered voice id').value") == voice
        page.js("__set('Speed', '1'); __send()")
        page.until("!!__answer().querySelector('h2')", within=60, what="the answer in the registered voice")
        assert page.js("__answer().querySelector('h2').textContent") == "Answered", page.js("__answer().textContent")
        call = pool.machine.speaking.model.calls[-1]
        assert call["sample"][:4] == b"RIFF" and call["sample_text"] == "Good evening."
        assert page.js("__bodies[1]") == {"model": "voice", "input": "Hello from the console", "response_format": "wav",
                                          "voice": {"id": voice}}, "a speed of 1 is not sent"

        # A refusal: one of OpenAI's voice names, which a build here does not speak in.
        page.js("__set('Voice from', 'built-in', 'change'); __set('Voice', 'alloy'); __send()")
        page.until("!!__answer().querySelector('h2')", within=60, what="the refusal")
        assert page.js("__answer().querySelector('h2').textContent") == "Refused"
        said = page.js("__answer().querySelector('.error').textContent")
        assert said.startswith("unsupported_feature: ") and "alloy" in said, said


@needs_a_browser
@pytest.mark.timeout(240)
def test_the_admin_key_is_never_sent_to_find_a_keys_voices(pool):  # noqa: F811
    pool.config.console.try_models = TryModelsConfig(router_url=pool.url, console_origins=[pool.control_url])
    with open_page(f"{pool.control_url}/ui/#try") as page:
        signed_in(page, "try")
        page.until("!!__field('What to say')", what="the speech form")
        page.js(f"__set('App key', {json.dumps(ADMIN_KEY)}); __set('Voice from', 'registered', 'change');"
                f"window.__asked = 0; const real = window.fetch; const router = {json.dumps(pool.url)};"
                "window.fetch = (...a) => { if (String(a[0]).startsWith(router)) __asked += 1; return real(...a); };"
                "__button(\"Find this key's voices\").click(); true")
        page.until("document.querySelector('#screen .error')?.textContent.includes('admin key')", what="the refusal")
        assert page.js("__asked") == 0


# --- the operator's Voices screen ---

@needs_a_browser
@pytest.mark.timeout(240)
def test_the_operator_lists_voices_without_their_names_and_removes_one(pool):  # noqa: F811
    mine = register(pool)
    shop = named_key(pool, "shop")
    theirs = register(pool, key=shop)
    with open_page(f"{pool.control_url}/ui/#voices") as page:
        signed_in(page, "voices")
        page.until(f"!!__row('{mine}') && !!__row('{theirs}')", what="both voices")
        screen = page.js("document.getElementById('screen').textContent")
        assert "Narrator" not in screen, "a voice's name is sealed under its key"
        assert "Registering is on for the shared pool's app keys." in screen and "2 voice(s) kept" in screen
        assert "Samples sent with speech requests are off (pool.voices.inline_samples)." in screen
        theirs_row = page.js(f"__row('{theirs}').textContent")
        assert "shop" in theirs_row and "attested" in theirs_row and "8.0 s" in theirs_row and "wav" in theirs_row
        assert "the configured app key" in page.js(f"__row('{mine}').textContent")
        assert page.js("document.querySelector('#nav a.active').textContent") == "Voices"

        page.js(f"[...__row('{theirs}').querySelectorAll('button')].find((b) => b.textContent === 'Remove').click(); true")
        page.until("document.getElementById('confirm-dialog').open", what="the confirmation")
        assert theirs in page.js("document.getElementById('confirm-title').textContent")
        page.js("document.getElementById('confirm-ok').click(); true")
        page.until(f"!__row('{theirs}') && !!__row('{mine}')", within=30, what="the voice gone from the list")

        page.js("document.querySelector('#screen input[type=checkbox]').click(); true")
        page.until(f"!!__row('{theirs}')", what="removed voices shown")
        assert "by the operator" in page.js(f"__row('{theirs}').textContent")
        assert not page.js(f"[...__row('{theirs}').querySelectorAll('button')].length"), "a removed voice cannot be removed again"
    (row,) = pool.database.query("SELECT deleted_why FROM voices WHERE voice_id = ?", (theirs,))
    assert row["deleted_why"] == "operator"
    with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {shop}"}, timeout=30) as app:
        assert app.get("/v1/audio/voices").json()["data"] == [], "gone for its app too"


@needs_a_browser
@pytest.mark.timeout(240)
def test_the_voices_screen_says_samples_sent_with_speech_are_on_and_counts_each_apps_today(pool):  # noqa: F811
    import base64

    from test_local_speech import printed_wav, speak

    pool.config.pool.voices.inline_samples = True
    voice = {"audio_sample": base64.b64encode(printed_wav()).decode(), "consent": True}
    assert speak(pool, voice=voice).status_code == 200
    assert speak(pool, key=named_key(pool, "shop"), voice=voice).status_code == 200
    with open_page(f"{pool.control_url}/ui/#voices") as page:
        signed_in(page, "voices")
        page.until("document.getElementById('screen').textContent.includes('Today:')", what="today's counts")
        screen = page.js("document.getElementById('screen').textContent")
        assert "Samples sent with speech requests are on for the shared pool's app keys, and kept nowhere" in screen
        assert "at most 500 a day (UTC)" in screen and "Today: the configured app key 1, shop 1." in screen


def test_the_voices_screen_reaches_only_the_control_api():
    from test_console import STATIC

    script = (STATIC / "app.js").read_text()
    screen = script[script.index("// --- voices apps registered (S24, D253 to D255) ---"):script.index("// --- try a model (D241) ---")]
    assert "fetch(" not in screen and "tryDraft" not in screen, "no app key, no router: the admin's calls alone"
    assert "innerHTML" not in screen and "html:" not in screen
