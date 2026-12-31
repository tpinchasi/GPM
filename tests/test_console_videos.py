"""The console's video jobs (S25 stage 7; D325): the operator's Videos screen — every
job and the clip store's use, over the control API with the admin key, never a prompt or a clip — and
"Try a model" making a clip as an app, with a typed app key, followed to its end and played.

Against the real router, job runner and control API, with the fake predict server standing in for a
`text-to-video` build (as test_video_jobs.py), driven in a real headless browser where one is
installed. No model, no GPU, no network beyond loopback.
"""

from __future__ import annotations

import json
import time

import httpx
import pytest
from fakes.browser import a_browser, open_page
from fakes.fake_predict_server import FAKE_CLIP
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_server.config import TryModelsConfig
from gpm_server.supervisor.control import create_control_app
from test_video_jobs import CLIPPER, OTHER_KEY, ClipAgent, fake, quick_retries, start, wait_for  # noqa: F401 - the fixture

ADMIN_KEY = "gpmx_video_admin"
needs_a_browser = pytest.mark.skipif(a_browser() is None, reason="no browser here; CI has one")


@pytest.fixture
def pool(monkeypatch):
    """A pool with a clip's build on one machine, its router and its control API on two loopback
    listeners, and "Try a model" pointed from the one to the other."""
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    with pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["clips", "llama"], catalog={"clips": {"variants": [CLIPPER]}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05, "max_attempts": 2}},
        host_overrides={"mac": {"models": ["clips"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
        extra_config={"auth": {"app_keys": [APP_KEY, OTHER_KEY], "admin_keys": [ADMIN_KEY]}},
    ) as harness:
        server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
        harness.control_url = server.base_url
        harness.config.console.try_models = TryModelsConfig(router_url=harness.url, console_origins=[server.base_url])
        harness.supervisor._agent_transport = ClipAgent().transport
        deadline = time.monotonic() + 20
        while not any(h.host_id == "mac" and h.state.value == "ready" for h in harness.state.hosts):
            if time.monotonic() > deadline:
                raise AssertionError("mac never ready")
            harness.reprobe()
            time.sleep(0.05)
        try:
            yield harness
        finally:
            fake(harness).video_gate.set()
            server.stop()


def admin(pool) -> httpx.Client:
    return httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30)


# --- the control API ---

def test_the_operator_reads_each_job_the_store_and_its_limits_never_what_was_asked(pool):
    job = start(pool, prompt="a secret prompt").json()
    assert wait_for(pool, job["id"])["status"] == "completed"
    with admin(pool) as control:
        listed = control.get("/pool/videos").json()
        status = control.get("/pool/status").json()
    (row,) = listed["jobs"]
    assert (row["id"], row["status"], row["model"], row["served_model"], row["host_id"]) == \
        (job["id"], "completed", "clips", "clipper", "mac")
    assert row["clip_bytes"] > len(FAKE_CLIP) and row["attempts"] == 1 and row["expires_at"] > row["finished_at"]
    assert listed["store"] == {"bytes": row["clip_bytes"], "max_bytes": 10_240_000_000}
    assert listed["settings"] == {"keep_s": 86400.0, "max_attempts": 2, "max_jobs_per_key": 4, "max_clips_per_key": 20,
                                  "max_jobs_per_workload": 50, "max_clips_per_workload": 50,
                                  "max_running": 8, "max_queued_s": 21600.0, "max_clip_mb": 100.0}
    assert "a secret prompt" not in json.dumps(listed) and "request" not in row and "public_key" not in row
    # What "Try a model" fills in and says for a clip: the pool's defaults, its most, how long one is kept.
    assert status["videos"] == {"default_seconds": 4, "default_size": "832x480", "max_seconds": 10, "max_side": 1920,
                                "keep_s": 86400.0}
    assert status["catalog"]["clips"][0]["kinds"] == ["predict", "video"]


# --- the Videos screen ---

HELPERS = r"""
window.__field = (label) => {
  const found = [...document.querySelectorAll('#screen label.field')].find((l) => l.querySelector('span')?.textContent === label);
  return found && found.querySelector('input, select, textarea');
};
window.__set = (label, value, event = 'input') => { const f = __field(label); f.value = value; f.dispatchEvent(new Event(event)); return true; };
window.__button = (text) => [...document.querySelectorAll('#screen button')].find((b) => b.textContent === text);
window.__answer = () => document.querySelector('.try-answer');
window.__row = (id) => document.querySelector(`tr[data-video="${id}"]`);
true;
"""


def signed_in(page, screen):
    page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
    page.js(f"document.getElementById('key-input').value = {json.dumps(ADMIN_KEY)};"
            "document.getElementById('key-form').requestSubmit(); true")
    page.js(HELPERS)
    page.until(f"location.hash === '#{screen}' && !!document.querySelector('#screen h1')", within=30, what=screen)


@needs_a_browser
@pytest.mark.timeout(240)
def test_the_videos_screen_shows_jobs_and_the_store_and_removes_a_running_one(pool):
    """A finished job with its clip's size and until when it is kept, one running with its progress —
    whose each is, never what it asked — and the running one removed: stopped on its machine."""
    done = start(pool, prompt="a secret prompt").json()
    assert wait_for(pool, done["id"])["status"] == "completed"
    fake(pool).video_gate.clear()  # the next job is held after its first step
    running = start(pool, key=OTHER_KEY, prompt="another secret").json()
    assert wait_for(pool, running["id"], statuses=("in_progress",), key=OTHER_KEY)["status"] == "in_progress"
    with open_page(f"{pool.control_url}/ui/#videos") as page:
        signed_in(page, "videos")
        page.until(f"!!__row('{done['id']}') && !!__row('{running['id']}')", what="both jobs")
        assert page.js("document.querySelector('#nav a.active').textContent") == "Videos"
        screen = page.js("document.getElementById('screen').textContent")
        assert "secret" not in screen, "what a job asked is never shown"
        assert "Jobs: 1 in progress, 1 completed." in screen and "of 10.2 GB" in screen
        assert "up to 2 times in all" in screen and "kept 24 h from when it finished" in screen and "at most 6 h for a machine" in screen
        finished = page.js(f"__row('{done['id']}').textContent")
        assert "completed" in finished and "the configured app key" in finished and "1 s · 480x832" in finished
        assert "KB" in finished and "1 of 2" in finished and "ran " in finished and "clipper" in finished
        busy = page.js(f"__row('{running['id']}').textContent")
        assert "in progress" in busy and "25%" in busy and "running " in busy, busy

        page.js(f"[...__row('{running['id']}').querySelectorAll('button')].find((b) => b.textContent === 'Remove').click(); true")
        page.until("document.getElementById('confirm-dialog').open", what="the confirmation")
        assert "it is stopped" in page.js("document.getElementById('confirm-body').textContent")
        page.js("document.getElementById('confirm-ok').click(); true")
        page.until(f"!__row('{running['id']}') && !!__row('{done['id']}')", within=30, what="the job gone from the list")
    assert pool.database.query("SELECT COUNT(*) AS n FROM video_jobs WHERE id = ?", (running["id"],))[0]["n"] == 0
    deadline = time.monotonic() + 20
    while fake(pool).video_cancelled < 1:  # its runner closes the engine's connection at its next look
        assert time.monotonic() < deadline, "the running job was never stopped on its machine"
        time.sleep(0.05)


def test_the_videos_screen_reaches_only_the_control_api():
    from test_console import STATIC

    script = (STATIC / "app.js").read_text()
    screen = script[script.index("// --- video jobs and the clips kept for them"):script.index("// --- try a model (D241) ---")]
    assert "fetch(" not in screen and "tryDraft" not in screen, "no app key, no router: the admin's calls alone"
    assert "innerHTML" not in screen and "html:" not in screen
    # Try a model's form is drawn again when what it fills in for a clip changes, as for the rest.
    assert "status.voices, status.videos]);" in script


# --- Try a model makes a clip ---

@needs_a_browser
@pytest.mark.timeout(300)
def test_try_a_model_makes_a_clip_as_an_app_follows_it_and_plays_it(pool):
    """Started with the typed app key, its progress drawn while the machine is held, its clip played
    with a download link; a failure in the pool's words; and watching stopped while the job goes on."""
    with open_page(f"{pool.control_url}/ui/#try") as page:
        signed_in(page, "try")
        page.until("!!__field('What to show')", what="the video form")
        assert page.js("__field('What to ask of it').value") == "video", "a clip's build is asked for a clip first"
        assert page.js("[__field('Seconds').value, __field('Size').value]") == ["4", "832x480"], "the pool's defaults"
        terms = page.js("document.querySelector('[data-video-terms]').textContent")
        assert "counts against that key's limits" in terms and "kept 24 h from when it finished" in terms, terms
        assert "Stop only stops watching it" in terms and "remove it on the Videos screen" in terms, terms
        page.js(f"window.__sent = []; const real = window.fetch; const router = {json.dumps(pool.url)};"
                "window.fetch = (url, init) => { if (String(url).startsWith(router)) __sent.push([init.method, String(url).slice(router.length),"
                " init.headers.Authorization, init.body ? JSON.parse(init.body) : null]); return real(url, init); }; true")
        fake(pool).video_gate.clear()
        page.js(f"__set('App key', {json.dumps(APP_KEY)}); __set('What to show', 'a red kite over the sea');"
                "__set('Seconds', '1'); __set('Size', '480x832'); __set('Steps (optional)', '3'); __button('Send').click(); true")
        page.until("__answer().textContent.includes('in progress: 25%')", within=60, what="the job's progress")
        assert page.js("__answer().querySelector('h2').textContent") == "Making the clip"
        # Typed over meanwhile: the job is still looked at with the key that started it.
        page.js("__set('App key', 'gpma_typed_meanwhile'); true")
        fake(pool).video_gate.set()
        page.until("!!__answer().querySelector('video')", within=60, what="the clip")
        assert page.js("__answer().querySelector('h2').textContent") == "Answered"
        assert page.js("__answer().querySelector('video').src.startsWith('blob:')")
        assert page.js("__answer().querySelector('a.try-download').download") == "video.mp4"
        assert "video/mp4" in page.js("__answer().textContent") and "mac" in page.js("__answer().textContent")
        sent = page.js("__sent")
        assert sent[0] == ["POST", "/v1/videos", f"Bearer {APP_KEY}",
                           {"model": "clips", "prompt": "a red kite over the sea", "seconds": 1, "steps": 3, "size": "480x832"}]
        job_id = pool.database.query("SELECT id FROM video_jobs")[0]["id"]
        assert all(call[0] == "GET" and call[1].startswith(f"/v1/videos/{job_id}") and call[2] == f"Bearer {APP_KEY}"
                   for call in sent[1:]), sent
        assert sent[-1][1] == f"/v1/videos/{job_id}/content"
        _, asked = fake(pool).received[-1]
        assert asked["inputs"] == {"prompt": "a red kite over the sea", "width": 480, "height": 832, "frames": 24,
                                   "fps": 24, "steps": 3}

        # A job that fails: said in the pool's words.
        fake(pool).video_mode = "error"
        page.js(f"__set('App key', {json.dumps(APP_KEY)}); __button('Send').click(); true")
        page.until("__answer().querySelector('h2')?.textContent === 'Failed'", within=60, what="the failure")
        assert page.js("__answer().querySelector('.error').textContent").startswith("engine_failed")

        # Watching stopped: the job goes on, and the page says where to remove it.
        fake(pool).video_mode = "ok"
        fake(pool).video_gate.clear()
        page.js("__button('Send').click(); true")
        page.until("__answer().textContent.includes('in progress')", within=60, what="the job running")
        page.js("__button('Stop watching').click(); true")
        page.until("__answer().textContent.includes('Stopped watching')", what="watching stopped")
        said = page.js("__answer().textContent")
        assert "goes on" in said and page.js("__answer().querySelector('a').getAttribute('href')") == "#videos"
        assert page.js("__button('Stop').hidden") and not page.js("__button('Send').disabled")
    (row,) = pool.database.query("SELECT id, status FROM video_jobs WHERE status != 'completed' AND status != 'failed'")
    assert row["status"] == "in_progress" and row["id"] in said
