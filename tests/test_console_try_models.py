"""The console's "Try a model" screen (D241; docs/spec/console-and-control-api.md).

The operator's browser sends an app's request straight to the router with an app key typed into
the page. So the router answers a browser that came from the console's address — and from no
other — the console's page may reach the router's address and nothing else beyond itself, and the
status says where the router is and what each model can be asked. Nothing here authenticates
anybody: the key is still checked by the request. Against fake engines.
"""

import re
import textwrap
from pathlib import Path

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_server.config import ConfigError, load_config
from test_console import BASE_YAML, STATIC, client, console  # noqa: F401, F811 - the fixture

MODEL = "m1"
CONSOLE = "http://127.0.0.1:8081"  # the control API's default address, as a browser writes it
ELSEWHERE = "https://elsewhere.example"
CHAT = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": False}


def config_of(tmp_path: Path, more: str = ""):
    path = tmp_path / "pool.yaml"
    path.write_text(BASE_YAML + f"\nrequest_log: {tmp_path / 'gpm.sqlite3'}\n" + textwrap.dedent(more))
    return load_config(path)


# --- where it is on, and at which addresses ---

def test_on_loopback_it_is_on_at_the_two_listeners_own_addresses(tmp_path):
    trying = config_of(tmp_path, """
        listen: {host: 127.0.0.1, port: 8100}
        control: {host: 127.0.0.1, port: 8101}
    """).try_models()
    assert trying.router_url == "http://127.0.0.1:8100"
    # A browser may have this machine under either name; nothing else is answered.
    assert trying.console_origins == ["http://127.0.0.1:8101", "http://localhost:8101"]


@pytest.mark.parametrize("host", ["::", "", "0.0.0.0"])
def test_every_interface_is_not_loopback_whatever_it_is_written_as(tmp_path, host):
    """Found in review: `::` and an empty host were taken for loopback, so a listener on every
    interface needed no TLS — and would have had this screen on."""
    with pytest.raises(ConfigError, match="requires TLS"):
        config_of(tmp_path, f"listen: {{host: '{host}', port: 8100}}\n")
    with pytest.raises(ConfigError, match="requires TLS"):
        config_of(tmp_path, f"control: {{host: '{host}', port: 8101}}\n")
    beyond = config_of(tmp_path, f"listen: {{host: '{host}', port: 8443, tls_certfile: c.pem, tls_keyfile: k.pem}}\n")
    assert beyond.try_models() is None


def test_loopback_by_its_other_names_is_still_loopback(tmp_path):
    trying = config_of(tmp_path, "listen: {host: '::1', port: 8100}\ncontrol: {host: localhost, port: 8101}\n").try_models()
    assert trying.router_url == "http://[::1]:8100"
    assert trying.console_origins == ["http://localhost:8101", "http://127.0.0.1:8101"]


def test_an_address_is_written_as_a_browser_writes_an_origin(tmp_path):
    """A browser never writes the scheme's own port, so one configured with it would never match."""
    stated = config_of(tmp_path, """
        console:
          try_models:
            router_url: "https://Pool.Example:443/"
            console_origins: ["https://console.example:443", "http://[::1]:8081", "http://console.example:80"]
    """).try_models()
    assert stated.router_url == "https://pool.example"
    assert stated.console_origins == ["https://console.example", "http://[::1]:8081", "http://console.example"]


def test_beyond_this_machine_it_is_off_until_the_addresses_are_stated(tmp_path):
    beyond = """
        listen: {host: 0.0.0.0, port: 8443, tls_certfile: cert.pem, tls_keyfile: key.pem}
    """
    assert config_of(tmp_path, beyond).try_models() is None, "a listener's own address is not what a browser far away uses"
    stated = config_of(tmp_path, beyond + """
        console:
          try_models:
            router_url: "https://Pool.Example:8443/"
            console_origins: ["https://console.example:8444"]
    """).try_models()
    assert stated.router_url == "https://pool.example:8443"
    assert stated.console_origins == ["https://console.example:8444"]


def test_it_can_be_turned_off(tmp_path):
    assert config_of(tmp_path, "console: {try_models: false}\n").try_models() is None


@pytest.mark.parametrize("bad", [
    "*", "https://*.example", "https://console.example/ui", "console.example:8444", "ftp://console.example",
    "https://user:word@console.example", "https://console.example?x=1", "https://console.example:port",
    "https://console.example; script-src 'unsafe-inline'", "https://console.example 'unsafe-eval'", "http://a:", "http://a:0",
    "https://a.example,https://b.example", "https://",
])
def test_an_origin_that_is_not_one_address_is_refused(tmp_path, bad):
    """Never a pattern: the router answers the addresses written, and a wildcard would be every site."""
    with pytest.raises(ConfigError):
        config_of(tmp_path, f"""
            console:
              try_models: {{router_url: "http://127.0.0.1:8080", console_origins: ["{bad}"]}}
        """)
    with pytest.raises(ConfigError):  # the router's address goes into the page's policy: held to the same
        config_of(tmp_path, f"""
            console:
              try_models: {{router_url: "{bad}", console_origins: ["http://127.0.0.1:8081"]}}
        """)


# --- the router answers the console's browser, and nobody else's ---

def a_pool(**extra):
    return pool_harness([EngineSpec(id="local-1", resident={MODEL})], model_set=[MODEL], **extra)


def test_the_browsers_question_is_answered_for_the_consoles_address_only():
    asking = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization, content-type"}
    with a_pool() as pool, httpx.Client(base_url=pool.url, timeout=30) as browser:
        yes = browser.options("/v1/chat/completions", headers={"Origin": CONSOLE, **asking})
        assert yes.status_code == 204 and yes.content == b""
        assert yes.headers["access-control-allow-origin"] == CONSOLE
        assert yes.headers["access-control-allow-methods"] == "GET, POST"
        assert yes.headers["access-control-allow-headers"] == "authorization, content-type"
        assert "access-control-allow-credentials" not in yes.headers, "no cookie is ever read"
        assert yes.headers["vary"] == "Origin"

        for origin in (ELSEWHERE, "http://127.0.0.1:9999", "null", CONSOLE + ".evil.example"):
            no = browser.options("/v1/chat/completions", headers={"Origin": origin, **asking})
            assert no.status_code == 405 and "access-control-allow-origin" not in no.headers, origin


def test_the_question_is_not_answered_for_a_method_or_a_header_no_request_uses():
    with a_pool() as pool, httpx.Client(base_url=pool.url, timeout=30) as browser:
        for asking in ({"Access-Control-Request-Method": "DELETE"},
                       {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization, cookie"}):
            answer = browser.options("/v1/chat/completions", headers={"Origin": CONSOLE, **asking})
            assert "access-control-allow-origin" not in answer.headers, asking
        pools_own = browser.options("/v1/chat/completions", headers={
            "Origin": CONSOLE, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, X-GPM-Priority, anthropic-version"})
        assert pools_own.headers["access-control-allow-headers"] == "authorization, x-gpm-priority, anthropic-version"


def test_an_answer_can_be_read_by_the_consoles_page_with_the_pools_own_headers():
    with a_pool() as pool, httpx.Client(base_url=pool.url, timeout=30, headers={"Authorization": f"Bearer {APP_KEY}"}) as browser:
        answer = browser.post("/v1/chat/completions", json=CHAT, headers={"Origin": CONSOLE})
        assert answer.status_code == 200
        assert answer.headers["access-control-allow-origin"] == CONSOLE
        shown = answer.headers["access-control-expose-headers"].split(", ")
        assert "x-gpm-host" in shown and "retry-after" in shown
        assert all(name == "retry-after" or name.startswith("x-gpm-") for name in shown)
        assert set(shown) >= {name.lower() for name in answer.headers if name.lower().startswith("x-gpm-")}

        other = browser.post("/v1/chat/completions", json=CHAT, headers={"Origin": ELSEWHERE})
        assert other.status_code == 200 and "access-control-allow-origin" not in other.headers
        app = browser.post("/v1/chat/completions", json=CHAT)
        assert app.status_code == 200, "a client that is not a browser is answered as ever"
        assert not [name for name in app.headers if name.lower().startswith("access-control-")]


def test_the_key_is_still_required_and_its_refusal_can_be_read():
    with a_pool() as pool, httpx.Client(base_url=pool.url, timeout=30) as browser:
        refused = browser.post("/v1/chat/completions", json=CHAT, headers={"Origin": CONSOLE})
        assert refused.status_code == 401 and refused.json()["error"] == "unauthorized"
        assert refused.headers["access-control-allow-origin"] == CONSOLE, "the page shows the refusal in the pool's words"


def test_turned_off_the_router_answers_no_browser():
    with a_pool(extra_config={"console": {"try_models": False}}) as pool, httpx.Client(base_url=pool.url, timeout=30) as browser:
        answer = browser.options("/v1/chat/completions", headers={"Origin": CONSOLE, "Access-Control-Request-Method": "POST"})
        assert answer.status_code == 405 and "access-control-allow-origin" not in answer.headers
        asked = browser.post("/v1/chat/completions", json=CHAT, headers={"Origin": CONSOLE, "Authorization": f"Bearer {APP_KEY}"})
        assert asked.status_code == 200 and "access-control-allow-origin" not in asked.headers


async def test_an_engines_own_word_on_browsers_is_never_relayed():
    """Seen live: Ollama answers every page on its machine with `Access-Control-Allow-Origin`, and
    the router passed it on beside its own. Which browsers may read an answer is the router's word."""
    from gpm_server.router.browser import ConsoleOrigin

    async def engine_says_anyone(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [
            (b"content-type", b"application/json"), (b"Access-Control-Allow-Origin", b"*"),
            (b"access-control-allow-credentials", b"true"), (b"vary", b"Origin"), (b"x-gpm-host", b"h")]})
        await send({"type": "http.response.body", "body": b"{}"})

    guarded = ConsoleOrigin(engine_says_anyone, origins=lambda: frozenset({CONSOLE}))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=guarded), base_url="http://router.test") as browser:
        for origin, named in ((CONSOLE, [CONSOLE]), (ELSEWHERE, []), (None, [])):
            answer = await browser.post("/v1/chat/completions", headers={"Origin": origin} if origin else {})
            assert answer.headers.get_list("access-control-allow-origin") == named, origin
            assert "access-control-allow-credentials" not in answer.headers
            assert answer.headers.get_list("vary") == ["Origin"] and answer.headers["x-gpm-host"] == "h"


# --- the console ---

def test_the_page_may_reach_the_router_and_nothing_else_beyond_itself(console):  # noqa: F811
    supervisor, url, _, _ = console
    with httpx.Client(base_url=url, timeout=30) as anonymous:
        policy = anonymous.get("/ui/").headers["content-security-policy"]
    router = supervisor.config.try_models().router_url
    assert f"connect-src 'self' {router};" in policy
    assert "media-src 'self' blob:;" in policy, "a sound answered is played from the page's own memory"
    assert "script-src 'self'" in policy and "unsafe-eval" not in policy and "*" not in policy


def test_status_says_where_the_router_is_and_what_each_build_serves(console):  # noqa: F811
    supervisor, url, _, _ = console
    with client(url) as admin:
        status = admin.get("/pool/status").json()
    assert status["try_models"] == {"router_url": supervisor.config.try_models().router_url}
    for builds in status["catalog"].values():
        for build in builds:
            assert build["kinds"] == sorted(build["kinds"]) and build["kinds"]


def test_the_screen_sends_the_app_key_to_the_router_and_keeps_it_nowhere():
    script = (STATIC / "app.js").read_text()
    screen = script[script.index("// --- try a model (D241) ---"):script.index("// --- shell ---")]
    # The admin key never goes to the router, and the app key never to the control API: the one
    # request this screen makes is to the router's address, with the typed key alone.
    assert "call(" not in screen and "api." not in screen
    # The admin key is named once: to refuse it, should it be typed where the app key goes.
    assert screen.count("ADMIN_KEY") == 1 and "tryDraft.key.trim() === ADMIN_KEY) throw" in screen
    assert len(re.findall(r"\bfetch\(", screen)) == 1 and "fetch(where + path" in screen
    # With the key typed, checked when it was read; a video job's looks keep the key that started it.
    assert "Authorization: `Bearer ${as}`" in screen and "as = typedKey()" in screen
    assert 'credentials: "omit"' in screen
    # Held in the page's memory only.
    assert "localStorage" not in screen and "sessionStorage" not in screen and "document.cookie" not in screen
    # What an answer carries is drawn as text or as media, never as markup.
    assert "html:" not in screen and "innerHTML" not in screen
    assert 'type: "password", autocomplete: "new-password"' in screen


# --- a browser draws each answer as what it is ---

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="

HARNESS = r"""
<script>
window.addEventListener("load", async () => {
  const kinds = (...k) => [{ tag: "t", kinds: k }];
  const status = { try_models: { router_url: "http://router.test" },
    model_set: ["talker", "painter", "editor", "speaker", "listener", "busy", "odd", "theirs"],
    catalog: { talker: kinds("chat", "embed"), painter: kinds("image", "predict"), editor: kinds("image"),
               speaker: kinds("speech"), listener: kinds("transcribe"), busy: kinds("chat"), odd: kinds("chat"), theirs: kinds("chat") } };
  const json = (body, status = 200) => new Response(JSON.stringify(body),
    { status, headers: { "content-type": "application/json", "x-gpm-host": "host-1" } });
  const answers = {
    talker: () => json({ choices: [{ message: { content: "hello <b>from</b> chat" } }] }),
    painter: () => json({ data: [{ b64_json: "__PNG__" }] }),
    editor: () => json({ data: [{ b64_json: "__PNG__" }] }),
    speaker: () => new Response(new Uint8Array([73, 68, 51, 4, 0, 0]), { headers: { "content-type": "audio/mpeg" } }),
    listener: () => json({ text: "what was said" }),
    busy: () => json({ error: "queue_timeout", detail: "all workers busy" }, 503),
    odd: () => json({ data: { not: "a list" }, choices: "nor this" }),
    theirs: () => json({ error: { type: "invalid_request_error", message: "said in the format's own shape" } }, 400),
  };
  const sent = [];
  ADMIN_KEY = "gpmx_never_sent_to_the_router";
  window.fetch = async (url, init) => {
    const model = init.body instanceof FormData ? init.body.get("model") : JSON.parse(init.body).model;
    sent.push({ url, auth: init.headers.Authorization, form: init.body instanceof FormData,
      images: init.body instanceof FormData ? null : (JSON.parse(init.body).images || null) });
    return answers[model]();
  };
  const out = document.createElement("div");
  out.id = "harness";
  document.body.append(out);
  try {
    for (const model of status.model_set) {
      tryDraft.model = model; tryDraft.kind = null; tryDraft.node = null;
      const screen = document.getElementById("screen");
      refill(screen, ...screens.try(status));
      const key = screen.querySelector('input[type="password"]');
      key.value = "gpma_try"; key.dispatchEvent(new Event("input"));
      const prompt = screen.querySelector("textarea");
      if (prompt) prompt.value = "a prompt";
      const file = screen.querySelector('input[type="file"]');
      const give = (name, type) => { const held = new DataTransfer(); held.items.add(new File(["x"], name, { type })); file.files = held.files; };
      if (file && file.accept.startsWith("audio")) give("a.wav", "audio/wav");
      if (file && model === "editor") give("a.png", "image/png");
      [...screen.querySelectorAll("button")].find((b) => b.textContent === "Send").click();
      for (let i = 0; i < 200 && !screen.querySelector(".try-answer h2"); i++) await new Promise((r) => setTimeout(r, 10));
      const answer = screen.querySelector(".try-answer");
      const last = sent[sent.length - 1] || {};
      const row = document.createElement("p");
      row.className = "case";
      row.textContent = JSON.stringify({ model, heading: answer.querySelector("h2")?.textContent,
        pictures: answer.querySelectorAll("img").length, sounds: answer.querySelectorAll("audio").length,
        text: answer.querySelector(".try-text")?.textContent || null, error: answer.querySelector(".error")?.textContent || null,
        markup: answer.querySelectorAll("b").length, shows_host: answer.textContent.includes("host-1"),
        url: last.url, auth: last.auth, form: last.form, images: last.images, kind: tryDraft.kind });
      out.append(row);
    }
    out.setAttribute("data-done", "yes");
  } catch (error) {
    out.textContent = "harness failed: " + error.stack;
  }
});
</script>
"""


@pytest.mark.timeout(180)
def test_a_browser_draws_each_answer_as_what_it_is(tmp_path):
    """The real page and script in a real browser, the router stood in for: a chat answer is text
    (never markup), a picture an image, speech a player, a transcription text, a refusal the
    pool's words — and every request carries the typed app key to the router's address."""
    import html
    import json
    import subprocess

    from test_console import _a_browser

    browser = _a_browser()
    if browser is None:
        pytest.skip("no browser here; CI has one")
    page = (STATIC / "index.html").read_text().replace('src="app.js"', f'src="{(STATIC / "app.js").as_uri()}"')
    page = page.replace('href="console.css"', f'href="{(STATIC / "console.css").as_uri()}"')
    harness = tmp_path / "harness.html"
    harness.write_text(page.replace("</body>", HARNESS.replace("__PNG__", PNG) + "</body>"))
    browsing = subprocess.Popen(
        [browser, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'profile'}",
         "--allow-file-access-from-files", "--virtual-time-budget=8000", "--dump-dom", harness.as_uri()],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        dom, complaints = browsing.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        browsing.kill()
        dom, complaints = browsing.communicate()
    assert 'data-done="yes"' in dom, dom[-1500:] + "\n" + complaints[-1500:]
    cases = {case["model"]: case for case in
             (json.loads(html.unescape(found)) for found in re.findall(r'<p class="case">(.*?)</p>', dom, re.S))}

    assert cases["talker"]["text"] == "hello <b>from</b> chat" and cases["talker"]["markup"] == 0
    assert cases["talker"]["url"] == "http://router.test/v1/chat/completions" and cases["talker"]["shows_host"]
    assert cases["painter"]["pictures"] == 1 and cases["painter"]["kind"] == "image"
    assert cases["painter"]["url"] == "http://router.test/v1/images/generations" and cases["painter"]["images"] is None
    # A picture drawn from pictures chosen on the page is asked on the edit path, each sent inside it (D242).
    assert cases["editor"]["url"] == "http://router.test/v1/images/edits" and cases["editor"]["pictures"] == 1
    assert cases["editor"]["images"] == [{"image_url": "data:image/png;base64,eA=="}] and cases["editor"]["form"] is False
    assert cases["speaker"]["sounds"] == 1 and cases["speaker"]["url"] == "http://router.test/v1/audio/speech"
    assert cases["listener"]["text"] == "what was said" and cases["listener"]["form"] is True
    assert cases["listener"]["url"] == "http://router.test/v1/audio/transcriptions"
    assert cases["busy"]["heading"] == "Refused" and cases["busy"]["error"] == "queue_timeout: all workers busy"
    assert cases["odd"]["heading"] == "Answered" and cases["odd"]["error"] is None, "an answer in no known shape is still an answer"
    assert cases["theirs"]["error"] == "invalid_request_error: said in the format's own shape"
    assert {case["auth"] for case in cases.values()} == {"Bearer gpma_try"}, "the typed app key, and never the admin key"
