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
])
def test_an_origin_that_is_not_one_address_is_refused(tmp_path, bad):
    """Never a pattern: the router answers the addresses written, and a wildcard would be every site."""
    with pytest.raises(ConfigError):
        config_of(tmp_path, f"""
            console:
              try_models: {{router_url: "http://127.0.0.1:8080", console_origins: ["{bad}"]}}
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
    assert "ADMIN_KEY" not in screen and "call(" not in screen and "api." not in screen
    assert len(re.findall(r"\bfetch\(", screen)) == 1 and "fetch(where + path" in screen
    assert "Authorization: `Bearer ${tryDraft.key.trim()}`" in screen
    assert 'credentials: "omit"' in screen
    # Held in the page's memory only.
    assert "localStorage" not in screen and "sessionStorage" not in screen and "document.cookie" not in screen
    # What an answer carries is drawn as text or as media, never as markup.
    assert "html:" not in screen and "innerHTML" not in screen
    assert 'type: "password", autocomplete: "off"' in screen
