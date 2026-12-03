"""Hosted APIs' pictures and speech (S21): asked on OpenAI's paths with the pool's one URL and key,
held at their worst case before they go and charged what they cost — through the real router and
supervisor, against a fake provider that answers pictures and speech as real ones do.
"""

import base64
import json

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_server import media, picture_links
from gpm_server.config import PoolConfig, Price
from gpm_server.engines import openai_api

PICTURE_PRICE = {"input": 5.0, "image_input": 10.0, "image_output": 40.0, "per_image": 0.25}
CATALOG = {
    "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
    "picture": {"variants": [{"tag": "provider-picture", "engine": "openai-api", "serves": ["image"],
                              "price": PICTURE_PRICE}]},
    "flat-picture": {"variants": [{"tag": "provider-flat", "engine": "openai-api", "serves": ["image"],
                                   "price": {"per_image": 0.04, "per_image_in": 0.01}}]},
    "voice": {"variants": [{"tag": "provider-voice", "engine": "openai-api", "serves": ["speech"],
                            "price": {"per_million_characters": 15.0}}]},
    "timed-voice": {"variants": [{"tag": "provider-timed-voice", "engine": "openai-api", "serves": ["speech"],
                                  "price": {"per_second": 0.001}}]},
}
#: The fake's picture usage — 50 text tokens in, 4 000 image tokens out — at the picture's prices.
USAGE_COST = (50 * 5.0 + 4000 * 40.0) / 1e6
DATA_URL = "data:image/png;base64,iVBORw0KGgo="


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi(models=("provider-picture", "provider-flat", "provider-voice", "provider-timed-voice"))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def hosted_pool(monkeypatch, url, *, budget=None):
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})],
        model_set=list(CATALOG), catalog=CATALOG,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0.3, "budget": budget or {"per_day": 5.0}}}},
    )


def post(pool, path, headers=None, **kwargs):
    return httpx.post(f"{pool.url}{path}", timeout=30,
                      headers={"Authorization": f"Bearer {APP_KEY}", **(headers or {})}, **kwargs)


def picture(pool, model="picture", headers=None, **extra):
    return post(pool, "/v1/images/generations", headers=headers,
                json={"model": model, "prompt": "a lighthouse at dusk", **extra})


def logged(pool, model):
    return [r for r in pool.request_log(50) if r["model_requested"] == model]


# --- pictures ---


def test_a_picture_goes_to_its_provider_and_is_charged_by_the_answers_own_counts(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = picture(pool)
        assert answered.status_code == 200, answered.text
        assert answered.json()["data"] == [{"b64_json": "QUJD"}]
        assert float(answered.headers["x-gpm-cost-usd"]) == pytest.approx(USAGE_COST)
        sent = fake.seen[-1]
        assert sent["path"] == "/v1/images/generations" and sent["body"]["model"] == "provider-picture"
        assert sent["headers"]["authorization"] == f"Bearer {KEY}", "the provider's key, never the app's"
        (row,) = logged(pool, "picture")
        assert row["kind"] == "image" and row["cost_usd"] == pytest.approx(USAGE_COST)


def test_a_picture_answer_with_no_counts_is_charged_per_picture_and_a_stated_cost_wins(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        fake.picture_usage = None
        answered = picture(pool, n=3)
        assert answered.status_code == 200 and len(answered.json()["data"]) == 3
        assert float(answered.headers["x-gpm-cost-usd"]) == pytest.approx(3 * 0.25)
        fake.picture_usage = {"prompt_tokens": 9, "completion_tokens": 1, "cost": 0.0123}
        stated = picture(pool)
        assert float(stated.headers["x-gpm-cost-usd"]) == pytest.approx(0.0123), "the provider's own figure"


def test_a_picture_whose_worst_case_the_budget_cannot_hold_is_never_sent(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url, budget={"per_request": 0.6, "per_day": 5.0}) as pool:
        pool.reprobe()
        refused = picture(pool, n=3)  # three at the dearest, $0.25 each: more than the request may cost
        assert refused.status_code == 503 and refused.json()["reason"] == "hosted_budget_spent"
        assert fake.seen == []
        assert picture(pool, n=2).status_code == 200, "two fit"


@pytest.mark.parametrize("extra", [{"n": 11}, {"n": 0}, {"n": "2"}, {"n": True}, {"partial_images": 4}])
def test_a_picture_count_no_provider_takes_is_refused_before_anything_is_held(monkeypatch, provider, extra):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        refused = picture(pool, **extra)
        assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field"
        assert fake.seen == []


def test_a_field_the_hold_is_read_from_is_named_once(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        twice = post(pool, "/v1/images/generations", content=b'{"model":"picture","prompt":"x","n":1,"N":10}',
                     headers={"Authorization": f"Bearer {APP_KEY}", "content-type": "application/json"})
        assert twice.status_code == 400 and twice.json()["reason"] == "ambiguous_field"
        assert fake.seen == []


def test_a_streamed_picture_is_not_asked_for_chat_usage_and_is_charged_from_its_completed_event(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        streamed = picture(pool, stream=True, partial_images=1)
        assert streamed.status_code == 200 and b"image_generation.completed" in streamed.content
        assert "stream_options" not in fake.seen[-1]["body"], "a chat stream's option is not a picture's"
        assert logged(pool, "picture")[0]["cost_usd"] == pytest.approx(USAGE_COST)


def test_an_edit_sends_its_pictures_inline_and_never_by_link(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        fake.picture_usage = None
        for given in ({"image_url": "https://elsewhere.example/a.png"}, {"file_id": "file-1"}):
            refused = post(pool, "/v1/images/edits", json={"model": "flat-picture", "prompt": "x", "images": [given]})
            assert refused.status_code == 400 and refused.json()["reason"] == "media_not_inline"
        assert fake.seen == []
        edited = post(pool, "/v1/images/edits", json={"model": "flat-picture", "prompt": "x",
                                                      "images": [{"image_url": DATA_URL}, {"image_url": DATA_URL}]})
        assert edited.status_code == 200, edited.text
        assert float(edited.headers["x-gpm-cost-usd"]) == pytest.approx(0.04 + 2 * 0.01), \
            "one picture made, two sent in at their own price"


def test_an_edit_sent_as_a_form_keeps_every_picture_and_names_the_providers_model(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        files = [("image[]", ("a.png", b"\x89PNG-one", "image/png")), ("image[]", ("b.png", b"\x89PNG-two", "image/png")),
                 ("mask", ("m.png", b"\x89PNG-mask", "image/png"))]
        edited = post(pool, "/v1/images/edits", data={"model": "picture", "prompt": "add a boat"}, files=files)
        assert edited.status_code == 200, edited.text
        raw = fake.seen[-1]["raw"]
        assert b"provider-picture" in raw and b'name="model"\r\n\r\npicture\r\n' not in raw
        for data in (b"\x89PNG-one", b"\x89PNG-two", b"\x89PNG-mask"):
            assert data in raw, "every file's bytes as sent"
        twice = post(pool, "/v1/images/edits", data={"model": "picture", "prompt": "x"},
                     files=[("mask", ("m.png", b"1", "image/png")), ("mask", ("n.png", b"2", "image/png"))])
        assert twice.status_code == 400 and twice.json()["reason"] == "bad_upload", "only a list's field repeats"


def test_a_picture_given_by_link_is_fetched_into_the_answer_or_left_and_said(monkeypatch, provider):
    fake, url = provider
    fetched: list[str] = []

    async def fetch(client, link):
        fetched.append(link)
        if "broken" in link:
            raise picture_links.LinkRefused("the link answered 404")
        return b"PNG-BYTES"

    monkeypatch.setattr(picture_links, "fetch", fetch)
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        fake.pictures_as, fake.picture_usage = "url", None
        answered = picture(pool, model="flat-picture")
        assert answered.status_code == 200, answered.text
        assert answered.json()["data"] == [{"b64_json": base64.b64encode(b"PNG-BYTES").decode()}]
        assert "x-gpm-picture-links" not in answered.headers and fetched == [fake.picture_link]
        assert float(answered.headers["x-gpm-cost-usd"]) == pytest.approx(0.04)
        fake.picture_link = "https://pictures.example/broken.png"
        kept = picture(pool, model="flat-picture")
        assert kept.json()["data"] == [{"url": fake.picture_link}], "paid for: the link is not lost"
        assert "404" in kept.headers["x-gpm-picture-links"]


# --- speech ---


def test_speech_is_passed_back_as_audio_and_charged_by_its_characters(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        text = "Good night, little one."
        spoken = post(pool, "/v1/audio/speech", json={"model": "voice", "input": text, "voice": "alloy"})
        assert spoken.status_code == 200, spoken.text
        assert spoken.content == fake.speech_bytes and spoken.headers["content-type"] == "audio/mpeg"
        assert fake.seen[-1]["body"]["model"] == "provider-voice"
        assert logged(pool, "voice")[0]["cost_usd"] == pytest.approx(len(text) * 15.0 / 1e6)


def test_speech_priced_by_the_second_is_charged_the_longest_the_text_could_take(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        text = "x" * 80
        post(pool, "/v1/audio/speech", json={"model": "timed-voice", "input": text, "speed": 0.5})
        longest = 80 / (media.SLOWEST_CHARACTERS_PER_S * 0.5)
        assert logged(pool, "timed-voice")[0]["cost_usd"] == pytest.approx(longest * 0.001)
        refused = post(pool, "/v1/audio/speech", json={"model": "timed-voice", "input": text, "speed": 9})
        assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field"


def test_a_picture_asked_of_a_voice_is_refused_as_a_kind_it_does_not_serve(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        refused = picture(pool, model="voice")
        assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served"
        assert fake.seen == []


# --- prices and the configuration ---


def catalog_with(variant):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["m"]}, "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"m": {"variants": [variant]}},
        "hosts": [{"id": "api", "kind": "hosted", "transport": {"type": "https", "base_url": "https://api.example/v1"}}],
    })


@pytest.mark.parametrize("serves, price, needs", [
    (["image"], {"input": 1.0, "output": 2.0}, "per_image"),
    (["speech"], {"input": 1.0, "output": 2.0}, "per_million_characters"),
    (["realtime"], {"input": 1.0, "output": 2.0}, "audio_input"),
])
def test_a_hosted_build_names_the_price_its_kind_is_held_at(serves, price, needs):
    with pytest.raises(ValueError, match=needs):
        catalog_with({"tag": "x", "engine": "openai-api", "serves": serves, "price": price})
    assert catalog_with({"tag": "x", "engine": "openai-api", "serves": serves, "price": {"plan": True}})


def test_a_price_names_something_it_can_charge():
    with pytest.raises(ValueError):
        Price.model_validate({"image_input": 1.0})
    with pytest.raises(ValueError, match="plan"):
        Price.model_validate({"plan": True, "per_image": 0.1})
    assert Price.model_validate({"per_image": 0.04}).prices("image")


def test_a_pictures_worst_case_counts_every_picture_its_prompt_what_it_sends_and_its_partials():
    price = Price.model_validate(PICTURE_PRICE)
    held = media.most_for_pictures(price, pictures=2, prompt_characters=100, pictures_in=1, partials=3)
    assert held == pytest.approx(2 * 0.25 + 2 * 3 * 100 * 40.0 / 1e6 + 100 * 10.0 / 1e6
                                 + media.MOST_TOKENS_PER_PICTURE_IN * 10.0 / 1e6)
    assert media.most_for_pictures(Price.model_validate({"plan": True}), 5, 10) == 0.0


def test_openrouters_pictures_go_to_its_own_path_read_from_its_preset():
    from gpm_server.engines.hosted import HostedOpenAIEngine
    from gpm_server.hosted_presets import preset_for

    found = preset_for("https://openrouter.ai/api/v1", "openai-api")
    assert HostedOpenAIEngine.upstream_path("/v1/images/generations", dict(found.paths)) == "/images"
    assert HostedOpenAIEngine.upstream_path("/v1/chat/completions", dict(found.paths)) == "/chat/completions"
    assert HostedOpenAIEngine.upstream_path("/v1/images/generations") == "/images/generations"


# --- reading answers ---


def test_a_picture_answers_cost_is_read_from_the_end_of_a_long_body():
    price = Price.model_validate(PICTURE_PRICE)
    body = json.dumps({"created": 1, "data": [{"b64_json": "A" * 200_000}],
                       "usage": {"input_tokens": 300, "input_tokens_details": {"text_tokens": 100, "image_tokens": 200},
                                 "output_tokens": 1000}}).encode()
    assert media.picture_cost(price, body) == pytest.approx((100 * 5 + 200 * 10 + 1000 * 40) / 1e6)
    assert media.picture_cost(price, body[-300:]) == pytest.approx((100 * 5 + 200 * 10 + 1000 * 40) / 1e6), \
        "a stream's tail holds the usage too"
    assert media.stated_cost({"cost_in_usd_ticks": 400_000_000}) == pytest.approx(0.04)


def test_a_live_sessions_answer_is_charged_by_what_it_heard_and_said():
    price = Price.model_validate({"input": 4.0, "cached_input": 0.4, "output": 16.0, "audio_input": 32.0,
                                  "audio_output": 64.0})
    usage = {"input_tokens": 1300, "output_tokens": 500,
             "input_token_details": {"text_tokens": 300, "audio_tokens": 1000, "cached_tokens": 600,
                                     "cached_tokens_details": {"text_tokens": 100, "audio_tokens": 500}},
             "output_token_details": {"text_tokens": 100, "audio_tokens": 400}}
    expected = (200 * 4 + 500 * 32 + 100 * 0.4 + 500 * 32 + 100 * 16 + 400 * 64) / 1e6
    assert media.answer_cost(price, usage) == pytest.approx(expected), "cached audio unpriced: charged as fresh"
    assert media.answer_cost(price, {"input_tokens": 10, "output_tokens": 10}) == pytest.approx((10 * 32 + 10 * 64) / 1e6)


def test_the_request_readers_hold_the_counts_the_worst_case_needs():
    speech = openai_api.facts("/v1/audio/speech", "application/json",
                              json.dumps({"model": "v", "input": "héllo", "speed": 0.25}).encode())
    assert (speech.kind, speech.characters, speech.speed) == ("speech", 5, 0.25)
    edit = openai_api.facts("/v1/images/edits", "application/json", json.dumps(
        {"model": "p", "prompt": "x", "n": 2, "images": [{"image_url": DATA_URL}], "mask": {"image_url": DATA_URL}}).encode())
    assert (edit.kind, edit.pictures, edit.pictures_in, edit.inputs) == ("image", 2, 2, frozenset({"image"}))


# --- links: what the pool will fetch ---


@pytest.mark.parametrize("link", ["http://pictures.example/a.png", "https://user:pw@pictures.example/a.png",
                                  "https://pictures.example:8443/a.png", "ftp://pictures.example/a.png", "https:///a.png"])
def test_a_link_off_https_or_carrying_credentials_or_a_port_is_never_fetched(link):
    with pytest.raises(picture_links.LinkRefused):
        picture_links._checked_url(link)


@pytest.mark.parametrize("host", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "::1", "::ffff:127.0.0.1", "192.168.1.2",
                                  "64:ff9b::a00:1", "::127.0.0.1", "::ffff:0:7f00:1", "fec0::1", "2002:a00:1::1"])
def test_a_link_to_an_address_that_is_not_public_is_never_fetched(host):
    import asyncio

    with pytest.raises(picture_links.LinkRefused, match="not public"):
        asyncio.run(picture_links._public_address(host))


def test_a_name_with_any_private_address_is_never_fetched(monkeypatch):
    import asyncio

    async def resolves(self, host, port, **_):
        return [(0, 0, 0, "", ("93.184.215.14", 443)), (0, 0, 0, "", ("10.1.2.3", 443))]

    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", resolves)
    with pytest.raises(picture_links.LinkRefused, match="not public"):
        asyncio.run(picture_links._public_address("pictures.example"))


# --- pictures from the pool's own machines (S21 stage 5) ---

COMMIT = "0123456789abcdef0123456789abcdef01234567"
DRAWER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
          "weights": {"hub": "owner/drawing-model", "revision": COMMIT}}


class DrawingAgent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding the build."""

    def __init__(self):
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "drawer", "on_disk": True, "loaded": True}]})


def drawing_pool(monkeypatch, url=None):
    monkeypatch.setenv("DRAW_AGENT_KEY", "test-agent-key")
    catalog = {"drawing": {"variants": [DRAWER]}, "llama": CATALOG["llama"]}
    if url is not None:
        monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
        catalog["drawing"]["variants"] = [DRAWER, {"tag": "provider-picture", "engine": "openai-api",
                                                   "serves": ["image"], "price": PICTURE_PRICE}]
    return pool_harness(
        [EngineSpec(id="mac", resident={"drawer"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["drawing", "llama"], catalog=catalog,
        pool_settings={"models_per_host": "declared",
                       **({"bursts": {"hosted": {"after_s": 30, "budget": {"per_day": 5.0}}}} if url else {})},
        host_overrides={"mac": {"models": ["drawing"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "DRAW_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}] if url else [],
    )


def ready(pool, host_id="mac"):
    import time

    pool.supervisor._agent_transport = DrawingAgent().transport
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        pool.reprobe()
        rows = {r["host_id"]: dict(r) for r in pool.database.query("SELECT host_id, state FROM hosts")}
        if rows.get(host_id, {}).get("state") == "ready":
            return
        time.sleep(0.1)
    raise AssertionError(f"{host_id} never ready: {rows}")


def test_a_picture_asked_in_openais_format_is_drawn_by_the_pools_own_text_to_image_build(monkeypatch):
    with drawing_pool(monkeypatch) as pool:
        ready(pool)
        answered = picture(pool, model="drawing", size="512x768", seed=3)
        assert answered.status_code == 200, answered.text
        said = answered.json()
        assert said["data"] == [{"b64_json": "iVBORw0KGgo="}] and said["size"] == "512x768"
        assert answered.headers["x-gpm-host"] == "mac"
        assert answered.headers["x-gpm-translated"] == "/v1/predict -> /v1/images/generations"
        path, sent = pool.engines["mac"].fake.received[-1]
        assert path == "/v1/predict"
        assert sent == {"model": "drawer", "inputs": {"prompt": "a lighthouse at dusk", "width": 512, "height": 768, "seed": 3}}
        assert "x-gpm-cost-usd" not in answered.headers, "the pool's own machine costs nothing per picture"


def test_what_a_drawing_build_cannot_do_is_refused_by_name_or_dropped_when_asked(monkeypatch):
    with drawing_pool(monkeypatch) as pool:
        ready(pool)
        refused = picture(pool, model="drawing", n=2, style="vivid")
        assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"
        assert "n (one picture" in refused.json()["detail"] and "style" in refused.json()["detail"]
        dropped = picture(pool, model="drawing", n=2, headers={"X-GPM-Unsupported": "drop"})
        assert dropped.status_code == 200, dropped.text
        assert "n (one picture" in dropped.headers["x-gpm-dropped"]
        streamed = picture(pool, model="drawing", stream=True, headers={"X-GPM-Unsupported": "drop"})
        assert streamed.status_code == 400, "a picture drawn here comes whole: a stream is never dropped into one"


def test_a_picture_the_pools_machine_cannot_draw_goes_to_the_hosted_api(monkeypatch, provider):
    fake, url = provider
    with drawing_pool(monkeypatch, url) as pool:
        ready(pool)
        mine = picture(pool, model="drawing")
        assert mine.headers["x-gpm-host"] == "mac" and fake.seen == []
        two = picture(pool, model="drawing", n=2)
        assert two.status_code == 200, two.text
        assert two.headers["x-gpm-host"] == "provider", "only the hosted API makes two at once"
        assert fake.seen[-1]["body"]["model"] == "provider-picture"


# --- the SDK ---


def test_the_sdk_makes_edits_and_speaks_and_says_what_each_cost(monkeypatch, provider):
    from gpm_client import PoolClient

    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        with PoolClient(pool.url, api_key=APP_KEY) as client:
            made = client.images("picture", "a lighthouse", size="1024x1024", quality="low")
            assert made.pictures == [b"ABC"] and made.cost_usd == pytest.approx(USAGE_COST)
            assert fake.seen[-1]["body"]["quality"] == "low" and fake.seen[-1]["body"]["size"] == "1024x1024"
            edited = client.edit_image("flat-picture", "add a boat", [b"\xff\xd8jpeg-bytes"], mask=b"\x89PNG-mask")
            assert edited.served_model == "provider-flat"
            sent = fake.seen[-1]["body"]
            assert sent["images"][0]["image_url"].startswith("data:image/jpeg;base64,")
            assert sent["mask"]["image_url"].startswith("data:image/png;base64,")
            spoken = client.speech("voice", "hello", voice="nova")
            assert spoken.audio == fake.speech_bytes and spoken.content_type == "audio/mpeg"
            where, headers = client.realtime("voice-live")
            assert where == pool.url.replace("http://", "ws://") + "/v1/realtime?model=voice-live"
            assert headers == {"Authorization": f"Bearer {APP_KEY}"}


# --- proposals from the public price list ---


def test_the_public_list_proposes_what_picture_voice_and_session_models_do_and_their_prices():
    import asyncio

    from gpm_server import hosted_prices

    table = {
        "gpt-image-1-mini": {"litellm_provider": "openai", "mode": "image_generation", "input_cost_per_token": 2e-06,
                             "input_cost_per_image_token": 2.5e-06, "output_cost_per_image_token": 8e-06},
        "openai/flat-image": {"litellm_provider": "openai", "mode": "image_generation", "output_cost_per_image": 0.134,
                              "input_cost_per_image": 0.0011, "input_cost_per_token": 2e-06},
        "tts-1": {"litellm_provider": "openai", "mode": "audio_speech", "input_cost_per_character": 1.5e-05},
        "gpt-4o-mini-tts": {"litellm_provider": "openai", "mode": "audio_speech", "output_cost_per_second": 0.00025},
        "gpt-realtime": {"litellm_provider": "openai", "mode": "realtime", "input_cost_per_token": 4e-06,
                         "output_cost_per_token": 1.6e-05, "input_cost_per_audio_token": 3.2e-05,
                         "output_cost_per_audio_token": 6.4e-05, "cache_read_input_audio_token_cost": 4e-07},
        "gpt-chat": {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06},
        "sora-2": {"litellm_provider": "openai", "mode": "video_generation", "output_cost_per_second": 0.1},
    }

    async def fetch(url, most=None):
        return json.dumps(table).encode()

    price_list = hosted_prices.PriceList("https://list.example/prices.json", fetch)
    openai_ids = ["gpt-image-1-mini", "flat-image", "tts-1", "gpt-4o-mini-tts", "gpt-realtime", "gpt-chat", "sora-2"]
    found, _ = asyncio.run(hosted_prices.proposed("openai", openai_ids, {}, price_list))
    assert found["gpt-image-1-mini"] == {"price": {"input": 2.0, "image_input": 2.5, "image_output": 8.0},
                                         "source": "price_list", "serves": ["image"]}, \
        "no price per picture in the list: the operator gives the dearest"
    assert found["tts-1"]["price"] == {"per_million_characters": 15.0} and found["tts-1"]["serves"] == ["speech"]
    assert found["gpt-4o-mini-tts"]["price"] == {"per_second": 0.00025}
    assert found["gpt-realtime"]["price"] == {"input": 4.0, "output": 16.0, "audio_input": 32.0, "audio_output": 64.0,
                                              "cached_audio_input": 0.4}
    assert found["gpt-realtime"]["serves"] == ["realtime"]
    assert found["gpt-chat"]["serves"] == ["chat"], "a chat model: chat alone, not the embeddings saying nothing would add"
    assert "sora-2" not in found, "video is not served: nothing proposed"
    assert found["flat-image"]["price"] == {"per_image": 0.134, "per_image_in": 0.0011, "input": 2.0}


def test_a_build_priced_for_one_kind_cannot_serve_another_for_nothing():
    with pytest.raises(ValueError, match="chat"):
        catalog_with({"tag": "x", "engine": "openai-api", "price": {"per_image": 0.04}})  # chat and embeddings
    with pytest.raises(ValueError, match="transcribe"):
        catalog_with({"tag": "x", "engine": "openai-api", "serves": ["transcribe"],
                      "price": {"per_million_characters": 1.0}})
    with pytest.raises(ValueError, match="chat"):
        catalog_with({"tag": "x", "engine": "openai-api", "serves": ["chat", "image"], "price": {"per_image": 0.04}})
    assert catalog_with({"tag": "x", "engine": "openai-api", "serves": ["chat", "image"],
                         "price": {"input": 1.0, "output": 2.0, "per_image": 0.04}})
    assert catalog_with({"tag": "x", "engine": "openai-api", "serves": ["transcribe"], "price": {"per_minute": 0.006}})


def test_a_picture_field_a_provider_names_its_own_way_is_held_to_the_same_rules():
    sent = lambda body: openai_api.facts("/v1/images/edits", "application/json", json.dumps(body).encode())  # noqa: E731
    with pytest.raises(Exception, match="link"):
        sent({"model": "p", "prompt": "x", "image": {"url": "https://elsewhere.example/a.png"}})
    with pytest.raises(Exception, match="file id"):
        sent({"model": "p", "prompt": "x", "image": {"File_Id": "file-1"}})
    counted = sent({"model": "p", "prompt": "x", "image": {"url": DATA_URL}, "input_references": [DATA_URL, DATA_URL]})
    assert counted.pictures_in == 3, "each picture sent, wherever, is held for"


def fetched_with(monkeypatch, answer):
    import asyncio

    async def public(host):
        return "93.184.215.14"

    monkeypatch.setattr(picture_links, "_public_address", public)
    seen = []

    def respond(request):
        seen.append(request)
        return answer

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await picture_links.fetch(client, "https://pictures.example/a.png?sig=1")

    return asyncio.run(run()), seen


@pytest.mark.parametrize("answer, why", [
    (httpx.Response(302, headers={"location": "http://127.0.0.1/"}), "answered 302"),
    (httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>"), "not a picture"),
    (httpx.Response(200, headers={"content-type": "image/png", "content-encoding": "gzip"}, content=b"x"), "compressed"),
])
def test_a_link_that_redirects_is_not_a_picture_or_comes_compressed_is_left(monkeypatch, answer, why):
    with pytest.raises(picture_links.LinkRefused, match=why):
        fetched_with(monkeypatch, answer)


def test_a_link_is_fetched_from_the_address_checked_with_its_name_for_tls_only(monkeypatch):
    picture, (request,) = fetched_with(monkeypatch, httpx.Response(200, headers={"content-type": "image/png"},
                                                                   stream=httpx.ByteStream(b"PNG")))
    assert picture == b"PNG"
    assert request.url.host == "93.184.215.14" and request.url.path == "/a.png" and request.url.query == b"sig=1"
    assert request.headers["host"] == "pictures.example" and request.extensions["sni_hostname"] == "pictures.example"
    assert request.headers["accept-encoding"] == "identity"


def test_a_picture_request_nested_deep_is_read_and_a_prompt_that_is_not_text_is_read_too():
    deep = {"model": "p", "prompt": "x", "extra": json.loads("[" * 5000 + "]" * 5000)}
    assert openai_api.facts("/v1/images/generations", "application/json", json.dumps(deep).encode()).pictures_in == 0
    with pytest.raises(Exception, match="link"):
        openai_api.facts("/v1/images/generations", "application/json",
                         json.dumps({"model": "p", "prompt": [{"image_url": "https://x.example/a.png"}]}).encode())
    assert openai_api.facts("/v1/images/generations", "application/json",
                            json.dumps({"model": "p", "prompt": "see https://x.example"}).encode()).pictures_in == 0


def test_a_form_edits_text_fields_are_held_to_the_inline_rule(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        files = [("image[]", ("a.png", b"\x89PNG-one", "image/png"))]
        linked = post(pool, "/v1/images/edits", files=files,
                      data={"model": "picture", "prompt": "x", "image_url": "https://elsewhere.example/a.png"})
        assert linked.status_code == 400 and linked.json()["reason"] == "media_not_inline"
        assert fake.seen == []


# --- a picture drawn from pictures sent in, by the pool's own build (D242) ---

DATA_URL = "data:image/png;base64,iVBORw0KGgo="


def edit(pool, headers=None, **body):
    return post(pool, "/v1/images/edits", headers=headers,
                json={"model": "drawing", "prompt": "the same lighthouse, at night", **body})


def test_a_json_edit_is_drawn_by_the_pools_own_build_from_the_pictures_sent_in(monkeypatch):
    with drawing_pool(monkeypatch) as pool:
        ready(pool)
        answered = edit(pool, images=[{"image_url": DATA_URL}, {"image_url": {"url": DATA_URL}}], size="512x512",
                        input_fidelity="high")
        assert answered.status_code == 200, answered.text
        assert answered.json()["data"] == [{"b64_json": "iVBORw0KGgo="}]
        assert answered.headers["x-gpm-translated"] == "/v1/predict -> /v1/images/edits"
        path, sent = pool.engines["mac"].fake.received[-1]
        assert path == "/v1/predict"
        assert sent == {"model": "drawer", "inputs": {"prompt": "the same lighthouse, at night", "width": 512,
                                                      "height": 512, "images": ["iVBORw0KGgo=", "iVBORw0KGgo="]}}
        assert logged(pool, "drawing")[0]["kind"] == "image"


def test_an_edit_a_build_cannot_draw_from_is_refused_by_name(monkeypatch):
    with drawing_pool(monkeypatch) as pool:
        ready(pool)
        before = len(pool.engines["mac"].fake.received)
        masked = edit(pool, images=[{"image_url": DATA_URL}], mask={"image_url": DATA_URL})
        assert masked.status_code == 400 and "mask" in masked.json()["detail"]
        none = edit(pool)
        assert none.status_code == 400 and "no pictures to draw from" in none.json()["detail"]
        form = post(pool, "/v1/images/edits", data={"model": "drawing", "prompt": "x"},
                    files={"image[]": ("a.png", b"\x89PNG\r\n\x1a\n", "image/png")})
        assert form.status_code == 400 and "send the edit as JSON" in form.json()["detail"]
        # Never dropped, even when the app allows drops: fewer pictures, or no mask, draw another picture.
        for extra in ({"mask": {"image_url": DATA_URL}}, {"image": DATA_URL}, {"input_references": [{"image_url": DATA_URL}]}):
            kept = edit(pool, images=[{"image_url": DATA_URL}], headers={"X-GPM-Unsupported": "drop"}, **extra)
            assert kept.status_code == 400 and next(iter(extra)) in kept.text, kept.text
        other = edit(pool, images=[{"image_url": DATA_URL}], style="vivid", headers={"X-GPM-Unsupported": "drop"})
        assert other.status_code == 200 and "style" in other.headers["x-gpm-dropped"]
        assert len(pool.engines["mac"].fake.received) == before + 1


def test_a_picture_named_by_a_link_is_never_fetched_for_a_build(monkeypatch):
    import json

    from gpm_server import translate

    with drawing_pool(monkeypatch) as pool:
        ready(pool)
        linked = edit(pool, images=[{"image_url": "https://example.com/a.png"}], headers={"X-GPM-Unsupported": "drop"})
        assert linked.status_code == 400, linked.text
        assert pool.engines["mac"].fake.received == []
    # The router refuses it as it reads the request; the translation refuses it of its own too.
    for picture in ("https://example.com/a.png", {"file_id": "file-1"}, "data:image/png,not-base64"):
        body = json.dumps({"model": "m", "prompt": "p", "images": [{"image_url": picture} if isinstance(picture, str) else picture]})
        with pytest.raises(translate.Unsupported, match="not sent inside the request"):
            translate.images_to_predict_request(body.encode(), lenient=True, edit=True)
        assert translate.unsupported("/v1/images/edits", body.encode())


# --- a drawing build that also answers in words about pictures (D243) ---

ANSWERING = {**DRAWER, "serves": ["predict", "image", "chat"]}


def answering_pool(monkeypatch):
    monkeypatch.setenv("DRAW_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={"drawer"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["drawing", "llama"], catalog={"drawing": {"variants": [ANSWERING]}, "llama": CATALOG["llama"]},
        pool_settings={"models_per_host": "declared"},
        host_overrides={"mac": {"models": ["drawing"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "DRAW_AGENT_KEY"}},
                        "box": {"models": ["llama"]}})


def ask(pool, headers=None, **body):
    return post(pool, "/v1/chat/completions", headers=headers, json={"model": "drawing", **body})


SHOWN = [{"role": "system", "content": "Be brief."},
         {"role": "user", "content": [{"type": "text", "text": "What is on this cover?"},
                                      {"type": "image_url", "image_url": {"url": DATA_URL}}]}]


def test_a_chat_request_with_a_picture_is_answered_by_the_drawing_build_itself(monkeypatch):
    with answering_pool(monkeypatch) as pool:
        ready(pool)
        answered = ask(pool, messages=SHOWN, max_tokens=64)
        assert answered.status_code == 200, answered.text
        said = answered.json()
        assert said["choices"][0]["message"] == {"role": "assistant", "content": "two children on a yellow cover"}
        assert said["usage"] == {"prompt_tokens": 600, "completion_tokens": 7, "total_tokens": 607}
        assert answered.headers["x-gpm-host"] == "mac" and "/v1/predict" in answered.headers["x-gpm-translated"]
        path, sent = pool.engines["mac"].fake.received[-1]
        assert path == "/v1/predict" and sent == {"model": "drawer", "ask": "answer", "inputs": {
            "messages": [{"role": "system", "content": "Be brief."},
                         {"role": "user", "content": "What is on this cover?", "images": ["iVBORw0KGgo="]}],
            "max_tokens": 64}}
        row = logged(pool, "drawing")[0]
        assert row["kind"] == "chat" and row["tokens_out"] == 7
        # The same build still draws.
        assert picture(pool, model="drawing").json()["data"] == [{"b64_json": "iVBORw0KGgo="}]


def test_what_such_a_build_cannot_be_asked_is_refused_by_name(monkeypatch):
    with answering_pool(monkeypatch) as pool:
        ready(pool)
        before = len(pool.engines["mac"].fake.received)
        user = [{"role": "user", "content": "hello"}]
        for extra, word in (({"stream": True}, "stream"), ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
                            ({"temperature": 0.7}, "temperature"), ({"response_format": {"type": "json_object"}}, "response_format")):
            refused = ask(pool, messages=user, **extra)
            assert refused.status_code == 400 and word in refused.text, refused.text
        for extra in ({"stream": True}, {"tools": [{"type": "function", "function": {"name": "f"}}]}):
            assert ask(pool, messages=user, headers={"X-GPM-Unsupported": "drop"}, **extra).status_code == 400, \
                "a stream or a tool is never dropped into a whole answer in words"
        linked = ask(pool, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}])
        assert linked.status_code == 400
        assert len(pool.engines["mac"].fake.received) == before
        dropped = ask(pool, messages=user, temperature=0.7, headers={"X-GPM-Unsupported": "drop"})
        assert dropped.status_code == 200 and "temperature" in dropped.headers["x-gpm-dropped"]


def test_a_drawing_build_that_does_not_say_it_answers_is_never_asked_a_chat_request(monkeypatch):
    with drawing_pool(monkeypatch) as pool:
        ready(pool)
        refused = ask(pool, messages=[{"role": "user", "content": "hello"}])
        assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served", refused.text
        assert pool.engines["mac"].fake.received == []


def test_a_limit_the_app_did_not_name_is_the_builds_own_and_one_above_its_most_is_carried_as_the_most(monkeypatch):
    """Found in review: the pool's own default of 4096 was sent where the app named none, and a
    real build refused it — every request that named no limit, the console's among them."""
    with answering_pool(monkeypatch) as pool:
        ready(pool)
        user = [{"role": "user", "content": "hello"}]
        assert ask(pool, messages=user).status_code == 200
        assert "max_tokens" not in pool.engines["mac"].fake.received[-1][1]["inputs"]
        assert ask(pool, messages=user, max_completion_tokens=9000).status_code == 200
        assert pool.engines["mac"].fake.received[-1][1]["inputs"]["max_tokens"] == 2048
        assert ask(pool, messages=user, max_tokens=0).status_code == 400


def test_anything_a_reader_takes_for_a_stream_is_refused_and_the_build_serves_on(monkeypatch):
    """Found in review: `stream: 1` with drops allowed was dropped, then read as a stream: a 500,
    and the build's worker never given back."""
    with answering_pool(monkeypatch) as pool:
        ready(pool)
        user = [{"role": "user", "content": "hello"}]
        for odd in (1, "yes", [1]):
            refused = ask(pool, messages=user, stream=odd, headers={"X-GPM-Unsupported": "drop"})
            assert refused.status_code == 400 and "stream" in refused.text, refused.text
        for _ in range(3):
            assert ask(pool, messages=user).status_code == 200


def test_only_a_text_to_image_build_of_pytorch_may_say_it_serves_chat():
    from gpm_server.config import Variant

    assert Variant(**ANSWERING).kinds() == frozenset({"predict", "image", "chat"})
    with pytest.raises(ValueError, match="D243"):
        Variant(**{**DRAWER, "serves": ["chat"]})
    with pytest.raises(ValueError):
        Variant(tag="upload/" + "a" * 64, engine="onnx", serves=["predict", "chat"])
    # Found in review: `thinking` was accepted on it, and then added to every request it refuses.
    with pytest.raises(ValueError, match="takes no `thinking`"):
        Variant(**{**ANSWERING, "thinking": "off"})
