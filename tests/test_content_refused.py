"""A provider's refusal on content grounds (D383), and a picture held at the size it asks for
(D384). Through the real router and supervisor, against fake providers whose refusals are modelled
on the live ones: no account, no network.
"""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from fakes.fake_gemini_api import KEY as GEMINI_KEY
from fakes.fake_gemini_api import FakeGeminiApi
from fakes.fake_hosted_api import KEY as HOSTED_KEY
from fakes.fake_hosted_api import MODERATED_MESSAGE, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_client import AsyncPoolClient, ContentRefused, PoolClient, PoolRequestError
from gpm_server import content_refusal, media, translate_gemini
from gpm_server.config import Price
from gpm_server.engines import openai_api
from gpm_server.engines.gemini import GeminiHostedEngine
from gpm_server.engines.hosted import HostedOpenAIEngine
from gpm_server.models import HostState
from gpm_server.router import app as router_app

OPENAI_CATALOG = {
    "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
    "picture": {"variants": [{"tag": "provider-picture", "engine": "openai-api", "serves": ["image"],
                              "price": {"input": 5.0, "image_input": 10.0, "image_output": 40.0, "per_image": 0.25}}]},
}
GEMINI_CATALOG = {
    "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
    "gem-picture": {"variants": [{"tag": "models/gemini-picture", "engine": "gemini-api", "serves": ["image"],
                                  "price": {"per_image": 0.2, "input": 2.0, "output": 12.0, "image_output": 120.0}}]},
}


@pytest.fixture
def openai():
    loop = BackgroundLoop()
    fake = FakeHostedApi(models=("provider-picture",))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


@pytest.fixture
def gemini():
    loop = BackgroundLoop()
    fake = FakeGeminiApi(models=("models/gemini-picture",))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def openai_pool(monkeypatch, url):
    monkeypatch.setenv("TEST_HOSTED_KEY", HOSTED_KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})], model_set=list(OPENAI_CATALOG), catalog=OPENAI_CATALOG,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}},
    )


def gemini_pool(monkeypatch, url):
    monkeypatch.setenv("TEST_GEMINI_KEY", GEMINI_KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})], model_set=list(GEMINI_CATALOG), catalog=GEMINI_CATALOG,
        extra_hosts=[{"id": "gemini", "kind": "hosted", "engine": "gemini-api", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1beta", "bearer_env": "TEST_GEMINI_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}},
    )


def picture(pool, model, **extra):
    return httpx.post(f"{pool.url}/v1/images/generations", timeout=30, headers={"Authorization": f"Bearer {APP_KEY}"},
                      json={"model": model, "prompt": "a lighthouse at dusk", **extra})


def logged(pool, model):
    return [r for r in pool.request_log(50) if r["model_requested"] == model]


def pictures_sent(fake):
    return [s for s in fake.seen if "/images" in s["path"]]


# --- OpenAI: a 400 moderation_blocked, as its picture API answered one through the pool ---


def test_an_openai_moderation_block_is_a_422_content_refused_in_the_pools_envelope(monkeypatch, openai):
    fake, url = openai
    fake.behaviour = ["moderated", "ok"]
    with openai_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = picture(pool, "picture")
        assert answered.status_code == 422, answered.text
        assert answered.json() == {
            "error": "unprocessable_content", "reason": "content_refused",
            "detail": f"the provider refused it on content grounds (moderation_blocked): {MODERATED_MESSAGE}",
            "stage": "input", "categories": ["other"],
            "provider": {"host": "provider", "status": 400, "code": "moderation_blocked",
                         "message": MODERATED_MESSAGE}}
        assert answered.headers["x-gpm-host"] == "provider" and answered.headers["x-gpm-contract"]
        assert answered.headers["x-gpm-cost-usd"] == "0.000000", "nothing made, nothing charged — and said"
        assert len(pictures_sent(fake)) == 1, "final: never sent again"
        rows = logged(pool, "picture")
        assert [(r["outcome"], r["status_code"], r["reason"], r["cost_usd"]) for r in rows] == [
            ("rejected", 422, "content_refused", 0.0)]
        host = next(h for h in pool.state.hosts if h.host_id == "provider")
        assert host.out_of_funds is None and host.failures == 0, "nothing held against the provider"
        assert picture(pool, "picture").status_code == 200, "the host takes the next request at once"


def test_the_older_content_policy_violation_is_read_alike(monkeypatch, openai):
    fake, url = openai
    fake.behaviour = ["policy"]
    with openai_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = picture(pool, "picture")
        assert answered.status_code == 422 and answered.json()["reason"] == "content_refused"
        said = answered.json()
        assert said["stage"] is None and said["categories"] is None, "unsaid where the provider said none"
        assert said["provider"]["code"] == "content_policy_violation"


def test_a_capability_400_is_passed_on_as_the_provider_said_it_not_as_a_content_refusal(monkeypatch, openai):
    fake, url = openai
    fake.behaviour = ["refused"]
    with openai_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = picture(pool, "picture")
        assert answered.status_code == 400 and answered.json()["error"]["code"] == "invalid_value"
        assert logged(pool, "picture")[0]["reason"] == "provider_refused"
        with PoolClient(pool.url, api_key=APP_KEY) as client, pytest.raises(PoolRequestError) as raised:
            client.images("picture", "a lighthouse")
        assert not isinstance(raised.value, ContentRefused) and raised.value.status_code == 400


def test_the_sdk_raises_content_refused_with_its_stage_and_categories_sync_and_async(monkeypatch, openai):
    fake, url = openai
    fake.behaviour = ["moderated"]
    with openai_pool(monkeypatch, url) as pool:
        pool.reprobe()
        with PoolClient(pool.url, api_key=APP_KEY) as client:
            with pytest.raises(ContentRefused) as raised:
                client.images("picture", "a lighthouse")
            with pytest.raises(ContentRefused):
                client.edit_image("picture", "add a boat", [b"\xff\xd8jpeg-bytes"])
        refused = raised.value
        assert isinstance(refused, PoolRequestError) and refused.status_code == 422
        assert (refused.reason, refused.stage, refused.categories) == ("content_refused", "input", ["other"])
        assert refused.provider_code == "moderation_blocked" and refused.provider_message == MODERATED_MESSAGE
        assert refused.cost_usd == 0.0 and "moderation_blocked" in refused.detail

        async def asked():
            async with AsyncPoolClient(pool.url, api_key=APP_KEY) as client:
                await client.images("picture", "a lighthouse")

        with pytest.raises(ContentRefused) as raised_async:
            asyncio.run(asked())
        assert (raised_async.value.stage, raised_async.value.categories) == ("input", ["other"])
        assert len(pictures_sent(fake)) == 3, "each sent once, none again"


def test_the_engine_reads_the_moderation_words_and_nothing_else_as_a_content_refusal():
    moderated = json.dumps({"error": {"message": MODERATED_MESSAGE, "type": "image_generation_user_error",
                                      "param": None, "code": "moderation_blocked"}}).encode()
    assert HostedOpenAIEngine.refusal(400, moderated) == "content_refused"
    assert HostedOpenAIEngine.refusal(400, b'{"error": {"type": "invalid_request_error", "message": "x"}}') == "request"
    assert content_refusal.from_openai(b'{"error": {"code": "invalid_value"}}') is None
    assert content_refusal.from_openai(b"<html>no</html>") is None


# --- Gemini: a 200 with no picture ---


def test_a_gemini_picture_refused_as_prohibited_content_is_a_422_charged_its_counts(monkeypatch, gemini):
    """Modelled on the provider's live answer to a refused prompt: a candidate finished
    `PROHIBITED_CONTENT`, no picture, 19 tokens in and none out — once a `200` with `data: []`."""
    fake, url = gemini
    fake.behaviour = ["prohibited"]
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = picture(pool, "gem-picture")
        assert answered.status_code == 422, answered.text
        said = answered.json()
        assert (said["error"], said["reason"]) == ("unprocessable_content", "content_refused")
        assert said["stage"] is None and said["categories"] is None, "the finish does not say which stage"
        assert said["provider"] == {"host": "gemini", "status": 200, "code": "PROHIBITED_CONTENT", "message": ""}
        assert said["detail"] == "the provider refused it on content grounds (PROHIBITED_CONTENT)"
        cost = 19 * 2.0 / 1e6
        assert float(answered.headers["x-gpm-cost-usd"]) == pytest.approx(cost), "what the provider counted"
        rows = logged(pool, "gem-picture")
        assert [(r["outcome"], r["status_code"], r["reason"]) for r in rows] == [("rejected", 422, "content_refused")]
        assert rows[0]["cost_usd"] == pytest.approx(cost)
        assert len(fake.seen) == 1, "final: never sent again"
        with PoolClient(pool.url, api_key=APP_KEY) as client, pytest.raises(ContentRefused) as raised:
            client.images("gem-picture", "a lighthouse")
        assert raised.value.provider_code == "PROHIBITED_CONTENT" and raised.value.cost_usd == pytest.approx(cost)


def test_a_gemini_image_safety_block_names_its_blocking_category_and_message(monkeypatch, gemini):
    fake, url = gemini
    fake.behaviour = ["image_safety"]
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        said = picture(pool, "gem-picture").json()
        assert said["reason"] == "content_refused" and said["stage"] == "output"
        assert said["categories"] == ["HARM_CATEGORY_DANGEROUS_CONTENT"], "only the rating that blocked"
        assert said["provider"]["message"] == "Unable to show the generated image."


def test_a_gemini_prompt_block_is_refused_at_the_input_stage(monkeypatch, gemini):
    fake, url = gemini
    fake.behaviour = ["prompt_blocked"]
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = picture(pool, "gem-picture")
        assert answered.status_code == 422
        said = answered.json()
        assert (said["stage"], said["categories"], said["provider"]["code"]) == (
            "input", ["HARM_CATEGORY_SEXUALLY_EXPLICIT"], "SAFETY")


def test_no_image_is_not_a_content_refusal_and_is_answered_as_before(monkeypatch, gemini):
    fake, url = gemini
    fake.behaviour = ["no_image"]
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = picture(pool, "gem-picture")
        assert answered.status_code == 200, answered.text
        assert answered.json()["data"] == [] and answered.json()["finish_reason"] == "NO_IMAGE"
        assert logged(pool, "gem-picture")[0]["outcome"] == "ok"


@pytest.mark.parametrize(("answer", "refused"), [
    ({"candidates": [{"finishReason": "IMAGE_OTHER"}]}, None),
    ({"candidates": [{"finishReason": "NO_IMAGE"}]}, None),
    ({"candidates": [{"finishReason": "OTHER"}]}, None),
    ({"candidates": [{"finishReason": "LANGUAGE"}]}, None),
    ({"candidates": [{"finishReason": "STOP"}]}, None),
    ({"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="}}]},
                      "finishReason": "SAFETY"}]}, None),
    ({"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="},
                                             "thought": True}]},
                      "finishReason": "IMAGE_SAFETY"}]}, ("IMAGE_SAFETY", "output")),
    ({"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]}, ("PROHIBITED_CONTENT", None)),
    ({"candidates": [{"finishReason": "SAFETY"}]}, ("SAFETY", None)),
    ({"candidates": [{"finishReason": "SPII"}]}, ("SPII", None)),
    ({"candidates": [{"finishReason": "IMAGE_RECITATION"}]}, ("IMAGE_RECITATION", "output")),
    ({"promptFeedback": {"blockReason": "OTHER"}}, ("OTHER", "input")),
    ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}, ("PROHIBITED_CONTENT", "input")),
    ({"promptFeedback": {"blockReason": "BLOCK_REASON_UNSPECIFIED"}}, None),
    ({}, None),
])
def test_which_gemini_words_are_a_content_refusal(answer, refused):
    found = content_refusal.from_gemini_picture(answer)
    if refused is None:
        assert found is None
    else:
        assert (found.code, found.stage) == refused
    translation = translate_gemini.Translation("/v1/images/generations", "models/p", lenient=False,
                                               default_max_tokens=1, stream=False)
    assert (translation.content_refusal(json.dumps(answer).encode()) is None) == (refused is None)
    chat = translate_gemini.Translation("/v1/chat/completions", "models/p", lenient=False, default_max_tokens=1,
                                        stream=False)
    assert chat.content_refusal(json.dumps(answer).encode()) is None, "only a picture's answer"


def test_a_blocked_gemini_picture_on_a_build_with_no_image_price_is_charged_its_counts_not_a_picture(
        monkeypatch, gemini):
    """D383: a refusal drew nothing, so it is charged its own counts — input and thinking — and never a
    whole picture's `per_image`, which a build with no image token price would otherwise fall to."""
    fake, url = gemini
    fake.behaviour = ["image_safety"]
    catalog = {**GEMINI_CATALOG, "gem-picture": {"variants": [{
        "tag": "models/gemini-picture", "engine": "gemini-api", "serves": ["image"],
        "price": {"per_image": 0.2, "input": 2.0, "output": 12.0}}]}}
    monkeypatch.setenv("TEST_GEMINI_KEY", GEMINI_KEY)
    with pool_harness(
            [EngineSpec(id="box", resident={"llama:7b"})], model_set=list(catalog), catalog=catalog,
            extra_hosts=[{"id": "gemini", "kind": "hosted", "engine": "gemini-api", "workers": 4, "capabilities": [],
                          "transport": {"type": "http", "base_url": f"{url}/v1beta",
                                        "bearer_env": "TEST_GEMINI_KEY"}}],
            pool_settings={"bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}}) as pool:
        pool.reprobe()
        answered = picture(pool, "gem-picture")
        assert answered.status_code == 422, answered.text
        cost = (19 * 2.0 + 200 * 12.0) / 1e6
        assert float(answered.headers["x-gpm-cost-usd"]) == pytest.approx(cost)
        assert logged(pool, "gem-picture")[0]["cost_usd"] == pytest.approx(cost), "never the picture's 0.2"
    price = Price.model_validate({"per_image": 0.2, "input": 2.0, "output": 12.0})
    assert media.refused_picture_cost(price, None) == 0.0, "no counts: nothing"


def test_a_form_edit_and_a_stream_refused_before_it_starts_are_422_too(monkeypatch, openai):
    fake, url = openai
    fake.behaviour = ["moderated"]
    with openai_pool(monkeypatch, url) as pool:
        pool.reprobe()
        edited = httpx.post(f"{pool.url}/v1/images/edits", timeout=30, headers={"Authorization": f"Bearer {APP_KEY}"},
                            data={"model": "picture", "prompt": "add a boat"},
                            files={"image[]": ("a.png", b"\x89PNG-not-really", "image/png")})
        assert edited.status_code == 422 and edited.json()["reason"] == "content_refused", edited.text
        streamed = picture(pool, "picture", stream=True, partial_images=1)
        assert streamed.status_code == 422 and streamed.json()["stage"] == "input", streamed.text
        assert [r["reason"] for r in logged(pool, "picture")] == ["content_refused", "content_refused"]


def test_a_refusal_is_final_with_two_hosts_the_other_never_tried_and_nothing_held_against_the_first(
        monkeypatch, openai):
    fake, url = openai
    other = FakeHostedApi(models=("provider-picture",))
    loop = BackgroundLoop()
    server = ServerHandle(other.app, loop)
    fake.behaviour = other.behaviour = ["moderated"]
    monkeypatch.setenv("TEST_HOSTED_KEY", HOSTED_KEY)
    hosts = [{"id": name, "kind": "hosted", "workers": 4, "capabilities": [],
              "transport": {"type": "http", "base_url": f"{base}/v1", "bearer_env": "TEST_HOSTED_KEY"}}
             for name, base in (("provider", url), ("provider-b", server.base_url))]
    try:
        with pool_harness([EngineSpec(id="box", resident={"llama:7b"})], model_set=list(OPENAI_CATALOG),
                          catalog=OPENAI_CATALOG, extra_hosts=hosts,
                          pool_settings={"bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}}) as pool:
            pool.reprobe()
            ready = {h.host_id for h in pool.state.hosts if h.state is HostState.READY}
            assert {"provider", "provider-b"} <= ready, "both could take it"
            answered = picture(pool, "picture")
            assert answered.status_code == 422, answered.text
            sent = {"provider": len(pictures_sent(fake)), "provider-b": len(pictures_sent(other))}
            assert sorted(sent.values()) == [0, 1], f"one host asked, the other never: {sent}"
            first = next(h for h in pool.state.hosts if h.host_id == answered.json()["provider"]["host"])
            assert first.out_of_funds is None and first.failures == 0
            assert first.cooling_until <= time.monotonic(), "not cooled as a busy host is"
            rows = logged(pool, "picture")
            assert [r["outcome"] for r in rows] == ["rejected"], "no redispatch, no substitute: one row"
    finally:
        server.stop()
        loop.stop()


def test_the_mcp_server_says_to_change_the_prompt_not_to_try_again():
    from gpm_mcp import results

    refused = ContentRefused(422, "content_refused", "the provider refused it on content grounds (moderation_blocked)",
                             body={"reason": "content_refused", "stage": "input", "categories": ["other"]})
    said = results.from_error(refused, url="http://pool", max_wait_s=30, keep_on=None)
    text = said.content[0].text
    assert said.is_error and "change the prompt or the pictures" in text and "another model" in text
    assert said.structured_content["stage"] == "input" and said.structured_content["categories"] == ["other"]


# --- a picture held at the size it asks for (D384) ---

#: Figures at or above what each tier's most tokens cost at the image price (1 120 × $60/M = $0.0672,
#: 1 680 × $60/M = $0.1008), as a provider's own price list gives them.
SIZED = {"per_image": 0.151, "per_image_by_size": {"1K": 0.0672, "2K": 0.101},
         "input": 2.0, "output": 12.0, "image_output": 60.0}


def facts_for(**fields):
    return openai_api.facts("/v1/images/generations", "application/json",
                            json.dumps({"model": "m", "prompt": "p", **fields}).encode())


@pytest.mark.parametrize(("size", "tier"), [
    ("1024x1024", "1K"), ("1024x768", "1K"), ("1536x1024", "2K"), ("2048x2048", "2K"), ("2049x1024", "4K"),
    ("4096x4096", "4K"), ("auto", None), ("big", None), ("0x10", None), (None, None)])
def test_a_sizes_tier_is_its_longest_side(size, tier):
    assert media.picture_size_tier(size) == tier


def test_the_tier_held_is_the_one_geminis_translation_sends():
    for size, sent in (("1024x1024", None), ("1536x1024", "2K"), ("2048x1152", "2K"), ("3840x2160", "4K")):
        config = translate_gemini._size(size, translate_gemini._Missing(False))
        assert config.get("imageSize") == sent
        assert (sent or "1K") == media.picture_size_tier(size)


def test_a_picture_is_held_at_its_sizes_figure_and_at_the_dearest_where_it_names_none_listed():
    price = Price.model_validate(SIZED)
    openai_engine, gemini_engine = HostedOpenAIEngine(), GeminiHostedEngine()
    dearest = max(0.151, media.MOST_TOKENS_PER_PICTURE_OUT * 60 / 1e6)
    prompt = 1 * 2.0 / 1e6  # the prompt's one character, at the dearer input price

    def held(engine, n=1, **fields):
        return router_app._worst_case(price, 100, 0, facts_for(n=n, **fields), engine)

    assert held(openai_engine, size="1024x1024") == pytest.approx(0.0672 + prompt)
    assert held(openai_engine, n=3, size="1536x1024") == pytest.approx(3 * 0.101 + prompt)
    assert held(openai_engine, size="4096x4096") == pytest.approx(dearest + prompt), "a tier not listed"
    assert held(openai_engine, size="auto") == pytest.approx(dearest + prompt), "auto: the dearest"
    assert held(openai_engine) == pytest.approx(dearest + prompt), "unsaid, where the provider chooses"
    thinking = media.THINKING_PER_PICTURE * 12.0 / 1e6
    assert held(gemini_engine) == pytest.approx(0.0672 + thinking + prompt), \
        "unsaid at Gemini: no size is sent, and it draws 1K; its thinking still held"
    assert held(gemini_engine, size="auto") == pytest.approx(0.0672 + thinking + prompt)
    assert held(gemini_engine, size="2048x2048") == pytest.approx(0.101 + thinking + prompt)
    unsized = Price.model_validate({k: v for k, v in SIZED.items() if k != "per_image_by_size"})
    assert router_app._worst_case(unsized, 100, 0, facts_for(size="1024x1024"), openai_engine) == \
        pytest.approx(dearest + prompt), "a price with no sizes: as before"


def test_a_tiers_figure_set_too_low_is_never_held_under_its_tokens_at_the_image_price():
    """A figure under what the tier's most tokens are charged at would hold less than the answer's
    own counts are then charged: the hold is the larger of the two (D384)."""
    low = Price.model_validate({"per_image": 0.4, "per_image_by_size": {"1K": 0.039, "2K": 0.067, "4K": 0.1},
                                "image_output": 120.0})
    for tier, tokens in (("1K", 1120), ("2K", 1680), ("4K", media.MOST_TOKENS_PER_PICTURE_OUT)):
        assert media.TOKENS_BY_TIER[tier] == tokens
        assert media.most_for_pictures(low, 1, 0, tier=tier) == pytest.approx(tokens * 120 / 1e6)
    charged = media.picture_cost(low, b"", usage={"input_tokens": 0, "output_tokens": 1120,
                                                  "output_tokens_details": {"image_tokens": 1120, "text_tokens": 0}})
    assert charged <= media.most_for_pictures(low, 1, 0, tier="1K") + 1e-12, "a 1K picture's charge fits its hold"
    flat = Price.model_validate({"per_image": 0.2, "per_image_by_size": {"1K": 0.04}})
    assert media.most_for_pictures(flat, 1, 0, tier="1K") == pytest.approx(0.04), "no token price: the figure"


def test_an_answer_that_counts_nothing_is_charged_at_the_figure_it_was_held_at():
    price = Price.model_validate({"per_image": 0.15, "per_image_by_size": {"1K": 0.04}})
    answer = json.dumps({"data": [{"b64_json": "AA=="}, {"b64_json": "AA=="}]}).encode()
    assert media.picture_cost(price, answer, tier="1K") == pytest.approx(0.08)
    assert media.picture_cost(price, answer, tier="2K") == pytest.approx(0.30), "a tier not listed: per_image"


def test_the_size_is_read_from_an_edit_sent_as_a_form_too():
    boundary = "b0undary"
    raw = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                   for k, v in (("model", "m"), ("prompt", "p"), ("size", "1536x1024")))
    raw += (f'--{boundary}\r\nContent-Disposition: form-data; name="image[]"; filename="a.png"\r\n'
            "Content-Type: image/png\r\n\r\n").encode() + b"\x89PNG" + f"\r\n--{boundary}--\r\n".encode()
    facts = openai_api.facts("/v1/images/edits", f"multipart/form-data; boundary={boundary}", raw)
    assert facts.size == "1536x1024" and media.picture_size_tier(facts.size) == "2K"


@pytest.mark.parametrize(("price", "said"), [
    ({"per_image": 0.1, "per_image_by_size": {"8K": 0.1}}, "is no size tier"),
    ({"per_image": 0.1, "per_image_by_size": {"1K": 0}}, "more than 0"),
    ({"per_image": 0.1, "per_image_by_size": {"1K": -1}}, "more than 0"),
    ({"per_image": 0.1, "per_image_by_size": {}}, "at least one size tier"),
    ({"per_image_by_size": {"1K": 0.1}}, "goes with `per_image`"),
    ({"per_image": 0.1, "per_image_by_size": {"2K": 0.2}}, "dearer than `per_image`"),
    ({"plan": True, "per_image_by_size": {"1K": 0.1}}, "names no other price"),
])
def test_a_price_by_size_is_held_to_its_rules(price, said):
    with pytest.raises(ValueError, match=said):
        Price.model_validate(price)
