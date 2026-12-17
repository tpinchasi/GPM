"""Google's Gemini API in its own format behind OpenAI's (D231): apps ask in OpenAI's format, a
`gemini-api` host is sent Gemini's, and the answer comes back in OpenAI's — chat (whole and
streamed, with tools and their thought signatures), pictures and embeddings, each held and charged
from Gemini's own counts. Through the real router and supervisor, against a fake Gemini.
"""

import base64
import json

import httpx
import pytest
from fakes.fake_gemini_api import KEY, PICTURE, FakeGeminiApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_server import translate_gemini

CATALOG = {
    "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
    "gem-chat": {"variants": [{"tag": "models/gemini-chat", "engine": "gemini-api", "price": {"input": 1.0, "output": 4.0}}]},
    "gem-picture": {"variants": [{"tag": "models/gemini-picture", "engine": "gemini-api", "serves": ["image"],
                                  "price": {"per_image": 0.2, "input": 2.0, "output": 12.0, "image_output": 120.0}}]},
    "gem-embed": {"variants": [{"tag": "models/gemini-embed", "engine": "gemini-api", "serves": ["embed"],
                                "price": {"input": 0.15, "output": 0.0}}]},
}
#: The fake's counts: 12 in, 30 out and 50 thinking — thinking billed as output.
CHAT_COST = (12 * 1.0 + 80 * 4.0) / 1e6
#: A picture: 20 in, 1 120 picture tokens and 100 thinking out.
PICTURE_COST = (20 * 2.0 + 1120 * 120.0 + 100 * 12.0) / 1e6


@pytest.fixture
def gemini():
    loop = BackgroundLoop()
    fake = FakeGeminiApi()
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def gemini_pool(monkeypatch, url, budget=None):
    monkeypatch.setenv("TEST_GEMINI_KEY", KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})],
        model_set=list(CATALOG), catalog=CATALOG,
        extra_hosts=[{"id": "gemini", "kind": "hosted", "engine": "gemini-api", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1beta", "bearer_env": "TEST_GEMINI_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0.3, "budget": budget or {"per_day": 5.0}}}},
    )


def post(pool, path, headers=None, **kwargs):
    return httpx.post(f"{pool.url}{path}", timeout=30, headers={"Authorization": f"Bearer {APP_KEY}", **(headers or {})},
                      **kwargs)


def chat(pool, headers=None, **extra):
    return post(pool, "/v1/chat/completions", headers=headers, json={"model": "gem-chat", "messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello?"}], **extra})


def logged(pool, model):
    return [r for r in pool.request_log(50) if r["model_requested"] == model]


# --- chat ---


def test_a_chat_request_is_sent_in_geminis_format_with_its_key_and_answered_in_openais(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = chat(pool, max_tokens=200, temperature=0.2, stop=["END"])
        assert answered.status_code == 200, answered.text
        said = answered.json()
        assert said["choices"][0]["message"]["content"] == "Hello from Gemini."
        assert said["choices"][0]["finish_reason"] == "stop"
        assert said["usage"]["completion_tokens"] == 80, "thinking counted as output, as Google bills it"
        assert float(answered.headers["x-gpm-cost-usd"]) == pytest.approx(CHAT_COST)
        sent = fake.seen[-1]
        assert sent["rest"] == "gemini-chat:generateContent"
        assert sent["headers"]["x-goog-api-key"] == KEY and "authorization" not in sent["headers"], \
            "the key in Google's own header, never as a bearer, and never the app's"
        body = sent["body"]
        assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
        assert body["contents"] == [{"role": "user", "parts": [{"text": "Hello?"}]}]
        assert body["generationConfig"]["maxOutputTokens"] == 200
        assert body["generationConfig"]["temperature"] == 0.2 and body["generationConfig"]["stopSequences"] == ["END"]
        assert body["generationConfig"]["responseModalities"] == ["TEXT"]


def test_a_chat_request_naming_no_limit_is_bounded_by_what_was_held_for_it(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        assert chat(pool).status_code == 200
        reserve = pool.state.config.pool.bursts.hosted.reserve_max_tokens
        assert fake.seen[-1]["body"]["generationConfig"]["maxOutputTokens"] == reserve


def test_a_stream_comes_back_as_openais_chunks_and_is_charged_from_its_last_usage(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        for asked, frames_with_usage in ((True, 1), (False, 0)):
            extra = {"stream_options": {"include_usage": True}} if asked else {}
            with httpx.stream("POST", f"{pool.url}/v1/chat/completions", timeout=30,
                              headers={"Authorization": f"Bearer {APP_KEY}"},
                              json={"model": "gem-chat", "stream": True, "messages": [{"role": "user", "content": "hi"}],
                                    **extra}) as streamed:
                lines = [line for line in streamed.iter_lines() if line.startswith("data:")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(line[5:]) for line in lines[:-1]]
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
            assert text == "Hello"
            assert sum(1 for c in chunks if c.get("usage")) == frames_with_usage
            assert fake.seen[-1]["rest"] == "gemini-chat:streamGenerateContent" and fake.seen[-1]["query"] == {"alt": "sse"}
        costs = [r["cost_usd"] for r in logged(pool, "gem-chat")]
        assert costs == [pytest.approx(CHAT_COST)] * 2


def test_a_tool_call_carries_its_thought_signature_there_and_back(monkeypatch, gemini):
    fake, url = gemini
    fake.behaviour = ["tool", "ok"]
    tools = [{"type": "function", "function": {"name": "weather", "description": "the weather",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        asked = [{"role": "user", "content": "Weather in Paris?"}]
        first = post(pool, "/v1/chat/completions", json={"model": "gem-chat", "messages": asked, "tools": tools,
                                                         "tool_choice": "required"})
        assert first.status_code == 200, first.text
        message = first.json()["choices"][0]["message"]
        (call,) = message["tool_calls"]
        assert call["function"] == {"name": "weather", "arguments": json.dumps({"city": "Paris"})}
        assert call["extra_content"] == {"google": {"thought_signature": "sig-call"}}
        assert first.json()["choices"][0]["finish_reason"] == "tool_calls"
        sent = fake.seen[-1]["body"]
        assert sent["tools"] == [{"functionDeclarations": [{"name": "weather", "description": "the weather",
                                                            "parametersJsonSchema": tools[0]["function"]["parameters"]}]}]
        assert sent["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}

        again = post(pool, "/v1/chat/completions", json={"model": "gem-chat", "tools": tools, "messages": [
            *asked, message, {"role": "tool", "tool_call_id": call["id"], "content": "sunny"}]})
        assert again.status_code == 200, again.text
        contents = fake.seen[-1]["body"]["contents"]
        assert contents[1] == {"role": "model", "parts": [
            {"functionCall": {"name": "weather", "args": {"city": "Paris"}, "id": "fc-1"}, "thoughtSignature": "sig-call"}]}
        assert contents[2] == {"role": "user", "parts": [
            {"functionResponse": {"name": "weather", "response": {"result": "sunny"}, "id": "fc-1"}}]}


def test_a_call_the_app_wrote_itself_is_sent_with_googles_value_for_history_it_did_not_write():
    body = json.dumps({"model": "m", "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}}]}]}).encode()
    out, _ = translate_gemini.chat_request(body, default_max_tokens=100)
    first, second = json.loads(out)["contents"][1]["parts"]
    assert first["thoughtSignature"] == translate_gemini.SKIP_SIGNATURE and "thoughtSignature" not in second, \
        "only the first of parallel calls carries one"


def test_what_gemini_cannot_say_is_refused_by_name_or_dropped_when_asked(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        refused = chat(pool, n=2, logit_bias={"1": 2})
        assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"
        assert "n" in refused.json()["detail"] and "logit_bias" in refused.json()["detail"]
        assert fake.seen == []
        dropped = chat(pool, logit_bias={"1": 2}, headers={"X-GPM-Unsupported": "drop"})
        assert dropped.status_code == 200, dropped.text
        assert "logit_bias" in dropped.headers["x-gpm-dropped"]


def test_a_picture_sent_inline_reaches_gemini_as_its_own_data(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = post(pool, "/v1/chat/completions", json={"model": "gem-chat", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/AA=="}}]}]})
        assert answered.status_code == 200, answered.text
        parts = fake.seen[-1]["body"]["contents"][0]["parts"]
        assert parts == [{"text": "what is this?"}, {"inlineData": {"mimeType": "image/jpeg", "data": "/9j/AA=="}}]


# --- pictures ---


def test_a_picture_asked_in_openais_format_is_drawn_by_gemini_and_charged_by_its_own_counts(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = post(pool, "/v1/images/generations", json={"model": "gem-picture", "prompt": "a lighthouse",
                                                               "size": "1536x1024"})
        assert answered.status_code == 200, answered.text
        said = answered.json()
        assert said["data"] == [{"b64_json": PICTURE}], "the picture, never Gemini's interim thought picture"
        assert said["output_format"] == "png"
        assert float(answered.headers["x-gpm-cost-usd"]) == pytest.approx(PICTURE_COST)
        sent = fake.seen[-1]
        assert sent["rest"] == "gemini-picture:generateContent"
        assert sent["body"]["generationConfig"] == {"responseModalities": ["IMAGE"],
                                                    "imageConfig": {"aspectRatio": "3:2", "imageSize": "2K"}}
        assert sent["body"]["contents"] == [{"role": "user", "parts": [{"text": "a lighthouse"}]}]


def test_an_edit_sends_its_pictures_inline_and_what_gemini_cannot_do_is_refused(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        picture = "data:image/png;base64," + base64.b64encode(b"\x89PNG-in").decode()
        edited = post(pool, "/v1/images/edits", json={"model": "gem-picture", "prompt": "add a boat",
                                                      "images": [{"image_url": picture}]})
        assert edited.status_code == 200, edited.text
        parts = fake.seen[-1]["body"]["contents"][0]["parts"]
        assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(b"\x89PNG-in").decode()}}
        for extra, said in (({"n": 2}, "n (one picture"), ({"mask": {"image_url": picture}}, "mask"),
                            ({"size": "1000x700"}, "size")):
            refused = post(pool, "/v1/images/edits", json={"model": "gem-picture", "prompt": "x",
                                                           "images": [{"image_url": picture}], **extra})
            assert refused.status_code == 400 and said in refused.json()["detail"], refused.text


# --- embeddings ---


def test_embeddings_are_one_batch_one_vector_per_input_in_order(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        answered = post(pool, "/v1/embeddings", json={"model": "gem-embed", "input": ["one", "two"], "dimensions": 768})
        assert answered.status_code == 200, answered.text
        said = answered.json()
        assert [d["index"] for d in said["data"]] == [0, 1] and said["data"][1]["embedding"] == [0.2, 0.2]
        sent = fake.seen[-1]
        assert sent["rest"] == "gemini-embed:batchEmbedContents"
        assert sent["body"]["requests"][0] == {"model": "models/gemini-embed", "outputDimensionality": 768,
                                               "content": {"parts": [{"text": "one"}]}}
        assert logged(pool, "gem-embed")[0]["cost_usd"] == pytest.approx(8 * 0.15 / 1e6), "charged its own count"


# --- refusals, and the host itself ---


def test_googles_answers_are_read_and_said_in_openais_shape(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        fake.behaviour = ["bad"]
        refused = chat(pool)
        assert refused.status_code == 400
        assert refused.json() == {"error": {"message": "Invalid JSON payload received.", "type": "INVALID_ARGUMENT",
                                            "code": 400}}
        fake.behaviour = ["out_of_funds"]
        broke = chat(pool)
        assert broke.status_code == 503 and broke.json()["provider"]["status"] == 402
        assert "Prepay credit balance is depleted" in broke.json()["provider"]["message"]
        assert chat(pool).status_code == 503, "out of money: never asked again until an operator says so"


def test_the_host_lists_every_page_of_geminis_models_under_their_ids(monkeypatch, gemini):
    import asyncio

    from gpm_server.engines.gemini import GeminiHostedEngine

    fake, url = gemini

    async def listed():
        async with httpx.AsyncClient(base_url=f"{url}/v1beta/", headers={"x-goog-api-key": KEY}) as client:
            return await GeminiHostedEngine().listing(client), await GeminiHostedEngine().health(client)

    entries, health = asyncio.run(listed())
    assert [e["id"] for e in entries] == list(fake.models), "three models across two pages"
    assert health.ok


def test_a_gemini_host_is_sent_its_key_in_googles_header_whatever_the_key_came_from(monkeypatch):
    from gpm_server import hosted_credentials
    from gpm_server.config import PoolConfig

    monkeypatch.setenv("TEST_GEMINI_KEY", KEY)
    config = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["g"]}, "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"g": {"variants": [{"tag": "models/g", "engine": "gemini-api", "price": {"input": 1, "output": 2}}]}},
        "hosts": [{"id": "gemini", "kind": "hosted", "engine": "gemini-api",
                   "transport": {"type": "https", "base_url": "https://gemini.example/v1beta",
                                 "bearer_env": "TEST_GEMINI_KEY"}}]})
    client = hosted_credentials.client(config, config.hosts[0])
    assert client.headers["x-goog-api-key"] == KEY and "authorization" not in client.headers


# --- what the review found (D231) ---


def test_a_stream_whose_last_chunk_is_large_is_charged_from_that_chunk_not_the_first(monkeypatch, gemini):
    fake, url = gemini
    fake.behaviour = ["big_call"]
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        with httpx.stream("POST", f"{pool.url}/v1/chat/completions", timeout=30, headers={"Authorization": f"Bearer {APP_KEY}"},
                          json={"model": "gem-chat", "stream": True, "messages": [{"role": "user", "content": "code"}]}) as s:
            body = b"".join(s.iter_bytes())
        assert b'"write"' in body
        assert logged(pool, "gem-chat")[0]["cost_usd"] == pytest.approx((12 * 1.0 + 3050 * 4.0) / 1e6)


def test_an_apps_own_google_key_never_replaces_the_hosts(monkeypatch, gemini):
    fake, url = gemini
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        assert chat(pool, headers={"x-goog-api-key": "an-apps-own", "x-goog-user-project": "p"}).status_code == 200
        sent = fake.seen[-1]["headers"]
        assert sent["x-goog-api-key"] == KEY and "x-goog-user-project" not in sent


def test_the_limit_sent_is_the_one_held_and_only_pictures_ride_in_a_pictures_part():
    for asked, sent in (({"max_completion_tokens": -1, "max_tokens": 10}, 10), ({"max_completion_tokens": True}, 99),
                        ({"max_tokens": 1.5}, 99)):
        out, _ = translate_gemini.chat_request(json.dumps({"model": "m", "messages": [], **asked}).encode(),
                                               default_max_tokens=99)
        assert json.loads(out)["generationConfig"]["maxOutputTokens"] == sent, asked
    video = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:video/mp4;base64,AAAA"}}]}]}
    assert translate_gemini.unsupported("/v1/chat/completions", json.dumps(video).encode()), \
        "a video in a picture's part: billed by its frames, never by its bytes"


def test_pictures_are_held_at_geminis_largest_and_their_thinking_and_pictures_sent_at_a_floor():
    from gpm_server import media
    from gpm_server.config import Price

    price = Price.model_validate({"per_image": 0.134, "input": 2.0, "output": 12.0, "image_output": 120.0})
    held = media.most_for_pictures(price, 1, 0, thinks=True)
    assert held == pytest.approx(media.MOST_TOKENS_PER_PICTURE_OUT * 120 / 1e6 + media.THINKING_PER_PICTURE * 12 / 1e6)
    assert media.most_for_pictures(price, 1, 0) == pytest.approx(media.MOST_TOKENS_PER_PICTURE_OUT * 120 / 1e6), \
        "no thinking held where the engine's picture models do not think"
    from gpm_server.engines import openai_api

    facts = openai_api.facts("/v1/chat/completions", "application/json", json.dumps({"model": "m", "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}] * 3}]}).encode())
    assert facts.pictures_in == 3


# --- the gaps closed after the review (D232) ---


def test_a_builds_thinking_off_reaches_gemini_where_the_app_said_nothing(monkeypatch, gemini):
    fake, url = gemini
    catalog = {**CATALOG, "gem-chat": {"variants": [{**CATALOG["gem-chat"]["variants"][0], "thinking": "off"}]}}
    monkeypatch.setitem(globals(), "CATALOG", catalog)
    with gemini_pool(monkeypatch, url) as pool:
        pool.reprobe()
        assert chat(pool).status_code == 200
        assert fake.seen[-1]["body"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
        assert chat(pool, reasoning_effort="high").status_code == 200
        assert fake.seen[-1]["body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}, "the app's word wins"


def test_a_stream_cut_or_ending_in_an_error_is_never_finished_as_though_it_answered():
    stream = translate_gemini.ChatStream("m", include_usage=True)
    out = stream.feed(b'data: {"candidates":[{"content":{"parts":[{"text":"Hel"}]}}],"usageMetadata":{"promptTokenCount":3}}\n\n')
    out += stream.finish_stream()
    assert b"[DONE]" not in out and b'"finish_reason":"stop"' not in out, "cut: no finish, no [DONE]"
    assert stream.final_tail() == b"{}", "charged its hold"
    errored = translate_gemini.ChatStream("m", include_usage=False)
    said = errored.feed(b'data: {"error":{"code":500,"message":"Internal error","status":"INTERNAL"}}\n\n')
    assert json.loads(said[5:])["error"]["message"] == "Internal error"
    assert errored.finish_stream() == b""


def test_sound_heard_is_charged_at_its_own_price_or_the_hold_where_none_is_named():
    from types import SimpleNamespace

    from gpm_server.config import Price
    from gpm_server.engines.gemini import GeminiHostedEngine
    from gpm_server.router.app import _charge

    answer = json.dumps({"usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 10,
                                           "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 200},
                                                                   {"modality": "AUDIO", "tokenCount": 800}]}}).encode()
    for price, expected in ((Price(input=0.3, output=2.5, audio_input=1.0), (1000 * 0.3 + 800 * 0.7 + 10 * 2.5) / 1e6),
                            (Price(input=0.3, output=2.5), 0.5)):
        state = SimpleNamespace(engine_of=lambda host: GeminiHostedEngine(), price_of=lambda tag, p=price: p)
        held = SimpleNamespace(host=None, variant=SimpleNamespace(tag="t"), hold=SimpleNamespace(amount=0.5))
        assert _charge(state, held, answer, "models/t:generateContent")["cost_usd"] == pytest.approx(expected)


def test_the_console_asks_for_a_gemini_chat_models_audio_price():
    """D232: without the field the console would never save the price, and every request carrying
    sound would be charged its hold. Read from the script: the Gemini preset's own page cannot be
    driven here without reaching Google."""
    import pathlib

    script = (pathlib.Path(__file__).parent.parent / "server/src/gpm_server/console/static/app.js").read_text()
    assert 'key: "audio_input", label: "$/1M audio in"' in script and 'format === "Gemini"' in script


# --- JSON answers and sampling beside engines that cannot say them (DGEMINI-JSON) ---

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
          "required": ["city", "days"], "additionalProperties": False}


def _generation(**extra):
    out, dropped = translate_gemini.chat_request(json.dumps({
        "model": "m", "messages": [{"role": "user", "content": "plan"}], **extra}).encode(), default_max_tokens=4096)
    assert dropped == []
    return json.loads(out)["generationConfig"]


def test_a_json_schema_and_sampling_are_carried_as_geminis_generation_config():
    config = _generation(response_format={"type": "json_schema",
                                          "json_schema": {"name": "trip", "strict": True, "schema": SCHEMA}},
                         temperature=0.7, top_p=0.9, max_tokens=300, seed=7, stop=["END"])
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == SCHEMA, "the schema as it was sent: JSON Schema, not converted"
    assert "responseSchema" not in config
    assert (config["temperature"], config["topP"], config["seed"]) == (0.7, 0.9, 7)
    assert config["maxOutputTokens"] == 300 and config["stopSequences"] == ["END"]
    assert config["responseModalities"] == ["TEXT"]


def test_json_object_asks_for_json_with_no_schema_and_text_says_nothing():
    config = _generation(response_format={"type": "json_object"})
    assert config["responseMimeType"] == "application/json" and "responseJsonSchema" not in config
    plain = _generation(response_format={"type": "text"})
    assert "responseMimeType" not in plain and "responseJsonSchema" not in plain


@pytest.mark.parametrize("response_format", [
    {"type": "json_schema", "json_schema": {"name": "trip"}},
    {"type": "json_schema", "json_schema": {"name": "trip", "schema": None}},
    {"type": "json_schema"},
])
def test_a_json_schema_naming_no_schema_asks_for_json_with_no_schema(response_format):
    config = _generation(response_format=response_format)
    assert config["responseMimeType"] == "application/json" and "responseJsonSchema" not in config


@pytest.mark.parametrize("response_format, word", [
    ({"type": "json_schema", "json_schema": {"name": "trip", "schema": "{}"}},
     "response_format json_schema schema (not an object)"),
    ({"type": "json_schema", "json_schema": "trip"}, "response_format json_schema (not an object)"),
    ({"type": "grammar", "grammar": "root ::= x"}, "response_format type 'grammar'"),
    ({"schema": {}}, "response_format type None"),
    ("json", "response_format (not an object)"),
])
def test_a_response_format_gemini_cannot_say_is_refused_by_name_never_sent_as_any_json(response_format, word):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}],
                       "response_format": response_format}).encode()
    with pytest.raises(translate_gemini.Unsupported) as refused:
        translate_gemini.chat_request(body, default_max_tokens=10)
    assert refused.value.fields == [word]
    out, dropped = translate_gemini.chat_request(body, lenient=True, default_max_tokens=10)
    assert dropped == [word] and "responseMimeType" not in json.loads(out)["generationConfig"]


class _PytorchFirst(frozenset):
    """The translating engines, asked in the order that once refused a request Gemini could take:
    the engine that cannot say it first."""

    def __iter__(self):
        return iter(sorted(frozenset.__iter__(self), key=lambda name: name != "pytorch"))

    def __sub__(self, other):
        return _PytorchFirst(frozenset(self) - other)


def beside_other_engines(monkeypatch, url):
    """A Gemini host beside a machine whose build answers through `predict` (it cannot say a
    sampling setting or JSON) and a Claude API (it cannot say `json_object`), neither serving gem-chat."""
    from gpm_server.router import app as router_app

    ordered = router_app._translating
    monkeypatch.setattr(router_app, "_translating", lambda state, path: _PytorchFirst(ordered(state, path)))
    monkeypatch.setenv("TEST_GEMINI_KEY", KEY)
    catalog = {**CATALOG, "claude": {"variants": [{"tag": "provider-claude", "engine": "anthropic-api",
                                                    "price": {"input": 3.0, "output": 15.0, "cache_write": 3.75,
                                                              "cached_input": 0.3}}]},
               "clips": {"variants": [{"tag": "clipper", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16",
                                       "weights": {"hub": "owner/clip-model", "revision": "a" * 40}}]}}
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"}), EngineSpec(id="trained", resident={"clipper"}, engine="pytorch")],
        model_set=list(catalog), catalog=catalog,
        host_overrides={"trained": {"models": ["clips"], "agent": {"url": "http://127.0.0.1:9", "bearer_env": "TEST_GEMINI_KEY"}},
                        "box": {"models": ["llama"]}},
        extra_hosts=[{"id": "gemini", "kind": "hosted", "engine": "gemini-api", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1beta", "bearer_env": "TEST_GEMINI_KEY"}},
                     {"id": "claude-api", "kind": "hosted", "engine": "anthropic-api", "workers": 1, "capabilities": [],
                      "transport": {"type": "http", "base_url": "http://127.0.0.1:9/v1", "bearer_env": "TEST_GEMINI_KEY"}}],
        pool_settings={"models_per_host": "declared", "bursts": {"hosted": {"after_s": 0.3, "budget": {"per_day": 5.0}}}},
    )


def test_a_json_schema_with_sampling_reaches_gemini_though_other_engines_here_cannot_say_it(monkeypatch, gemini):
    fake, url = gemini
    with beside_other_engines(monkeypatch, url) as pool:
        pool.reprobe()
        schema = {"type": "json_schema", "json_schema": {"name": "trip", "schema": SCHEMA}}
        answered = chat(pool, response_format=schema, temperature=0.7, max_tokens=300)
        assert answered.status_code == 200, answered.text
        config = fake.seen[-1]["body"]["generationConfig"]
        assert config["responseJsonSchema"] == SCHEMA and config["responseMimeType"] == "application/json"
        assert config["temperature"] == 0.7 and config["maxOutputTokens"] == 300
        assert "x-gpm-dropped" not in answered.headers
        loose = chat(pool, response_format={"type": "json_object"}, temperature=0.7)
        assert loose.status_code == 200, loose.text
        assert fake.seen[-1]["body"]["generationConfig"]["responseMimeType"] == "application/json"
        with httpx.stream("POST", f"{pool.url}/v1/chat/completions", timeout=30,
                          headers={"Authorization": f"Bearer {APP_KEY}"},
                          json={"model": "gem-chat", "stream": True, "response_format": schema, "temperature": 0.7,
                                "messages": [{"role": "user", "content": "hi"}]}) as streamed:
            assert streamed.status_code == 200
            lines = [line for line in streamed.iter_lines() if line.startswith("data:")]
        assert lines[-1] == "data: [DONE]"
        assert fake.seen[-1]["rest"] == "gemini-chat:streamGenerateContent"
        assert fake.seen[-1]["body"]["generationConfig"]["responseJsonSchema"] == SCHEMA


def test_a_refusal_names_what_the_engines_serving_the_model_cannot_say(monkeypatch, gemini):
    fake, url = gemini
    with beside_other_engines(monkeypatch, url) as pool:
        pool.reprobe()
        # Claude's API could carry both, the machine's build neither; Gemini all but the one.
        refused = chat(pool, temperature=0.7, parallel_tool_calls=False)
        assert refused.status_code == 400 and refused.json()["reason"] == "unsupported_feature"
        detail = refused.json()["detail"]
        assert "parallel_tool_calls" in detail and "temperature" not in detail, \
            "Gemini's word, not that of an engine that does not serve the model"
        assert fake.seen == []
