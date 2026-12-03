"""The SDK's side of sessions, the answer cache and repeatable pictures (D244, D245, D246)."""

import io

import pytest
from fakes.fake_ollama import inference_seen
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_client import AsyncPoolClient, PoolClient, picture_seed
from test_answer_cache import settle
from test_hosted_pictures_and_speech import DRAWER, DrawingAgent, ready  # noqa: F401 — the drawing pool's parts

MODEL = "m1"


def test_a_repeatable_pictures_seed_is_its_request_and_nothing_else(tmp_path):
    words, photo = "the same two children, on a horse", b"\x89PNG one picture"
    seed = picture_seed(words, [photo])
    assert seed == picture_seed(words, [photo]) and 0 <= seed < 2**63
    assert seed == picture_seed(words, photo), "one picture, or a list of one"
    on_disk = tmp_path / "photo.png"
    on_disk.write_bytes(photo)
    assert seed == picture_seed(words, [on_disk]) == picture_seed(words, [str(on_disk)]) == picture_seed(words, [io.BytesIO(photo)])
    others = {picture_seed(words, [photo], variation=1), picture_seed(words, [photo], variation=2),
              picture_seed(words + "!", [photo]), picture_seed(words, [photo + b"."]), picture_seed(words),
              picture_seed(words, [photo, photo])}
    assert len(others) == 6 and seed not in others
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="whole number"):
            picture_seed(words, variation=bad)


def drawing(monkeypatch, tmp_path):
    monkeypatch.setenv("DRAW_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={"drawer"}, engine="pytorch"), EngineSpec(id="box", resident={MODEL})],
        model_set=["drawing", MODEL], catalog={"drawing": {"variants": [DRAWER]}},
        pool_settings={"models_per_host": "declared",
                       "answer_cache": {"enabled": True, "directory": str(tmp_path / "kept")}},
        host_overrides={"mac": {"models": ["drawing"], "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "DRAW_AGENT_KEY"}},
                        "box": {"models": [MODEL]}})


def test_a_repeatable_picture_is_drawn_once_and_then_given_again_and_a_variation_is_another(monkeypatch, tmp_path):
    with drawing(monkeypatch, tmp_path) as pool:
        ready(pool)
        drawn = pool.engines["mac"].fake.received
        with PoolClient(pool.url, api_key=APP_KEY) as client:
            words = "a lighthouse at dusk"
            first = client.images("drawing", words, size="512x512", repeatable=True, session_id="talk-a")
            assert first.cached is False and len(first.pictures) == 1
            sent = drawn[-1][1]["inputs"]
            assert sent["seed"] == picture_seed(words) and sent["prompt"] == words
            settle(pool, tmp_path, 1)
            again = client.images("drawing", words, size="512x512", repeatable=True, session_id="talk-a")
            assert again.cached is True and again.pictures == first.pictures and len(drawn) == 1
            other = client.images("drawing", words, size="512x512", repeatable=True, variation=1, session_id="talk-a")
            assert other.cached is False and drawn[-1][1]["inputs"]["seed"] == picture_seed(words, variation=1) != sent["seed"]
            # Not said to be repeatable: no seed is sent, a fresh picture each time, and none is kept.
            for _ in range(2):
                fresh = client.images("drawing", words, size="512x512", session_id="talk-a")
                assert fresh.cached is False and "seed" not in drawn[-1][1]["inputs"]
            assert len(drawn) == 4
            # Asked not to be given what was kept: drawn again, from the same seed.
            redrawn = client.images("drawing", words, size="512x512", repeatable=True, session_id="talk-a", cache="off")
            assert redrawn.cached is False and drawn[-1][1]["inputs"]["seed"] == sent["seed"] and len(drawn) == 5
            with pytest.raises(ValueError, match="`seed` or `repeatable`, not both"):
                client.images("drawing", words, repeatable=True, seed=7)
            with pytest.raises(ValueError, match="say repeatable=True"):
                client.images("drawing", words, variation=2)
            with pytest.raises(ValueError, match='cache is "use", "off" or left out'):
                client.images("drawing", words, cache="always")


def test_the_cache_argument_and_the_facts_of_an_answer_reach_every_kind_of_call(tmp_path):
    with pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=2)], model_set=[MODEL],
                      pool_settings={"answer_cache": {"enabled": True, "directory": str(tmp_path / "kept")}}) as pool:
        fake = pool.engines["box-1"].fake
        with PoolClient(pool.url, api_key=APP_KEY, api="openai") as client:
            said = [{"role": "user", "content": "hi"}]
            plain = client.chat(MODEL, said, session_id="talk-a")
            assert (plain.cached, plain.affinity) == (False, "new")
            assert client.chat(MODEL, said, session_id="talk-a").cached is False, "a chat answer is not kept by itself"
            kept = client.chat(MODEL, said, session_id="talk-a", cache="use")
            assert kept.cached is False and kept.affinity == "kept"
            settle(pool, tmp_path, 1)
            before = len(inference_seen(fake))
            hit = client.chat(MODEL, said, session_id="talk-a", cache="use")
            assert hit.cached is True and hit.content == kept.content and len(inference_seen(fake)) == before
            assert client.chat(MODEL, said, session_id="talk-a", cache="off").cached is False
            assert client.chat(MODEL, said).affinity is None, "no session named: neither kept nor given a host of its own"


async def test_the_async_client_says_the_same(monkeypatch, tmp_path):
    with drawing(monkeypatch, tmp_path) as pool:
        ready(pool)
        async with AsyncPoolClient(pool.url, api_key=APP_KEY) as client:
            photo = b"\x89PNG\r\n\x1a\n a picture"
            first = await client.edit_image("drawing", "the same, at night", [photo], repeatable=True, session_id="s")
            sent = pool.engines["mac"].fake.received[-1][1]["inputs"]
            assert sent["seed"] == picture_seed("the same, at night", [photo]) and len(sent["images"]) == 1
            assert first.cached is False


def test_an_engines_own_refusal_is_read_as_its_reason_and_its_words():
    import httpx
    from gpm_client.transport import _parse_503, _parse_error

    engines = httpx.Response(503, json={"error": {"message": "does_not_fit: needs 33 GB", "type": "does_not_fit"}})
    assert _parse_503(engines) == ("does_not_fit", None, "does_not_fit: needs 33 GB")
    pools = httpx.Response(503, json={"error": "no_capacity", "reason": "no_lease", "detail": "nothing serves it", "retry_after_s": 30})
    assert _parse_503(pools) == ("no_lease", 30, "nothing serves it")
    assert _parse_error(httpx.Response(400, json={"error": {"message": "this build takes no reference pictures", "type": "bad_input"}})) \
        == ("bad_input", "this build takes no reference pictures")
    assert _parse_error(httpx.Response(400, json={"error": "bad_request", "reason": "invalid_field", "detail": "x"})) == ("invalid_field", "x")
    assert _parse_error(httpx.Response(400, json=["not", "an", "object"])) == (None, None)


def test_an_answer_is_kept_before_it_ends_so_asking_again_at_once_is_given_it(tmp_path):
    """Found in review: the pool wrote after it replied, and two calls in a row — as every example
    showed — were both answered by a machine."""
    with pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=2)], model_set=[MODEL],
                      pool_settings={"answer_cache": {"enabled": True, "directory": str(tmp_path / "kept")}}) as pool:
        with PoolClient(pool.url, api_key=APP_KEY, api="openai") as client:
            for n in range(12):
                said = [{"role": "user", "content": f"hi {n}"}]
                first = client.chat(MODEL, said, session_id="talk-a", cache="use")
                again = client.chat(MODEL, said, session_id="talk-a", cache="use")
                assert (first.cached, again.cached) == (False, True), n
                assert again.affinity is None and again.route is None, "a kept answer was given by no machine"


def test_a_picture_is_sent_as_what_it_is_and_a_file_is_left_where_it_was(tmp_path):
    from gpm_client.client import _edit_body, _repeatable

    gif = tmp_path / "a.gif"
    gif.write_bytes(b"GIF89a....")
    jpeg = io.BytesIO(b"\xff\xd8\xff\xe0 a jpeg")
    extra, pictures = _repeatable({}, "p", [gif, jpeg, memoryview(b"\x89PNG bytes")], True, 0)
    body = _edit_body("m", "p", pictures, None, 1, None, extra)
    assert [item["image_url"].split(";")[0] for item in body["images"]] == ["data:image/gif", "data:image/jpeg", "data:image/png"]
    assert extra["seed"] == picture_seed("p", [gif, b"\xff\xd8\xff\xe0 a jpeg", b"\x89PNG bytes"])
    # Found in review: read for its seed, an open file was left at its end and then sent empty.
    photo = io.BytesIO(b"\x89PNG the picture")
    seed = picture_seed("p", [photo])
    extra, pictures = _repeatable({}, "p", [photo], True, 0)
    assert extra["seed"] == seed and pictures == [b"\x89PNG the picture"]
    assert picture_seed("p", memoryview(b"abc")) == picture_seed("p", [b"abc"]), "one picture, not a list of its bytes"
    for bad in ([97], [None], [3.5]):
        with pytest.raises(TypeError, match="a picture is bytes, a path or an open binary file"):
            _repeatable({}, "p", bad, True, 0)
    with pytest.raises(ValueError, match="whole number"):
        picture_seed("p", variation=2**64)


def test_every_call_takes_the_cache_argument_and_an_older_pools_answer_says_neither_fact():
    import inspect

    import httpx
    from gpm_client.client import _cache_header, _facts

    for client in (PoolClient, AsyncPoolClient):
        for name in ("chat", "embed", "transcribe", "rerank", "predict", "images", "edit_image", "speech"):
            assert "cache" in inspect.signature(getattr(client, name)).parameters, (client.__name__, name)
    assert _cache_header("use") == {"X-GPM-Cache": "use"} and _cache_header("off") == {"X-GPM-Cache": "off"} and _cache_header(None) == {}
    older = _facts(httpx.Response(200, headers={"X-GPM-Host": "box"}))
    assert older["cached"] is False and older["affinity"] is None
    assert _facts(httpx.Response(200, headers={"X-GPM-Cache": "miss"}))["cached"] is False
