"""What each model takes and gives back, as `GET /pool/status` says it (D389): `inputs` now says
`text` where a model takes words and what its kind takes by itself (a cutout's picture); `outputs`
says what it answers with, by the kinds its builds serve — a clip as `video_with_sound` where its
catalog entry says `makes_sound: true`, or its build gives a clip sound by its task. A description
only: what a request is routed by is the catalog's `inputs`, as before (D143). Fake engines; no GPU,
no account.
"""

from __future__ import annotations

import base64

import pytest
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_server.catalog import takes
from gpm_server.config import BUILD_KINDS, OUTPUTS_BY_KIND, STATUS_INPUTS, PoolConfig, Variant
from test_source_video import FOLEY
from test_video_jobs import CLIPPER, COMMIT

HOSTED_PRICE = {"per_image": 0.04}
GEMINI_PRICE = {"input": 1.5, "output": 9.0, "video_per_second": {720: 0.07}}
CUTTER = {"tag": "cutter", "engine": "pytorch", "task": "image-matting", "dtype": "float32",
          "weights": {"hub": "owner/matting-model", "revision": COMMIT}}
CLEANER = {"tag": "cleaner", "engine": "pytorch", "task": "enhance-audio", "dtype": "float32",
           "weights": {"hub": "owner/enhance-model", "revision": COMMIT}}
SOUNDER = {"tag": "sounder", "engine": "pytorch", "task": "text-to-audio", "dtype": "float32",
           "weights": {"hub": "owner/sound-model", "revision": COMMIT}}
SPEAKER = {"tag": "speaker", "engine": "pytorch", "task": "text-to-speech", "dtype": "float32",
           "weights": {"hub": "owner/voice-model", "revision": COMMIT}}
DRAWER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "bfloat16",
          "weights": {"hub": "owner/picture-model", "revision": COMMIT}}
HOSTED_CLIP = {"tag": "models/clip", "engine": "gemini-api", "serves": ["video"], "price": GEMINI_PRICE}
ONNX_PICTURES = {"tag": "owner/classifier.onnx", "engine": "onnx", "spec": {
    "inputs": {"photo": {"as": "image", "input": "x", "size": [224, 224], "channels": "rgb", "layout": "nchw"}},
    "outputs": {"label": {"as": "scores", "output": "y", "labels": ["cat", "dog"]}}}}
ONNX_FIGURES = {"tag": "owner/regressor.onnx", "engine": "onnx", "spec": {
    "inputs": {"row": {"as": "features", "input": "x", "names": ["a", "b"]}},
    "outputs": {"value": {"as": "value", "output": "y"}}}}
CONTAINER = {"tag": "registry.example/owner/model@sha256:" + "a" * 64, "engine": "container", "port": 8080}


def build(**fields) -> Variant:
    return Variant.model_validate(fields)


# --- what each kind gives back, and takes ---


def test_every_kind_a_build_may_serve_says_what_it_gives_back():
    assert set(OUTPUTS_BY_KIND) == set(BUILD_KINDS)


@pytest.mark.parametrize(("variant", "inputs", "outputs"), [
    ({"tag": "chat:7b"}, {"text"}, {"text", "embedding"}),
    ({"tag": "chat:7b", "inputs": ["image"]}, {"text", "image"}, {"text", "embedding"}),
    ({"tag": "owner/embedder", "engine": "vllm", "serves": ["embed"]}, {"text"}, {"embedding"}),
    ({"tag": "owner/ranker", "engine": "vllm", "serves": ["rerank"]}, {"text"}, {"ranking"}),
    ({"tag": "owner/whisper", "engine": "vllm", "serves": ["transcribe"]}, {"audio"}, {"text"}),
    ({"tag": "provider-picture", "engine": "openai-api", "serves": ["image"], "price": HOSTED_PRICE},
     {"text"}, {"image"}),
    ({"tag": "provider-voice", "engine": "openai-api", "serves": ["speech"], "price": {"per_million_characters": 15}},
     {"text"}, {"speech"}),
    ({"tag": "provider-live", "engine": "openai-api", "serves": ["realtime"],
      "price": {"input": 4, "output": 16}}, {"text", "audio"}, {"text", "speech"}),
    (SPEAKER, {"text"}, {"speech"}),
    (SOUNDER, {"text"}, {"sound"}),
    (CLEANER, {"audio"}, {"speech"}),
    (CUTTER, {"image"}, {"image"}),
    (DRAWER, {"text"}, {"image"}),
    (CLIPPER, {"text"}, {"video"}),
    ({**CLIPPER, "inputs": ["image"]}, {"text", "image"}, {"video"}),
    ({**CLIPPER, "makes_sound": True}, {"text"}, {"video_with_sound"}),
    ({**CLIPPER, "makes_sound": False}, {"text"}, {"video"}),
    ({**CLIPPER, "inputs": ["image", "audio"], "makes_sound": True}, {"text", "image", "audio"}, {"video_with_sound"}),
    (HOSTED_CLIP, {"text"}, {"video"}),
    ({**HOSTED_CLIP, "makes_sound": True}, {"text"}, {"video_with_sound"}),
    (FOLEY, {"text", "video"}, {"video_with_sound"}),
    (ONNX_PICTURES, {"image"}, {"prediction"}),
    (ONNX_FIGURES, set(), {"prediction"}),
    (CONTAINER, set(), {"prediction"}),
])
def test_what_a_build_takes_and_gives_back(variant, inputs, outputs):
    said = build(**variant)
    assert said.status_inputs() == inputs
    assert said.status_outputs() == outputs
    assert said.status_inputs() <= STATUS_INPUTS, "never a word a job alone carries"


def test_a_clip_given_sound_takes_its_source_as_video_in_the_status_and_source_video_in_routing():
    foley = build(**FOLEY)
    assert foley.accepts() == {"source_video"}, "routing's word, unchanged (D354)"
    assert "source_video" not in foley.status_inputs() and "video" in foley.status_inputs()


# --- makes_sound ---


@pytest.mark.parametrize("variant", [CLIPPER, HOSTED_CLIP])
@pytest.mark.parametrize("value", [True, False])
def test_makes_sound_is_taken_on_a_build_that_makes_clips(variant, value):
    assert build(**variant, makes_sound=value).makes_sound is value


def test_a_clip_given_sound_may_say_it_makes_sound_and_never_that_it_does_not():
    assert build(**FOLEY, makes_sound=True).status_outputs() == {"video_with_sound"}
    with pytest.raises(ValueError, match=r"video-to-audio.*always carry sound.*D389"):
        build(**FOLEY, makes_sound=False)


@pytest.mark.parametrize("variant", [
    {"tag": "chat:7b"},
    {"tag": "provider-picture", "engine": "openai-api", "serves": ["image"], "price": HOSTED_PRICE},
    DRAWER, SOUNDER, SPEAKER, CUTTER, CONTAINER,
])
def test_makes_sound_is_refused_on_a_build_that_makes_no_clip(variant):
    with pytest.raises(ValueError, match=r"`makes_sound` says whether a build's clips carry sound \(D389\)"):
        build(**variant, makes_sound=True)


def test_makes_sound_is_a_yes_or_no_written_as_one():
    with pytest.raises(ValueError, match="makes_sound is true or false"):
        build(**CLIPPER, makes_sound="true")


# --- a model's, over its builds ---


def provider_pool(catalog) -> PoolConfig:
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": list(catalog), "models_per_host": "declared"},
        "auth": {"app_keys": [APP_KEY]},
        "catalog": catalog,
        "hosts": [
            {"id": "mac", "kind": "local", "transport": {"type": "http", "base_url": "http://127.0.0.1:9"},
             "models": [name for name, entry in catalog.items()
                        if not any(v.get("engine") for v in entry["variants"])]},
            {"id": "provider", "kind": "hosted", "engine": "gemini-api", "workers": 2, "capabilities": [],
             "transport": {"type": "http", "base_url": "http://127.0.0.1:9/v1beta", "bearer_env": "TEST_HOSTED_KEY"}},
        ],
    })


def test_a_models_outputs_are_its_builds_together_and_routing_reads_what_it_did():
    config = provider_pool({
        "clips": {"variants": [{**HOSTED_CLIP, "makes_sound": True},
                               {**HOSTED_CLIP, "tag": "models/quiet-clip", "inputs": ["image"]}]},
        "vision": {"variants": [{"tag": "vision:7b", "inputs": ["image"]}]},
    })
    assert config.model_io("clips") == ({"text", "image"}, {"video", "video_with_sound"})
    assert config.model_io("vision") == ({"text", "image"}, {"text", "embedding"})
    # What the best-model checks and every route read is unchanged: no `text`, and pictures alone.
    assert config.model_traits("vision")[1] == {"image"}
    assert config.model_traits("clips")[1] == {"image"}
    assert config.takes_video_input("clips", "image") and config.takes_video_input("clips", "text")


def test_a_model_said_to_take_pictures_is_still_refused_a_recording_by_routing():
    vision = build(tag="vision:7b", inputs=["image"])
    assert "text" in vision.status_inputs()
    assert takes(frozenset({"audio"}), vision.accepts()) is False
    assert takes(frozenset({"image"}), vision.accepts()) is True


# --- through the pool ---


RECORDING = base64.b64encode(b"RIFF" + bytes(64)).decode()


def test_the_status_says_what_each_model_takes_and_gives_back_and_routing_is_unchanged(monkeypatch):
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    catalog = {
        "loud": {"variants": [{**CLIPPER, "tag": "loud-clipper", "makes_sound": True}]},
        "quiet": {"variants": [{**CLIPPER, "tag": "quiet-clipper", "inputs": ["image"]}]},
        "vision": {"variants": [{"tag": "vision:7b", "inputs": ["image"]}]},
    }
    with pool_harness(
        [EngineSpec(id="mac", resident={"loud-clipper", "quiet-clipper"}, engine="pytorch"),
         EngineSpec(id="box", resident={"vision:7b"})],
        model_set=list(catalog), catalog=catalog, pool_settings={"models_per_host": "declared"},
        host_overrides={"mac": {"models": ["loud", "quiet"],
                                "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["vision"]}},
    ) as pool, pool.client() as client:
        models = client.get("/pool/status").json()["models"]
        assert (models["loud"]["inputs"], models["loud"]["outputs"]) == (["text"], ["video_with_sound"])
        assert (models["quiet"]["inputs"], models["quiet"]["outputs"]) == (["image", "text"], ["video"])
        assert (models["vision"]["inputs"], models["vision"]["outputs"]) == (["image", "text"], ["embedding", "text"])
        # The status's `text` is a description: a recording is still refused where the entry lists pictures alone.
        heard = client.post("/v1/chat/completions", json={"model": "vision", "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": RECORDING, "format": "wav"}}]}]})
        assert (heard.status_code, heard.json()["reason"]) == (400, "input_not_accepted"), heard.text
        assert not [path for path, *_ in pool.engines["box"].fake.received if "chat" in path]
