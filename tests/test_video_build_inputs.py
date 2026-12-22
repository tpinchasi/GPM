"""What a clip build's catalog entry says it takes (D388): a `pytorch` text-to-video build may list
`inputs: [image]`, so `GET /pool/status` says a model makes a clip from a picture; for a clip,
`image` covers a picture to start from and reference pictures alike — a hosted clip build's too —
and the engine's own word still narrows it. A speech track and a clip without sound stay the
engine's to say, whatever the entry lists. Unset says nothing, as before.
"""

from __future__ import annotations

import pytest
import test_hosted_video
from gpm_server.catalog import takes
from gpm_server.config import Variant
from test_hosted_video import clip_pool as hosted_pool
from test_hosted_video import gemini  # noqa: F401 - the fixture
from test_hosted_video import quick as hosted_quick  # noqa: F401 - the fixture
from test_hosted_video import start as hosted_start
from test_hosted_video import wait_for as hosted_wait_for
from test_talking_picture import audio_url, wav
from test_video_jobs import (  # noqa: F401 - the fixture
    CLIPPER,
    ClipAgent,
    clip_pool,
    data_url,
    fake,
    png_header,
    quick_retries,
    ready,
    start,
    wait_for,
)

SAYS_PICTURES = {**CLIPPER, "inputs": ["image"]}
ON = {"enabled": True, "shared": True}


def jobs_written(pool) -> int:
    return pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"]


def status_models(pool):
    with pool.client() as client:
        answer = client.get("/pool/status")
    assert answer.status_code == 200, answer.text
    return answer.json()["models"]


# --- the catalog ---


@pytest.mark.parametrize("inputs", [["image"], []])
def test_a_pytorch_clip_build_may_say_it_takes_pictures_or_none(inputs):
    build = Variant.model_validate({**CLIPPER, "inputs": inputs})
    assert build.accepts() == frozenset(inputs)


@pytest.mark.parametrize("inputs", [["video"], ["image", "video"]])
def test_a_pytorch_clip_build_lists_image_and_audio_alone(inputs):
    with pytest.raises(ValueError, match=r"text-to-video build's `inputs` are of `image` and `audio` alone"):
        Variant.model_validate({**CLIPPER, "inputs": inputs})


@pytest.mark.parametrize("inputs", [["audio"], ["image", "audio"]])
def test_a_pytorch_clip_build_may_say_it_follows_a_speech_track(inputs):
    # `audio` on a clip build (D389) is the status's word for a speech track: never routed by.
    assert Variant.model_validate({**CLIPPER, "inputs": inputs}).inputs == inputs


def test_other_trained_builds_still_take_no_inputs():
    speaker = {"tag": "speaker", "engine": "pytorch", "task": "text-to-speech", "dtype": "bfloat16",
               "weights": {"hub": "owner/voice-model", "revision": CLIPPER["weights"]["revision"]}, "inputs": ["image"]}
    with pytest.raises(ValueError, match="`inputs` are not a pytorch build's"):
        Variant.model_validate(speaker)
    drawer = {**CLIPPER, "tag": "drawer", "task": "text-to-image", "inputs": ["image"]}
    with pytest.raises(ValueError, match="`inputs` are not a pytorch build's"):
        Variant.model_validate(drawer)


# --- how a job is judged against it ---


def test_image_covers_reference_pictures_and_the_engine_still_narrows_them():
    pictures = frozenset({"image"})
    assert takes(frozenset({"reference_images"}), pictures) is True
    assert takes(frozenset({"image", "reference_images"}), pictures) is True
    # Its engine says it takes a start picture alone, or references alone (D282, D284).
    assert takes(frozenset({"reference_images"}), pictures, seen=frozenset({"image"}), engine_read=True) is False
    assert takes(frozenset({"reference_images"}), pictures, seen=frozenset({"reference_images"}),
                 engine_read=True) is True
    assert takes(frozenset({"image"}), pictures, seen=frozenset({"reference_images"}), engine_read=True) is False
    # A list that leaves pictures out refuses both; unset says nothing (D143).
    assert takes(frozenset({"reference_images"}), frozenset()) is False
    assert takes(frozenset({"image"}), frozenset()) is False
    assert takes(frozenset({"reference_images"}), None) is None


def test_a_speech_track_and_no_sound_stay_the_engines_to_say():
    pictures = frozenset({"image"})
    for carried in ({"speech_track"}, {"no_sound"}, {"image", "speech_track"}, {"image", "no_sound"}):
        carried = frozenset(carried)
        said = frozenset(carried | {"image"})
        assert takes(carried, pictures, seen=said, engine_read=True) is True, carried
        assert takes(carried, pictures, seen=frozenset({"image"}), engine_read=True) is False, carried
        assert takes(carried, pictures) is None, "the entry's list says nothing of them"


# --- through the pool ---


def test_the_status_says_a_clip_build_takes_pictures_where_its_entry_says(monkeypatch):
    with clip_pool(monkeypatch, clipper=SAYS_PICTURES) as pool:
        assert status_models(pool)["clips"]["inputs"] == ["image", "text"]
    with clip_pool(monkeypatch) as pool:
        assert status_models(pool)["clips"]["inputs"] == ["text"], "unset says nothing of pictures (D389: words)"


def test_a_build_saying_pictures_takes_a_start_picture_and_references(monkeypatch):
    picture = data_url(png_header())
    with clip_pool(monkeypatch, clipper=SAYS_PICTURES) as pool:
        ready(pool, agent=ClipAgent(inputs=["image", "reference_images"]))
        for fields in ({"input_reference": picture}, {"reference_images": [picture]},
                       {"input_reference": picture, "reference_images": [picture]}):
            started = start(pool, **fields)
            assert started.status_code == 202, (fields, started.text)
            assert wait_for(pool, started.json()["id"])["status"] == "completed", fields
        # Its engine says it takes a start picture alone: references are refused, as before (D284).
        ready(pool, agent=ClipAgent(inputs=["image"]))
        refused = start(pool, reference_images=[picture])
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text


def test_a_build_whose_list_leaves_pictures_out_is_refused_them_before_anything_is_written(monkeypatch):
    picture = data_url(png_header())
    with clip_pool(monkeypatch, clipper={**CLIPPER, "inputs": []}) as pool:
        ready(pool)
        for fields in ({"input_reference": picture}, {"reference_images": [picture]}):
            refused = start(pool, **fields)
            assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert jobs_written(pool) == 0
        assert start(pool).status_code == 202, "a clip from words alone is taken"


@pytest.mark.parametrize("inputs", [["image"], ["image", "audio"]])
def test_a_build_saying_pictures_still_gets_its_speech_track_and_no_sound_jobs(monkeypatch, inputs):
    # `audio` on its list (D389) says a speech track for the status alone: routed as without it.
    talker = {**SAYS_PICTURES, "fps": 25, "inputs": inputs}
    with clip_pool(monkeypatch, clipper=talker, speech_driven=ON) as pool:
        ready(pool, agent=ClipAgent(inputs=["image", "speech_track", "no_sound"]))
        with pool.client() as client:
            spoken = client.post("/v1/videos", json={
                "model": "clips", "size": "480x832", "input_reference": data_url(png_header()),
                "input_audio": audio_url(wav(1.0)), "consent": True})
        assert spoken.status_code == 202, spoken.text
        assert wait_for(pool, spoken.json()["id"])["status"] == "completed"
        assert "audio" in fake(pool).received[-1][1]["inputs"]
        silent = start(pool, sound=False)
        assert silent.status_code == 202, silent.text
        assert wait_for(pool, silent.json()["id"])["status"] == "completed"
        assert fake(pool).received[-1][1]["inputs"]["sound"] is False


def test_a_hosted_clip_build_saying_pictures_takes_a_start_picture_and_references(monkeypatch, gemini):  # noqa: F811
    fake_api, url = gemini
    catalog = {**test_hosted_video.CATALOG, "gem-clip": {"variants": [
        {**test_hosted_video.CATALOG["gem-clip"]["variants"][0], "inputs": ["image"]}]}}
    monkeypatch.setattr(test_hosted_video, "CATALOG", catalog)
    picture = data_url(png_header())
    with hosted_pool(monkeypatch, url) as pool:
        assert status_models(pool)["gem-clip"]["inputs"] == ["image", "text"]
        for fields in ({"input_reference": picture}, {"reference_images": [picture, picture]}):
            started = hosted_start(pool, **fields)
            assert started.status_code == 202, (fields, started.text)
            assert hosted_wait_for(pool, started.json()["id"])["status"] == "completed", fields
