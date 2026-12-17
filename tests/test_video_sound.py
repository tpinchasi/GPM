"""A clip asked for without sound (DVIDEO-SOUND): `sound: false` on `POST /v1/videos`, read once
as every field is, carried to the engine's inputs as `sound`, and sent only to a build whose engine
says it takes it (`no_sound`) — an older agent, which says nothing of it and would refuse an input it
does not know, is never sent one. Refused where it contradicts the job (`input_audio`,
`source_video`); a hosted API's clip takes none. Through the real router and supervisor, against
fakes: no account, no GPU.
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from fakes.harness import APP_KEY
from gpm_client import AsyncPoolClient, PoolClient
from gpm_server import video_jobs
from gpm_server.catalog import takes
from gpm_server.config import PoolConfig, SpeechDrivenConfig, VideoJobsConfig
from gpm_server.db import Database
from gpm_server.engines import ENGINE_SAID_INPUTS, INPUTS, NO_SOUND
from gpm_server.video_jobs import VideoRefused
from test_hosted_video import clip_pool as hosted_pool
from test_hosted_video import gemini, starts  # noqa: F401 - the fixture
from test_hosted_video import quick as hosted_quick  # noqa: F401 - the fixture
from test_hosted_video import start as hosted_start
from test_hosted_video import wait_for as hosted_wait_for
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

ON = {"enabled": True, "shared": True}


def read(raw: bytes, content_type="application/json", **settings):
    return video_jobs.read_request(content_type, raw, VideoJobsConfig(**settings), fps_of=lambda model: 8)


def body(**fields) -> bytes:
    return json.dumps({"model": "clips", "prompt": "a kite", "seconds": 1, "size": "64x64", **fields}).encode()


def form(**fields):
    boundary = "b0undary"
    out = b""
    for name, value in {"model": "clips", "prompt": "a kite", "seconds": "1", "size": "64x64", **fields}.items():
        for one in value if isinstance(value, list) else [value]:
            out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{one}\r\n").encode()
    return out + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


# --- the request ---


def test_sound_false_in_json_or_a_form_reaches_the_engines_inputs_and_true_asks_nothing():
    for asked in (read(body(sound=False)), read(*form(sound="false")), read(*form(sound=" FALSE "))):
        assert asked.inputs["sound"] is False and NO_SOUND in asked.carries
    for asked in (read(body(sound=True)), read(body(sound=None)), read(body()), read(*form(sound="true"))):
        assert "sound" not in asked.inputs and NO_SOUND not in asked.carries, "the model's own way: nothing sent"


@pytest.mark.parametrize("raw", [body(sound="no"), body(sound=0), body(sound=1), body(sound="false"),
                                 body(sound=[False]), form(sound="no"), form(sound="0"), form(sound="")])
def test_a_sound_not_true_or_false_is_refused(raw):
    raw, kind = raw if isinstance(raw, tuple) else (raw, "application/json")
    with pytest.raises(VideoRefused) as refused:
        read(raw, kind)
    assert (refused.value.status, refused.value.reason) == (400, "invalid_field") and "`sound`" in refused.value.detail


def test_sound_named_twice_is_refused():
    twice = b'{"model": "clips", "prompt": "a kite", "sound": false, "sound": true}'
    with pytest.raises(VideoRefused) as refused:
        read(twice)
    assert refused.value.reason == "ambiguous_field"
    with pytest.raises(VideoRefused) as refused:
        read(b'{"model": "clips", "prompt": "a kite", "Sound": false}')
    assert refused.value.reason == "ambiguous_field"
    with pytest.raises(VideoRefused) as refused:
        read(*form(sound=["false", "true"]))
    assert refused.value.reason == "bad_upload"


def test_sound_false_with_a_speech_track_or_a_source_clip_is_refused():
    track = "data:audio/wav;base64,UklGRg=="
    with pytest.raises(VideoRefused) as refused:
        read(body(sound=False, input_audio=track, consent=True, input_reference=data_url(png_header())),
             speech_driven=SpeechDrivenConfig(**ON))
    assert refused.value.reason == "invalid_field" and "input_audio" in refused.value.detail
    # The switch is held first, as for any track (D337).
    with pytest.raises(VideoRefused) as refused:
        read(body(sound=False, input_audio=track, consent=True))
    assert refused.value.reason == "speech_driven_off"
    source = {"model": "sounds", "source_video": "video_" + "0" * 32, "sound": False}
    with pytest.raises(VideoRefused) as refused:
        read(json.dumps(source).encode())
    assert refused.value.reason == "invalid_field" and "source_video" in refused.value.detail
    # `sound: true` with a source asks nothing: the job is read on (to its source, which is none here).
    with pytest.raises(VideoRefused) as refused:
        read(json.dumps({**source, "sound": True}).encode())
    assert refused.value.reason == "source_video_not_found"


def test_only_an_engine_says_a_build_takes_no_sound():
    silent = frozenset({NO_SOUND})
    assert NO_SOUND in INPUTS and NO_SOUND in ENGINE_SAID_INPUTS
    assert takes(silent, None) is None and takes(silent, frozenset({"image"})) is None, "nothing the catalog says"
    assert takes(silent, None, seen=None, engine_read=True) is False, "an engine that says nothing: not sent"
    assert takes(silent, None, seen=frozenset({"image"}), engine_read=True) is False
    assert takes(silent | {"image"}, None, seen=frozenset({"image", NO_SOUND}), engine_read=True) is True


# --- through the pool ---


def jobs_written(pool) -> int:
    return pool.database.query("SELECT COUNT(*) AS n FROM video_jobs")[0]["n"]


def test_sound_false_goes_to_a_build_whose_engine_says_it_takes_it(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool, agent=ClipAgent(inputs=["no_sound"]))
        started = start(pool, sound=False)
        assert started.status_code == 202, started.text
        assert wait_for(pool, started.json()["id"])["status"] == "completed"
        assert fake(pool).received[-1][1]["inputs"]["sound"] is False
        plain = start(pool, sound=True)
        assert plain.status_code == 202 and wait_for(pool, plain.json()["id"])["status"] == "completed"
        assert "sound" not in fake(pool).received[-1][1]["inputs"], "true is never sent"


@pytest.mark.parametrize("inputs", [None, [], ["image"]])
def test_an_older_agent_is_never_sent_sound_false_and_nothing_is_written(monkeypatch, inputs):
    """An agent before this release says nothing of what a clip's build takes (None), or says it
    without `no_sound`: its server would refuse the input, so the job is refused at once."""
    with clip_pool(monkeypatch) as pool:
        ready(pool, agent=ClipAgent(inputs=inputs))
        refused = start(pool, sound=False)
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert "no sound track" in refused.json()["detail"]
        assert jobs_written(pool) == 0
        assert start(pool).status_code == 202, "a job asking nothing is taken as before"


RENTS_CLIPS = {"provider": "fake", "engine": "pytorch", "workers": 1, "models": ["clips"],
               "bidding": {"premium": 0.02}, "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00}}


def test_a_machine_the_pool_could_rent_never_counts_for_sound_false(monkeypatch):
    """As for a speech track (D337): a rented host may keep an older agent, and the catalog
    cannot say a build is speech-driven — so a job no ready machine takes is refused at once, never
    queued for a machine to be rented. Nothing opens a lease here."""
    from fakes.harness import EngineSpec, pool_harness

    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    with pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["clips", "llama"], catalog={"clips": {"variants": [CLIPPER]}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05}},
        host_overrides={"mac": {"models": ["clips"],
                                "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
        rented=RENTS_CLIPS,
    ) as pool:
        assert any(holder.host_id is None for holder in pool.state._holders_of("clips"))
        ready(pool, agent=ClipAgent(inputs=[]))
        refused = start(pool, sound=False)
        assert (refused.status_code, refused.json()["reason"]) == (400, "input_not_accepted"), refused.text
        assert jobs_written(pool) == 0
        assert start(pool).status_code == 202, "a job asking nothing may still wait for a rented machine"


def test_a_queued_job_asking_no_sound_asks_the_shared_lease_for_no_machine(tmp_path):
    from gpm_server.supervisor.service import Supervisor

    config = PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["clips"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]}, "catalog": {"clips": {"variants": [CLIPPER]}}, "hosts": [],
        "rented": RENTS_CLIPS,
    })
    database = Database(tmp_path / "jobs.sqlite3")
    now = time.time()
    for n, inputs in enumerate(({"prompt": "a kite", "sound": False}, {"prompt": "a \"sound\": false kite"})):
        database.execute(
            "INSERT INTO video_jobs (id, owner, model, status, seconds, size, request, public_key, created_at, "
            "queued_at) VALUES (?, ?, 'clips', 'queued', 1, '64x64', ?, ?, ?, ?)",
            (f"video_{n:032d}", "owner", json.dumps(inputs), b"\0" * 32, now, now))
    try:
        supervisor = SimpleNamespace(config=config, db=database, MACHINE_ASKED_WINDOW_S=Supervisor.MACHINE_ASKED_WINDOW_S)
        assert Supervisor._asked_unserved(supervisor, frozenset({"clips"})) == {"clips": (0, 1)}, \
            "the silent job asks for none; the one whose prompt only says the words does"
    finally:
        database.close()


# --- a hosted API's clip ---


def test_a_hosted_clip_refuses_sound_false_and_drops_it_where_the_app_says(monkeypatch, gemini):  # noqa: F811
    fake_api, url = gemini
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        refused = hosted_start(pool, sound=False)
        assert (refused.status_code, refused.json()["reason"]) == (400, "unsupported_feature"), refused.text
        assert "`sound`" in refused.json()["detail"]
        assert fake_api.video_seen == [] and pool.database.query("SELECT id FROM video_jobs") == []
        dropped = hosted_start(pool, headers={"X-GPM-Unsupported": "drop"}, sound=False)
        assert dropped.status_code == 202, dropped.text
        assert dropped.headers["x-gpm-dropped"] == "sound"
        assert hosted_wait_for(pool, dropped.json()["id"])["status"] == "completed"
        assert "sound" not in json.dumps(starts(fake_api)[-1]["body"]), "the API is asked nothing of it"
        plain = hosted_start(pool, sound=True)
        assert plain.status_code == 202 and "x-gpm-dropped" not in plain.headers, "true asks nothing"


def test_a_job_whose_model_turned_hosted_while_it_waited_fails_rather_than_be_made_with_sound(monkeypatch, gemini):  # noqa: F811,E501
    """Accepted for a model its machines made, run once a hosted API makes it (the catalog
    changed): the API leaves no sound out, so the job fails, said, and the API is never asked."""
    from gpm_server import sealing

    fake_api, url = gemini
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        job_id = video_jobs.new_id()
        asked = video_jobs.VideoRequest(model="gem-clip", seconds=4, size="1280x720",
                                        inputs={"prompt": "a kite", "sound": False})
        video_jobs.VideoJobs(pool.database).create(job_id, video_jobs.owner_of(APP_KEY), None, asked,
                                                   sealing.public_key(APP_KEY, job_id), pool.state.config.pool.videos)
        said = hosted_wait_for(pool, job_id)
        assert said["status"] == "failed" and said["error"]["code"] == "engine_refused", said
        assert "cannot leave out" in said["error"]["message"]
        assert fake_api.video_seen == []


# --- the SDK ---


def test_both_clients_send_sound_only_where_it_is_given(monkeypatch):
    with clip_pool(monkeypatch) as pool:
        ready(pool, agent=ClipAgent(inputs=["no_sound"]))
        with PoolClient(base_url=pool.url + "/v1", api_key=APP_KEY) as sdk:
            job = sdk.create_video("clips", "a kite", seconds=1, size="480x832", sound=False)
            assert sdk.wait_for_video(job, timeout_s=15).status == "completed"
            assert fake(pool).received[-1][1]["inputs"]["sound"] is False
            job = sdk.create_video("clips", "a kite", seconds=1, size="480x832")
            assert sdk.wait_for_video(job, timeout_s=15).status == "completed"
            assert "sound" not in fake(pool).received[-1][1]["inputs"]
            with pytest.raises(TypeError):
                sdk.create_video("clips", "a kite", sound="false")

        async def run():
            async with AsyncPoolClient(base_url=pool.url + "/v1", api_key=APP_KEY) as sdk:
                job = await sdk.create_video("clips", "a kite", seconds=1, size="480x832", sound=False)
                return (await sdk.wait_for_video(job, timeout_s=15)).status

        assert asyncio.run(run()) == "completed"
        assert fake(pool).received[-1][1]["inputs"]["sound"] is False
