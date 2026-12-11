"""Sound from words on the `pytorch` engine's server (S29 stage 1: D-SOUND-KIND, D-SOUND-TASK).

No PyTorch, no model, no soundfile, no network: the build's pipeline is a stand-in named as Stable
Audio Open's is, taking what its call takes and answering a sound of the length asked, in two
channels, as diffusers answers one — `(batch, channels, frames)`; `soundfile` is `fakes.speech`'s.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import types
import wave

import httpx
import numpy
import pytest
from fakes.speech import Runtime, speech_entry, stand_in_soundfile
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.pytorch_server import BadInput, Cancelled, ModelFault, OutputFault, Server

GB = 10**9
TASK = "text-to-audio"
SHAPE = pytorch_builds.tasks()[TASK]["sounds"]["inputs"]
RATE = 44_100


class StableAudioPipeline:
    """A text-to-audio pipeline, by the name and call of diffusers' Stable Audio's: its longest sound
    is its transformer's sample size times its decoder's hop length over its rate (47.55 s), it calls
    back each step by the library's older callback, and answers a ramp of the length asked."""

    def __init__(self, channels=2, rate=RATE):
        self.calls: list[dict] = []
        self.channels = channels
        self.vae = types.SimpleNamespace(hop_length=2048, config=types.SimpleNamespace(sampling_rate=rate))
        self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(sample_size=1024))

    def __call__(self, prompt=None, audio_end_in_s=None, audio_start_in_s=0.0, num_inference_steps=100,
                 guidance_scale=7.0, negative_prompt=None, num_waveforms_per_prompt=1, eta=0.0, generator=None,
                 latents=None, initial_audio_waveforms=None, initial_audio_sampling_rate=None, return_dict=True,
                 callback=None, callback_steps=1, output_type="pt"):
        self.calls.append({"prompt": prompt, "seconds": audio_end_in_s, "steps": num_inference_steps,
                           "guidance": guidance_scale, "negative_prompt": negative_prompt, "generator": generator,
                           "waveforms": num_waveforms_per_prompt, "recording": initial_audio_waveforms,
                           "output_type": output_type, "callback_steps": callback_steps})
        for index in range(num_inference_steps):
            if callback is not None:
                callback(index, index, None)
        frames = int(audio_end_in_s * self.vae.config.sampling_rate)
        ramp = numpy.linspace(-0.5, 0.5, frames, dtype="float32")
        audios = numpy.stack([ramp * (1 if c == 0 else -1) for c in range(self.channels)])[None]
        return types.SimpleNamespace(audios=audios)


class SoundRuntime(Runtime):
    def generator(self, seed):
        return ("generator", seed)


def made(inputs, pipeline=None, step=lambda: None):
    pipeline = pipeline or StableAudioPipeline()
    return pipeline, pytorch_server.text_to_audio(pipeline, inputs, SoundRuntime(), step)


def frames_of(answer):
    with wave.open(io.BytesIO(base64.b64decode(answer["audio"]))) as reader:
        return reader.getnchannels(), reader.getframerate(), reader.getnframes(), reader.readframes(4)


# --- the runner ---


def test_a_sound_is_made_from_words_in_two_channels_at_its_models_rate_and_length():
    pipeline, answer = made({"prompt": "rain on a tin roof", "seconds": 2.5, "format": "wav"})
    call = pipeline.calls[0]
    assert call["prompt"] == "rain on a tin roof" and call["seconds"] == 2.5 and call["output_type"] == "np"
    assert call["waveforms"] == 1 and call["recording"] is None, "words in only: no recording is handed to it"
    assert call["generator"] == ("generator", answer["seed"]), "a seed drawn where none was asked, and said back"
    channels, rate, frames, first = frames_of(answer)
    assert (channels, rate, frames) == (2, RATE, int(2.5 * RATE))
    left, right = numpy.frombuffer(first, dtype="<i2")[:2]
    assert left == -right != 0, "the channels interleaved, each its own"
    assert answer["format"] == "wav" and answer["sample_rate"] == RATE and answer["channels"] == 2
    assert answer["audio_seconds"] == 2.5 and answer["steps"] == 100, "the pipeline's own steps where none asked"


def test_the_seed_steps_guidance_and_negative_prompt_asked_are_what_it_is_made_with():
    pipeline, answer = made({"prompt": "a door creaks", "seconds": 1.0, "seed": 7, "steps": 12, "guidance": 3.5,
                             "negative_prompt": "music"})
    call = pipeline.calls[0]
    assert (call["steps"], call["guidance"], call["negative_prompt"]) == (12, 3.5, "music")
    assert call["generator"] == ("generator", 7) and answer["seed"] == 7 and answer["steps"] == 12


def test_a_sound_longer_than_its_model_makes_is_refused_by_name_before_it_runs():
    pipeline = StableAudioPipeline()
    with pytest.raises(BadInput, match="seconds is at most 47.5"):
        made({"prompt": "wind", "seconds": 48.0}, pipeline)
    assert pipeline.calls == []
    assert pytorch_server.sound_limit(pipeline) == pytest.approx(1024 * 2048 / RATE)


def test_a_one_channel_sound_is_written_in_one():
    _, answer = made({"prompt": "a bell", "seconds": 0.5}, StableAudioPipeline(channels=1))
    assert frames_of(answer)[:3] == (1, RATE, RATE // 2) and answer["channels"] == 1


@pytest.mark.parametrize(("kind", "written"), [("flac", ("FLAC", "PCM_16", RATE)), ("mp3", ("MP3", "MPEG_LAYER_III", RATE)),
                                               ("opus", ("OGG", "OPUS", 48_000))])
def test_each_format_is_written_in_the_sounds_two_channels_and_opus_at_its_own_rate(monkeypatch, kind, written):
    files = stand_in_soundfile(monkeypatch)
    resampled = []

    def resample(samples, rate, to):
        resampled.append((numpy.shape(samples), rate, to))
        return numpy.zeros((int(len(samples) * to / rate), 2), dtype="float32")

    monkeypatch.setattr(pytorch_server, "resample", resample)
    _, answer = made({"prompt": "a bird", "seconds": 1.0, "format": kind})
    assert files[0][:3] == written and answer["sample_rate"] == written[2] and answer["channels"] == 2
    if kind == "opus":
        assert resampled == [((RATE, 2), RATE, 48_000)], "resampled each channel along time, held (frames, channels)"
        assert files[0][3] == 48_000
    else:
        assert resampled == [] and files[0][3] == RATE


def test_a_sound_is_stopped_at_the_step_its_caller_goes():
    pipeline, told = StableAudioPipeline(), []

    def going():
        told.append(1)
        if len(told) == 3:
            raise Cancelled("the caller went")

    with pytest.raises(Cancelled):
        made({"prompt": "thunder", "seconds": 1.0, "steps": 50}, pipeline, going)
    assert len(told) == 3 and pipeline.calls[0]["callback_steps"] == 1, "checked every step (D312's older callback)"


def test_a_pipeline_this_server_makes_no_sound_with_is_a_fault_of_the_build():
    class AudioLDM2Pipeline(StableAudioPipeline):
        pass

    with pytest.raises(ModelFault, match="not one this server makes sound with"):
        made({"prompt": "x", "seconds": 1.0}, AudioLDM2Pipeline())
    odd = StableAudioPipeline(rate=7)
    with pytest.raises(ModelFault, match="no rate"):
        made({"prompt": "x", "seconds": 1.0}, odd)


def test_samples_are_one_or_two_channels_held_frames_first():
    assert pytorch_server.channels_of(numpy.zeros(5)) == 1
    assert pytorch_server.channels_of(numpy.zeros((5, 2))) == 2
    with pytest.raises(OutputFault):
        pytorch_server.channels_of(numpy.zeros((5, 3)))
    with pytest.raises(OutputFault):
        pytorch_server.channels_of(numpy.zeros((2, 5, 1)))
    with wave.open(io.BytesIO(pytorch_server.wav_bytes(numpy.zeros((10, 2)), 8000))) as reader:
        assert (reader.getnchannels(), reader.getnframes()) == (2, 10)


def test_pcm_stays_one_channel_speech_and_a_sound_takes_no_pcm():
    with pytest.raises(BadInput, match="format is one of wav, flac, mp3, opus"):
        made({"prompt": "x", "seconds": 1.0, "format": "pcm"})


# --- the server, with a sound build in its plan ---


def sound_entry(**extra):
    """A sound build's plan entry as the agent writes it (D-SOUND-TASK)."""
    task = pytorch_builds.tasks()[TASK]
    entry = {"path": "/models/sounder", "task": TASK, "dtype": "float32", "variant": None,
             "pipeline": "StableAudioPipeline", "classes": {"pipelines": ["StableAudioPipeline"]},
             "reference_pictures": False, "memory_bytes": 6 * GB, "pinned": True, "sounds": task["sounds"]["inputs"],
             "deadline_s": task["sounds"]["deadline_s"], **extra}
    return {k: v for k, v in entry.items() if v is not None or k == "variant"}


def a_server(loaded):
    def load(entry, runtime):
        pipeline = StableAudioPipeline()
        loaded.append(pipeline)
        return pipeline

    return Server(None, runtime=SoundRuntime(), loader=load, available=lambda: 40 * GB, total=lambda: 48 * GB,
                  settle_s=0.0)


def planned(made_server, **entry):
    made_server.apply_plan(json.dumps({"reserve_bytes": 8 * GB, "builds": {"sounder": sound_entry(**entry)}}).encode())


def test_a_sound_build_is_warmed_up_by_a_second_of_one_step_and_answers_on_the_sound_path():
    loaded = []
    server = a_server(loaded)
    planned(server)
    assert server.builds["sounder"].loaded and not server.builds["sounder"].fault
    assert loaded[0].calls[0]["seconds"] == 1.0 and loaded[0].calls[0]["steps"] == 1
    out = server.predict("sounder", {"prompt": "a dog barks", "seconds": 3.0, "seed": 4}, lambda: False, sound=True)
    assert out["seed"] == 4 and out["channels"] == 2 and out["audio_seconds"] == 3.0


@pytest.mark.parametrize("inputs", [{"prompt": "a dog barks"}, {"prompt": "x", "seconds": 1.0}, {"text": "x"}])
def test_predict_is_refused_for_a_sound_build_whatever_it_is_sent(inputs):
    loaded = []
    server = a_server(loaded)
    planned(server, pinned=False)
    with pytest.raises(BadInput, match="/v1/predict is refused for it"):
        server.predict("sounder", inputs, lambda: False)
    assert loaded == [], "refused before the build is loaded"


@pytest.mark.parametrize(("inputs", "said"), [
    ({"seconds": 1.0}, "prompt"), ({"prompt": "x" * 2001}, "prompt"), ({"prompt": "x", "seconds": 0.1}, "seconds"),
    ({"prompt": "x", "steps": 0}, "steps"), ({"prompt": "x", "format": "pcm"}, "format"),
    ({"prompt": "x", "audio": "UklGRg=="}, "audio"), ({"prompt": "x", "seed": -1}, "seed"),
])
def test_a_sound_request_is_held_to_its_shape_before_its_build_is_loaded(inputs, said):
    loaded = []
    server = a_server(loaded)
    planned(server, pinned=False)
    with pytest.raises(BadInput, match=said):
        server.predict("sounder", inputs, lambda: False, sound=True)
    assert loaded == []


def test_a_build_of_another_task_is_never_asked_on_the_sound_path():
    server = Server(None, runtime=SoundRuntime(), loader=lambda e, r: None, available=lambda: 40 * GB,
                    total=lambda: 48 * GB)
    server.apply_plan(json.dumps({"builds": {"speaker": {**speech_entry(), "pinned": False}}}).encode())
    with pytest.raises(BadInput, match="makes no sound"):
        server.predict("speaker", {"prompt": "x"}, lambda: False, sound=True)


@pytest.mark.parametrize("change", [
    {"pipeline": "AudioLDM2Pipeline"}, {"turns": ["text_encoder"]}, {"quantized": "int8"},
    {"modular": {"blocks": "B", "drop": [], "components": {}}}, {"inputs": SHAPE}, {"sounds": None}, {"sounds": {}},
])
def test_a_plan_entry_that_is_not_a_sound_builds_whole_shape_is_refused(change):
    server = a_server([])
    planned(server, **change)
    assert server.builds["sounder"].fault and not server.builds["sounder"].loaded


def test_only_a_sound_build_names_a_sound_shape():
    server = Server(None, runtime=SoundRuntime(), loader=lambda e, r: None, available=lambda: 40 * GB,
                    total=lambda: 48 * GB)
    entry = {**sound_entry(), "task": "text-to-image", "pipeline": "StableDiffusionXLPipeline",
             "inputs": pytorch_builds.tasks()["text-to-image"]["predict"]["inputs"]}
    server.apply_plan(json.dumps({"builds": {"drawer": entry}}).encode())
    assert "only a sound build" in server.builds["drawer"].fault


def test_the_http_server_answers_sound_on_its_own_path_and_refuses_it_on_predict():
    server = a_server([])
    planned(server)
    http = pytorch_server.serve(server, 0)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{http.server_address[1]}"
        said = httpx.post(f"{url}/v1/sound", json={"model": "sounder", "inputs": {"prompt": "rain", "seconds": 1.0}})
        assert said.status_code == 200 and said.json()["outputs"]["channels"] == 2
        refused = httpx.post(f"{url}/v1/predict", json={"model": "sounder", "inputs": {"prompt": "rain"}})
        assert refused.status_code == 400 and "refused for it" in refused.json()["error"]["message"]
        streamed = httpx.post(f"{url}/v1/sound", json={"model": "sounder", "inputs": {"prompt": "rain"},
                                                       "progress": True})
        assert streamed.status_code == 400 and "answers whole" in streamed.json()["error"]["message"]
    finally:
        http.shutdown()
        http.server_close()
