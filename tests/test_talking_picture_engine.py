"""A talking picture's engine (S27 stage 2, D338): the `text-to-video` task's
`speech_driven` list, Kandinsky S2V's modular pipelines and `decode_in_tiles`. The clip's sound is
the track as sent, never marked (the owner, 2026-12-11).

A fake modular pipeline stands in for the model, a stand-in `soundfile` decodes the track: no
PyTorch, no model, no download, no network. The clip is encoded by the server's own code with PyAV
and read back.
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
import types
import wave

import av
import numpy
import pytest
from fakes.speech import stand_in_soundfile
from gpm_agent import pytorch_builds, pytorch_engine, pytorch_server
from gpm_agent.pytorch_builds import Refused, check_repository
from gpm_agent.pytorch_server import (
    SPEECH_DRIVEN,
    BadInput,
    Cancelled,
    ModelFault,
    Server,
    SpeechClip,
    SpeechTrack,
    checked_inputs,
)
from gpm_server.config import PoolConfig

GB = 10**9
COMMIT = "0123456789abcdef0123456789abcdef01234567"
S2V = "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers"
TASK = pytorch_builds.tasks()["text-to-video"]
SHAPE = TASK["predict"]["inputs"]
DISTILLED = "KandinskyS2VDistilledModularPipeline"


def wav(seconds=3.0, rate=48_000, channels=2):
    """A recording each channel of which is told apart: a slow rise on the left, a fall on the right."""
    count = int(seconds * rate)
    left = numpy.linspace(-0.5, 0.5, count)
    columns = [left, -left][:channels]
    samples = (numpy.stack(columns, axis=1) * 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(samples.tobytes())
    return out.getvalue()


def b64(data):
    return base64.b64encode(data).decode()


def track(seconds=3.0, rate=48_000, channels=2):
    return checked_inputs({"prompt": None, "audio": b64(wav(seconds, rate, channels)), "width": 64, "height": 64,
                           "frames": math.ceil(seconds * 25), "fps": 25}, SHAPE)["audio"]


# --- the task's list and the server's (stage 2) ---


def test_the_servers_speech_driven_pipelines_are_the_tasks_own_and_none_is_marked():
    spec = TASK["speech_driven"]
    assert SPEECH_DRIVEN == spec["pipelines"]
    assert "watermark" not in spec and TASK["roles"] == ["main"], "no generator beside the build (Q6: no)"
    assert not hasattr(pytorch_server, "SPEECH_WATERMARK")
    assert set(TASK["modular"]) == set(spec["pipelines"]) | set(TASK["modular_clips"]["pipelines"]), \
        "the task's only modular pipelines but those that make a clip with its sound (D390)"
    assert set(spec["pipelines"]) <= set(TASK["start_picture"]["pipelines"]), "a picture is required"
    for name in spec["pipelines"]:
        modular = TASK["modular"][name]
        assert set(modular["required"]) == {"audio", "image"} and "prompt" in modular["inputs"], name


def test_a_track_is_read_from_its_header_and_bounded_by_its_shape_never_decoded_there(monkeypatch):
    stand_in_soundfile(monkeypatch)
    read = checked_inputs({"audio": b64(wav(12.0)), "image": None, "width": 512, "height": 768, "frames": 300,
                           "fps": 25}, SHAPE)
    heard = read["audio"]
    assert isinstance(heard, SpeechTrack) and (heard.kind, heard.rate, heard.channels) == ("wav", 48_000, 2)
    assert heard.seconds == pytest.approx(12.0) and read["frames"] == 300, "a track's clip passes 241 frames"
    assert "prompt" not in read and sys_opened() == [], "no prompt needed beside a track; nothing decoded"
    with pytest.raises(BadInput, match="frames is from 1 to 241"):
        checked_inputs({"prompt": "waves", "width": 64, "height": 64, "frames": 300}, SHAPE)
    with pytest.raises(BadInput, match="'prompt' is missing"):
        checked_inputs({"width": 64, "height": 64, "frames": 5}, SHAPE)
    with pytest.raises(BadInput, match="base64"):
        checked_inputs({"audio": "@@@@", "width": 64, "height": 64, "frames": 5}, SHAPE)
    with pytest.raises(BadInput, match="1 to 86400 seconds"):
        checked_inputs({"audio": b64(wav(0.5)), "width": 64, "height": 64, "frames": 5}, SHAPE)


def sys_opened():
    import sys

    return sys.modules["soundfile"].opened


# --- the runner, against a fake pipeline ---


class FakeScheduler:
    def __init__(self):
        self.steps = 0

    def step(self, model_output, timestep, sample):
        self.steps += 1
        return sample


class FakeSpeechPipeline:
    """Kandinsky S2V's modular pipeline, as the server calls it: a picture and one channel of speech
    in, a clip out — drawn `chunk_frames` at a time, its scheduler stepped each step of each chunk,
    and trimmed to the track's length at its rate, as the library's decode step trims it."""

    def __init__(self):
        self.scheduler = FakeScheduler()
        self.calls = []

    def __call__(self, audio, image, output, output_type, num_inference_steps=16, fps=25, height=64, width=64,
                 prompt=None, generator=None):
        self.calls.append({"audio": audio, "image": image, "output": output, "steps": num_inference_steps,
                           "fps": fps, "prompt": prompt, "size": (width, height)})
        seconds = len(audio) / 16_000
        chunks = max(1, math.ceil(seconds * fps / 125))
        for _ in range(chunks):
            for index in range(num_inference_steps):
                self.scheduler.step(None, 1000 - index, None)
        made = min(chunks * 125, int(seconds * fps))
        shades = numpy.linspace(0.1, 0.9, made, dtype=numpy.float32)
        return [numpy.ones((made, height, width, 3), dtype=numpy.float32) * shades[:, None, None, None]]


INPUTS = {"num_inference_steps": 16, "fps": 25, "height": None, "width": None, "prompt": "default", "generator": None,
          "audio": None, "image": None, "output_type": "np", "num_latent_frames": 32, "num_chunks": None,
          "scale_factor": None}


def speech_clip(most_seconds=300.0):
    return SpeechClip(FakeSpeechPipeline(), dict(INPUTS), {}, most_seconds, 16_000, 125)


class Runtime:
    device = "cpu"

    def generator(self, seed):
        return ("generator", seed)


@pytest.fixture
def no_torch(monkeypatch):
    """The track's resampling by linear interpolation, in place of torchaudio's."""
    stand_in_soundfile(monkeypatch)

    def resample(samples, rate, to):
        count = int(round(len(samples) * to / rate))
        return numpy.interp(numpy.linspace(0, len(samples) - 1, count), numpy.arange(len(samples)), samples)

    monkeypatch.setattr(pytorch_server, "resample", resample)


def clip_inputs(seconds=3.0, fps=25, **more):
    return {"audio": track(seconds), "image": "a picture", "width": 64, "height": 64,
            "frames": math.ceil(round(seconds * fps, 6)), "fps": fps, "steps": 2, "seed": 3, **more}


def sound_of(data):
    with av.open(io.BytesIO(data)) as container:
        audio = container.streams.audio[0]
        frames = sum(1 for _ in container.decode(container.streams.video[0]))
        return frames, audio.rate, audio.channels, float(container.duration) / av.time_base


def test_the_pipeline_hears_one_channel_at_its_rate_and_the_clips_sound_is_the_track_unmarked(no_torch,
                                                                                               monkeypatch):
    clip = speech_clip()
    told, encoded = [], []
    encode = pytorch_server.encode_clip

    def spy(frames, fps, step, **options):
        encoded.append(options.get("sound"))
        return encode(frames, fps, step, **options)

    monkeypatch.setattr(pytorch_server, "encode_clip", spy)
    inputs = clip_inputs(3.0)
    answer = pytorch_server.speech_to_video(clip, inputs, Runtime(), lambda *said: told.append(said))
    call = clip.pipeline.calls[0]
    heard = call["audio"]
    assert heard.dtype == numpy.float32 and heard.ndim == 1 and len(heard) == 48_000, "3 s at 16 kHz, one channel"
    assert float(heard.min()) >= -1.0 and float(heard.max()) <= 1.0
    assert abs(float(heard.mean())) < 0.01, "the two channels, opposite, averaged"
    assert call["image"] == "a picture" and call["output"] == "videos" and call["fps"] == 25
    assert call["prompt"] is None, "the pipeline's own prompt where the job sends none"
    # The clip's sound is the track's own — its rate, its channels, its very samples — never marked.
    samples, rate = inputs["audio"].decode()
    assert encoded[0][1] == rate == 48_000 and numpy.array_equal(encoded[0][0], samples)
    frames, rate, channels, seconds = sound_of(base64.b64decode(answer["video"]))
    assert frames == answer["frames"] == 75 and channels == answer["audio_channels"] == 2
    assert rate == answer["audio_rate"] == 48_000
    assert seconds == pytest.approx(3.0, abs=0.1), "the sound cut with the frames"
    # Progress: each step of each chunk, then each frame encoded.
    assert told[0] == (0, 2) and (2, 2) in told


def test_a_twelve_second_track_is_three_chunks_of_steps_and_every_frame_comes_back(no_torch):
    clip = speech_clip()
    told = []
    answer = pytorch_server.speech_to_video(clip, clip_inputs(12.0), Runtime(), lambda *said: told.append(said))
    assert clip.pipeline.scheduler.steps == 2 * 3 and told[0] == (0, 6) and (6, 6) in told
    assert answer["frames"] == 300 and answer["steps"] == 2


def test_a_run_stops_at_its_schedulers_step(no_torch):
    clip = speech_clip()

    def step(done=None, total=None):
        if done == 3:
            raise Cancelled("the caller went")

    with pytest.raises(Cancelled):
        pytorch_server.speech_to_video(clip, clip_inputs(12.0), Runtime(), step)
    assert clip.pipeline.scheduler.steps == 2, "stopped at its third step, checked before it ran"


def test_a_track_past_what_the_build_hears_is_refused_before_it_is_decoded(no_torch):
    import sys

    clip = speech_clip(most_seconds=10.0)
    with pytest.raises(BadInput, match="hears at most 10 s"):
        pytorch_server.speech_to_video(clip, clip_inputs(12.0), Runtime(), lambda *said: None)
    assert sys.modules["soundfile"].opened == [] and clip.pipeline.calls == []
    with pytest.raises(BadInput, match="frames is the speech track's length"):
        pytorch_server.speech_to_video(speech_clip(), clip_inputs(3.0, frames=40), Runtime(), lambda *said: None)
    with pytest.raises(BadInput, match="send `image`"):
        pytorch_server.speech_to_video(speech_clip(), clip_inputs(3.0, image=None), Runtime(), lambda *said: None)
    # Its clip's sound is the track it follows (D376): a clip without sound is refused.
    with pytest.raises(BadInput, match="carries the speech track"):
        pytorch_server.speech_to_video(speech_clip(), clip_inputs(3.0, sound=False), Runtime(), lambda *said: None)


def test_a_track_sent_to_a_build_that_follows_none_is_refused():
    with pytest.raises(BadInput, match="takes no speech track"):
        pytorch_server.text_to_video(object(), {"audio": "x", "prompt": "p"}, Runtime(), lambda *said: None)


# --- the build: its plan entry, its memory, what it says it takes ---


def speech_entry(tmp_path, **extra):
    folder = tmp_path / "talker"
    (folder / "tokenizer").mkdir(parents=True)
    (folder / "tokenizer" / "processor_config.json").write_text(json.dumps(
        {"feature_extractor": {"n_samples": 4_800_000, "sampling_rate": 16_000}}))
    entry = {"path": str(folder), "task": "text-to-video", "dtype": "bfloat16", "variant": None,
             "pipeline": DISTILLED, "classes": {"pipelines": [DISTILLED]}, "inputs": SHAPE,
             "deadline_s": TASK["deadline_s"], "start_picture": True, "memory_bytes": 13 * GB, "pinned": True,
             "unguided": True, "speech_driven": True, "decode_in_tiles": True,
             "modular": {"blocks": "KandinskyS2VDistilledAutoBlocks", "drop": [], "components": {
                 "tokenizer": ["transformers", "Qwen2_5OmniProcessor", "tokenizer"],
                 "vae": ["diffusers", "AutoencoderKLHunyuanVideo", "vae"]}}}
    entry.update(extra)
    return {k: v for k, v in entry.items() if v is not None}


def test_a_speech_driven_builds_limit_is_its_processors_own(tmp_path):
    entry = speech_entry(tmp_path)
    assert pytorch_server.speech_limit(entry) == 300.0
    (tmp_path / "talker" / "tokenizer" / "processor_config.json").write_text("{}")
    with pytest.raises(ModelFault, match="longest track it hears"):
        pytorch_server.speech_limit(entry)


@pytest.mark.parametrize("change,said", [
    ({"pipeline": "WanPipeline", "modular": None}, "not a speech-driven pipeline"),
    ({"speech_driven": None}, "only modular pipelines this server makes clips with are speech-driven"),
    ({"speech_driven": "yes"}, "not a speech-driven pipeline"),
    ({"turns": ["text_encoder"]}, "not a speech-driven pipeline"),
    ({"decode_in_tiles": "yes"}, "how its decoder decodes"),
    ({"decode_in_tiles": 1}, "how its decoder decodes"),
])
def test_a_plan_for_a_speech_driven_build_this_server_cannot_serve_is_that_builds_failure(tmp_path, change, said):
    entry = speech_entry(tmp_path)
    entry.update(change)
    entry = {k: v for k, v in entry.items() if v is not None}
    with pytest.raises(ModelFault, match=said):
        pytorch_server._checked_entry("talker", entry)


def test_the_decoder_decodes_in_tiles_where_the_build_says_so_and_never_whole_in_its_place():
    told = []
    vae = types.SimpleNamespace(enable_tiling=lambda: told.append("tiles"))
    assert pytorch_server.decode_in_tiles({"task": "text-to-video", "decode_in_tiles": True}, vae) is True
    assert told == ["tiles"]
    with pytest.raises(ModelFault, match="cannot"):
        pytorch_server.decode_in_tiles({"task": "text-to-video", "decode_in_tiles": True}, object())
    with pytest.raises(ModelFault, match="cannot"):
        pytorch_server.decode_in_tiles({"task": "text-to-video", "decode_in_tiles": True}, None)


def test_a_clips_decoder_decodes_in_tiles_by_default_wherever_it_can_and_whole_where_it_cannot():
    """D377: a clip's build that says nothing decodes in tiles where its decoder can, and
    whole — never refused — where it cannot; `false` decodes whole; a picture's build is never tiled."""
    told = []
    vae = types.SimpleNamespace(enable_tiling=lambda: told.append("tiles"))
    assert pytorch_server.decode_in_tiles({"task": "text-to-video"}, vae) is True and told == ["tiles"]
    assert pytorch_server.decode_in_tiles({"task": "text-to-video"}, object()) is False, "no refusal"
    assert pytorch_server.decode_in_tiles({"task": "text-to-video"}, None) is False
    assert pytorch_server.decode_in_tiles({"task": "text-to-video", "decode_in_tiles": False}, vae) is False
    assert pytorch_server.decode_in_tiles({"task": "text-to-image"}, vae) is False
    assert told == ["tiles"], "decoded whole where it says false, and a picture's decoder left as it is"


@pytest.mark.parametrize("said,can,tiles", [(None, True, True), (None, False, False), (True, True, True),
                                            (False, True, False)])
def test_a_speech_driven_build_is_loaded_with_its_decoder_as_its_entry_says(tmp_path, monkeypatch, said, can, tiles):
    told = []
    vae = types.SimpleNamespace(enable_tiling=lambda: told.append("tiles")) if can else object()
    blocks = types.SimpleNamespace(inputs=[])
    monkeypatch.setattr(pytorch_server, "_modular_loaded",
                        lambda entry, runtime: (blocks, FakeSpeechPipeline(), {"vae": vae}))
    loaded = pytorch_server.load_speech_clip(speech_entry(tmp_path, decode_in_tiles=said), Runtime())
    assert loaded.decodes_in_tiles is tiles and told == (["tiles"] if tiles else [])


def test_a_speech_driven_build_is_warmed_up_with_its_picture_and_a_second_of_silence(tmp_path):
    warm = pytorch_server.warm_up_of(speech_entry(tmp_path))
    assert isinstance(warm["audio"], SpeechTrack) and warm["audio"].seconds == 1.0 and warm["audio"].rate == 16_000
    assert warm["frames"] == warm["fps"] and warm["image"].size == (warm["width"], warm["height"])
    assert "prompt" not in warm and warm["guidance"] == 1.0


class Loads:
    def __init__(self, tiles=False):
        self.clips = []
        self.tiles = tiles

    def __call__(self, entry, runtime):
        runtime.allocated_now += 5 * GB
        made = speech_clip()
        made.decodes_in_tiles = self.tiles  # what its load found, as `load_speech_clip` says it
        self.clips.append(made)
        return made


class MetalRuntime:
    device = "mps"

    def __init__(self):
        self.allocated_now = 0

    def unavailable(self):
        return None

    def budget(self):
        return 36 * GB

    def allocated(self):
        return self.allocated_now

    def release(self):
        pass

    def dtype(self, name):
        return name

    def generator(self, seed):
        return ("generator", seed)


@pytest.mark.parametrize("said,found,tiles", [
    (True, True, True), (False, False, False),
    # Unsaid (D377): as its load found — in tiles where its decoder can, whole where not.
    (None, True, True), (None, False, False)])
def test_a_twelve_second_clip_is_counted_as_one_chunk_on_the_card_and_all_its_frames_beside_it(
        tmp_path, no_torch, monkeypatch, said, found, tiles):
    """D263's figures for such a build are keyed by one chunk's frames — the card's work — while the
    frames handed back, and the track decoded, are counted for the whole clip beside it. From review:
    its decoder's last pass decodes the whole clip, so only a decoder in tiles keeps the card's work to
    a chunk's; one decoding whole is counted at the clip's every frame."""
    runtime, loads = MetalRuntime(), Loads(found)
    made = Server(None, runtime=runtime, loader=loads, available=lambda: 40 * GB, total=lambda: 48 * GB,
                  sleep=lambda s: time.sleep(0.01), settle_s=0.0)
    made.reserve = 4 * GB
    entry = speech_entry(tmp_path, decode_in_tiles=said)
    made.apply_plan(json.dumps({"reserve_bytes": 4 * GB, "builds": {"talker": entry}}).encode())
    started = []
    original = Server._start_clip

    def spy(self, build, gone, deadline, pixels, frames, drawn=None, beside=0):
        started.append((pixels, frames, drawn, beside))
        return original(self, build, gone, deadline, pixels, frames, drawn, beside)

    monkeypatch.setattr(Server, "_start_clip", spy)
    answer = made.predict("talker", {"audio": b64(wav(12.0)), "image": png(), "width": 64, "height": 64,
                                     "frames": 300, "fps": 25, "steps": 2}, lambda: False)
    assert answer["frames"] == 300
    pixels, frames, drawn, beside = started[-1]
    chunk = 125 if tiles else 300
    assert (pixels, frames, drawn) == (64 * 64, 300, chunk)
    assert beside == track(12.0).decoded_bytes > 12 * 48_000 * 2 * 4
    measured = made.builds["talker"]
    assert (64 * 64, chunk) in measured.clips, "measured by what the card drew at once"
    assert (measured.by_clip_tiled if tiles else measured.by_clip) is measured.clips, \
        "a tiled clip's figure kept apart from a whole one's (D377)"
    assert not (measured.by_clip if tiles else measured.by_clip_tiled)
    row = made.describe()["data"][0]
    assert row["inputs"] == ["image", "speech_track"] and row["unguided"] is True
    assert row["decode_in_tiles"] is tiles, "whether it decodes in tiles, said beside what it takes"
    with pytest.raises(BadInput, match="send `audio`"):
        made.predict("talker", {"prompt": "p", "image": png(), "width": 64, "height": 64, "frames": 5}, lambda: False)


def png():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 30, 30)).save(out, format="PNG")
    return b64(out.getvalue())


# --- the agent: the repository, `decode_in_tiles` and the build's folder ---


def s2v_repository():
    """Shaped like Kandinsky S2V Lite distilled's diffusers repository (read 2026-12-11): every
    component from its own repository, the speech-and-text encoder in one file."""
    def entry(library, name, folder):
        return [library, name, {"pretrained_model_name_or_path": S2V, "revision": None, "subfolder": folder,
                                "type_hint": [library, name], "variant": None}]

    index = {"_blocks_class_name": "KandinskyS2VDistilledAutoBlocks", "_class_name": DISTILLED,
             "_diffusers_version": "0.43.0",
             "transformer": entry("diffusers", "KandinskyS2VTransformer3DModel", "transformer"),
             "vae": entry("diffusers", "AutoencoderKLHunyuanVideo", "vae"),
             "text_encoder": entry("transformers", "Qwen2_5OmniThinkerForConditionalGeneration", "text_encoder"),
             "tokenizer": entry("transformers", "Qwen2_5OmniProcessor", "tokenizer"),
             "text_encoder_2": entry("transformers", "CLIPTextModel", "text_encoder_2"),
             "tokenizer_2": entry("transformers", "CLIPTokenizer", "tokenizer_2"),
             "scheduler": entry("diffusers", "PiflowScheduler", "scheduler")}
    texts = {
        "modular_model_index.json": json.dumps(index),
        "transformer/config.json": json.dumps({"_class_name": "KandinskyS2VTransformer3DModel"}),
        "vae/config.json": json.dumps({"_class_name": "AutoencoderKLHunyuanVideo"}),
        "text_encoder/config.json": json.dumps({"architectures": ["Qwen2_5OmniThinkerForConditionalGeneration"]}),
        "tokenizer/processor_config.json": json.dumps({"feature_extractor": {"n_samples": 4_800_000,
                                                                             "sampling_rate": 16_000}}),
        "tokenizer/tokenizer.json": json.dumps({"model": {"type": "BPE"}}),
        "tokenizer/tokenizer_config.json": json.dumps({"processor_class": "Qwen2_5OmniProcessor"}),
        "text_encoder_2/config.json": json.dumps({"architectures": ["CLIPTextModel"]}),
        "tokenizer_2/tokenizer_config.json": json.dumps({"tokenizer_class": "CLIPTokenizer"}),
        "tokenizer_2/vocab.json": json.dumps({"a": 0}),
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "PiflowScheduler"}),
    }
    files = {path: len(text) for path, text in texts.items()}
    files.update({"transformer/diffusion_pytorch_model.safetensors": 4_540_000_000,
                  "vae/diffusion_pytorch_model.safetensors": 986_000_000,
                  "text_encoder/model.safetensors": 17_860_000_000, "tokenizer/chat_template.jinja": 1_000,
                  "text_encoder_2/model.safetensors": 492_000_000, "tokenizer_2/merges.txt": 500_000,
                  "README.md": 9_000})
    return files, texts


def test_kandinsky_s2v_is_a_speech_driven_build_of_its_own_repository_and_draws_without_guidance():
    files, texts = s2v_repository()
    found = check_repository("text-to-video", files, texts, repository=S2V)
    assert found.class_name == DISTILLED and found.modular["drop"] == []
    assert set(found.modular["components"]) == {"transformer", "vae", "text_encoder", "tokenizer", "text_encoder_2",
                                                "tokenizer_2", "scheduler"}
    assert "README.md" not in found.files and "tokenizer/chat_template.jinja" in found.files
    assert pytorch_builds.speech_driven("text-to-video", DISTILLED) == {"rate": 16_000, "chunk_frames": 125}
    assert pytorch_engine._draws_unguided(TASK, found), "PiflowScheduler: distilled, no guidance (D297)"
    assert pytorch_engine._requires_a_picture(TASK, found)


def test_the_fetched_tree_of_a_speech_driven_build_is_its_own_repositorys_files_alone(tmp_path):
    files, texts = s2v_repository()
    root = tmp_path / "build"
    for path in files:
        if path == "README.md":
            continue
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(texts[path].encode() if path in texts else b"\0" * 8)
    found = pytorch_builds.check_tree("text-to-video", root, repository=S2V)
    assert found.class_name == DISTILLED
    (root / "watermark").mkdir()
    (root / "watermark" / "generator.safetensors").write_bytes(b"\0" * 64)
    with pytest.raises(Refused, match="not one of the files"):
        pytorch_builds.check_tree("text-to-video", root, repository=S2V)


def test_the_agent_reads_tiles_as_data_and_every_folder_keeps_its_name():
    said = {"engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16", "decode_in_tiles": True,
            "weights": [{"hub": S2V, "revision": COMMIT, "role": "main"}]}
    spec = pytorch_engine.checked_spec("talker", said)
    assert spec["hub"] == S2V and spec["decode_in_tiles"] is True and "watermark" not in spec
    plain = pytorch_engine.checked_spec("talker", {k: v for k, v in said.items() if k != "decode_in_tiles"})
    assert plain["decode_in_tiles"] is None, "unset: the engine's default, tiles where the decoder can"
    whole = pytorch_engine.checked_spec("talker", {**said, "decode_in_tiles": False})
    assert whole["decode_in_tiles"] is False
    old = json.dumps({"task": "text-to-video", "variant": None, "include": None}, sort_keys=True)
    import hashlib

    assert pytorch_engine.directory_name(plain) == pytorch_engine.directory_name(spec) == \
        f"{S2V.replace('/', '__')}.{COMMIT}." + hashlib.sha256(old.encode()).hexdigest()[:12], \
        "tiles change how it decodes, not which files it holds"


def pool_config(*builds):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": ["chatter"], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "catalog": {"talk": {"variants": list(builds), "workloads_only": True},
                    "chatter": {"variants": [{"tag": "chatter:7b"}]}},
        "hosts": [{"id": "mac", "kind": "local", "models": ["chatter"],
                   "transport": {"type": "http", "base_url": "http://127.0.0.1:11434"}}],
    })


def test_the_pool_sends_decode_in_tiles_and_holds_it_to_a_clips_build():
    talker = {"tag": "talker", "engine": "pytorch", "task": "text-to-video", "dtype": "bfloat16", "fps": 25,
              "steps": 16, "unguided": True, "decode_in_tiles": True,
              "weights": {"hub": S2V, "revision": COMMIT}}
    sent = pool_config(talker).trained_build_specs(["talker"])["talker"]
    assert sent["decode_in_tiles"] is True
    plain = {k: v for k, v in talker.items() if k != "decode_in_tiles"}
    assert "decode_in_tiles" not in pool_config(plain).trained_build_specs(["talker"])["talker"], \
        "an older agent is sent nothing new for a build that does not use it"
    assert pool_config(plain).catalog["talk"].variants[0].decode_in_tiles is None, \
        "unset: its agent's default, in tiles wherever the decoder can (D377)"
    whole = pool_config({**talker, "decode_in_tiles": False})
    assert whole.trained_build_specs(["talker"])["talker"]["decode_in_tiles"] is False, "the opt-out is sent"
    with pytest.raises(ValueError, match="decode_in_tiles"):
        pool_config({**talker, "decode_in_tiles": "sometimes"})
    with pytest.raises(ValueError, match="makes no clip"):
        pool_config({"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
                     "decode_in_tiles": False, "weights": {"hub": "owner/drawing", "revision": COMMIT}})
    picture = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
               "decode_in_tiles": True, "weights": {"hub": "owner/drawing", "revision": COMMIT}}
    with pytest.raises(ValueError, match="makes no clip"):
        pool_config(picture)
    with pytest.raises(ValueError, match="role 'watermark' is not one text-to-video takes"):
        pool_config({**talker, "weights": [{"hub": S2V, "revision": COMMIT},
                                           {"hub": "owner/mark", "revision": COMMIT, "role": "watermark"}]})


@pytest.mark.parametrize("said", [True, False, None])
def test_every_speech_driven_build_is_planned_unguided_whole_and_speech_driven(tmp_path, monkeypatch, said):
    """From review: the guided S2V pipeline's blocks take no guidance either — its guider draws at
    its own — and its engine refuses a `guidance` over 1, so the pool must be told (D326), or a job
    asking for guidance is sent, refused, and its app's daily count spent for nothing. Both builds
    are planned `unguided`, whole and `speech_driven`, with tiles where the entry says so."""
    import dataclasses

    from test_agent_pytorch import SPEC, TAG, engine_for

    clip_spec = {**SPEC, "task": "text-to-video", "dtype": "bfloat16", "decode_in_tiles": True}
    if said is not True:
        clip_spec = {k: v for k, v in {**clip_spec, "decode_in_tiles": said}.items() if v is not None}
    engine = engine_for(tmp_path, spec=clip_spec, reserve_memory_gb=2)
    engine._metal_budget = int(40.2 * GB)
    monkeypatch.setattr(pytorch_engine.modelhub, "is_complete", lambda directory: True)
    files, texts = s2v_repository()
    distilled = check_repository("text-to-video", files, texts, repository=S2V)
    guided = dataclasses.replace(distilled, class_name="KandinskyS2VModularPipeline", components=tuple(
        (library, "FlowMatchEulerDiscreteScheduler" if name == "PiflowScheduler" else name)
        for library, name in distilled.components))
    assert not pytorch_engine._draws_unguided(TASK, guided), "no distilled scheduler: guided by its files"
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    for found in (distilled, guided):
        monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory, found=found: found)
        build = engine._plan()["builds"][TAG]
        assert build["speech_driven"] is True and build["unguided"] is True, found.class_name
        assert "turns" not in build and "watermark" not in build
        # Its decoder as its entry says; unsaid, nothing is planned, and its server tiles where it can.
        assert build.get("decode_in_tiles") is said
