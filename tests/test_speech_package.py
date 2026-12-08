"""Speech from text by a model package in the `pytorch` engine (S24 stages 1, 2 and 4; D265 to D269).

No PyTorch, no model, no soundfile, no network: the check is pure; the server's speech runner is
given a model that says silence, a watermark that marks it and a Hebrew step that writes a vowel
(`fakes.speech`); the loaders are read with stand-in modules that record how they were called.
"""

from __future__ import annotations

import base64
import io
import json
import re
import struct
import sys
import types
import wave

import numpy
import pytest
from fakes.speech import (
    MARK,
    RATE,
    VOWEL,
    Mark,
    Runtime,
    Speaker,
    Vowels,
    speech_entry,
    speech_loader,
    stand_in_soundfile,
)
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.pytorch_builds import Refused, check_repository
from gpm_agent.pytorch_server import BadInput, ModelFault, Server, Speaking, checked_inputs
from gpm_server import audio_header

GB = 10**9
TASK = "text-to-speech"
SHAPE = pytorch_builds.tasks()[TASK]["speech"]["inputs"]
REPO = "someone/voxcpm2-speech"
#: Phonikud's marks for how a text is read (D275): ole on the letter whose vowel is stressed, meteg
#: on a letter whose shva is spoken.
STRESS, SPOKEN = "\u05ab", "\u05bd"


# --- the repository's check (D265, D266, D267) ---


def converted_repository(hebrew=True):
    """Shaped like a converted speech build: VoxCPM2's files at the root, every weights file
    safetensors, no code; AudioSeal's generator in `watermark/`; Phonikud's model in `hebrew/`."""
    files = {".gitattributes": 1519, "LICENSE": 11298, "README.md": 2029, "audiovae.safetensors": 376890060,
             "config.json": 4336, "model.safetensors": 4580080592, "special_tokens_map.json": 1632,
             "tokenizer.json": 3676772, "tokenizer_config.json": 4953,
             "watermark/config.json": 900, "watermark/generator.safetensors": 58_000_000}
    texts = {
        "config.json": json.dumps({"architecture": "voxcpm2", "lm_config": {"hidden_size": 2048},
                                   "audio_vae_config": {"sample_rate": 16000}, "dtype": "bfloat16"}),
        "special_tokens_map.json": json.dumps({"bos_token": {"content": "<s>"}}),
        "tokenizer.json": json.dumps({"model": {"type": "BPE"}}),
        "tokenizer_config.json": json.dumps({"tokenizer_class": "LlamaTokenizerFast", "bos_token": "<s>"}),
        "watermark/config.json": json.dumps({"architecture": "audioseal_wm", "nbits": 16}),
    }
    if hebrew:
        files.update({"hebrew/config.json": 800, "hebrew/model.safetensors": 1_223_063_808,
                      "hebrew/tokenizer.json": 40_000, "hebrew/tokenizer_config.json": 1200, "hebrew/vocab.txt": 3000})
        texts.update({"hebrew/config.json": json.dumps({"architectures": ["PhonikudModel"], "model_type": "bert"}),
                      "hebrew/tokenizer.json": json.dumps({"model": {"type": "WordPiece"}}),
                      "hebrew/tokenizer_config.json": json.dumps({"tokenizer_class": "BertTokenizer"})})
    return files, texts


ROOT_FILES = ("audiovae.safetensors", "config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
              "tokenizer_config.json")
WATERMARK_FILES = ("watermark/config.json", "watermark/generator.safetensors")
#: The root's own files by name: a pattern's `*` reaches into the parts' folders too.
ROOT_INCLUDE = ["config.json", "tokenizer*.json", "special_tokens_map.json", "model.safetensors", "audiovae.safetensors"]
HEBREW_FILES = ("hebrew/config.json", "hebrew/model.safetensors", "hebrew/tokenizer.json",
                "hebrew/tokenizer_config.json", "hebrew/vocab.txt")


def test_a_converted_speech_repository_is_its_root_files_its_watermark_and_its_hebrew_step():
    files, texts = converted_repository()
    found = check_repository(TASK, files, texts, repository=REPO)
    assert found.task == TASK and found.class_name == "VoxCPM2Model"
    assert found.files == tuple(sorted(ROOT_FILES + WATERMARK_FILES + HEBREW_FILES)), \
        "never the licence, the card or git's own file"
    assert found.size_bytes == sum(files[p] for p in found.files) and found.components == ()
    assert pytorch_builds.parts_present(TASK, found.files) == ("hebrew", "watermark")


def test_the_hebrew_step_is_off_where_the_repository_has_none_or_the_include_leaves_it_out_whole():
    files, texts = converted_repository(hebrew=False)
    found = check_repository(TASK, files, texts)
    assert pytorch_builds.parts_present(TASK, found.files) == ("watermark",)
    files, texts = converted_repository()
    # A pattern's `*` reaches into folders, so the root's files are named to leave the step out.
    narrowed = check_repository(TASK, files, texts, include=["config.json", "tokenizer*.json", "special_tokens_map.json",
                                                             "model.safetensors", "audiovae.safetensors", "watermark/*"])
    assert pytorch_builds.parts_present(TASK, narrowed.files) == ("watermark",)
    assert not [p for p in narrowed.files if p.startswith("hebrew/")]


@pytest.mark.parametrize("include", [
    [*ROOT_INCLUDE, "watermark/*", "hebrew/config.json", "hebrew/model.safetensors"],
    [*ROOT_INCLUDE, "watermark/*", "hebrew/*.json", "hebrew/vocab.txt"],
])
def test_a_part_is_taken_whole_or_not_at_all(include):
    files, texts = converted_repository()
    with pytest.raises(Refused, match="a part is taken whole or not at all"):
        check_repository(TASK, files, texts, include=include)


def test_a_hebrew_step_without_its_tokenizer_file_is_refused_before_anything_is_fetched():
    files, texts = converted_repository()
    with pytest.raises(Refused, match="leave out hebrew/tokenizer.json, which the part hebrew loads"):
        check_repository(TASK, {k: v for k, v in files.items() if k != "hebrew/tokenizer.json"},
                         {k: v for k, v in texts.items() if k != "hebrew/tokenizer.json"})


def test_a_build_without_its_watermark_is_no_build():
    files, texts = converted_repository()
    with pytest.raises(Refused, match="leave out watermark/generator.safetensors, which the part watermark loads"):
        check_repository(TASK, {k: v for k, v in files.items() if k != "watermark/generator.safetensors"}, texts)
    with pytest.raises(Refused, match="leaves out watermark/config.json, which the part watermark needs"):
        check_repository(TASK, files, texts, include=[*ROOT_INCLUDE, "hebrew/*"])
    with pytest.raises(Refused, match="leave out watermark/config.json"):
        check_repository(TASK, {k: v for k, v in files.items() if not k.startswith("watermark/")},
                         {k: v for k, v in texts.items() if not k.startswith("watermark/")})


def test_a_pickle_in_place_of_a_parts_weights_is_refused_with_what_to_do():
    """AudioSeal's own weights are a pickle (D266): they are converted once and published."""
    files, texts = converted_repository()
    files = {k: v for k, v in files.items() if k != "watermark/generator.safetensors"}
    with pytest.raises(Refused, match="generator.safetensors are a pickle in this repository; a pytorch build loads "
                                      "safetensors — convert them and publish the converted files"):
        check_repository(TASK, {**files, "watermark/generator.pth": 58_805_980}, texts)


def test_a_parts_config_naming_code_is_refused_as_every_builds_is():
    """Phonikud's own repository names its classes by code (D267): republished without."""
    files, texts = converted_repository()
    named = json.dumps({"architectures": ["PhonikudModel"], "auto_map": {"AutoModel": "phonikud_model.PhonikudModel"}})
    with pytest.raises(Refused, match="custom code"):
        check_repository(TASK, files, {**texts, "hebrew/config.json": named})
    with pytest.raises(Refused, match="holds Python code"):
        check_repository(TASK, {**files, "hebrew/phonikud_model.py": 4000}, texts)


def test_the_upstream_repository_is_refused_for_its_code_and_its_pickle():
    files, texts = converted_repository()
    files = {k: v for k, v in files.items() if k != "audiovae.safetensors"}
    with pytest.raises(Refused, match="holds Python code"):
        check_repository(TASK, {**files, "audiovae.pth": 376951122, "tokenization_voxcpm2.py": 2895}, texts)
    with pytest.raises(Refused, match="audiovae.safetensors are a pickle in this repository"):
        check_repository(TASK, {**files, "audiovae.pth": 376951122}, texts)
    with pytest.raises(Refused, match="leave out audiovae.safetensors, which the package loads"):
        check_repository(TASK, files, texts)


def test_a_tokenizer_naming_code_is_refused_as_every_builds_is():
    files, texts = converted_repository()
    auto_map = {"AutoTokenizer": ["tokenization_voxcpm2.VoxCPM2Tokenizer", None]}
    with pytest.raises(Refused, match="custom code"):
        check_repository(TASK, files, {**texts, "tokenizer_config.json": json.dumps({"auto_map": auto_map})})
    with pytest.raises(Refused, match="generic loader"):
        check_repository(TASK, files, {**texts, "tokenizer_config.json": json.dumps({"tokenizer_class": "AutoTokenizer"})})


def test_a_package_build_takes_no_variant_and_an_include_only_narrows_it():
    files, texts = converted_repository()
    with pytest.raises(Refused, match="takes no variant"):
        check_repository(TASK, files, texts, variant="fp16")
    with pytest.raises(Refused, match="leave out model.safetensors"):
        check_repository(TASK, files, texts, include=[*ROOT_INCLUDE[:3], "audiovae.safetensors", "watermark/*"])
    with pytest.raises(Refused, match="leaves out tokenizer.json, which the package needs"):
        check_repository(TASK, files, texts, include=["model.safetensors", "audiovae.safetensors", "config.json",
                                                       "tokenizer_config.json", "special_tokens_map.json", "watermark/*"])


def test_a_package_build_takes_no_shards_index():
    files, texts = converted_repository()
    index = json.dumps({"weight_map": {"a": "model.safetensors"}})
    with pytest.raises(Refused, match="takes no shards' index"):
        check_repository(TASK, {**files, "hebrew/model.safetensors.index.json": 40},
                         {**texts, "hebrew/model.safetensors.index.json": index})


def test_no_folder_but_the_parts_is_ever_fetched_nor_one_inside_them():
    files, texts = converted_repository()
    found = check_repository(TASK, {**files, "extra/weights.safetensors": 10, "extra/config.json": 10,
                                    "watermark/old/generator.safetensors": 10}, texts)
    assert not [p for p in found.files if p.startswith(("extra/", "watermark/old/"))]


def test_an_architecture_no_package_names_is_no_build():
    files, texts = converted_repository()
    with pytest.raises(Refused, match="names no model class"):
        check_repository(TASK, files, {**texts, "config.json": json.dumps({"architecture": "other"})})


def test_the_check_on_the_machine_refuses_a_pickle_beside_the_converted_files(tmp_path):
    files, texts = converted_repository()
    for name in files:
        if name in texts or name.endswith((".safetensors", ".txt")):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(texts[name]) if name in texts else (tmp_path / name).write_bytes(b"\0" * 8)
    assert pytorch_builds.check_tree(TASK, tmp_path).class_name == "VoxCPM2Model"
    (tmp_path / "watermark" / "generator.pth").write_bytes(b"\0")
    with pytest.raises(Refused, match="loads by unpickling"):
        pytorch_builds.check_tree(TASK, tmp_path)


# --- the voice sample: untrusted audio, read only on the speech path (D268) ---


def wav(seconds=6.0, rate=16000, channels=1, width=2, value=1000):
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        frame = {1: bytes([128 + value % 100]), 2: struct.pack("<h", value), 3: struct.pack("<i", value << 8)[:3],
                 4: struct.pack("<i", value << 16)}[width] * channels
        writer.writeframes(frame * int(seconds * rate))
    return out.getvalue()


def flac(seconds=10.0, rate=24_000, channels=1, bits=16):
    total = int(seconds * rate)
    packed = (rate << 44) | ((channels - 1) << 41) | ((bits - 1) << 36) | total
    info = (4096).to_bytes(2, "big") * 2 + bytes(6) + packed.to_bytes(8, "big") + bytes(16)
    return b"fLaC" + bytes([0x80]) + len(info).to_bytes(3, "big") + info + b"\xff\xf8frames"


def mp3(seconds=10.0, tag=True):
    frame = bytes([0xFF, 0xFB, 0x90, 0xC0]) + bytes(413)
    count = int(seconds * 44_100 / 1152)
    head = b"ID3\x04\x00\x00\x00\x00\x00\x0a" + bytes(10) if tag else b""
    return head + frame * count + (b"TAG" + bytes(125) if tag else b"")


def b64(data):
    return base64.b64encode(data).decode()


def spoken(inputs):
    return checked_inputs(inputs, SHAPE, speaking=True)


@pytest.mark.parametrize("data", [wav(), wav(channels=2, width=3, rate=44100), flac(), mp3(), mp3(tag=False),
                                  wav(seconds=0.5), b"OggS" + bytes(100), b"RIFF" + bytes(40), flac()[:30],
                                  mp3()[:200], b"ID3\x04\x00\x00\x80\x00\x00\x00"])
def test_the_server_reads_a_samples_header_as_the_pools_reader_does(data):
    """What the registry accepted, the engine reads — the same bounds and the same words (D253)."""
    try:
        pool = audio_header.read(data)
        said = (pool.format, pool.seconds, pool.rate, pool.channels)
    except audio_header.AudioRefused:
        said = None
    try:
        engine = pytorch_server.audio_facts(data, "the sample")
    except BadInput:
        engine = None
    assert engine == said


def test_the_servers_bounds_are_the_pools():
    assert pytorch_server.VOICE_RATES == (audio_header.MIN_RATE, audio_header.MAX_RATE)
    assert pytorch_server.VOICE_CHANNELS == audio_header.MAX_CHANNELS
    assert pytorch_server.VOICE_SPARE_BYTES == audio_header.SPARE_BYTES
    assert pytorch_server._MP3_KBPS == audio_header._KBPS and pytorch_server._MP3_RATES == audio_header._RATES
    # What the registry may accept is what a speech build reads: never a voice that cannot be spoken.
    from gpm_server.config import VoicesConfig

    largest = VoicesConfig.model_fields["max_sample_mb"].metadata
    assert [rule.le for rule in largest if hasattr(rule, "le")] == [16]
    assert pytorch_builds.tasks()["text-to-speech"]["speech"]["inputs"]["voice_sample"]["max_bytes"] == 16 * 1_000_000
    assert pytorch_server.VOICE_BYTES == 16 * 1_000_000


def test_a_voice_sample_is_decoded_as_its_header_says_and_written_afresh_as_one_channel_of_16_bits(monkeypatch):
    stand_in_soundfile(monkeypatch)
    sample = spoken({"text": "Hello", "voice_sample": b64(wav(channels=2, width=3, rate=44100))})["voice_sample"]
    assert sample.rate == 44100 and sample.seconds == 6.0 and sample.kind == "wav"
    with wave.open(io.BytesIO(sample.wav)) as again:
        assert (again.getnchannels(), again.getsampwidth(), again.getframerate(), again.getnframes()) == \
            (1, 2, 44100, 6 * 44100)
        first = struct.unpack("<h", again.readframes(1))[0]
    assert abs(first - 1000) <= 1, "the same sound, down-mixed and rescaled"
    for data in (flac(), mp3()):
        assert spoken({"text": "x", "voice_sample": b64(data)})["voice_sample"].kind in ("flac", "mp3")


@pytest.mark.parametrize(("sample", "said"), [
    (b64(wav(seconds=0.5)), "1 to 60 seconds"),
    (b64(wav(seconds=61, rate=8000)), "1 to 60 seconds"),
    (b64(wav(rate=96000)), "rate is outside 8000–48000 Hz"),
    (b64(wav(channels=3)), "neither mono nor stereo"),
    (b64(b"OggS" + bytes(200)), "not WAV, FLAC or MP3"),
    (b64(wav()[:-1000]), "shorter than its header says"),
    ("not base64!", "WAV, FLAC or MP3 file as base64"),
    ("A" * 21_400_000, "at most 16 MB"),
    (["a list"], "WAV, FLAC or MP3 file as base64"),
])
def test_a_voice_sample_outside_its_bounds_is_refused_before_anything_decodes_it(monkeypatch, sample, said):
    stand_in_soundfile(monkeypatch)
    with pytest.raises(BadInput, match=said):
        spoken({"text": "Hello", "voice_sample": sample})
    assert sys.modules["soundfile"].opened == [], "never handed to the decoder"


def test_a_sample_the_decoder_reads_as_another_kind_or_longer_than_its_header_is_refused(monkeypatch):
    stand_in_soundfile(monkeypatch, lie="OGG")
    with pytest.raises(BadInput, match="not the WAV file its header says"):
        spoken({"text": "Hello", "voice_sample": b64(wav())})
    stand_in_soundfile(monkeypatch, extra_frames=10_000)
    with pytest.raises(BadInput, match="holds more audio than its header says"):
        spoken({"text": "Hello", "voice_sample": b64(flac())})


def test_an_mp3_may_decode_to_its_encoders_delay_less_than_its_header_counts_and_no_more(monkeypatch):
    """A LAME file at 44.1 kHz decodes up to about 3 300 samples short of what its frames count (its
    info frame, delay and padding): read. A WAV or FLAC file short by as much, or an MP3 by more, is
    not what its header says."""
    stand_in_soundfile(monkeypatch, missing_frames=3_300)
    assert spoken({"text": "Hello", "voice_sample": b64(mp3())})["voice_sample"].kind == "mp3"
    with pytest.raises(BadInput, match="holds less audio than its header says"):
        spoken({"text": "Hello", "voice_sample": b64(wav())})
    stand_in_soundfile(monkeypatch, missing_frames=pytorch_server.MP3_SHORTFALL + 1)
    with pytest.raises(BadInput, match="holds less audio than its header says"):
        spoken({"text": "Hello", "voice_sample": b64(mp3())})


def test_no_predict_shape_ever_reads_a_voice_sample():
    """By construction (D268): audio is read on the speech path alone, whatever a plan declares."""
    with pytest.raises(ModelFault, match="only the speech path reads"):
        checked_inputs({"text": "Hello", "voice_sample": b64(wav())}, SHAPE)


@pytest.mark.parametrize(("inputs", "said"), [
    ({"text": ""}, "1 to 500 characters"),
    ({"text": "x" * 501}, "1 to 500 characters"),
    ({"text": "x", "seed": -1}, "from 0"),
    ({"text": "x", "speed": 5}, "from 0.25 to 4.0"),
    ({"text": "x", "format": "aac"}, "format is one of wav, mp3, opus, flac, pcm"),
    ({"text": "x", "watermark": False}, "does not take: watermark"),
    ({"text": "Hello", "voice_sample_text": "hi"}, "voice_sample_text goes with voice_sample"),
])
def test_the_speech_inputs_are_held_to_the_tasks_shape(inputs, said):
    with pytest.raises(BadInput, match=said):
        spoken(inputs)


# --- the runner (D266, D267, D268, D269) ---


def speaking(hebrew=True, voices=None):
    return Speaking(Speaker(), Mark(), Vowels() if hebrew else None, voices or {"default": {"seed": 1}, "calm": {"seed": 9}})


def heard(out):
    """The samples of a WAV answer."""
    with wave.open(io.BytesIO(base64.b64decode(out["audio"]))) as said:
        return said.getframerate(), numpy.frombuffer(said.readframes(said.getnframes()), dtype="<i2")


def test_every_answer_is_marked_by_the_builds_watermark_after_it_is_spoken_and_before_it_is_encoded():
    loaded = speaking()
    out = pytorch_server.text_to_speech(loaded, {"text": "Hello", "format": "wav"}, None, lambda: None)
    rate, samples = heard(out)
    assert loaded.watermark.marked == 1 and out["watermarked"] is True
    assert rate == RATE and len(samples) == RATE // 10 and (samples == int(MARK * 32767)).all(), \
        "silence spoken, the mark heard in every sample"


def test_a_build_is_never_made_without_its_watermark_and_never_speaks_without_one():
    with pytest.raises(ModelFault, match="never loaded without its watermark"):
        Speaking(Speaker(), None, None, {"default": {"seed": 1}})
    stripped = speaking()
    stripped.watermark = None
    with pytest.raises(ModelFault, match="has no watermark, so it speaks nothing"):
        pytorch_server.text_to_speech(stripped, {"text": "Hello"}, None, lambda: None)
    assert stripped.model.calls == []


@pytest.mark.parametrize("inputs", [
    {"text": "Hello", "format": "mp3"}, {"text": "Hello", "format": "pcm", "speed": 2.0},
    {"text": "שלום", "voice": "calm", "seed": 4},
])
def test_no_input_or_setting_goes_around_the_watermark(monkeypatch, inputs):
    stand_in_soundfile(monkeypatch)
    monkeypatch.setattr(pytorch_server, "stretch", lambda samples, speed: samples[: int(len(samples) / speed)])
    monkeypatch.setattr(pytorch_server, "resample", lambda samples, rate, to: numpy.asarray(samples)[:: rate // to])
    loaded = speaking()
    pytorch_server.text_to_speech(loaded, spoken(inputs), None, lambda: None)
    assert loaded.watermark.marked == 1


def test_speech_in_a_samples_voice_is_read_from_a_private_file_removed_after(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    inputs = spoken({"text": "  Good\n  morning ", "voice_sample": b64(wav()), "voice_sample_text": " hi ",
                     "seed": 7, "format": "wav"})
    out = pytorch_server.text_to_speech(loaded, inputs, None, lambda: None)
    call = loaded.model.calls[0]
    assert call["text"] == "Good morning" and call["sample_text"] == "hi" and call["seed"] == 7
    assert call["sample"] == inputs["voice_sample"].wav, "the package reads the file this server wrote"
    import os

    assert "gpm-voice-" in call["path"] and not os.path.exists(call["path"]), "removed once the speech is made"
    assert out["seed"] == 7 and out["sample_rate"] == RATE and out["audio_seconds"] == 0.1


def test_a_samples_hebrew_transcript_is_read_to_the_model_in_latin_letters_as_the_text_is(monkeypatch):
    """D287: the package continues the sample's speech from its transcript into the text, so a
    Hebrew transcript is handed over as the text is — in Latin letters, the step run on it — never
    in Hebrew letters beside a text in Latin ones."""
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    inputs = spoken({"text": "שלום", "voice_sample": b64(wav()), "voice_sample_text": " עולם, hi "})
    pytorch_server.text_to_speech(loaded, inputs, None, lambda: None)
    call = loaded.model.calls[-1]
    assert loaded.hebrew.calls == ["שלום", "עולם, hi"], "the step ran on the text and on the transcript"
    pointed = "".join(c + VOWEL if "א" <= c <= "ת" else c for c in "עולם, hi")
    assert call["sample_text"] == "Avalama, hi", "the step's reading, with no stress mark (D291)"
    assert pytorch_server.hebrew_in_latin(pointed, True) == "Avalamá, hi"
    assert not re.search("[\u0590-\u05ff]", call["sample_text"] + call["text"]), "no Hebrew reaches the model"


def test_a_transcripts_hebrew_is_handed_over_with_no_stress_mark_and_its_latin_as_written(monkeypatch):
    """D291 through D287: the transcript is read by the same `read_aloud` as the text, so its
    Hebrew loses the marks the reading would write — an app's ole included — while Latin the app
    wrote keeps its accents."""
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    inputs = spoken({"text": f"עֶ{STRESS}רֶב טוֹב", "voice_sample": b64(wav()),
                     "voice_sample_text": f" Café עֶ{STRESS}רֶב, עולם "})
    pytorch_server.text_to_speech(loaded, inputs, None, lambda: None)
    call = loaded.model.calls[-1]
    assert loaded.hebrew.calls == ["Café ערב, עולם"], "the step ran on the transcript, the app's marks taken out"
    assert call["sample_text"] == "Café erev, avalama" and call["text"] == "Erev tov"


@pytest.mark.parametrize("transcript", [" Good morning ", "שָׁלוֹם"])
def test_a_transcript_with_no_unpointed_hebrew_does_not_run_the_step(monkeypatch, transcript):
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    inputs = spoken({"text": "Hello", "voice_sample": b64(wav()), "voice_sample_text": transcript})
    pytorch_server.text_to_speech(loaded, inputs, None, lambda: None)
    assert loaded.hebrew.calls == []
    assert loaded.model.calls[-1]["sample_text"] == {" Good morning ": "Good morning", "שָׁלוֹם": "Shalom"}[transcript]


def test_a_hebrew_transcript_beside_english_text_leaves_the_answers_hebrew_about_the_text(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    out = pytorch_server.text_to_speech(
        loaded, spoken({"text": "Hello", "voice_sample": b64(wav()), "voice_sample_text": "שלום"}), None, lambda: None)
    assert out["hebrew"] is False and loaded.hebrew.calls == ["שלום"]


def test_a_transcripts_reading_is_a_place_the_request_may_be_stopped(monkeypatch):
    """The step's pointing of the transcript calls back first, as the text's does: a request stopped
    then is stopped before the transcript is pointed (D287)."""
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    seen = []

    def step():
        seen.append(list(loaded.hebrew.calls))

    pytorch_server.text_to_speech(
        loaded, spoken({"text": "Hello", "voice_sample": b64(wav()), "voice_sample_text": "שלום"}), None, step)
    assert seen[0] == [], "called back before the transcript is pointed"


def test_a_build_without_the_hebrew_step_hands_a_hebrew_transcript_over_trimmed(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = speaking(hebrew=False)
    pytorch_server.text_to_speech(
        loaded, spoken({"text": "Hello", "voice_sample": b64(wav()), "voice_sample_text": " שלום לך "}), None,
        lambda: None)
    assert loaded.model.calls[-1]["sample_text"] == "שלום לך"


def test_a_built_in_voice_is_its_seed_and_any_other_name_is_refused(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    assert pytorch_server.text_to_speech(loaded, {"text": "x", "voice": "calm"}, None, lambda: None)["seed"] == 9
    assert pytorch_server.text_to_speech(loaded, {"text": "x"}, None, lambda: None)["seed"] == 1
    assert loaded.model.calls[-1]["path"] is None
    with pytest.raises(BadInput, match="this build's own voices are calm, default"):
        pytorch_server.text_to_speech(loaded, {"text": "x", "voice": "alloy"}, None, lambda: None)
    with pytest.raises(BadInput, match="a built-in voice or in a sample's, not both"):
        pytorch_server.text_to_speech(loaded, spoken({"text": "x", "voice": "calm", "voice_sample": b64(wav())}),
                                      None, lambda: None)


def test_hebrew_without_marks_is_given_its_vowels_and_read_to_the_model_in_latin_letters(monkeypatch):
    """The step points the text (D267), and what the model is handed is that pointing written in
    Latin letters — never the pointed Hebrew (D275) — with no stress mark (D291)."""
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    out = pytorch_server.text_to_speech(loaded, {"text": "שלום, עולם"}, None, lambda: None)
    assert loaded.hebrew.calls == ["שלום, עולם"] and out["hebrew"] is True
    pointed = "".join(c + VOWEL if "א" <= c <= "ת" else c for c in "שלום, עולם")
    said = loaded.model.calls[-1]["text"]
    assert said == "Shalavama, avalama"
    assert pytorch_server.hebrew_in_latin(pointed, True) == "Shalavamá, avalamá", "the reading itself has its stress"
    assert not re.search("[\u0590-\u05ff]", said), "no Hebrew letter or mark reaches the model"


@pytest.mark.parametrize("text", ["Hello", "Hello, world 42!"])
def test_text_with_no_hebrew_letters_is_spoken_as_written(monkeypatch, text):
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    out = pytorch_server.text_to_speech(loaded, {"text": text}, None, lambda: None)
    assert loaded.hebrew.calls == [] and out["hebrew"] is False and loaded.model.calls[-1]["text"] == text


@pytest.mark.parametrize(("text", "said"), [
    ("שָׁלוֹם", "Shalom"),
    ("לְךָ, Dana", "Lekha, Dana"),
    (f"מָחָ{STRESS}ר", "Makhar"),
    (f"עֶ{STRESS}רֶב טוֹב", "Erev tov"),
])
def test_text_the_app_pointed_is_read_from_its_own_marks_without_the_model(monkeypatch, text, said):
    """An app's marks win (D267): the step's model is not run, and the app's own pointing is what
    is written in Latin — with no stress mark, its ole's included (D291)."""
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    out = pytorch_server.text_to_speech(loaded, {"text": text}, None, lambda: None)
    assert loaded.hebrew.calls == [] and out["hebrew"] is True and loaded.model.calls[-1]["text"] == said


#: How the stand-in step points three words, as Phonikud might: לך as said to a man.
GUESSED = {"תודה": f"תּוֹדָ{STRESS}ה", "לך": f"לְ{SPOKEN}ךָ{STRESS}", "רבה": f"רַבָּ{STRESS}ה"}


@pytest.mark.parametrize(("text", "said"), [
    ("תודה לָךְ", "Toda lakh"),  # the app says it is to a woman; the step would have said "lekha"
    ("תודה רבה לָךְ!", "Toda raba lakh!"),
    ("לָךְ, תודה", "Lakh, toda"),
    ("תודה לְךָ", "Toda lekha"),
    ("תודה לך", "Toda lekha"),  # no marks: the step's pointing, as before
])
def test_a_word_the_app_pointed_keeps_its_pointing_and_every_other_word_is_given_its_vowels(monkeypatch, text,
                                                                                          said):
    """D279: the step is run once, on the whole text with the app's marks taken out, and each word
    the app wrote no mark on is read as the step pointed it; each word it pointed, as it did."""
    stand_in_soundfile(monkeypatch)
    loaded = Speaking(Speaker(), Mark(), Vowels(GUESSED), {"default": {"seed": 1}})
    out = pytorch_server.text_to_speech(loaded, {"text": text}, None, lambda: None)
    assert loaded.hebrew.calls == [re.sub("[\u0591-\u05c7]", "", text)], "once, the whole sentence, no marks"
    assert loaded.model.calls[-1]["text"] == said and out["hebrew"] is True


def test_the_request_may_be_stopped_before_the_step_where_it_runs(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    seen: list[list[str]] = []
    pytorch_server.text_to_speech(loaded, {"text": "תודה לָךְ"}, None, lambda: seen.append(list(loaded.hebrew.calls)))
    assert seen[0] == [] and seen[1] == ["תודה לך"], "a stop between the stages, the first before the step"


def test_a_step_that_changes_the_texts_letters_is_a_fault_not_a_reading(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = Speaking(Speaker(), Mark(), Vowels(letters={"ת": "ט"}), {"default": {"seed": 1}})
    with pytest.raises(pytorch_server.OutputFault, match="changed the text's letters"):
        pytorch_server.text_to_speech(loaded, {"text": "תודה לָךְ"}, None, lambda: None)
    assert loaded.model.calls == []


@pytest.mark.parametrize("text", ["בית־ספר גדול", "פסוק׀ אחד׃"])
def test_hebrew_punctuation_is_not_a_writers_marks(monkeypatch, text):
    """Maqaf, paseq and sof pasuq are written in unpointed text too: it is still given its vowels."""
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    out = pytorch_server.text_to_speech(loaded, {"text": text}, None, lambda: None)
    assert loaded.hebrew.calls == [text] and out["hebrew"] is True


def test_text_of_spaces_alone_is_nothing_to_speak(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = speaking()
    with pytest.raises(BadInput, match="not only spaces"):
        pytorch_server.text_to_speech(loaded, {"text": " \n\t "}, None, lambda: None)
    assert loaded.model.calls == []


@pytest.mark.parametrize("text", ["שלום", "שָׁלוֹם"])
def test_a_build_without_its_hebrew_step_speaks_hebrew_as_written(monkeypatch, text):
    stand_in_soundfile(monkeypatch)
    loaded = speaking(hebrew=False)
    out = pytorch_server.text_to_speech(loaded, {"text": text}, None, lambda: None)
    assert out["hebrew"] is False and loaded.model.calls[-1]["text"] == text


def test_the_formats_are_what_the_engines_libraries_write(monkeypatch):
    written = stand_in_soundfile(monkeypatch)
    monkeypatch.setattr(pytorch_server, "resample", lambda samples, rate, to: numpy.zeros(len(samples) * to // rate))
    loaded = speaking()
    said = {}
    for kind in ("wav", "mp3", "opus", "flac", "pcm"):
        out = pytorch_server.text_to_speech(loaded, {"text": "x", "format": kind}, None, lambda: None)
        said[kind] = (base64.b64decode(out["audio"]), out["sample_rate"], out["format"])
    assert said["wav"][0][:4] == b"RIFF" and said["wav"][1] == RATE
    assert said["pcm"][1] == 24_000 and len(said["pcm"][0]) == 2 * 2400, "24 kHz, 16 bits, no header"
    assert written == [("MP3", "MPEG_LAYER_III", RATE, RATE // 10), ("OGG", "OPUS", RATE, RATE // 10),
                       ("FLAC", "PCM_16", RATE, RATE // 10)]
    assert pytorch_server.encode_speech(numpy.zeros(441), 44_100, "opus")[1] == 48_000, "Opus at a rate it takes"


def test_a_request_past_its_deadline_is_stopped_between_stages():
    loaded = speaking()

    def passed():
        raise pytorch_server.Cancelled("the request's deadline passed")

    with pytest.raises(pytorch_server.Cancelled):
        pytorch_server.text_to_speech(loaded, {"text": "Hello"}, None, passed)
    assert loaded.model.calls == []


# --- the server, with a speech build in its plan ---


def a_server(loaded, *, clock=None, available=40 * GB, deadline_s=600.0):
    return Server(None, runtime=Runtime(), loader=speech_loader(loaded), available=lambda: available,
                  total=lambda: 48 * GB, settle_s=0.0, deadline_s=deadline_s, **({"clock": clock} if clock else {}))


def planned(made, **entry):
    made.apply_plan(json.dumps({"reserve_bytes": 8 * GB, "builds": {"speaker": speech_entry(**entry)}}).encode())


def test_a_speech_build_is_loaded_warmed_up_by_words_with_hebrew_and_answers_on_the_speech_path(monkeypatch):
    stand_in_soundfile(monkeypatch)
    loaded = []
    made = a_server(loaded)
    planned(made)
    build = made.builds["speaker"]
    assert build.loaded and loaded[0].model.calls[0]["text"].startswith("Hello"), "warmed up by words (D179)"
    assert loaded[0].hebrew.calls == ["Hello, שלום."], "its Hebrew step loaded and measured with it"
    out = made.predict("speaker", {"text": "Good morning", "voice_sample": b64(wav())}, lambda: False, speech=True)
    assert out["watermarked"] is True and loaded[0].model.calls[-1]["sample"] is not None


@pytest.mark.parametrize("inputs", [{"text": "Hello"}, {"text": "Hello", "voice_sample": b64(wav())}, {"prompt": "x"}])
def test_predict_is_refused_for_a_speech_build_whatever_it_is_sent(monkeypatch, inputs):
    """No app can clone around the registry (D268): the speech path is the router's alone."""
    stand_in_soundfile(monkeypatch)
    loaded = []
    made = a_server(loaded)
    planned(made, pinned=False)
    with pytest.raises(BadInput, match="/v1/predict is refused for it"):
        made.predict("speaker", inputs, lambda: False)
    assert loaded == [], "refused before the build is loaded"
    assert sys.modules["soundfile"].opened == []


def test_a_build_of_another_task_is_never_asked_on_the_speech_path():
    made = Server(None, runtime=Runtime(), loader=lambda e, r: None, available=lambda: 40 * GB, total=lambda: 48 * GB)
    entry = {**speech_entry(), "task": "text-to-image", "pipeline": "StableDiffusionXLPipeline",
             "inputs": pytorch_builds.tasks()["text-to-image"]["predict"]["inputs"]}
    for key in ("speech", "parts", "voices", "deadline_s"):
        entry.pop(key)
    made.apply_plan(json.dumps({"builds": {"drawer": {**entry, "pinned": False}}}).encode())
    with pytest.raises(BadInput, match="speaks nothing"):
        made.predict("drawer", {"text": "Hello"}, lambda: False, speech=True)


@pytest.mark.parametrize("change", [
    {"pipeline": "SomeOtherModel"}, {"turns": ["text_encoder"]},
    {"modular": {"blocks": "B", "drop": [], "components": {}}},
    {"inputs": SHAPE}, {"speech": None}, {"parts": ["hebrew"]}, {"parts": ["watermark", "extra"]}, {"parts": None},
    {"voices": {"calm": {"seed": 1}}}, {"voices": {"default": {"seed": "1"}}}, {"deadline_s": 0},
])
def test_a_plan_entry_that_is_not_a_speech_builds_whole_shape_is_refused(change):
    made = a_server([])
    planned(made, **change)
    assert made.builds["speaker"].fault and not made.builds["speaker"].loaded


def test_only_a_speech_build_names_a_speech_shape_parts_or_voices():
    made = Server(None, runtime=Runtime(), loader=lambda e, r: None, available=lambda: 40 * GB, total=lambda: 48 * GB)
    entry = {**speech_entry(), "task": "text-to-image", "pipeline": "StableDiffusionXLPipeline",
             "inputs": pytorch_builds.tasks()["text-to-image"]["predict"]["inputs"]}
    made.apply_plan(json.dumps({"builds": {"drawer": entry}}).encode())
    assert "only a speech build" in made.builds["drawer"].fault


def test_a_speech_request_runs_to_its_tasks_deadline_not_the_servers(monkeypatch):
    stand_in_soundfile(monkeypatch)
    now = [0.0]
    loaded = []
    made = a_server(loaded, clock=lambda: now[0], deadline_s=600.0)
    planned(made, deadline_s=30)
    loaded[0].model.delay = lambda: now.__setitem__(0, now[0] + 31)
    with pytest.raises(pytorch_server.Cancelled, match="deadline passed"):
        made.predict("speaker", {"text": "Hello"}, lambda: False, speech=True)
    assert loaded[0].watermark.marked == 1, "only the warm-up was marked: the request stopped after speaking"


def test_a_speech_build_that_does_not_fit_is_refused_with_the_numbers():
    made = a_server([], available=10 * GB)
    planned(made, pinned=False)
    with pytest.raises(pytorch_server.DoesNotFit, match="does_not_fit") as refused:
        made.predict("speaker", {"text": "Hello"}, lambda: False, speech=True)
    # D261's figures, as a picture's and a clip's refusal carries them, for the pool's request log.
    figures = refused.value.figures
    assert {"need_bytes", "available_bytes", "reserve_bytes"} <= set(figures), figures
    assert all(type(value) is int for value in figures.values())
    status, answer, _ = pytorch_server._outcome(
        "speaker", lambda: made.predict("speaker", {"text": "Hello"}, lambda: False, speech=True))
    assert status == 503 and answer["error"]["type"] == "does_not_fit" and answer["error"]["memory"] == figures


def test_the_http_server_answers_speech_on_its_own_path_and_refuses_it_on_predict(monkeypatch):
    import threading

    import httpx

    stand_in_soundfile(monkeypatch)
    made = a_server([])
    planned(made)
    http = pytorch_server.serve(made, 0)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{http.server_address[1]}"
        said = httpx.post(f"{url}/v1/speech", json={"model": "speaker", "inputs": {"text": "Hi", "format": "wav"}})
        assert said.status_code == 200 and said.json()["outputs"]["watermarked"] is True
        refused = httpx.post(f"{url}/v1/predict", json={"model": "speaker", "inputs": {"text": "Hi"}})
        assert refused.status_code == 400 and "refused for it" in refused.json()["error"]["message"]
        # Streamed steps are the predict path's (D262): the speech path answers whole, never as predict.
        streamed = httpx.post(f"{url}/v1/speech", json={"model": "speaker", "inputs": {"text": "Hi"}, "progress": True})
        assert streamed.status_code == 400 and "answers whole" in streamed.json()["error"]["message"]
    finally:
        http.shutdown()
        http.server_close()


# --- what a speech build measured is kept under its packages' versions (D233, D265) ---


def test_the_stack_is_the_libraries_and_a_speech_builds_figures_are_kept_under_its_packages_too(monkeypatch):
    import importlib.metadata

    versions = {"voxcpm": "2.0.3", "audioseal": "0.2.1"}
    monkeypatch.setattr(importlib.metadata, "version", lambda name: versions.get(name, "1.0"))
    assert "voxcpm" not in pytorch_server._stack() and "audioseal" not in pytorch_server._stack(), \
        "a set that gains a package keeps every picture build's figures"
    assert pytorch_server._packages(TASK) == "voxcpm=2.0.3 audioseal=0.2.1"
    assert pytorch_server._packages("text-to-image") == ""


def test_a_speech_builds_figure_is_saved_with_its_packages_and_not_kept_past_another_version(monkeypatch, tmp_path):
    import importlib.metadata

    stand_in_soundfile(monkeypatch)
    versions = {"voxcpm": "2.0.3", "audioseal": "0.2.1"}
    monkeypatch.setattr(importlib.metadata, "version", lambda name: versions.get(name, "1.0"))
    plan_path = tmp_path / "plan.json"
    entry = speech_entry()
    plan_path.write_text(json.dumps({"reserve_bytes": 8 * GB, "builds": {"speaker": entry}}))
    made = Server(str(plan_path), runtime=Runtime(), loader=speech_loader([]), available=lambda: 40 * GB,
                  total=lambda: 48 * GB, settle_s=0.0)
    made.apply_plan(plan_path.read_bytes())
    made.builds["speaker"].known_held = made.builds["speaker"].known_load = 5 * GB
    made._save_sizes()
    saved = json.loads((tmp_path / "plan.json.sizes.json").read_text())["builds"]["speaker"]
    assert saved["packages"] == "voxcpm=2.0.3 audioseal=0.2.1" and saved["held"] > 0
    record ={"build": pytorch_server._identity(entry), "held": 1, "load": 2, "by_pixels": {}, "by_total": {},
              "packages": "voxcpm=2.0.3 audioseal=0.2.1"}
    assert Server._kept_record({"speaker": record}, "speaker", entry) is record
    versions["audioseal"] = "0.2.2"
    assert Server._kept_record({"speaker": record}, "speaker", entry) is None
    assert Server._kept_record({"speaker": {**record, "packages": ""}}, "speaker", entry) is None, \
        "a figure saved before the packages were named is not kept"
    picture = {**entry, "task": "text-to-image"}
    assert Server._kept_record({"drawer": {**record, "build": pytorch_server._identity(picture)}}, "drawer", picture) \
        is None, "a picture build's record names no packages"
    plain = {k: v for k, v in record.items() if k != "packages"}
    assert Server._kept_record({"drawer": {**plain, "build": pytorch_server._identity(picture)}}, "drawer", picture)


# --- the loaders, read with stand-ins ---


class Tensor:
    """A tensor as the loaders handle one: a name, a shape, and what was copied into it."""

    def __init__(self, name, shape=(2,)):
        self.name, self.shape, self.filled = name, shape, None

    def copy_(self, other):
        self.filled = other.name


#: What the stand-in files hold, by file: each tensor's name and shape.
FILES = {"model.safetensors": {"base_lm.w": (2,)}, "audiovae.safetensors": {"vae.w": (2,)},
         "generator.safetensors": {"encoder.w": (2,)}}


def stand_in_torch(monkeypatch, calls, files):
    torch = types.ModuleType("torch")
    torch.float32 = "float32"

    class Context:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            calls.append((self.name, "on"))

        def __exit__(self, *_):
            calls.append((self.name, "off"))

    class Device(Context):
        def __init__(self, name):
            super().__init__(f"device {name}")
            self.type = name

    torch.device = Device
    torch.no_grad = lambda: Context("no_grad")
    torch.manual_seed = lambda seed: calls.append(("seed", seed))
    safetensors = types.ModuleType("safetensors")

    class Handle:
        def __init__(self, path, framework, device):
            self.name = path.rsplit("/", 1)[-1]
            calls.append(("open", self.name, framework, device))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def keys(self):
            return list(files[self.name])

        def get_tensor(self, key):
            calls.append(("read", self.name, key))
            return Tensor(f"{self.name}:{key}", files[self.name][key])

    safetensors.safe_open = Handle
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    return torch


def stand_in_package(monkeypatch, calls, *, files=None, model_dtype="float32", own=None):
    stand_in_torch(monkeypatch, calls, files if files is not None else FILES)
    transformers = types.ModuleType("transformers")

    class LlamaTokenizerFast:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(("tokenizer", path, kwargs))
            return cls()

    transformers.LlamaTokenizerFast = LlamaTokenizerFast

    class Config:
        def __init__(self, raw):
            raw = json.loads(raw)
            self.dtype, self.audio_vae_config = "bfloat16", {"sample_rate": 16000}
            self.max_length = raw.get("max_length", 8192)

    class VoxCPMConfig:
        @staticmethod
        def model_validate_json(text):
            calls.append(("config",))
            return Config(text)

    class AudioVAEV2:
        def __init__(self, config=None):
            calls.append(("vae", config))

    class VoxCPM2Model:
        sample_rate = 48000

        def __init__(self, config, tokenizer, audio_vae, lora, device=None):
            calls.append(("model", device, lora, config.dtype))
            config.dtype = model_dtype
            self.config, self.audio_vae = config, audio_vae
            self.tensors = own if own is not None else {"base_lm.w": Tensor("own lm"), "audio_vae.vae.w": Tensor("own vae")}

        def state_dict(self):
            return self.tensors

        def eval(self):
            calls.append(("eval",))
            return self

    voxcpm2 = types.ModuleType("voxcpm.model.voxcpm2")
    voxcpm2.VoxCPM2Model, voxcpm2.VoxCPMConfig = VoxCPM2Model, VoxCPMConfig
    audiovae = types.ModuleType("voxcpm.modules.audiovae")
    audiovae.AudioVAEV2 = AudioVAEV2
    for name, module in (("transformers", transformers),
                         ("voxcpm", types.ModuleType("voxcpm")), ("voxcpm.model", types.ModuleType("voxcpm.model")),
                         ("voxcpm.model.voxcpm2", voxcpm2),
                         ("voxcpm.modules", types.ModuleType("voxcpm.modules")), ("voxcpm.modules.audiovae", audiovae)):
        monkeypatch.setitem(sys.modules, name, module)


def build_directory(tmp_path, **config):
    for name in ("model.safetensors", "audiovae.safetensors"):
        (tmp_path / name).write_bytes(b"\0")
    (tmp_path / "config.json").write_text(json.dumps({"architecture": "voxcpm2", **config}))
    return str(tmp_path)


def test_voxcpm2_is_made_on_the_device_in_float32_and_filled_one_tensor_at_a_time(tmp_path, monkeypatch):
    calls = []
    stand_in_package(monkeypatch, calls)
    path = build_directory(tmp_path)
    loaded = pytorch_server.load_voxcpm2({**speech_entry(), "path": path}, Runtime())
    assert ("tokenizer", path, {"local_files_only": True, "trust_remote_code": False}) in calls
    made = calls.index(("model", "mps", None, "float32"))
    assert calls[made - 2] == ("device mps", "on") and calls[made + 1] == ("device mps", "off"), \
        "made on the device, never first on the processor"
    assert ("open", "model.safetensors", "pt", "cpu") in calls and ("open", "audiovae.safetensors", "pt", "cpu") in calls
    tensors = loaded.model.tensors
    assert tensors["base_lm.w"].filled == "model.safetensors:base_lm.w"
    assert tensors["audio_vae.vae.w"].filled == "audiovae.safetensors:vae.w", "the codec's weights under its own name"
    first_read = next(i for i, c in enumerate(calls) if c[0] == "read")
    assert ("no_grad", "on") in calls[:first_read] and calls[-1] == ("eval",)


def test_voxcpm2_refuses_weights_that_leave_some_out_or_do_not_fit_the_model(tmp_path, monkeypatch):
    path = build_directory(tmp_path)
    stand_in_package(monkeypatch, [], files={"model.safetensors": {}, "audiovae.safetensors": {"vae.w": (2,)}})
    with pytest.raises(ModelFault, match="leave out 1 of the model's, base_lm.w first"):
        pytorch_server.load_voxcpm2({**speech_entry(), "path": path}, Runtime())
    stand_in_package(monkeypatch, [], files={**FILES, "model.safetensors": {"base_lm.w": (3,)}})
    with pytest.raises(ModelFault, match="base_lm.w is not the shape"):
        pytorch_server.load_voxcpm2({**speech_entry(), "path": path}, Runtime())
    calls = []
    stand_in_package(monkeypatch, calls, files={**FILES, "model.safetensors": {"base_lm.w": (2,), "extra": (1,)}})
    pytorch_server.load_voxcpm2({**speech_entry(), "path": path}, Runtime())
    assert ("read", "model.safetensors", "extra") not in calls, "a tensor the model does not have is never read"


def test_voxcpm2_loads_only_in_float32_and_only_the_packages_own_context(tmp_path, monkeypatch):
    calls = []
    stand_in_package(monkeypatch, calls)
    with pytest.raises(ModelFault, match="loads in float32"):
        pytorch_server.load_voxcpm2({**speech_entry(), "path": build_directory(tmp_path), "dtype": "bfloat16"}, Runtime())
    assert calls == [], "refused before anything is read"
    with pytest.raises(ModelFault, match="sizes its context past the package's 8192"):
        pytorch_server.load_voxcpm2({**speech_entry(), "path": build_directory(tmp_path, max_length=200000)}, Runtime())
    assert not [c for c in calls if c[0] == "model"], "refused before its caches are made"
    stand_in_package(monkeypatch, [], model_dtype="bfloat16")
    with pytest.raises(ModelFault, match="made this build in bfloat16, not float32"):
        pytorch_server.load_voxcpm2({**speech_entry(), "path": build_directory(tmp_path)}, Runtime())


def test_a_speech_build_is_loaded_whole_its_watermark_always_and_its_hebrew_step_where_planned(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setitem(pytorch_server.SPEECH_LOADERS, "VoxCPM2Model", lambda entry, runtime: seen.append("model") or Speaker())
    monkeypatch.setattr(pytorch_server, "load_watermark", lambda folder, runtime: seen.append(folder) or Mark())
    monkeypatch.setattr(pytorch_server, "load_hebrew", lambda folder, runtime: seen.append(folder) or Vowels())
    whole = pytorch_server.load_speech({**speech_entry(), "path": "/b"}, Runtime())
    assert seen == ["model", "/b/watermark", "/b/hebrew"] and whole.hebrew is not None
    seen.clear()
    plain = pytorch_server.load_speech({**speech_entry(parts=["watermark"]), "path": "/b"}, Runtime())
    assert seen == ["model", "/b/watermark"] and plain.hebrew is None
    with pytest.raises(ModelFault, match="not one this server loads speech with"):
        pytorch_server.load_speech({**speech_entry(), "classes": {"pipelines": []}}, Runtime())


def watermark_config(**change):
    seanet = {"channels": 1, "dimension": 128, "n_filters": 32, "n_residual_layers": 1, "kernel_size": 7,
              "last_kernel_size": 7, "residual_kernel_size": 3, "dilation_base": 2, "compress": 2, "lstm": 2,
              "disable_norm_outer_blocks": 0, "activation": "ELU", "norm": "none", "pad_mode": "constant",
              "causal": False, "true_skip": True, "ratios": [8, 5, 4, 2], "activation_params": {"alpha": 1.0},
              "norm_params": {}}
    config = {"architecture": "audioseal_wm", "nbits": 16, "seanet": seanet,
              "decoder": {"final_activation": None, "final_activation_params": None, "trim_right_ratio": 1.0}}
    for key, value in change.items():
        if key in seanet:
            seanet[key] = value
        else:
            config[key] = value
    return config


def watermark_folder(tmp_path, **change):
    folder = tmp_path / "watermark"
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(watermark_config(**change)))
    (folder / "generator.safetensors").write_bytes(b"\0")
    return str(folder)


@pytest.mark.parametrize(("change", "said"), [
    ({"architecture": "other"}, "not AudioSeal's 16-bit generator"),
    ({"nbits": 32}, "not AudioSeal's 16-bit generator"),
    ({"norm": "weight_norm"}, "norm is not one this server makes"),
    ({"dimension": 100_000}, "dimension is outside"),
    ({"lstm": True}, "lstm is outside"),
    ({"ratios": [8] * 20}, "ratios are not"),
    ({"activation_params": {"alpha": 2.0}}, "activation and norm settings"),
    ({"decoder": {"final_activation": "Tanh"}}, "decoder settings"),
])
def test_a_watermark_config_past_audioseals_own_is_refused_before_anything_is_made(tmp_path, change, said):
    with pytest.raises(ModelFault, match=said):
        pytorch_server.load_watermark(watermark_folder(tmp_path, **change), Runtime())


def test_the_watermark_is_made_by_audioseals_builder_on_the_device_and_filled_strictly(tmp_path, monkeypatch):
    calls = []
    torch = stand_in_torch(monkeypatch, calls, FILES)
    builder = types.ModuleType("audioseal.builder")

    class Generator:
        def __init__(self):
            self.tensors = {"encoder.w": Tensor("own")}

        def state_dict(self):
            return self.tensors

        def eval(self):
            return self

    def create_generator(config, device, dtype):
        calls.append(("generator", config.nbits, config.seanet["norm"], device.type, dtype))
        return Generator()

    builder.create_generator = create_generator
    builder.AudioSealWMConfig = lambda **kw: types.SimpleNamespace(**kw)
    builder.SEANetConfig = lambda **kw: kw
    builder.DecoderConfig = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "audioseal", types.ModuleType("audioseal"))
    monkeypatch.setitem(sys.modules, "audioseal.builder", builder)
    marked = pytorch_server.load_watermark(watermark_folder(tmp_path), Runtime())
    assert ("generator", 16, "none", "mps", torch.float32) in calls
    assert marked.generator.tensors["encoder.w"].filled == "generator.safetensors:encoder.w"
    with pytest.raises(ModelFault, match="hold 1 the model does not have"):
        stand_in_torch(monkeypatch, [], {"generator.safetensors": {"encoder.w": (2,), "extra": (1,)}})
        pytorch_server.load_watermark(watermark_folder(tmp_path), Runtime())


def hebrew_folder(tmp_path, **change):
    folder = tmp_path / "hebrew"
    folder.mkdir(exist_ok=True)
    config = {"architectures": ["PhonikudModel"], "model_type": "bert", "vocab_size": 1024, "hidden_size": 1024,
              "num_hidden_layers": 24, "num_attention_heads": 16, "intermediate_size": 4096,
              "max_position_embeddings": 2048, "type_vocab_size": 2,
              "nikud_classes": ["", "ַ", "ָ", "ִ", "<MAT_LECT>"], "shin_classes": ["ׁ", "ׂ"],
              **change}
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "model.safetensors").write_bytes(b"\0")
    (folder / "tokenizer.json").write_text("{}")
    return str(folder)


@pytest.mark.parametrize(("change", "said"), [
    ({"architectures": ["BertModel"]}, "not Phonikud's"),
    ({"hidden_size": 100_000}, "hidden_size is outside"),
    ({"num_hidden_layers": 48}, "num_hidden_layers is outside"),
    ({"nikud_classes": ["a"]}, "vowel classes are not vowel points"),
    ({"nikud_classes": ["ַ" * 4]}, "vowel classes are not vowel points"),
    ({"nikud_classes": ["", "ַ־"]}, "vowel classes are not vowel points"),  # a maqaf is punctuation, not a mark
    ({"shin_classes": ["x", "y"]}, "shin classes"),
    ({"hidden_act": "relu"}, "not the BERT Phonikud is"),
])
def test_a_hebrew_step_config_past_phonikuds_own_is_refused_before_anything_is_made(tmp_path, change, said):
    with pytest.raises(ModelFault, match=said):
        pytorch_server.load_hebrew(hebrew_folder(tmp_path, **change), Runtime())


def test_the_hebrew_step_writes_vowels_and_shin_dots_on_hebrew_letters_and_nothing_else():
    """Read with the `tokenizers` library's own encoding: a token a character, each with its place."""
    text = "שם a"

    class Tokenizer:
        def encode(self, said):
            assert said == text
            return types.SimpleNamespace(ids=[1, 234, 222, 36, 85, 2],
                                         offsets=[(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (0, 0)])

    seen = {}

    class Model:
        def __call__(self, inputs):
            seen.update(inputs)
            return Logits([0, 1, 4, 2, 3, 0]), Logits([0, 1, 0, 0, 0, 0]), Read([[-1, -1, -1]] * 6)

    torch = types.SimpleNamespace(
        long="long", inference_mode=lambda: __import__("contextlib").nullcontext(),
        tensor=lambda rows, dtype, device: ("ids", tuple(rows[0]), dtype, device),
        ones_like=lambda ids: ("ones", ids[1]), zeros_like=lambda ids: ("zeros", ids[1]))
    vowels = ["", "\u05b7", "\u05b8", "\u05b4", "<MAT_LECT>"]
    step = pytorch_server.HebrewVowels(Model(), Tokenizer(), torch, "mps", vowels)
    assert step(text) == "ש\u05c2\u05b7ם a", "sin dot and patah on the shin, the mem read as written, the rest as it was"
    assert seen["input_ids"] == ("ids", (1, 234, 222, 36, 85, 2), "long", "mps")
    assert seen["attention_mask"][0] == "ones" and seen["token_type_ids"][0] == "zeros"


class Logits:
    """A head's logits as the step reads them: the class of each token by `argmax`."""

    def __init__(self, rows):
        self.rows = rows

    def argmax(self, axis):
        return [types.SimpleNamespace(tolist=lambda: self.rows)]


class Read:
    """Phonikud's third head's logits for one text: three a token (stress, spoken shva, a prefix's
    end), each said where it is above 0."""

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, index):
        assert index == 0
        return self

    def __gt__(self, other):
        return types.SimpleNamespace(tolist=lambda: [[value > other for value in row] for row in self.rows])


def test_the_hebrew_step_writes_phonikuds_stress_and_spoken_shva_from_its_third_head():
    """The head's first output is a stressed vowel (ole), its second a spoken shva (meteg, written
    only on a shva), its third a prefix's end (not written) — each where its logit is above 0, as
    Phonikud's own package reads it (D275)."""
    text = "לך מה"

    class Tokenizer:
        def encode(self, said):
            return types.SimpleNamespace(ids=[1, 10, 11, 12, 13, 14, 2],
                                         offsets=[(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 0)])

    class Model:
        def __call__(self, inputs):
            return (Logits([0, 1, 2, 0, 3, 0, 0]), Logits([0] * 7),
                    Read([[0, 0, 0], [-2, 3, 5], [4, -1, -1], [-1, -1, -1], [-1, 2, -1], [0.5, -1, 9], [0, 0, 0]]))

    torch = types.SimpleNamespace(
        long="long", inference_mode=lambda: __import__("contextlib").nullcontext(),
        tensor=lambda rows, dtype, device: rows, ones_like=lambda ids: ids, zeros_like=lambda ids: ids)
    step = pytorch_server.HebrewVowels(Model(), Tokenizer(), torch, "mps", ["", "\u05b0", "\u05b8", "\u05b7"])
    pointed = step(text)
    assert pointed == f"ל\u05b0{SPOKEN}ך\u05b8{STRESS} מ\u05b7ה{STRESS}", \
        "spoken shva on the lamed, stress on the kaf; no meteg on the mem, which has no shva"
    assert pytorch_server.hebrew_in_latin(pointed, True) == "Lekhá ma"


def test_a_character_the_tokenizer_makes_several_tokens_of_is_written_once():
    """Phonikud's tokenizer normalizes first (NFKC): "…" becomes three dots, three tokens all at
    that one character. It is written once, and the step's text with its marks taken out is the
    text it was handed — so a word an app pointed beside it is kept, and nothing fails (D279)."""
    text = "שם… לך"

    class Tokenizer:
        def encode(self, said):
            return types.SimpleNamespace(ids=[1, 10, 11, 5, 5, 5, 0, 12, 13, 2],
                                         offsets=[(0, 0), (0, 1), (1, 2), (2, 3), (2, 3), (2, 3), (3, 4), (4, 5),
                                                  (5, 6), (0, 0)])

    class Model:
        def __call__(self, inputs):
            return Logits([0, 1, 1, 0, 0, 0, 0, 1, 1, 0]), Logits([0] * 10), Read([[-1, -1, -1]] * 10)

    torch = types.SimpleNamespace(
        long="long", inference_mode=lambda: __import__("contextlib").nullcontext(),
        tensor=lambda rows, dtype, device: rows, ones_like=lambda ids: ids, zeros_like=lambda ids: ids)
    step = pytorch_server.HebrewVowels(Model(), Tokenizer(), torch, "mps", ["", "ַ"])
    assert step(text) == "שַׁםַ… לַךַ"
    pieces = pytorch_server.hebrew_words("שם… לָךְ", step)
    assert pieces == [("שַׁםַ", True), ("… ", None), ("לָךְ", False)]


def test_the_hebrew_step_reads_its_tokenizer_from_its_own_file(tmp_path):
    folder = hebrew_folder(tmp_path)
    (tmp_path / "hebrew" / "tokenizer.json").unlink()
    with pytest.raises(ModelFault, match="has no tokenizer.json"):
        pytorch_server.load_hebrew(folder, Runtime())


# --- long pauses in mid-speech (D285) ---


def _tone(seconds: float, rate: int = RATE) -> numpy.ndarray:
    times = numpy.arange(int(seconds * rate)) / rate
    return (0.5 * numpy.sin(2 * numpy.pi * 220 * times)).astype("float32")


def _hush(seconds: float, rate: int = RATE, floor: float = 0.0) -> numpy.ndarray:
    """Silence, or a room's hiss at `floor` (a peak of 0.001 is −60 dBFS)."""
    if not floor:
        return numpy.zeros(int(seconds * rate), dtype="float32")
    return (floor * numpy.random.default_rng(7).uniform(-1, 1, int(seconds * rate))).astype("float32")


def test_a_long_silence_inside_a_speech_is_shortened_and_nothing_else_is_touched():
    rate = RATE
    pieces = [_hush(0.3), _tone(0.5), _hush(1.2, floor=0.001), _tone(0.5), _hush(0.2), _tone(0.3), _hush(0.5)]
    said = numpy.concatenate(pieces)
    kept = said.copy()
    short = pytorch_server.shorten_pauses(said, rate)
    assert numpy.array_equal(said, kept), "the caller's samples are never changed"
    cut = len(said) - len(short)
    assert abs(cut - int((1.2 - pytorch_server.LONGEST_PAUSE_S) * rate)) <= int(0.04 * rate), \
        "only the long pause, shortened to the longest kept"
    lead = int(0.3 * rate)
    assert not short[:lead].any() and short[lead:lead + 100].any(), "the silence before it begins is left"
    assert not short[-int(0.5 * rate):].any(), "and the silence after it ends"
    assert numpy.array_equal(short[-int(1.0 * rate):], said[-int(1.0 * rate):]), "a short pause is left as it was"
    assert numpy.abs(numpy.diff(short)).max() < 0.05, "no cut clicks"
    # Each side of the cut fades to nothing: the hiss goes to zero where the two ends meet.
    joint = lead + int(0.5 * rate) + int(pytorch_server.LONGEST_PAUSE_S * rate) // 2
    assert numpy.abs(short[joint - 2:joint + 2]).max() < 1e-4 < numpy.abs(said[joint - 2000:joint + 2000]).max()


def test_speech_without_a_long_pause_or_without_sound_comes_back_as_it_was():
    plain = numpy.concatenate([_tone(0.4), _hush(0.3), _tone(0.4)])
    assert pytorch_server.shorten_pauses(plain, RATE) is plain
    silent = _hush(2.0)
    assert pytorch_server.shorten_pauses(silent, RATE) is silent
    assert pytorch_server.shorten_pauses(_hush(0.01), RATE) is not None


def test_every_answer_has_its_long_pauses_shortened_before_its_speed_and_its_watermark(monkeypatch):
    loaded = speaking()
    long_pause = numpy.concatenate([_tone(0.5), _hush(1.5), _tone(0.5)])
    monkeypatch.setattr(loaded.model, "speak", lambda *args, **kwargs: (long_pause, RATE))
    stretched = []
    monkeypatch.setattr(pytorch_server, "stretch", lambda samples, speed: stretched.append(len(samples)) or samples)
    pytorch_server.text_to_speech(loaded, {"text": "Hello", "format": "wav", "speed": 1.5}, None, lambda: None)
    assert abs(stretched[0] / RATE - (1.0 + pytorch_server.LONGEST_PAUSE_S)) < 0.05, "shortened before its speed"
    out = pytorch_server.text_to_speech(loaded, {"text": "Hello", "format": "wav"}, None, lambda: None)
    rate, samples = heard(out)
    assert loaded.watermark.marked == 2, "marked after it: the mark's constant would hide the silence"
    assert abs(len(samples) / rate - (1.0 + pytorch_server.LONGEST_PAUSE_S)) < 0.05
    assert out["audio_seconds"] == round(len(samples) / rate, 3)
