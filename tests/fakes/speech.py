"""Stand-ins for what a speech build runs on (S24): no PyTorch, no model, no soundfile.

`stand_in_soundfile` puts a `soundfile` module in place that decodes WAV with the standard library
(a FLAC or an MP3 as silence of the length its header says) and records what it is asked to write;
`speech_loader` loads a speech build as a model that says silence, a watermark that marks it and,
where the build's plan names one, a Hebrew step that writes a mark on every Hebrew letter.
"""

from __future__ import annotations

import io
import sys
import types
import wave
from typing import Any

import numpy
from gpm_agent import pytorch_server

#: What the watermark stand-in adds to every sample: heard in any answer it marked.
MARK = 0.25
#: The rate the model stand-in speaks at (VoxCPM2's).
RATE = 48_000
#: What the Hebrew stand-in writes after each Hebrew letter (a patah).
VOWEL = "ַ"


def stand_in_soundfile(monkeypatch: Any, *, lie: str | None = None, extra_frames: int = 0,
                       missing_frames: int = 0) -> list[tuple]:
    """A `soundfile` module, installed for the test: what it is asked to write is returned, each
    `(format, subtype, rate, frames)`. `lie` makes it say it opened another format than the bytes
    are; `extra_frames` makes a file hold more audio than its header says, `missing_frames` less
    (as an MP3 encoder's delay and padding do)."""
    written: list[tuple] = []
    opened: list[str] = []
    module = types.ModuleType("soundfile")

    class SoundFile:
        def __init__(self, file: Any) -> None:
            data = file.read()
            kind, seconds, rate, channels = pytorch_server.audio_facts(data, "the file")
            opened.append(kind)
            self.format = lie or {"wav": "WAV", "flac": "FLAC", "mp3": "MP3"}[kind]
            self.samplerate, self.channels = rate, channels
            if kind == "wav":
                with wave.open(io.BytesIO(data)) as reader:
                    width = reader.getsampwidth()
                    raw = reader.readframes(reader.getnframes())
                kinds = {1: "u1", 2: "<i2", 4: "<i4"}
                scale = float(2 ** (8 * width - 1))
                if width == 3:  # widened to 32 bits as the low three bytes of each, sign kept
                    raw = b"".join(raw[i:i + 3] + (b"\xff" if raw[i + 2] & 0x80 else b"\0")
                                   for i in range(0, len(raw), 3))
                    width = 4
                values = numpy.frombuffer(raw, dtype=kinds[width]).astype("float64")
                if width == 1:
                    values = values - 128
                frames = values.reshape(-1, channels) / scale
            else:
                frames = numpy.zeros((int(seconds * rate), channels))
            frames = frames[:len(frames) - missing_frames]
            self.frames = numpy.concatenate([frames, numpy.zeros((extra_frames, channels))])

        def __enter__(self) -> "SoundFile":
            return self

        def __exit__(self, *_: Any) -> None:
            pass

        def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = False) -> Any:
            return self.frames[:frames].astype(dtype)

    def write(file: Any, data: Any, rate: int, format: str, subtype: str) -> None:  # noqa: A002 — soundfile's own name
        written.append((format, subtype, rate, len(data)))
        file.write(f"{format}/{subtype}:{rate}:{len(data)}".encode())

    module.SoundFile, module.write = SoundFile, write
    module.opened = opened
    monkeypatch.setitem(sys.modules, "soundfile", module)
    return written


class Speaker:
    """A speech model that says silence: what it was asked, the sample file it was given — read
    while it exists — and a tenth of a second at 48 kHz."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.delay: Any = None

    def speak(self, text: str, sample_path: Any, sample_text: Any, seed: int, step: Any = None) -> tuple[Any, int]:
        sent = open(sample_path, "rb").read() if sample_path else None
        self.calls.append({"text": text, "path": sample_path, "sample": sent, "sample_text": sample_text, "seed": seed})
        if self.delay is not None:
            self.delay()
        return numpy.zeros(RATE // 10, dtype="float32"), RATE


class Mark:
    """A watermark that adds `MARK` to every sample, and counts what it marked."""

    def __init__(self) -> None:
        self.marked = 0

    def __call__(self, samples: Any, rate: int) -> Any:
        self.marked += 1
        return numpy.clip(numpy.asarray(samples, dtype="float32") + MARK, -1.0, 1.0)


class Vowels:
    """A Hebrew step that writes `VOWEL` after each Hebrew letter — or, for a word in `words` (its
    letters, unpointed), that word's pointing, as Phonikud would point it — and changes nothing else.
    `letters` stands in for a broken step that changes the text's letters too."""

    def __init__(self, words: dict[str, str] | None = None, letters: dict[str, str] | None = None) -> None:
        self.calls: list[str] = []
        self.words, self.letters = words or {}, letters or {}

    def __call__(self, text: str) -> str:
        self.calls.append(text)
        out = pytorch_server._HEBREW_WORD.sub(
            lambda m: self.words.get(m.group(0), "".join(c + VOWEL if "א" <= c <= "ת" else c for c in m.group(0))),
            text)
        return "".join(self.letters.get(c, c) for c in out)


def speech_loader(loaded: list[Any]) -> Any:
    """A loader for a server's speech builds: each build loaded is appended to `loaded`."""

    def load(entry: dict[str, Any], runtime: Any) -> Any:
        speaking = pytorch_server.Speaking(Speaker(), Mark(), Vowels() if "hebrew" in entry["parts"] else None,
                                           entry["voices"])
        loaded.append(speaking)
        return speaking

    return load


class Runtime:
    """What the server reads of PyTorch, for a build that holds nothing it can count."""

    device = "mps"

    def unavailable(self) -> None:
        return None

    def budget(self) -> int:
        return 36 * 10**9

    def allocated(self) -> None:
        return None

    def release(self) -> None:
        pass


def speech_entry(**extra: Any) -> dict[str, Any]:
    """A speech build's plan entry as the agent writes it (D268)."""
    from gpm_agent import pytorch_builds

    task = pytorch_builds.tasks()["text-to-speech"]
    return {"path": "/models/speaker", "task": "text-to-speech", "dtype": "float32", "variant": None,
            "pipeline": "VoxCPM2Model", "classes": {"pipelines": ["VoxCPM2Model"]}, "reference_pictures": False,
            "memory_bytes": 14 * 10**9, "pinned": True, "speech": task["speech"]["inputs"],
            "deadline_s": task["speech"]["deadline_s"], "parts": ["hebrew", "watermark"],
            "voices": task["packages"]["voxcpm2"]["voices"], **extra}
