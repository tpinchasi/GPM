"""Questions about a video, asked as pictures and words the pool already takes (S23 step 1, D250),
or — to a build that reads a clip as video — as the clip itself (S23 step 2, D-VIDEO-READ).

No chat request carries video in a standard way, and a picture build's reader (D243) takes pictures.
So a clip is asked about as its **frames** — taken here, on the app's own machine, one a second or
spread across a longer clip — with the times they were taken said in words, and, where the clip has
sound, **what is said in it**, transcribed by the pool with its times. The model answers once, about
both.

The decoder is PyAV, an optional extra (`pip install "gpm-client[video]"`), imported only when a
helper here is called: the SDK's own dependency stays `httpx` alone. PyAV's wheels carry FFmpeg,
built with GPL parts (x264, x265); the extra is the app's choice to install.

A clip may come from anyone (a chat app's upload), so it is read with care:

- from its bytes, never by a path FFmpeg could follow elsewhere, and only as MP4/MOV or
  Matroska/WebM, the format forced from the file's first bytes — a playlist or a list of other files
  is refused, not followed;
- its pictures' declared size is bounded before any is decoded, and decoded without frame threads,
  so a small file that declares a huge picture cannot take gigabytes;
- its sound is decoded to a bounded length, what a transcription request can carry.

Sent as video (`as_video=True`), the clip goes to the pool whole, inside the request, its container
checked by its first bytes alone: the build's engine reads it, in a process of its own, and takes
its frames at the model's own rate. Its sound is still transcribed here first where asked — the
build reads pictures, never sound — and where no build of the model reads a clip, the pool says so
(`input_not_accepted`) and the clip is asked about as its frames instead.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import math
import wave
from fractions import Fraction
from typing import Any, Optional

#: The containers a clip is read as, by the bytes it starts with: what phones, cameras and browsers
#: record. Anything else is refused before FFmpeg sees it.
_CONTAINERS = (("mov", lambda b: b[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")),
               ("matroska", lambda b: b[:4] == b"\x1a\x45\xdf\xa3"))
#: The longest side of a frame sent: about 200 tokens a frame to a Qwen-VL reader, 16 of them well
#: within what one answer request takes (D249).
FRAME_SIDE = 448
#: The most pixels a clip's picture may have: 4096x4096 (16.8 MP). 4K is 8.3 MP; 8K (33 MP) is
#: refused before a frame is decoded.
MOST_PIXELS = 4096 * 4096
#: How the sound is sent to be transcribed: what Whisper models hear.
SOUND_RATE = 16000
#: The most sound sent: 12 minutes of 16 kHz WAV is 23 MB, within a pool's default request size
#: (24 MB). A longer clip's sound is cut there, and the question says so.
SOUND_MOST_S = 720.0


class VideoUnreadable(ValueError):
    """A clip that is not one this module reads, in words."""


@dataclasses.dataclass
class Frame:
    """One frame of a clip: when it was taken (from the clip's start), and the frame as a JPEG."""

    at_s: float
    jpeg: bytes
    width: int
    height: int

    def part(self) -> dict[str, Any]:
        """The frame as a chat content part, inline."""
        encoded = base64.b64encode(self.jpeg).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


@dataclasses.dataclass
class Sound:
    """A clip's sound as a WAV recording, and how much of it that is."""

    wav: bytes
    seconds: float
    #: Whether the clip's sound went on past what was kept.
    cut: bool = False


@dataclasses.dataclass
class VideoAnswer:
    """An answer about a clip: its words, and what it was asked from."""

    text: str
    #: The chat reply, with what the pool said of it (host, cached, …).
    reply: Any
    #: When each frame sent was taken, in seconds from the clip's start.
    frames_at: list[float]
    #: The clip's length in seconds, where it could be told.
    duration_s: Optional[float]
    #: What is said in the clip, as transcribed; None where it has no sound or none was asked for.
    transcript: Any = None
    #: Seconds of sound transcribed, and whether the clip's sound went on past them.
    heard_s: Optional[float] = None
    sound_cut: bool = False
    #: Whether the clip itself was sent and read as video (S23 step 2, D-VIDEO-READ) — `frames_at`
    #: then empty and `duration_s` None, the frames being the build's own choice — rather than
    #: frames taken here.
    as_video: bool = False


def _av() -> Any:
    try:
        import av
    except ImportError:
        raise ImportError('questions about a video need the decoder: pip install "gpm-client[video]"') from None
    return av


def _bytes_of(video: Any) -> bytes:
    from .client import _read_source

    return _read_source(video)[1]


def _open(data: bytes) -> Any:
    for name, starts in _CONTAINERS:
        if starts(data[:16]):
            av = _av()
            try:
                return av.open(io.BytesIO(data), format=name)
            except Exception as failed:  # noqa: BLE001 — whatever FFmpeg says of a damaged file
                raise VideoUnreadable(f"the clip could not be read as {name}: {failed}") from None
    raise VideoUnreadable("the clip is not an MP4, MOV, MKV or WebM file")


def _start(stream: Any) -> float:
    return float(stream.start_time * stream.time_base) if stream.start_time is not None and stream.time_base else 0.0


def _duration(container: Any, stream: Any) -> Optional[float]:
    """The clip's length, from its start — not counting where its clock began."""
    if stream.duration and stream.time_base:
        return float(stream.duration * stream.time_base)
    if container.duration:
        began = container.start_time / 1_000_000 if container.start_time is not None else 0.0
        return max(container.duration / 1_000_000 - began, 0.0) or None
    return None


def frame_times(duration_s: float, every_s: float = 1.0, most: int = 16) -> list[float]:
    """When to take frames from a clip: about one each `every_s`, or `most` spread evenly across a
    longer clip — each in the middle of its stretch, never the first instant (often black)."""
    if every_s <= 0 or most < 1:
        raise ValueError("every_s is above 0 and most at least 1")
    count = max(1, min(most, math.ceil(duration_s / every_s - 1e-9)))
    step = duration_s / count
    return [round((i + 0.5) * step, 3) for i in range(count)]


def _upright(av: Any, frame: Any) -> Any:
    """The frame turned as the clip says it is shown — a phone's portrait clip is stored on its
    side, with a rotation to show it by (counter-clockwise degrees, as PyAV reads it)."""
    turn = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
    if not turn:
        return frame
    graph = av.filter.Graph()
    source = graph.add_buffer(width=frame.width, height=frame.height, format=frame.format.name,
                              time_base=Fraction(1, 1000))
    steps = {1: [("transpose", "cclock")], 2: [("hflip", ""), ("vflip", "")], 3: [("transpose", "clock")]}[turn]
    last = source
    for name, args in steps:
        step = graph.add(name, args)
        last.link_to(step)
        last = step
    sink = graph.add("buffersink")
    last.link_to(sink)
    graph.configure()
    frame.pts = 0
    source.push(frame)
    return sink.pull()


def _jpeg(av: Any, frame: Any, at_s: float, side: int) -> Frame:
    frame = _upright(av, frame)
    scale = min(1.0, side / max(frame.width, frame.height))
    width = max(2, round(frame.width * scale) // 2 * 2)
    height = max(2, round(frame.height * scale) // 2 * 2)
    small = frame.reformat(width=width, height=height, format="yuvj420p")
    encoder = av.CodecContext.create("mjpeg", "w")
    encoder.width, encoder.height, encoder.pix_fmt = width, height, "yuvj420p"
    encoder.time_base = Fraction(1, 25)
    packets = encoder.encode(small) + encoder.encode(None)
    return Frame(at_s=round(max(at_s, 0.0), 3), jpeg=b"".join(bytes(p) for p in packets), width=width, height=height)


def _picture_stream(container: Any) -> Any:
    if not container.streams.video:
        raise VideoUnreadable("the clip has no pictures")
    stream = container.streams.video[0]
    # A damaged clip can declare a picture stream FFmpeg has no decoder for (no codec context), or
    # one it could not decode a picture of while probing (no size). Said as the clip's fault, as
    # every other unreadable clip is.
    context = stream.codec_context
    if context is None:
        raise VideoUnreadable("the clip's pictures cannot be read (their codec is not known)")
    width, height = context.width, context.height
    if not width or not height:
        raise VideoUnreadable("the clip's pictures cannot be read (no picture size in it)")
    if width * height > MOST_PIXELS:
        raise VideoUnreadable(f"the clip's pictures are {width}x{height}; at most 4096x4096 is read")
    # Slices, not frames, in parallel: frame threads hold a frame per thread.
    stream.thread_type = "SLICE"
    return stream


def _checked(frame: Any) -> Any:
    if frame.width * frame.height > MOST_PIXELS:
        raise VideoUnreadable(f"a frame of the clip is {frame.width}x{frame.height}; at most 4096x4096 is read")
    return frame


def _length_by_reading(data: bytes) -> Optional[float]:
    """A clip's length where its file does not say it (a browser's recording): its packets read
    through, nothing decoded."""
    with _open(data) as container:
        stream = _picture_stream(container)
        start, last = _start(stream), None
        for packet in container.demux(stream):
            if packet.pts is not None:
                end = float((packet.pts + (packet.duration or 0)) * stream.time_base)
                last = end if last is None else max(last, end)
        return None if last is None else max(last - start, 0.0)


def video_frames(video: Any, *, every_s: float = 1.0, most: int = 16, side: int = FRAME_SIDE) -> list[Frame]:
    """Frames from a clip — a path, bytes or a binary file object — about one each `every_s` seconds,
    or `most` spread evenly across a longer clip; each turned upright and scaled so its longer side is
    at most `side`, never up. Times are from the clip's start."""
    frames, _ = _frames_and_length(_bytes_of(video), every_s, most, side)
    return frames


def _frames_and_length(data: bytes, every_s: float, most: int, side: int) -> tuple[list[Frame], Optional[float]]:
    av = _av()
    try:
        with _open(data) as container:
            stream = _picture_stream(container)
            duration = _duration(container, stream)
        if duration is None:
            duration = _length_by_reading(data)
        if not duration:
            raise VideoUnreadable("the clip's length could not be told")
        wanted = frame_times(duration, every_s, most)
        frames: list[Frame] = []
        with _open(data) as container:
            stream = _picture_stream(container)
            start = _start(stream)
            seekable = True
            for at in wanted:
                if seekable:
                    try:
                        container.seek(int((start + at) / stream.time_base), stream=stream, backward=True)
                    except av.FFmpegError:
                        seekable = False  # read on from where decoding is
                taken = None
                for frame in container.decode(stream):
                    taken = _checked(frame)
                    if frame.time is not None and frame.time - start + 1e-3 >= at:
                        break
                if taken is None:
                    break
                when = float(taken.time) - start if taken.time is not None else at
                if not frames or round(when, 3) != frames[-1].at_s:
                    frames.append(_jpeg(av, taken, when, side))
    except av.FFmpegError as failed:
        raise VideoUnreadable(f"the clip could not be decoded: {failed}") from None
    if not frames:
        raise VideoUnreadable("no frame of the clip could be decoded")
    return frames, round(duration, 3)


def _sound(data: bytes, rate: int, most_s: float) -> Optional[Sound]:
    av = _av()
    most = int(rate * most_s) * 2
    pcm, cut = bytearray(), False
    try:
        with _open(data) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            resampler, shape = None, None
            for frame in container.decode(stream):
                # A sound whose rate or channels change part way gets a resampler of its own.
                now = (frame.format.name, frame.layout.name, frame.sample_rate)
                if now != shape:
                    if resampler is not None:
                        for out in resampler.resample(None):
                            pcm += bytes(out.planes[0])[: out.samples * 2]
                    resampler, shape = av.AudioResampler(format="s16", layout="mono", rate=rate), now
                for out in resampler.resample(frame):
                    pcm += bytes(out.planes[0])[: out.samples * 2]
                if len(pcm) >= most:
                    cut = True
                    break
            if resampler is not None and not cut:
                for out in resampler.resample(None):
                    pcm += bytes(out.planes[0])[: out.samples * 2]
    except av.FFmpegError as failed:
        raise VideoUnreadable(f"the clip's sound could not be decoded: {failed}") from None
    del pcm[most:]
    if not pcm:
        return None
    recording = io.BytesIO()
    with wave.open(recording, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return Sound(wav=recording.getvalue(), seconds=round(len(pcm) / 2 / rate, 3), cut=cut)


def video_sound(video: Any, *, rate: int = SOUND_RATE, most_s: float = SOUND_MOST_S) -> Optional[bytes]:
    """A clip's sound as a WAV recording, one channel at `rate` — what a transcription takes — of at
    most `most_s` seconds (12 minutes: what a pool's default request size carries); None where the
    clip has no sound."""
    sound = _sound(_bytes_of(video), rate, most_s)
    return sound.wav if sound else None


def _said_lines(transcript: Any) -> list[str]:
    segments = getattr(transcript, "segments", None) or []
    lines = []
    for segment in segments:
        words = str(segment.get("text") or "").strip()
        if words:
            lines.append(f"[{float(segment.get('start') or 0):.1f}–{float(segment.get('end') or 0):.1f} s] {words}")
    if not lines and getattr(transcript, "text", "").strip():
        lines.append(transcript.text.strip())
    return lines


def video_question(frames: list[Frame], question: str, *, transcript: Any = None,
                   duration_s: Optional[float] = None, heard_s: Optional[float] = None) -> list[dict[str, Any]]:
    """One chat message asking `question` about a clip: its frames as pictures, in order, with the
    time of each said in words, and what is said in it, by time, where there is a transcript
    (`heard_s`: where only the clip's first seconds were heard).

    The times are listed by the frames' order rather than placed beside each: a reader that takes
    pictures and words apart (D243) keeps the order of the pictures, not where the words were."""
    length = f" {duration_s:.1f} seconds long" if duration_s else ""
    times = ", ".join(f"{n}: {f.at_s:.1f} s" for n, f in enumerate(frames, 1))
    intro = (f"These {len(frames)} pictures are frames of one video{length}, in the order they were taken. "
             f"When each was taken: {times}.")
    said = _said_lines(transcript) if transcript is not None else []
    if said:
        heard = f" (only its first {heard_s:.0f} seconds were heard)" if heard_s else ""
        intro += f"\nWhat is said in the video, by time{heard}:\n" + "\n".join(said) + \
            "\nAnswer from what is seen and what is said together, as one answer."
    return [{"role": "user", "content": [{"type": "text", "text": intro}, *[f.part() for f in frames],
                                         {"type": "text", "text": question}]}]


#: The media type a clip is sent as, by the container its first bytes say it is.
_CLIP_TYPES = {"mov": "video/mp4", "matroska": "video/webm"}


def clip_part(data: bytes) -> dict[str, Any]:
    """A whole clip as a chat content part, inline (`video_url`, a `data:` address: D224) — for a
    build that reads a clip as video (S23 step 2, D-VIDEO-READ). Only an MP4, MOV, MKV or WebM file,
    by its first bytes; nothing of it is decoded here, and no decoder is needed."""
    for name, starts in _CONTAINERS:
        if starts(data[:16]):
            encoded = base64.b64encode(data).decode("ascii")
            return {"type": "video_url", "video_url": {"url": f"data:{_CLIP_TYPES[name]};base64,{encoded}"}}
    raise VideoUnreadable("the clip is not an MP4, MOV, MKV or WebM file")


def clip_question(data: bytes, question: str, *, transcript: Any = None,
                  heard_s: Optional[float] = None) -> list[dict[str, Any]]:
    """One chat message asking `question` about a clip sent whole, for a build that reads it as
    video — its pictures alone, never its sound — with what is said in it, by time, where there is
    a transcript (`heard_s`: where only the clip's first seconds were heard)."""
    content: list[dict[str, Any]] = []
    said = _said_lines(transcript) if transcript is not None else []
    if said:
        heard = f" (only its first {heard_s:.0f} seconds were heard)" if heard_s else ""
        content.append({"type": "text", "text": f"What is said in the video, by time{heard}:\n" + "\n".join(said)
                        + "\nAnswer from what is seen and what is said together, as one answer."})
    return [{"role": "user", "content": [*content, clip_part(data), {"type": "text", "text": question}]}]


def clip_sound(data: bytes) -> Optional[Sound]:
    """A clip's sound as `prepare_video` reads it: its first 12 minutes, one channel at 16 kHz; None
    where it has none."""
    return _sound(data, SOUND_RATE, SOUND_MOST_S)


def prepare_video(data: bytes, *, every_s: float = 1.0, most: int = 16, side: Optional[int] = None,
                  sound: bool = False) -> tuple[list[Frame], Optional[float], Optional[Sound]]:
    """A clip's frames, its length and, where asked, its sound."""
    frames, length = _frames_and_length(data, every_s, most, side or FRAME_SIDE)
    return frames, length, (_sound(data, SOUND_RATE, SOUND_MOST_S) if sound else None)


def _sound_file(sound: bytes) -> io.BytesIO:
    """The WAV recording as a named file, so the pool and the engine see what it is."""
    named = io.BytesIO(sound)
    named.name = "sound.wav"
    return named
