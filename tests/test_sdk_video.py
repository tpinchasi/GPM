"""Questions about a video from the SDK (S23 step 1, D250): frames and sound taken on the app's
machine, asked as pictures and words the pool already takes."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import wave

import httpx
import numpy as np
import pytest
from gpm_client import (
    AsyncPoolClient,
    PoolClient,
    VideoUnreadable,
    frame_times,
    video_frames,
    video_question,
    video_sound,
)
from gpm_client.transport import async_pool_transport, pool_transport

av = pytest.importorskip("av")

KEY = "gpmx_video_test"


class Unseekable(io.RawIOBase):
    """Where a browser's recorder writes: forward only, so no length or index is written back."""

    def __init__(self) -> None:
        self.written = bytearray()

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def write(self, data) -> int:
        self.written += bytes(data)
        return len(data)


def clip(seconds: float = 3.0, fps: int = 10, *, sound: bool = True, container: str = "mp4",
         size: tuple[int, int] = (640, 360), codec: str = "mpeg4", starts_at: float = 0.0,
         rotation: int = 0, unseekable: bool = False) -> bytes:
    """A clip of a white square crossing a black field, with a tone where `sound`; its clock
    starting at `starts_at`, shown turned by `rotation` (counter-clockwise degrees)."""
    width, height = size
    out_bytes = Unseekable() if unseekable else io.BytesIO()
    with av.open(out_bytes, "w", format=container) as out:
        video = out.add_stream(codec, rate=fps)
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        if rotation:
            video.set_display_rotation(rotation)
        audio = None
        if sound:
            audio = out.add_stream("aac", rate=16000)
            audio.layout = "mono"
        frames = int(seconds * fps)
        for i in range(frames):
            picture = np.zeros((height, width, 3), np.uint8)
            left = int(i * (width - 60) / max(frames - 1, 1))
            picture[height // 3: height // 3 + 60, left:left + 60] = 255
            frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
            frame.pts = i + round(starts_at * fps)
            for packet in video.encode(frame):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
        if audio is not None:
            t = np.arange(int(16000 * seconds)) / 16000
            tone = (0.3 * np.sin(2 * math.pi * 440 * t) * 32767).astype(np.int16)
            for start in range(0, len(tone), 1024):
                frame = av.AudioFrame.from_ndarray(tone[None, start:start + 1024], format="s16", layout="mono")
                frame.rate = 16000
                for packet in audio.encode(frame):
                    out.mux(packet)
            for packet in audio.encode():
                out.mux(packet)
    return bytes(out_bytes.written) if unseekable else out_bytes.getvalue()


def test_frames_are_one_a_second_or_spread_across_a_longer_clip():
    assert frame_times(3.0) == [0.5, 1.5, 2.5]
    assert frame_times(0.4) == [0.2], "a clip shorter than a step still gives one frame"
    long = frame_times(60.0, most=16)
    assert len(long) == 16 and long[0] == 1.875 and long[-1] == 58.125
    assert frame_times(10.0, every_s=2.0) == [1.0, 3.0, 5.0, 7.0, 9.0]
    for bad in ({"every_s": 0}, {"most": 0}):
        with pytest.raises(ValueError):
            frame_times(5.0, **bad)


def test_a_clips_frames_are_taken_at_their_times_as_jpegs_no_larger_than_asked():
    frames = video_frames(clip())
    assert [f.at_s for f in frames] == [0.5, 1.5, 2.5]
    assert all(f.jpeg[:3] == b"\xff\xd8\xff" for f in frames)
    assert {(f.width, f.height) for f in frames} == {(448, 252)}, "the longer side 448, the shape kept"
    assert len({f.jpeg for f in frames}) == 3, "the square moved between them"
    part = frames[0].part()
    assert part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    longer = video_frames(clip(20.0, fps=4, sound=False), most=16, side=200)
    assert len(longer) == 16 and max(max(f.width, f.height) for f in longer) <= 200
    assert all(b > a for a, b in zip([f.at_s for f in longer][:-1], [f.at_s for f in longer][1:], strict=True))
    small = video_frames(clip(2.0, size=(160, 120)))
    assert {(f.width, f.height) for f in small} == {(160, 120)}, "never scaled up"


def test_a_clip_whose_clock_does_not_start_at_zero_is_timed_from_its_start():
    """A trimmed or remuxed recording keeps the clock it was cut from: frames are still taken
    across it, and timed from the clip's own start, as its transcript is."""
    for container in ("mp4", "matroska"):
        data = clip(6.0, fps=4, sound=False, container=container, starts_at=10.0)
        frames = video_frames(data)
        assert [f.at_s for f in frames] == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5], container
        assert len({f.jpeg for f in frames}) == 6, "each a frame of its own"


def test_a_portrait_phone_clip_is_sent_upright():
    """A phone stores a portrait clip on its side, with a rotation to show it by."""
    for rotation in (90, -90):
        frames = video_frames(clip(2.0, sound=False, size=(640, 360), rotation=rotation))
        assert {(f.width, f.height) for f in frames} == {(252, 448)}, rotation
    upside_down = video_frames(clip(2.0, sound=False, size=(640, 360), rotation=180))
    assert {(f.width, f.height) for f in upside_down} == {(448, 252)}


def test_a_turned_frame_is_turned_the_way_the_clip_is_shown():
    """The white square starts at the left edge, a third of the way down (rows 60-119, columns
    0-59 of 320x180); turned a quarter counter-clockwise, as FFmpeg shows it, it is at the bottom,
    a third of the way across (rows 260-319, columns 60-119 of 180x320)."""
    import av as decoder
    from gpm_client.video import _upright

    with decoder.open(io.BytesIO(clip(1.0, fps=2, sound=False, size=(320, 180), rotation=90)), format="mov") as c:
        turned = _upright(decoder, next(c.decode(video=0)))
    pixels = turned.to_ndarray(format="gray")
    assert pixels.shape == (320, 180)
    rows, cols = np.where(pixels > 128)
    assert (rows.min(), rows.max()) == (260, 319) and (cols.min(), cols.max()) == (60, 119)


def test_a_clip_declaring_a_huge_picture_is_refused_before_a_frame_is_decoded():
    huge = clip(0.2, fps=5, sound=False, size=(4112, 4112))
    with pytest.raises(VideoUnreadable, match="at most 4096x4096"):
        video_frames(huge)


def test_a_browsers_recording_with_no_stored_length_is_read_across_its_whole_length():
    recorded = clip(40.0, fps=2, sound=False, container="webm", codec="libvpx-vp9", size=(64, 48), unseekable=True)
    with av.open(io.BytesIO(recorded), format="matroska") as c:
        assert c.streams.video[0].duration is None and c.duration is None, "as a recorder leaves it"
    frames = video_frames(recorded)
    assert len(frames) == 16 and frames[0].at_s < 2 and frames[-1].at_s > 37


def test_a_clip_is_read_from_a_path_a_file_or_bytes_and_as_matroska_too(tmp_path):
    data = clip(2.0, sound=False, container="matroska")
    on_disk = tmp_path / "clip.mkv"
    on_disk.write_bytes(data)
    for source in (data, on_disk, str(on_disk), io.BytesIO(data)):
        assert [f.at_s for f in video_frames(source)] == [0.5, 1.5]


@pytest.mark.parametrize("data", [
    b"#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:10,\nfile:///etc/passwd\n",
    b"ffconcat version 1.0\nfile '/etc/passwd'\n",
    b"not a video at all, only words",
    b"",
])
def test_anything_but_an_mp4_mov_mkv_or_webm_is_refused_before_ffmpeg_reads_it(data):
    with pytest.raises(VideoUnreadable, match="not an MP4, MOV, MKV or WebM"):
        video_frames(data)


def test_a_damaged_clip_is_refused_in_words():
    whole = clip(2.0)
    with pytest.raises(VideoUnreadable):
        video_frames(whole[:64])


def test_a_clip_damaged_anywhere_is_read_or_refused_in_words_and_never_trips_the_reader():
    """Bytes changed at random through a clip: whatever FFmpeg makes of it, the SDK reads it or
    says it is unreadable — never another error (a picture stream with no codec context once
    raised AttributeError)."""
    import random

    from gpm_client.video import prepare_video

    whole = clip(2.0)
    for seed in range(150):
        chance, damaged = random.Random(seed), bytearray(whole)
        for _ in range(20):
            where = chance.randrange(len(damaged))
            damaged[where] = chance.randrange(256)
        try:
            prepare_video(bytes(damaged), sound=True)
        except VideoUnreadable:
            pass
        except Exception as tripped:  # noqa: BLE001 — the failure names its seed, to be run again
            pytest.fail(f"seed {seed}: {type(tripped).__name__}: {tripped}")
    # One damage that hits it on every build: the box describing the picture stream renamed, so
    # FFmpeg knows no codec for it.
    with pytest.raises(VideoUnreadable, match="codec is not known"):
        video_frames(clip(2.0, sound=False).replace(b"stsd", b"xxxx", 1))


def test_a_clips_sound_is_a_wav_recording_of_one_channel_and_none_where_it_has_none():
    recording = video_sound(clip(3.0))
    with wave.open(io.BytesIO(recording)) as heard:
        assert (heard.getnchannels(), heard.getsampwidth(), heard.getframerate()) == (1, 2, 16000)
        assert 2.9 <= heard.getnframes() / 16000 <= 3.2
    assert video_sound(clip(2.0, sound=False)) is None
    with wave.open(io.BytesIO(video_sound(clip(3.0), most_s=1.0))) as cut:
        assert cut.getnframes() == 16000, "no more than asked for"


def test_the_question_names_each_frames_time_and_what_is_said_by_time():
    frames = video_frames(clip(2.0, sound=False))

    class Heard:
        text = "hello there. the door opens."
        segments = [{"start": 0.0, "end": 1.2, "text": " hello there."}, {"start": 1.2, "end": 2.0, "text": "the door opens."}]

    messages = video_question(frames, "When does the door open?", transcript=Heard(), duration_s=2.0)
    assert len(messages) == 1 and messages[0]["role"] == "user"
    intro, *pictures, asked = messages[0]["content"]
    assert len(pictures) == 2 and all(p["type"] == "image_url" for p in pictures)
    assert "2 pictures are frames of one video 2.0 seconds long" in intro["text"]
    assert "1: 0.5 s, 2: 1.5 s" in intro["text"]
    assert "[0.0–1.2 s] hello there." in intro["text"] and "[1.2–2.0 s] the door opens." in intro["text"]
    assert "what is seen and what is said together" in intro["text"]
    assert asked == {"type": "text", "text": "When does the door open?"}
    silent = video_question(frames, "What moves?")[0]["content"][0]["text"]
    assert "said" not in silent

    class NoTimes:
        text = "only words"
        segments = None

    assert "only words" in video_question(frames, "?", transcript=NoTimes())[0]["content"][0]["text"]
    assert "only its first 720 seconds were heard" in video_question(frames, "?", transcript=Heard(), heard_s=720.0)[0]["content"][0]["text"]


class Pool:
    """A pool as the SDK sees one: it transcribes with times and answers chat."""

    def __init__(self) -> None:
        self.asked: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pool/status":
            # The SDK's look at how long the pool waits for whole answers (D321): not an answer asked.
            return httpx.Response(200, json={"limits": {}})
        self.asked.append(request)
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "hello there", "language": "en",
                                             "segments": [{"start": 0.2, "end": 1.4, "text": "hello there"}]})
        body = json.loads(request.content)
        return httpx.Response(200, headers={"X-GPM-Cache": "miss"}, json={
            "model": body["model"], "choices": [{"message": {"role": "assistant", "content": "A square crosses; someone says hello."}}]})


def _form_fields(request: httpx.Request) -> str:
    return request.content.decode("latin-1")


def test_ask_about_video_sends_the_sound_to_be_transcribed_and_asks_once_about_both():
    pool = Pool()
    with PoolClient("http://pool.test", api_key=KEY, transport=pool_transport(transport=httpx.MockTransport(pool))) as client:
        answer = client.ask_about_video("reader", clip(3.0), "What happens?", transcribe_model="whisper",
                                        language="en", session_id="talk-1")
    heard, asked = pool.asked
    assert heard.url.path == "/v1/audio/transcriptions"
    form = _form_fields(heard)
    assert 'filename="sound.wav"' in form and "verbose_json" in form and "whisper" in form
    assert "x-gpm-cache" not in heard.headers, "a transcription is kept by the pool's own default"
    assert heard.headers["x-gpm-session"] == asked.headers["x-gpm-session"] == "talk-1"
    assert asked.headers["x-gpm-cache"] == "use", "the question is asked to be kept for the session"
    body = json.loads(asked.content)
    intro, *pictures, question = body["messages"][0]["content"]
    assert body["model"] == "reader" and len(pictures) == 3 and question["text"] == "What happens?"
    assert "[0.2–1.4 s] hello there" in intro["text"]
    assert answer.text == "A square crosses; someone says hello."
    assert answer.frames_at == [0.5, 1.5, 2.5] and answer.duration_s == pytest.approx(3.0, abs=0.1)
    assert answer.transcript.text == "hello there" and answer.reply.cached is False
    assert answer.heard_s == pytest.approx(3.0, abs=0.1) and answer.sound_cut is False


def test_without_a_transcription_model_or_sound_only_the_frames_are_asked_about():
    pool = Pool()
    with PoolClient("http://pool.test", api_key=KEY, transport=pool_transport(transport=httpx.MockTransport(pool))) as client:
        plain = client.ask_about_video("reader", clip(2.0), "What moves?", cache=None)
        silent = client.ask_about_video("reader", clip(2.0, sound=False), "What moves?", transcribe_model="whisper",
                                        cache="off")
    assert [r.url.path for r in pool.asked] == ["/v1/chat/completions"] * 2, "nothing to transcribe"
    assert "x-gpm-cache" not in pool.asked[0].headers and pool.asked[1].headers["x-gpm-cache"] == "off"
    assert plain.transcript is None and silent.transcript is None
    with PoolClient("http://pool.test", api_key=KEY, transport=pool_transport(transport=httpx.MockTransport(pool))) as client:
        client.ask_about_video("reader", clip(2.0), "What?", transcribe_model="whisper", cache="off")
    assert pool.asked[-2].headers["x-gpm-cache"] == pool.asked[-1].headers["x-gpm-cache"] == "off", \
        "kept nowhere, the transcription included"


class RefusesClips(Pool):
    """A pool whose model reads no clip as video: a question carrying the clip itself is refused
    `input_not_accepted`, so the SDK asks again about its frames."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and b"video" in request.content and b"image_url" not in request.content:
            self.asked.append(request)
            return httpx.Response(400, json={"error": "bad_request", "reason": "input_not_accepted", "detail": "no clip"})
        return super().__call__(request)


@pytest.mark.parametrize("as_video, pool_of, paths", [
    (False, Pool, ["/v1/audio/transcriptions", "/v1/chat/completions"]),
    (True, Pool, ["/v1/audio/transcriptions", "/v1/chat/completions"]),
    (True, RefusesClips, ["/v1/audio/transcriptions", "/v1/chat/completions", "/v1/chat/completions"]),
])
def test_a_question_about_a_video_carries_its_tag_on_every_request_it_makes(as_video, pool_of, paths):
    """`tag=` (DREQUEST-TAG) reaches the transcription and every question — the clip itself, and
    its frames where the clip is refused."""
    pool = pool_of()
    with PoolClient("http://pool.test", api_key=KEY, transport=pool_transport(transport=httpx.MockTransport(pool))) as client:
        answer = client.ask_about_video("reader", clip(2.0), "What happens?", transcribe_model="whisper",
                                        as_video=as_video, tag="tenant=42")
    assert [r.url.path for r in pool.asked] == paths
    assert [r.headers.get("x-gpm-tag") for r in pool.asked] == ["tenant=42"] * len(paths)
    assert answer.as_video is (as_video and pool_of is Pool)


@pytest.mark.parametrize("as_video", [False, True])
async def test_the_async_client_carries_the_tag_on_every_request_of_a_question(as_video):
    pool = Pool()
    transport = async_pool_transport(transport=httpx.MockTransport(pool))
    async with AsyncPoolClient("http://pool.test", api_key=KEY, transport=transport) as client:
        await client.ask_about_video("reader", clip(2.0), "What happens?", transcribe_model="whisper",
                                     as_video=as_video, tag="tenant=42")
        await client.ask_about_video("reader", clip(2.0), "What happens?", transcribe_model="whisper",
                                     as_video=as_video)
    assert [r.headers.get("x-gpm-tag") for r in pool.asked] == ["tenant=42", "tenant=42", None, None]


async def test_the_async_client_asks_the_same_way():
    pool = Pool()
    transport = async_pool_transport(transport=httpx.MockTransport(pool))
    async with AsyncPoolClient("http://pool.test", api_key=KEY, transport=transport) as client:
        answer = await client.ask_about_video("reader", clip(2.0), "What happens?", transcribe_model="whisper")
    assert [r.url.path for r in pool.asked] == ["/v1/audio/transcriptions", "/v1/chat/completions"]
    assert answer.frames_at == [0.5, 1.5] and "hello" in answer.text


def test_the_sdk_imports_no_decoder_until_a_video_helper_is_called(monkeypatch):
    found = subprocess.run([sys.executable, "-c", "import sys, gpm_client; print('av' in sys.modules)"],
                           capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "False"
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(ImportError, match=r'pip install "gpm-client\[video\]"'):
        video_frames(b"\x00\x00\x00\x18ftypmp42")
