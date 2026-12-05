"""What a recording says of itself, read from its header and never decoded (S24).

A voice an app registers is untrusted audio. Before anything decodes it, its kind, length, rate
and channels are read from what the file says about itself, and anything outside the bounds is
refused: WAV and FLAC state their length in their header; an MP3's is counted from its frames'
own headers, walked from start to end without decoding one. Nothing here allocates more than the
bytes it was given, and every loop is bounded by their length.

Read by the kind the bytes say they are — their first bytes — never by a file name or a declared
type. Only WAV (PCM or float), FLAC and MP3 (MPEG audio layer III) are read; anything else is
refused rather than guessed at.
"""

from __future__ import annotations

import dataclasses
import struct

#: The rates a sample may be recorded at: below 8 kHz is no voice; above 48 kHz is more than any
#: speech model reads, in bytes the pool would keep for nothing.
MIN_RATE, MAX_RATE = 8_000, 48_000
#: Mono or stereo.
MAX_CHANNELS = 2
#: What a WAV or FLAC file may carry besides the audio its header counts: its headers, a few
#: metadata chunks or blocks, a small picture. More would be audio, or anything, uncounted.
SPARE_BYTES = 65_536

WAV, FLAC, MP3 = "wav", "flac", "mp3"


class AudioRefused(ValueError):
    """A recording that is not read. `why` is fixed English: it never repeats the client's bytes."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


@dataclasses.dataclass(frozen=True)
class AudioFacts:
    format: str
    seconds: float
    rate: int
    channels: int


def read(data: bytes) -> AudioFacts:
    """The recording's kind, length, rate and channels, from its header — or `AudioRefused`."""
    try:
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            facts = _wav(data)
        elif data[:4] == b"fLaC":
            facts = _flac(data)
        elif data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
            facts = _mp3(data)
        else:
            raise AudioRefused("the sample is not WAV, FLAC or MP3")
    except AudioRefused:
        raise
    except (struct.error, IndexError, ZeroDivisionError, ValueError):
        # Every check above is meant to come first; whatever slips past them is still a refusal.
        raise AudioRefused("the sample's header could not be read") from None
    if not MIN_RATE <= facts.rate <= MAX_RATE:
        raise AudioRefused(f"the sample's rate is outside {MIN_RATE}–{MAX_RATE} Hz")
    if not 1 <= facts.channels <= MAX_CHANNELS:
        raise AudioRefused("the sample is neither mono nor stereo")
    return facts


# --- WAV ---

_PCM, _FLOAT, _EXTENSIBLE = 1, 3, 0xFFFE


def _wav(data: bytes) -> AudioFacts:
    """A RIFF WAVE file: its `fmt ` chunk, then its `data` chunk, whose size is its length."""
    at, end = 12, len(data)
    fmt = None
    while at + 8 <= end:
        chunk, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        body = at + 8
        if chunk == b"fmt ":
            if size < 16 or body + size > end:
                raise AudioRefused("the WAV sample's format chunk is cut short")
            code, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", data, body)
            if code == _EXTENSIBLE:
                if size < 40:
                    raise AudioRefused("the WAV sample's extended format chunk is cut short")
                code = struct.unpack_from("<H", data, body + 24)[0]  # the sub-format's first two bytes
            if code not in (_PCM, _FLOAT) or bits not in (8, 16, 24, 32) or (code == _FLOAT and bits != 32):
                raise AudioRefused("the WAV sample is not plain PCM or 32-bit float")
            if rate == 0 or channels < 1 or align != channels * bits // 8 or byte_rate != rate * align:
                raise AudioRefused("the WAV sample's format chunk does not add up")
            fmt = (channels, rate, byte_rate)
        elif chunk == b"data":
            if fmt is None:
                raise AudioRefused("the WAV sample's data comes before its format")
            if body + size > end:
                raise AudioRefused("the WAV sample is shorter than its header says")
            if end - size > SPARE_BYTES:
                raise AudioRefused("the WAV sample carries more than its audio and a little about it")
            channels, rate, byte_rate = fmt
            return AudioFacts(WAV, size / byte_rate, rate, channels)
        at = body + size + (size & 1)  # chunks are padded to an even length
    raise AudioRefused("the WAV sample has no data chunk")


# --- FLAC ---


def _flac(data: bytes) -> AudioFacts:
    """`fLaC`, then its STREAMINFO block — first, by the format's rule — which says the rate, the
    channels and how many samples the stream holds."""
    if len(data) < 8 + 34:
        raise AudioRefused("the FLAC sample is cut short")
    kind, length = data[4] & 0x7F, int.from_bytes(data[5:8], "big")
    if kind != 0 or length != 34:
        raise AudioRefused("the FLAC sample does not start with its stream information")
    packed = int.from_bytes(data[8 + 10:8 + 18], "big")  # rate 20 bits, channels 3, depth 5, samples 36
    rate, channels, total = packed >> 44, ((packed >> 41) & 0x7) + 1, packed & ((1 << 36) - 1)
    depth = ((packed >> 36) & 0x1F) + 1
    if rate == 0 or total == 0:
        raise AudioRefused("the FLAC sample does not say its rate or its length")
    # FLAC never takes more than the audio would uncompressed: bytes beyond that would be audio
    # the header does not count, past the bound on length.
    if len(data) > total * channels * ((depth + 7) // 8) + SPARE_BYTES:
        raise AudioRefused("the FLAC sample is larger than the length its header says")
    return AudioFacts(FLAC, total / rate, rate, channels)


# --- MP3 ---

#: Layer III's bitrates in kbit/s by index, for MPEG-1 and for MPEG-2 and 2.5; index 0 is "free".
_KBPS = {1: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
         2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)}
#: Rates by version bits: 3 MPEG-1, 2 MPEG-2, 0 MPEG-2.5 (1 is reserved).
_RATES = {3: (44_100, 48_000, 32_000), 2: (22_050, 24_000, 16_000), 0: (11_025, 12_000, 8_000)}


def _frame(data: bytes, at: int) -> tuple[int, int, int, int] | None:
    """(frame length, samples in it, rate, channels) of a layer III frame header at `at`, or None."""
    if at + 4 > len(data):
        return None
    head = int.from_bytes(data[at:at + 4], "big")
    if head >> 21 != 0x7FF:
        return None
    version, layer = (head >> 19) & 0x3, (head >> 17) & 0x3
    rate_index, kbps_index = (head >> 10) & 0x3, (head >> 12) & 0xF
    if version == 1 or layer != 1 or rate_index == 3 or kbps_index in (0, 15):
        return None  # reserved, not layer III, or a free-format bitrate no length can be read from
    rate = _RATES[version][rate_index]
    kbps = _KBPS[1 if version == 3 else 2][kbps_index]
    padding = (head >> 9) & 0x1
    per_frame = 1152 if version == 3 else 576
    length = (per_frame // 8) * kbps * 1000 // rate + padding
    channels = 1 if (head >> 6) & 0x3 == 3 else 2
    return length, per_frame, rate, channels


def _mp3(data: bytes) -> AudioFacts:
    """Every frame walked from the first to the last, its own header read and none decoded: the
    length is the samples they hold. An ID3v2 tag before them and an ID3v1 tag after are passed;
    anything else that is not a frame is refused, and every frame must be of the first's rate."""
    at, end = 0, len(data)
    if data[:3] == b"ID3":
        if end < 10 or any(b & 0x80 for b in data[6:10]):
            raise AudioRefused("the MP3 sample's tag is malformed")
        size = (data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]
        at = 10 + size + (10 if data[5] & 0x10 else 0)
    first = _frame(data, at)
    if first is None:
        raise AudioRefused("the MP3 sample has no layer III frame where its audio should start")
    _, _, rate, channels = first
    samples = 0
    while at < end:
        if end - at == 128 and data[at:at + 3] == b"TAG":
            break
        found = _frame(data, at)
        if found is None:
            raise AudioRefused("the MP3 sample holds something other than layer III frames")
        length, per_frame, frame_rate, _ = found
        if frame_rate != rate:
            raise AudioRefused("the MP3 sample changes its rate")
        if at + length > end:
            break  # a last frame cut short: not counted
        samples += per_frame
        at += length
    if samples == 0:
        raise AudioRefused("the MP3 sample holds no whole frame")
    return AudioFacts(MP3, samples / rate, rate, channels)
