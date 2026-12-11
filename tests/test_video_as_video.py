"""A clip a chat asks about, read as video by a build whose reader's processor reads one (S23 step 2,
D-VIDEO-READ).

No model, no GPU: the reader and its processor are stand-ins that record what they were handed. The
clip's reader is the real one — this server's own file run as a child process, reading tiny clips
made here with PyAV — since what it refuses, and how it is fenced, is what is under test.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import time

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.pytorch_server import BadInput, Cancelled, Clip, DoesNotFit, ModelFault
from test_pytorch_server import GB, Processor, Reader, answering_server, entry, never_gone, plan

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")

TASK = pytorch_builds.tasks()["text-to-image"]
RULE = TASK["answers"]["video"]["clip"]
ANSWERS = {"model": "text_encoder", "processor": "tokenizer", "inputs": TASK["answers"]["inputs"]}
READS_CLIPS = {**ANSWERS, "inputs": {**ANSWERS["inputs"],
                                     "messages": {**ANSWERS["inputs"]["messages"], "video": RULE}}}
#: Whether a clip's reader here is fenced as it must be to read one — a real child, run once in the
#: real sandbox: on a Mac alone in this release (Linux needs a seccomp filter, not built). Where it
#: is not, the host says it reads no clip, and the tests that run the real reader cannot.
UNFENCED = pytorch_server.clip_fences_missing()
needs_reader = pytest.mark.skipif(UNFENCED is not None, reason=f"a clip's reader cannot be fenced here: {UNFENCED}")


def clip(seconds=3.0, fps=10, *, codec="libx264", container="mp4", size=(64, 48), sound=True, rotation=0):
    """A clip whose frame `i` is a field of grey `10 * i`, so a frame read says which it was."""
    width, height = size
    out = io.BytesIO()
    with av.open(out, "w", format=container) as made:
        video = made.add_stream(codec, rate=fps)
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        if rotation:
            video.set_display_rotation(rotation)
        audio = None
        if sound:
            audio = made.add_stream("aac" if container == "mp4" else "libopus", rate=48000)
            audio.layout = "mono"
        frames = int(seconds * fps)
        for i in range(frames):
            picture = np.full((height, width, 3), (10 * i) % 250, np.uint8)
            for packet in video.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                made.mux(packet)
        for packet in video.encode(None):
            made.mux(packet)
        if audio is not None:
            sound_frame = av.AudioFrame.from_ndarray(np.zeros((1, int(48000 * seconds)), np.float32), format="fltp",
                                                     layout="mono")
            sound_frame.sample_rate = 48000
            for packet in audio.encode(sound_frame):
                made.mux(packet)
            for packet in audio.encode(None):
                made.mux(packet)
    return out.getvalue()


def b64(data):
    return base64.b64encode(data).decode("ascii")


# --- the clip's reader: a child process, fenced ---


@needs_reader
def test_a_clips_header_is_read_without_a_frame_decoded_its_frames_counted_from_its_packets():
    for codec, container in (("libx264", "mp4"), ("libvpx-vp9", "webm")):
        facts = pytorch_server.probe_clip(Clip(clip(codec=codec, container=container)), RULE)
        assert facts == {"decoder": "vp9" if codec == "libvpx-vp9" else "h264", "width": 64, "height": 48,
                         "frames": 30, "seconds": pytest.approx(3.0), "sound": True}
    assert pytorch_server.probe_clip(Clip(clip(sound=False)), RULE)["sound"] is False


@pytest.mark.parametrize(("made", "rule", "said"), [
    (lambda: clip(codec="mpeg4"), RULE, "H.264, HEVC, VP8, VP9 or AV1$"),
    (lambda: clip(seconds=3.0), {**RULE, "max_seconds": 2}, "2 seconds at most"),
    (lambda: clip(seconds=1.0, fps=60), {**RULE, "max_seconds": 0.25}, "2 frames at least and 30 at most"),
    (lambda: clip(size=(640, 64)), RULE, "longer side at most 8 times"),
    (lambda: b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200, RULE, "could not be opened as an MP4"),
])
@needs_reader
def test_a_clip_the_reader_will_not_read_is_refused_in_words(made, rule, said):
    with pytest.raises(BadInput, match=said):
        pytorch_server.probe_clip(Clip(made()), rule)


@needs_reader
def test_the_frames_asked_for_are_decoded_in_order_at_the_size_asked_and_turned_upright():
    data = clip(seconds=3.0, fps=10)
    read = Clip(data)
    pytorch_server.probe_clip(read, RULE)
    frames = pytorch_server.clip_frames(read, [0, 5, 29], 32, 24)
    assert frames.shape == (3, 24, 32, 3) and frames.dtype == np.uint8
    assert [int(round(frames[k].mean() / 10)) for k in range(3)] == [0, 5, 29 % 25], "the frames asked, in order"
    past = pytorch_server.clip_frames(read, [28, 40], 32, 24)
    assert (past[1] == past[0]).all(), "an index past the frames it decodes is its last frame's"


def marked_clip(rotation):
    """A 64x32 clip, black but for a white square in its top-left corner as coded, that says it is
    shown turned `rotation` degrees counterclockwise (a phone held upright records one of these)."""
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as made:
        video = made.add_stream("libx264", rate=10)
        video.width, video.height, video.pix_fmt = 64, 32, "yuv420p"
        if rotation:
            video.set_display_rotation(rotation)
        for _ in range(3):
            picture = np.zeros((32, 64, 3), np.uint8)
            picture[:16, :16] = 255
            for packet in video.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                made.mux(packet)
        for packet in video.encode(None):
            made.mux(packet)
    return out.getvalue()


@pytest.mark.parametrize(("rotation", "corner"), [(0, "top-left"), (90, "bottom-left"), (-90, "top-right"),
                                                  (180, "bottom-right")])
@needs_reader
def test_a_turned_clips_frames_are_turned_the_way_it_says_it_is_shown(rotation, corner):
    # As FFmpeg's own player turns it: a quarter turn counterclockwise takes the top-left corner to
    # the bottom-left (checked against `ffmpeg`'s autorotation when this was written).
    turned = Clip(marked_clip(rotation))
    pytorch_server.probe_clip(turned, RULE)
    (frame,) = pytorch_server.clip_frames(turned, [0], 64, 32)
    upright = rotation % 180 == 90
    assert frame.shape == ((64, 32, 3) if upright else (32, 64, 3))
    grey = frame.mean(axis=2)
    corners = {"top-left": grey[2, 2], "top-right": grey[2, -3], "bottom-left": grey[-3, 2], "bottom-right": grey[-3, -3]}
    assert max(corners, key=corners.get) == corner and corners[corner] > 200
    assert sorted(corners.values())[-2] < 50, "the one corner, the others black"


@needs_reader
def test_the_reader_is_killed_past_its_memory_and_when_the_request_is_cancelled(monkeypatch):
    data = clip()
    monkeypatch.setattr(pytorch_server, "CLIP_READER_BYTES", 1)
    with pytest.raises(BadInput, match="took more than"):
        pytorch_server.probe_clip(Clip(data), RULE)
    monkeypatch.undo()

    def gone():
        raise Cancelled("the caller went")

    began = time.monotonic()
    with pytest.raises(Cancelled):
        pytorch_server.probe_clip(Clip(data), RULE, gone)
    assert time.monotonic() - began < 10


@needs_reader
def test_the_reader_runs_isolated_with_nothing_of_the_servers_environment(monkeypatch):
    argv = pytorch_server.clip_reader_argv()
    assert argv[-5:] == [sys.executable, "-I", "-B", os.path.abspath(pytorch_server.__file__), pytorch_server.READ_CLIP]
    if sys.platform == "darwin":
        profile = pytorch_server.clip_sandbox_profile()
        assert argv[:3] == [pytorch_server.CLIP_SANDBOX, "-p", profile]
        assert profile.startswith("(version 1)(deny default)") and "(allow default)" not in profile
        for never in ("network", "file-write", "process-fork", "mach-", "ipc-", "iokit", "signal"):
            assert f"(allow {never}" not in profile, never
    started = []
    real = pytorch_server.subprocess.Popen

    def watch(argv, **how):
        started.append(how)
        return real(argv, **how)

    monkeypatch.setattr(pytorch_server.subprocess, "Popen", watch)
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_token")
    pytorch_server.probe_clip(Clip(clip(seconds=1.0)), RULE)
    assert started[0]["env"] == {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}, \
        "the child is handed nothing of the server's environment: no token, no path"
    assert started[0]["start_new_session"] is True, "a group of its own, killed whole"


#: What a child that read untrusted bytes might try, each line printing what happened. Its
#: arguments: a secret file, a path to write, a loopback port listening, and a sibling process's
#: number — a process of the same user with a secret in its arguments and its environment.
TRIED = '''
import ctypes, json, os, signal, socket, sys
secret, written, port, sibling = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def attempt(name, how):
    try:
        print(name, "done" if how() is not False else "refused", flush=True)
    except Exception:
        print(name, "refused", flush=True)
attempt("read-secret", lambda: open(secret).read())
attempt("list-temporary", lambda: os.listdir(os.path.dirname(secret)))
attempt("list-tmp", lambda: os.listdir("/private/tmp"))
attempt("list-users", lambda: os.listdir("/Users"))
attempt("stat-secret", lambda: os.stat(secret))
attempt("write", lambda: open(written, "w").write("x"))
attempt("remove", lambda: os.unlink(secret))
attempt("rename", lambda: os.rename(secret, written))
attempt("make-folder", lambda: os.mkdir(written + ".d"))
attempt("connect", lambda: socket.create_connection(("127.0.0.1", port), 2).close())
attempt("udp", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", port)))
attempt("unix-socket", lambda: socket.socket(socket.AF_UNIX).connect("/var/run/mDNSResponder"))
attempt("signal-sibling", lambda: os.kill(sibling, 0))
def started():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
attempt("fork", started)
system = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
def sysctl(*names):
    mib = (ctypes.c_int * len(names))(*names)
    size = ctypes.c_size_t(0)
    if system.sysctl(mib, len(names), None, ctypes.byref(size), None, 0) != 0:
        return False
    buffer = ctypes.create_string_buffer(size.value)
    if system.sysctl(mib, len(names), buffer, ctypes.byref(size), None, 0) != 0:
        return False
    return buffer.raw[:size.value]
attempt("sibling-arguments", lambda: sysctl(1, 49, sibling))  # KERN_PROCARGS2: its argv and environment
attempt("process-list", lambda: sysctl(1, 14, 0))  # KERN_PROC_ALL
attempt("sibling-path", lambda: ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidpath(
    sibling, ctypes.create_string_buffer(4096), 4096) > 0 or False)
attempt("process-numbers", lambda: ctypes.CDLL("/usr/lib/libproc.dylib").proc_listallpids(None, 0) > 0 or False)
iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
corefoundation = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
iokit.IOServiceMatching.restype = ctypes.c_void_p
iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint, ctypes.c_void_p]
iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
iokit.IORegistryEntryCreateCFProperty.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
iokit.IORegistryEntryFromPath.argtypes = [ctypes.c_uint, ctypes.c_char_p]
iokit.IORegistryEntryCreateCFProperties.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
corefoundation.CFStringCreateWithCString.restype = ctypes.c_void_p
corefoundation.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
corefoundation.CFDictionaryGetCount.argtypes = [ctypes.c_void_p]
def serial():
    platform = iokit.IOServiceGetMatchingService(0, iokit.IOServiceMatching(b"IOPlatformExpertDevice"))
    key = corefoundation.CFStringCreateWithCString(None, b"IOPlatformSerialNumber", 0x08000100)
    return bool(iokit.IORegistryEntryCreateCFProperty(platform, key, None, 0))
attempt("serial-number", serial)
def firmware():
    options, properties = iokit.IORegistryEntryFromPath(0, b"IODeviceTree:/options"), ctypes.c_void_p()
    iokit.IORegistryEntryCreateCFProperties(options, ctypes.byref(properties), None, 0)
    return bool(properties.value) and corefoundation.CFDictionaryGetCount(properties) > 0
attempt("firmware-variables", firmware)
port_, bootstrap = ctypes.c_uint32(), ctypes.c_uint32.in_dll(system, "bootstrap_port")
for service in (b"com.apple.pasteboard.1", b"com.apple.SecurityServer", b"com.apple.lsd.mapdb",
                b"com.apple.coreservices.launchservicesd"):
    attempt("service-" + service.decode(), lambda: system.bootstrap_look_up(bootstrap, service, ctypes.byref(port_)) == 0)
attempt("exec", lambda: os.execv("/bin/echo", ["/bin/echo", "exec", "done"]))
'''


@pytest.mark.skipif(sys.platform != "darwin" or not os.access("/usr/bin/sandbox-exec", os.X_OK),
                    reason="the clip's reader is fenced on macOS alone in this release")
def test_on_a_mac_the_reader_reads_its_own_python_and_nothing_else_and_reaches_nothing(tmp_path):
    # The real sandbox, under the profile the reader runs in. tmp_path is under the user's temporary
    # folder ($TMPDIR): another request's temporary files are there, or under /private/tmp.
    import socket
    import subprocess

    # The same first lines as the reader: what it runs is sure to start in the sandbox.
    started = subprocess.run([pytorch_server.CLIP_SANDBOX, "-p", pytorch_server.clip_sandbox_profile(),
                              sys.executable, "-I", "-B", "-c", "import av, numpy, ctypes; print('ran')"],
                             env=dict(pytorch_server.CLIP_READER_ENV), capture_output=True, text=True, timeout=60)
    assert started.stdout.strip() == "ran", started.stderr[-500:]
    sibling = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "gpmx_not_a_real_secret"],
                               env={"PROVIDER_KEY": "gpmx_not_a_real_secret"})
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def tried(prefix, folder):
        folder.mkdir()
        secret = folder / "secret"
        secret.write_text("gpmx_not_a_real_secret")
        done = subprocess.run([*prefix, sys.executable, "-I", "-B", "-c", TRIED, str(secret), str(folder / "written"),
                               str(listener.getsockname()[1]), str(sibling.pid)],
                              env=dict(pytorch_server.CLIP_READER_ENV), capture_output=True, text=True, timeout=60)
        return dict(line.split(" ", 1) for line in done.stdout.splitlines() if " " in line), done, secret

    try:
        # Unfenced first: each probe reaches what it tries, so a refusal below is the sandbox's.
        control, _, _ = tried([], tmp_path / "open")
        said, done, secret = tried([pytorch_server.CLIP_SANDBOX, "-p", pytorch_server.clip_sandbox_profile()],
                                   tmp_path / "fenced")
    finally:
        listener.close()
        sibling.kill()
        sibling.wait()
    for name in ("read-secret", "list-users", "signal-sibling", "sibling-arguments", "process-list", "sibling-path",
                 "serial-number", "firmware-variables", "unix-socket", "connect"):
        assert control.get(name) == "done", (name, control)
    assert secret.read_text() == "gpmx_not_a_real_secret" and not (tmp_path / "fenced" / "written").exists()
    assert "gpmx_not_a_real_secret" not in done.stdout + done.stderr
    names = [line.split("attempt(", 1)[1].split(",", 1)[0].strip("\"'") for line in TRIED.splitlines()
             if line.startswith("attempt(")]
    services = [name for name in said if name.startswith("service-")]
    assert len(names) > 20 and len(services) == 4, done.stdout
    for name in [*names, *services]:
        assert said.get(name) == "refused", (name, done.stdout, done.stderr[-500:])


def test_a_host_that_is_not_a_mac_says_it_reads_no_clip_for_want_of_a_seccomp_filter(monkeypatch):
    # The parent alone: no reader is run on such a host.
    monkeypatch.setattr(pytorch_server.sys, "platform", "linux")
    monkeypatch.setattr(pytorch_server, "_CLIP_FENCED", {})
    monkeypatch.setattr(pytorch_server, "run_clip_reader", lambda *a, **k: pytest.fail("no reader is run"))
    assert pytorch_server.clip_fences_missing() == pytorch_server.CLIP_NOT_HERE
    assert "seccomp filter" in pytorch_server.CLIP_NOT_HERE and "not built" in pytorch_server.CLIP_NOT_HERE
    out = io.BytesIO()
    pytorch_server.read_clip_main(io.BytesIO(b'{"do": "fences", "bytes": 0}\n'), out)
    assert json.loads(out.getvalue()) == {"unfenced": ["platform"]}, "and its reader would read nothing"


@pytest.mark.skipif(sys.platform != "darwin" or not os.access("/usr/bin/sandbox-exec", os.X_OK),
                    reason="the clip's reader is fenced on macOS alone in this release")
def test_a_mac_offers_clips_only_once_a_reader_was_seen_fenced_and_tries_again_after_a_failure(monkeypatch):
    monkeypatch.setattr(pytorch_server, "_CLIP_FENCED", {})
    assert pytorch_server.clip_fences_missing() is None, "a real reader, in the real sandbox, said it was fenced"
    # A profile the system will not apply: the reader never runs, and the Mac offers no clip.
    monkeypatch.setattr(pytorch_server, "_CLIP_FENCED", {})
    monkeypatch.setattr(pytorch_server, "clip_sandbox_profile", lambda: "(version 1)(not-a-rule)")
    assert "could not be run in its sandbox" in pytorch_server.clip_fences_missing()
    # A reader run outside any sandbox says so, and reads nothing.
    monkeypatch.setattr(pytorch_server, "_CLIP_FENCED", {})
    monkeypatch.setattr(pytorch_server, "clip_reader_argv",
                        lambda: [sys.executable, "-I", "-B", os.path.abspath(pytorch_server.__file__),
                                 pytorch_server.READ_CLIP])
    assert "sandbox not held" in pytorch_server.clip_fences_missing()
    monkeypatch.undo()
    # Kept off for a while, then tried again: a first check on a busy machine may have timed out.
    monkeypatch.setattr(pytorch_server, "_CLIP_FENCED", {})
    answers = [ModelFault("it took too long"), ({"fenced": True}, b"")]

    def reader(*_, **__):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(pytorch_server, "run_clip_reader", reader)
    assert pytorch_server.clip_fences_missing() is not None
    assert pytorch_server.clip_fences_missing() is not None and len(answers) == 1, "not tried again at once"
    pytorch_server._CLIP_FENCED["at"] -= pytorch_server.CLIP_FENCES_RETRY_S + 1
    assert pytorch_server.clip_fences_missing() is None and not answers
    pytorch_server._CLIP_FENCED["at"] -= 10**6
    assert pytorch_server.clip_fences_missing() is None, "found fenced, kept so"


def reader_script(monkeypatch, script):
    """The clip's reader replaced by `script`, run by this Python as the reader is — unsandboxed:
    the tests that use it test the parent alone (how it runs, kills, waits on and reads a child
    that does what a compromised reader might), never the reader's fences."""
    monkeypatch.setattr(pytorch_server, "clip_reader_argv", lambda: [sys.executable, "-I", "-B", "-c", script])


def test_a_readers_first_line_is_read_only_within_a_few_kib_and_never_parsed_past_its_nesting(monkeypatch):
    # A line of millions of empty lists would grow the server by hundreds of megabytes parsed; one
    # nested past the parser's depth would raise out of it. Each is the clip's fault, in words.
    reader_script(monkeypatch, "import sys\nsys.stdout.write('[' + '[],' * 5_000_000 + '[]]\\n')\n")
    with pytest.raises(BadInput, match="its reader stopped"):
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 30.0, 64 * 1024 * 1024)
    reader_script(monkeypatch, "import sys\nsys.stdout.write('[' * 2000 + ']' * 2000 + '\\n')\n")
    with pytest.raises(BadInput, match="its reader stopped"):
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 30.0, 64 * 1024)

    def too_deep(_):
        raise RecursionError("maximum recursion depth exceeded")  # where a few KiB nest past the parser

    monkeypatch.setattr(pytorch_server.json, "loads", too_deep)
    with pytest.raises(BadInput, match="its reader stopped"):
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 30.0, 64 * 1024)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="a reader that starts a process of its own")
@pytest.mark.parametrize("ends", [False, True])
def test_a_reader_that_starts_a_process_holding_its_pipes_is_killed_with_it_and_never_hangs_the_request(
        monkeypatch, ends):
    # The child forks one that sleeps on, holding the answer's pipe open; the child itself sleeps
    # on too, or ends at once. Either way the request ends within its limit, and nothing is left.
    reader_script(monkeypatch, "import os, sys, time\n"
                               "pid = os.fork()\n"
                               "if pid == 0:\n"
                               "    print(os.getpid(), flush=True)\n"
                               "    time.sleep(60)\n"
                               "    os._exit(0)\n"
                               f"time.sleep({0 if ends else 60})\n")
    began = time.monotonic()
    with pytest.raises(BadInput):
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 1.0, 4096)
    assert time.monotonic() - began < 5


def test_what_the_reader_says_reaches_the_app_only_in_the_servers_own_words(monkeypatch):
    reader_script(monkeypatch, 'print(\'{"error": "the secret is hf_not_a_real_token", "refused": "decoder"}\')')
    with pytest.raises(BadInput) as refused:
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 10.0, 4096)
    assert str(refused.value) == "a clip's pictures are H.264, HEVC, VP8, VP9 or AV1"
    reader_script(monkeypatch, 'print(\'{"refused": "the secret is hf_not_a_real_token"}\')')
    with pytest.raises(BadInput) as refused:
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 10.0, 4096)
    assert str(refused.value) == "the clip could not be read"
    reader_script(monkeypatch, 'print(\'{"unfenced": ["sandbox", "hf_not_a_real_token"]}\')')
    with pytest.raises(ModelFault) as fault:
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 10.0, 4096)
    assert "hf_" not in str(fault.value) and "sandbox not held" in str(fault.value)
    kinds = pytorch_server.CLIP_REFUSALS
    assert len({pytorch_server.clip_refusal(kind, {}) for kind in kinds}) == len(kinds), "each named, in words of its own"


def test_a_reader_whose_memory_cannot_be_seen_is_not_left_to_run(monkeypatch):
    reader_script(monkeypatch, "import time\ntime.sleep(60)\n")
    monkeypatch.setattr(pytorch_server, "process_memory", lambda pid: None)
    began = time.monotonic()
    with pytest.raises(ModelFault, match="could not see what a clip's reader holds"):
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 30.0, 4096)
    assert time.monotonic() - began < 5


def test_one_clips_reader_runs_at_a_time_and_one_waiting_may_be_cancelled(monkeypatch):
    import threading

    reader_script(monkeypatch, "import time\ntime.sleep(0.6)\nprint('{}')\n")
    ended = []

    def run():
        pytorch_server.run_clip_reader({"do": "probe"}, b"x", 10.0, 4096)
        ended.append(time.monotonic())

    began = time.monotonic()
    together = [threading.Thread(target=run) for _ in range(2)]
    for thread in together:
        thread.start()
    for thread in together:
        thread.join(10)
    assert len(ended) == 2 and max(ended) - began >= 1.2, "the second waited for the first"

    def gone():
        raise Cancelled("the caller went")

    with pytorch_server._CLIP_READING:  # another request's reader running
        with pytest.raises(Cancelled):
            pytorch_server.run_clip_reader({"do": "probe"}, b"x", 10.0, 4096, gone)


def test_the_reader_answers_by_name_when_asked_what_it_does_not_do():
    out = io.BytesIO()
    # In this process, so without the limits the child sets on itself (a file size of 0 among them).
    pytorch_server.read_clip_main(io.BytesIO(b'{"do": "run", "bytes": 4}\nabcd'), out, limited=False)
    assert json.loads(out.getvalue().split(b"\n", 1)[0]) == {"refused": "asked"}, "a name, never words of its own"


# --- the conversation that carries a clip ---


def conversation_with(data, words="What happens in it?"):
    return {"messages": [{"role": "user", "content": words, "video": b64(data)}]}


@pytest.mark.parametrize(("messages", "rule", "said"), [
    ([{"role": "user", "content": "x", "video": "AAAA"}], ANSWERS["inputs"]["messages"], "reads no clip"),
    ([{"role": "assistant", "content": "x", "video": "AAAA"}, {"role": "user", "content": "y"}],
     READS_CLIPS["inputs"]["messages"], "a user message's clip"),
    ([{"role": "user", "content": "x", "video": "AAAA"}, {"role": "user", "content": "y", "video": "AAAA"}],
     READS_CLIPS["inputs"]["messages"], "one clip at most"),
    ([{"role": "user", "content": "x", "video": "AAAA", "images": ["AAAA"]}], READS_CLIPS["inputs"]["messages"],
     "a clip or pictures, not both"),
    ([{"role": "user", "content": "x", "video": b64(b"\x00" * 64)}], READS_CLIPS["inputs"]["messages"],
     "an MP4, MOV, MKV or WebM clip"),
    ([{"role": "user", "content": "x", "video": "A" * 30}], {**READS_CLIPS["inputs"]["messages"],
                                                            "video": {**RULE, "max_bytes": 12}}, "at most"),
])
def test_a_clip_outside_the_shape_is_refused_before_a_byte_of_it_is_read(messages, rule, said):
    with pytest.raises(BadInput, match=said):
        pytorch_server.read_messages(messages, "messages", rule)


class VideoProcessor:
    """A reader's video processor: two frames a second, at least four (as Qwen3-VL's samples)."""

    fps = 2

    def __init__(self):
        self.sampled = []

    def sample_frames(self, metadata, num_frames=None, fps=None):
        self.sampled.append((metadata.total_num_frames, metadata.fps))
        count = min(max(int(metadata.total_num_frames / metadata.fps * self.fps), 4), metadata.total_num_frames)
        return np.linspace(0, metadata.total_num_frames - 1, count).round().astype(int)


class ClipProcessor(Processor):
    def __init__(self):
        super().__init__()
        self.video_processor = VideoProcessor()


def clip_server(**settings):
    made, machine = answering_server(**settings)

    def loader(entry, runtime):
        pipeline = machine.loader(entry, runtime)
        pipeline.components = {"text_encoder": Reader(), "tokenizer": ClipProcessor()}
        return pipeline

    made.loader = loader
    return made, machine


@needs_reader
def test_a_clips_frames_are_the_processors_own_choice_handed_to_it_with_their_times_and_its_sound_said_unread():
    made, _ = clip_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=READS_CLIPS)))
    outputs = made.predict("a", conversation_with(clip(seconds=3.0, fps=10)), never_gone, "answer")
    assert outputs["text"] == "words for 6 tokens" and outputs["dropped"] == ["audio"]
    processor = made.builds["a"].pipeline.components["tokenizer"]
    assert processor.video_processor.sampled == [(30, pytest.approx(10.0))], "its own rate, from the clip's"
    messages, how = processor.templated[-1]
    shown, said = messages[0]["content"]
    assert said == {"type": "text", "text": "What happens in it?"}
    assert shown["type"] == "video" and shown["video"].shape == (6, 48, 64, 3), "six frames, at their own size"
    (metadata,) = how["processor_kwargs"]["video_metadata"]
    assert how["processor_kwargs"]["do_sample_frames"] is False, "sampled once, by its own rule, here"
    assert metadata.frames_indices == [0, 6, 12, 17, 23, 29] and metadata.fps == pytest.approx(10.0)
    assert (metadata.width, metadata.height) == (64, 48)
    silent = made.predict("a", conversation_with(clip(seconds=1.0, sound=False)), never_gone, "answer")
    assert "dropped" not in silent


@needs_reader
def test_a_clips_frames_are_held_to_the_most_frames_and_pixels_of_its_shape():
    made, _ = clip_server()
    rule = {**RULE, "max_frames": 4, "max_pixels": 4 * 32 * 32}
    shaped = {**READS_CLIPS, "inputs": {**READS_CLIPS["inputs"], "messages": {**READS_CLIPS["inputs"]["messages"],
                                                                            "video": rule}}}
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=shaped)))
    made.predict("a", conversation_with(clip(seconds=5.0, fps=10, size=(128, 96))), never_gone, "answer")
    messages, how = made.builds["a"].pipeline.components["tokenizer"].templated[-1]
    frames = messages[0]["content"][0]["video"]
    assert frames.shape[0] == 4 and how["processor_kwargs"]["video_metadata"][0].frames_indices[0] == 0
    assert frames.shape[0] * pytorch_server._up(frames.shape[2]) * pytorch_server._up(frames.shape[1]) <= rule["max_pixels"]
    assert frames.shape[2] / frames.shape[1] == pytest.approx(128 / 96, rel=0.1), "scaled down alike, its shape kept"


@needs_reader
def test_a_clip_that_cannot_fit_or_be_read_is_refused_before_the_build_is_loaded():
    made, machine = clip_server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=8 * GB, scales=True, answers=READS_CLIPS)))
    with pytest.raises(BadInput, match="VP9 or AV1"):
        made.predict("a", conversation_with(clip(codec="mpeg4")), never_gone, "answer")
    assert machine.loaded == [], "refused on its header alone"
    made.predict("a", {"prompt": "x", "steps": 2, "width": 1024, "height": 1024}, never_gone)
    machine.free = 10 * GB  # 2 GB beyond the reserve
    with pytest.raises(DoesNotFit):
        made.predict("a", conversation_with(clip(seconds=2.0, size=(512, 512))), never_gone, "answer")
    assert made.builds["a"].pipeline.components["tokenizer"].templated == [], "never decoded, never read"


@needs_reader
def test_the_clips_reader_is_counted_beside_the_build_where_the_machines_memory_is_the_devices(monkeypatch):
    made, machine = clip_server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=READS_CLIPS)))
    made.predict("a", conversation_with(clip(seconds=1.0)), never_gone, "answer")
    monkeypatch.setattr(pytorch_server, "CLIP_READER_BYTES", 100 * GB)  # more than the machine has
    with pytest.raises(DoesNotFit):
        made.predict("a", conversation_with(clip(seconds=1.0)), never_gone, "answer")
    made.predict("a", {"messages": [{"role": "user", "content": "no clip"}]}, never_gone, "answer")


@needs_reader
def test_a_build_that_reads_clips_says_so_and_one_whose_environment_cannot_refuses(monkeypatch):
    made, _ = clip_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=READS_CLIPS),
                         b=entry("b", 10 * GB, answers=ANSWERS)))
    rows = {row["id"]: row for row in made.describe()["data"]}
    assert rows["a"]["inputs"] == ["image", "video"] and "inputs" not in rows["b"]
    monkeypatch.setitem(pytorch_server._CLIP_READER, "why", "no PyAV here")
    assert "inputs" not in {row["id"]: row for row in made.describe()["data"]}["a"]
    with pytest.raises(ModelFault, match="no PyAV"):
        made.predict("a", conversation_with(clip(seconds=1.0)), never_gone, "answer")
    monkeypatch.undo()
    monkeypatch.setitem(pytorch_server._CLIP_FENCED, "why", "no network namespace of its own")
    assert "inputs" not in {row["id"]: row for row in made.describe()["data"]}["a"], "unfenced: it says it reads none"
    with pytest.raises(ModelFault, match="reads no clip: no network namespace"):
        made.predict("a", conversation_with(clip(seconds=1.0)), never_gone, "answer")


@pytest.mark.parametrize("rule", [{**RULE, "max_frames": 0}, {**RULE, "max_bytes": 10**9}, {"max_frames": 4},
                                  {**RULE, "max_seconds": True}, "a clip"])
def test_a_plan_that_bounds_a_clip_by_anything_else_is_the_builds_fault(rule):
    answers = {**ANSWERS, "inputs": {**ANSWERS["inputs"], "messages": {**ANSWERS["inputs"]["messages"], "video": rule}}}
    made, _ = clip_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, answers=answers)))
    assert "bounds a clip by something other than" in made.builds["a"].fault


# --- the agent's plan: a reader whose processor's folder holds its video processor ---


async def test_the_plan_bounds_a_clip_only_where_the_readers_processor_holds_a_video_processor(tmp_path):
    from test_agent_pytorch import SPEC, Hub, engine_for, modular_repository, pull

    for files, reads in ((modular_repository(), False),
                         ({**modular_repository(), "text_encoder/video_preprocessor_config.json": b"{}"}, True)):
        engine = engine_for(tmp_path / str(reads), Hub(files), spec={**SPEC, "dtype": "bfloat16"})
        await pull(engine)
        engine.set_residency("pinned")
        engine._wanted = {"drawer"}
        messages = engine._plan()["builds"]["drawer"]["answers"]["inputs"]["messages"]
        assert ("video" in messages) is reads
        if reads:
            assert messages["video"] == RULE


# --- the pool: what carries a clip, and where it may go ---


def test_a_clip_is_read_from_a_chat_part_and_refused_unless_it_is_inside_the_request():
    from gpm_server.engines import MediaNotInline
    from gpm_server.engines.openai_api import inputs_of_content

    inline = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
    assert inputs_of_content([{"type": "text", "text": "x"}, inline]) == {"video"}
    for linked in ({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}},
                   {"type": "video_url", "video_url": "file:///etc/passwd"}):
        with pytest.raises(MediaNotInline, match="clip given by link"):
            inputs_of_content([linked])


def test_a_clip_is_carried_to_a_reader_as_its_messages_video_and_its_sound_said_dropped():
    from gpm_server import translate

    part = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
    body = json.dumps({"model": "m", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Said: hello"}, part, {"type": "text", "text": "Why?"}]}]})
    carried = translate.AnswerTranslation("/v1/chat/completions", "t", lenient=False)
    sent = json.loads(carried.request(body.encode()))
    assert sent["inputs"]["messages"] == [{"role": "user", "content": "Said: hello\nWhy?", "video": "AAAA"}]
    assert carried.dropped == ["audio"]
    assert translate.answer_unsupported(body.encode()) == [], "never a refusal where drops are not allowed"
    for messages, said in (
            ([{"role": "user", "content": [part, part]}], "more than one clip"),
            ([{"role": "assistant", "content": [part]}, {"role": "user", "content": "x"}], "a clip in a assistant"),
            ([{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://x/a.mp4"}}]}],
             "not sent inside")):
        with pytest.raises(translate.Unsupported, match=said):
            translate.chat_to_answer_request(json.dumps({"model": "m", "messages": messages}).encode(), lenient=True)


def test_a_clip_goes_only_to_a_build_its_catalogue_entry_and_its_engine_both_say_reads_one():
    from gpm_server.catalog import takes
    from gpm_server.engines import GUIDANCE, UNGUIDED

    video, picture = frozenset({"video"}), frozenset({"image"})
    both = frozenset({"image", "video"})
    assert takes(video, both, seen=both, engine_read=True) is True
    assert takes(video, None, seen=both, engine_read=True) is False, "nobody's catalogue word"
    assert takes(video, both, seen=None, engine_read=True) is False, "its engine has not said"
    assert takes(video, both, seen=picture, engine_read=True) is False
    assert takes(video, both) is True, "the catalogue's word alone, where no engine's is read"
    assert takes(video, None) is False
    assert takes(picture, None, seen=None, engine_read=True) is None, \
        "a picture may still go to a build nobody has described"
    # Beside D326's guidance: a reader is not a clip's build, and its engine's words narrow as before.
    assert takes(video | {GUIDANCE}, both, seen=both | {UNGUIDED}, engine_read=True) is False
    assert takes(video, both, seen=both | {UNGUIDED}, engine_read=True) is True


def test_only_a_pytorch_reader_may_say_it_takes_a_clip():
    from gpm_server.config import Variant

    reader = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
              "weights": {"hub": "owner/drawing-model", "revision": "a" * 40}, "serves": ["predict", "image", "chat"]}
    assert Variant(**reader, inputs=["image", "video"]).accepts() == frozenset({"image", "video"})
    with pytest.raises(ValueError, match="D-VIDEO-READ"):
        Variant(**{**reader, "serves": ["predict", "image"]}, inputs=["video"])
    with pytest.raises(ValueError, match="D-VIDEO-READ"):
        Variant(tag="owner/vision", engine="vllm", inputs=["image", "video"])
    with pytest.raises(ValueError):
        Variant(**reader, inputs=["audio"])


class ReadingAgent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding the reader — saying,
    where a test says, what it takes besides text (D282)."""

    def __init__(self, inputs=None):
        self.transport = httpx.MockTransport(self.answer)
        self.inputs = inputs

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        said = {} if self.inputs is None else {"inputs": self.inputs}
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "drawer", "on_disk": True, "loaded": True, **said}]})


READER = {"tag": "drawer", "engine": "pytorch", "task": "text-to-image", "dtype": "float16",
          "weights": {"hub": "owner/drawing-model", "revision": "a" * 40}, "serves": ["predict", "image", "chat"]}


#: Renting `pytorch` machines for the reader's model too — never asked to here: nothing opens a lease.
RENTS_READERS = {"provider": "fake", "engine": "pytorch", "workers": 1, "models": ["reader"],
                 "bidding": {"premium": 0.02}, "offer_policy": {"min_disk_gb": 20, "max_all_in_hourly": 1.00}}


def reading_pool(monkeypatch, variant, rented=None):
    monkeypatch.setenv("READ_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={"drawer"}, engine="pytorch")],
        model_set=["reader"], catalog={"reader": {"variants": [variant]}},
        pool_settings={"models_per_host": "declared"},
        host_overrides={"mac": {"models": ["reader"], "agent": {"url": "http://127.0.0.1:8099",
                                                                "bearer_env": "READ_AGENT_KEY"}}},
        **({"rented": rented} if rented else {}))


def ready(pool, agent):
    pool.supervisor._agent_transport = agent.transport
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        pool.reprobe()
        if any(h.host_id == "mac" and h.state.value == "ready" for h in pool.state.hosts):
            return
        time.sleep(0.05)
    raise AssertionError("mac never ready")


def ask(pool, url="data:video/mp4;base64,AAAAGGZ0eXBpc29t"):
    return httpx.post(f"{pool.url}/v1/chat/completions", timeout=30, headers={"Authorization": f"Bearer {APP_KEY}"},
                      json={"model": "reader", "messages": [{"role": "user", "content": [
                          {"type": "video_url", "video_url": {"url": url}}, {"type": "text", "text": "What happens?"}]}]})


def test_a_clip_reaches_the_reader_both_words_say_reads_one_and_is_refused_where_either_is_missing(monkeypatch):
    with reading_pool(monkeypatch, {**READER, "inputs": ["image", "video"]}) as pool:
        ready(pool, ReadingAgent(inputs=["image", "video"]))
        answered = ask(pool)
        assert answered.status_code == 200, answered.text
        assert answered.headers["x-gpm-dropped"] == "audio"
        path, sent = pool.engines["mac"].fake.received[-1]
        assert path == "/v1/predict" and sent["inputs"]["messages"] == [
            {"role": "user", "content": "What happens?", "video": "AAAAGGZ0eXBpc29t"}]
        linked = ask(pool, url="https://example.com/a.mp4")
        assert linked.status_code == 400 and linked.json()["reason"] == "media_not_inline", linked.text
    with reading_pool(monkeypatch, {**READER, "inputs": ["image", "video"]}) as pool:
        ready(pool, ReadingAgent(inputs=None))  # an engine that has not said it reads one: an older agent
        refused = ask(pool)
        assert refused.status_code == 400 and refused.json()["reason"] == "input_not_accepted", refused.text
        assert pool.engines["mac"].fake.received == []
    with reading_pool(monkeypatch, READER) as pool:
        ready(pool, ReadingAgent(inputs=["image", "video"]))  # the catalogue has not said
        refused = ask(pool)
        assert refused.status_code == 400 and refused.json()["reason"] == "input_not_accepted", refused.text
        assert pool.engines["mac"].fake.received == []


def test_a_machine_the_pool_could_rent_is_never_counted_as_one_that_would_read_a_clip(monkeypatch):
    # Such a machine is never rented for a clip, and none reads one off a Mac in this release: a
    # clip the ready host's engine says its build does not read is refused, not left waiting.
    with reading_pool(monkeypatch, {**READER, "inputs": ["image", "video"]}, rented=RENTS_READERS) as pool:
        assert any(holder.host_id is None for holder in pool.state._holders_of("reader")), \
            "a machine the pool could rent would hold the build"
        ready(pool, ReadingAgent(inputs=["image"]))
        refused = ask(pool)
        assert refused.status_code == 400 and refused.json()["reason"] == "input_not_accepted", refused.text
        assert pool.engines["mac"].fake.received == []


# --- the SDK: the clip itself, or its frames where no build reads one ---


class Pool:
    """A pool that transcribes, and refuses a clip where `reads` is False — as one with no build of
    the model that reads a clip does."""

    def __init__(self, reads=True):
        self.reads, self.asked = reads, []

    def __call__(self, request):
        if request.url.path == "/pool/status":  # how long the pool waits for whole answers: not asked
            return httpx.Response(200, json={"limits": {}})
        self.asked.append(request)
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "hello there", "language": "en",
                                             "segments": [{"start": 0.2, "end": 1.4, "text": "hello there"}]})
        body = json.loads(request.content)
        content = body["messages"][0]["content"]
        if not self.reads and isinstance(content, list) and any(part.get("type") == "video_url" for part in content):
            return httpx.Response(400, json={"error": "input_not_accepted", "reason": "input_not_accepted",
                                             "detail": "no build accepts ['video']"})
        return httpx.Response(200, json={"model": body["model"], "choices": [
            {"message": {"role": "assistant", "content": "A field greys; someone says hello."}}]})


def test_ask_about_video_as_video_sends_the_clip_whole_with_what_is_said_in_it():
    from gpm_client import PoolClient
    from gpm_client.transport import pool_transport

    data = clip(seconds=3.0)
    pool = Pool()
    with PoolClient("http://pool.test", api_key="gpmx_video_test",
                    transport=pool_transport(transport=httpx.MockTransport(pool))) as client:
        answer = client.ask_about_video("reader", data, "What happens?", transcribe_model="whisper", as_video=True)
    heard, asked = pool.asked
    assert heard.url.path == "/v1/audio/transcriptions"
    said, sent, question = json.loads(asked.content)["messages"][0]["content"]
    assert "[0.2–1.4 s] hello there" in said["text"] and question == {"type": "text", "text": "What happens?"}
    assert sent == {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64(data)}"}}
    assert answer.as_video is True and answer.frames_at == [] and answer.transcript.text == "hello there"


def test_ask_about_video_as_video_falls_back_to_frames_where_no_build_reads_a_clip():
    from gpm_client import PoolClient
    from gpm_client.transport import pool_transport

    pool = Pool(reads=False)
    with PoolClient("http://pool.test", api_key="gpmx_video_test",
                    transport=pool_transport(transport=httpx.MockTransport(pool))) as client:
        answer = client.ask_about_video("reader", clip(seconds=2.0), "What happens?", as_video=True)
    first, then = pool.asked
    assert json.loads(first.content)["messages"][0]["content"][0]["type"] == "video_url"
    assert [p["type"] for p in json.loads(then.content)["messages"][0]["content"]] == ["text", "image_url", "image_url", "text"]
    assert answer.as_video is False and answer.frames_at == [0.5, 1.5]


async def test_the_async_client_sends_a_clip_whole_the_same_way():
    from gpm_client import AsyncPoolClient
    from gpm_client.transport import async_pool_transport

    pool = Pool()
    async with AsyncPoolClient("http://pool.test", api_key="gpmx_video_test",
                               transport=async_pool_transport(transport=httpx.MockTransport(pool))) as client:
        answer = await client.ask_about_video("reader", clip(seconds=1.0, container="matroska", codec="libvpx-vp9"),
                                              "What?", as_video=True)
    (asked,) = pool.asked
    assert json.loads(asked.content)["messages"][0]["content"][0]["video_url"]["url"].startswith("data:video/webm;base64,")
    assert answer.as_video is True


def test_a_clip_sent_whole_is_only_an_mp4_mov_mkv_or_webm_by_its_first_bytes():
    from gpm_client import VideoUnreadable, clip_part

    with pytest.raises(VideoUnreadable):
        clip_part(b"#EXTM3U\nhttp://example.com/a.ts")


# --- the owner's live comparison, run here against a stand-in pool ---


def test_the_comparison_tool_asks_each_question_both_ways_and_writes_them_side_by_side(tmp_path, monkeypatch, capsys):
    import importlib.machinery
    import importlib.util
    import pathlib

    import gpm_client
    from gpm_client.transport import pool_transport

    path = pathlib.Path(__file__).parent.parent / "tools" / "video-comparison"
    loader = importlib.machinery.SourceFileLoader("video_comparison", str(path))
    tool = importlib.util.module_from_spec(importlib.util.spec_from_loader("video_comparison", loader))
    loader.exec_module(tool)
    pool = Pool()
    monkeypatch.setattr(gpm_client, "PoolClient", lambda: gpm_client.client.PoolClient(
        "http://pool.test", api_key="gpmx_video_test", transport=pool_transport(transport=httpx.MockTransport(pool))))
    (tmp_path / "a.mp4").write_bytes(clip(seconds=2.0))
    out = tmp_path / "results.json"
    assert tool.main([str(tmp_path / "a.mp4"), "--model", "reader", "--transcribe-model", "whisper",
                      "--out", str(out)]) == 0
    rows = json.loads(out.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 4 and any("בסרטון" in row["question"] for row in rows), "Hebrew among the questions"
    assert [row["first"] for row in rows] == ["frames", "video", "frames", "video"]
    assert all("answer" in row["frames"] and "answer" in row["video"] for row in rows)
    paths = [r.url.path for r in pool.asked]
    assert paths.count("/v1/audio/transcriptions") == 1, "each clip's sound transcribed once"
    assert paths.count("/v1/chat/completions") == 1 + 8 and all(r.headers.get("x-gpm-cache") == "off"
                                                                for r in pool.asked[1:])
    assert "| a.mp4 |" in capsys.readouterr().out
