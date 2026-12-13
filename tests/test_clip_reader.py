import functools
import http.server
import importlib.util
import os
import queue
import threading
import time

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from clip_reader import ClipReader, probe  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("serve_clips", os.path.join(ROOT, "mac", "serve-clips.py"))
serve_clips = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve_clips)

FRAMES = 40


def write_clip(path):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    if not w.isOpened():
        pytest.skip("this OpenCV cannot write mp4")
    for i in range(FRAMES):
        w.write(np.full((48, 64, 3), i * 5, np.uint8))
    w.release()


def serve(directory, ranges=True):
    if ranges:
        srv = serve_clips.make_server(str(directory), 0, "127.0.0.1")
    else:   # the old server: python3 -m http.server
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


@pytest.fixture
def clip_dir(tmp_path):
    write_clip(tmp_path / "a clip.mp4")
    return tmp_path


def read_all(reader):
    n = 0
    while True:
        f = reader.read(timeout=10)
        if f is None:
            return n
        n += 1


def test_probe(clip_dir):
    srv, base = serve(clip_dir)
    old, old_base = serve(clip_dir, ranges=False)
    try:
        assert probe(base + "a%20clip.mp4") == "ok"
        assert probe(base + "missing.mp4") == "gone"
        assert probe(old_base + "a%20clip.mp4") == "no-ranges"
        assert probe("http://127.0.0.1:9/x.mp4", timeout=2) == "unreachable"
        assert probe(str(clip_dir / "a clip.mp4")) == "ok"
        assert probe(str(clip_dir / "nope.mp4")) == "gone"
    finally:
        srv.shutdown()
        old.shutdown()


def test_reads_every_frame_off_the_range_server(clip_dir):
    srv, base = serve(clip_dir)
    try:
        r = ClipReader(base + "a%20clip.mp4", depth=4)
        assert r.wait_open(10)
        assert r.fps == pytest.approx(10, abs=0.5)
        assert r.frames == FRAMES and r.duration == pytest.approx(4, abs=0.2)
        assert read_all(r) == FRAMES
        assert r.read(timeout=1) is None           # the end stays the end
        r.close()
    finally:
        srv.shutdown()


def test_a_local_file_plays_in_place(clip_dir):
    r = ClipReader(str(clip_dir / "a clip.mp4"))
    assert r.wait_open(10) and read_all(r) == FRAMES
    r.close()


def test_a_clip_that_will_not_open(clip_dir):
    r = ClipReader(str(clip_dir / "missing.mp4"))
    assert not r.wait_open(10)
    assert r.error == "cannot open"
    assert r.read(timeout=1) is None
    r.close()


def test_the_queue_is_bounded_and_close_does_not_hang(clip_dir):
    r = ClipReader(str(clip_dir / "a clip.mp4"), depth=3)
    assert r.wait_open(10)
    time.sleep(0.5)
    assert r.decoded <= 4                          # three queued and one waiting to go in
    t0 = time.time()
    r.close()
    assert time.time() - t0 < 3


def test_a_slow_source_raises_empty_not_none():
    class Slow:
        def isOpened(self):
            return True

        def get(self, prop):
            return 30.0 if prop == cv2.CAP_PROP_FPS else 100

        def read(self):
            time.sleep(2)
            return False, None

        def release(self):
            pass

    r = ClipReader("slow", capture=lambda p: Slow())
    assert r.wait_open(2)
    with pytest.raises(queue.Empty):
        r.read(timeout=0.2)
    assert r.read(timeout=5) is None
    r.close()
