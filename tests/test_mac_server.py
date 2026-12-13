import importlib.util
import os
import struct
import threading
import urllib.request

import pytest

from dashcam_walker import list_videos

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("serve_clips", os.path.join(ROOT, "mac", "serve-clips.py"))
serve_clips = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve_clips)


@pytest.fixture
def server(tmp_path):
    srv = serve_clips.make_server(str(tmp_path), 0, "127.0.0.1")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield tmp_path, f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()
    srv.server_close()


def get(url, rng=None, method="GET"):
    req = urllib.request.Request(url, method=method, headers={"Range": rng} if rng else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


@pytest.mark.parametrize("header,size,want", [
    (None, 100, None),
    ("bytes=0-9", 100, (0, 9)),
    ("bytes=90-", 100, (90, 99)),
    ("bytes=-10", 100, (90, 99)),
    ("bytes=-500", 100, (0, 99)),
    ("bytes=50-500", 100, (50, 99)),
    ("bytes=100-", 100, "unsatisfiable"),
    ("bytes=9-3", 100, "unsatisfiable"),
    ("bytes=-0", 100, "unsatisfiable"),
    ("bytes=0-1,5-6", 100, None),        # several ranges: the whole file
    ("items=0-1", 100, None),
])
def test_parse_range(header, size, want):
    assert serve_clips.parse_range(header, size) == want


def test_whole_file_and_ranges(server):
    d, base = server
    body = bytes(range(256)) * 40
    (d / "clip.mp4").write_bytes(body)
    url = base + "clip.mp4"

    status, h, got = get(url)
    assert status == 200 and got == body
    assert h["Accept-Ranges"] == "bytes" and h["Content-Length"] == str(len(body))

    status, h, got = get(url, "bytes=100-199")
    assert status == 206 and got == body[100:200]
    assert h["Content-Range"] == f"bytes 100-199/{len(body)}"

    status, h, got = get(url, "bytes=-16")
    assert status == 206 and got == body[-16:]

    status, h, got = get(url, f"bytes={len(body)}-")
    assert status == 416 and h["Content-Range"] == f"bytes */{len(body)}"

    status, h, got = get(url, "bytes=0-9", method="HEAD")
    assert status == 206 and got == b"" and h["Content-Length"] == "10"

    assert get(base + "missing.mp4")[0] == 404


def test_listing_is_the_one_the_walker_reads(server):
    d, base = server
    (d / "b clip.mp4").write_bytes(b"1")
    (d / "a.MOV").write_bytes(b"1")
    (d / "notes.txt").write_text("x")
    (d / "day2").mkdir()
    (d / "day2" / "c.mp4").write_bytes(b"1")
    assert list_videos(base) == sorted([base + "a.MOV", base + "b%20clip.mp4", base + "day2/c.mp4"])


def boxes(path):
    out, pos, size = [], 0, os.path.getsize(path)
    with open(path, "rb") as f:
        while pos < size:
            f.seek(pos)
            n, t = struct.unpack(">I4s", f.read(8))
            if n == 1:
                n = struct.unpack(">Q", f.read(8))[0]
            out.append(t.decode())
            if n == 0:
                break
            pos += n
    return out


def test_a_clip_with_its_index_at_the_end_plays_over_http(server):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    d, base = server
    path = str(d / "tail.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    if not w.isOpened():
        pytest.skip("this OpenCV cannot write mp4")
    for i in range(20):
        w.write(np.full((48, 64, 3), i * 10, np.uint8))
    w.release()
    b = boxes(path)
    assert b.index("moov") > b.index("mdat"), b      # the dashcam's layout: the index after the media

    cap = cv2.VideoCapture(base + "tail.mp4")
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    assert n == 20
