"""Read a clip straight off the clip server (or a local file) at play speed.

A dashcam MP4 keeps its index (the moov box) at the end of the file and has one
keyframe, at 0 s. So the reader asks the server for byte ranges (mac/serve-clips.py
answers them), reads the tail once for the index, then the media front to back,
and never seeks inside the clip. Nothing is written to disk.

ClipReader decodes on its own thread into a short queue of frames, about a
second, so a network hiccup is absorbed there and the frame loop keeps its
rate. A dropped connection is resumed by ffmpeg at its byte offset with a new
range (reconnect), so the decoder never sees it. Opening the next clip a few
seconds before the current one ends makes the cut immediate.
"""
import os
import queue
import threading
import urllib.error
import urllib.request

# OpenCV's FFmpeg backend reads this once, at the first capture it opens, so it is
# set on import, before render_stream opens anything. rw_timeout is in microseconds.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rw_timeout;10000000|reconnect;1|reconnect_on_network_error;1|reconnect_delay_max;4")

import cv2  # noqa: E402

_END = object()


def probe(url, timeout=10):
    """What the server says about a clip before it is opened.

    Returns "ok", "gone" (404), "no-ranges" (the server cannot serve a clip whose
    index sits at its end: the old python3 -m http.server) or "unreachable"."""
    if not url.startswith(("http://", "https://")):
        return "ok" if os.path.exists(url) else "gone"
    req = urllib.request.Request(url, method="HEAD", headers={"Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ranges = r.status == 206 or r.headers.get("Accept-Ranges", "").lower() == "bytes"
            return "ok" if ranges else "no-ranges"
    except urllib.error.HTTPError as e:
        return "gone" if e.code == 404 else "unreachable"
    except Exception:
        return "unreachable"


class ClipReader:
    """One clip, decoded on a thread into a bounded queue of frames."""

    def __init__(self, path, depth=30, capture=None):
        self.path = path
        self.fps = None
        self.frames = 0                 # from the index; 0 when the container does not say
        self.error = None
        self.decoded = 0
        self.opened = threading.Event()
        self._q = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._capture = capture or (lambda p: cv2.VideoCapture(p, cv2.CAP_FFMPEG))
        self._t = threading.Thread(target=self._run, name="clip-reader", daemon=True)
        self._t.start()

    @property
    def duration(self):
        return self.frames / self.fps if self.fps and self.frames else 0.0

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        cap = None
        try:
            cap = self._capture(self.path)
            if cap is None or not cap.isOpened():
                self.error = "cannot open"
                return
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.opened.set()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                self.decoded += 1
                if not self._put(frame):
                    break
        except Exception as e:          # a reader must never take the renderer down with it
            self.error = f"{e.__class__.__name__}: {e}"
        finally:
            if cap is not None:
                cap.release()
            self.opened.set()
            self._put(_END)

    def wait_open(self, timeout=None):
        """True once the clip is open and its first frames are on the way."""
        self.opened.wait(timeout)
        return self.opened.is_set() and self.error is None and self.fps is not None

    def read(self, timeout):
        """The next frame; None at the end of the clip (or after an error).
        Raises queue.Empty when no frame came within timeout (a slow network)."""
        item = self._q.get(timeout=timeout)
        if item is _END:
            self._q.put(_END)           # stays the end for any later read
            return None
        return item

    def close(self):
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._t.join(timeout=2)
