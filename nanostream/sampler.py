"""Hand the MiNiFi agent single frames from a window ahead of the playhead.

The sampler is a second reader on the same clip list as the renderer. It runs
--minifi-lead seconds (20) ahead of the picture, keeps one frame every
1/--minifi-fps seconds (4), blacks out the dashcam's burned-in readout with
mask_hud, and writes it as a JPEG into the agent's frames folder on tmpfs:

    <clip>@<t_s>@<frame>.jpg        e.g. 250120_131206_00012_@0124.00@3785.jpg

The agent's GetFile takes each one and deletes it, and its UpdateAttribute
reads video.clip, video.t_s and video.frame back out of the name. Each file is
written as .part and renamed, so the agent never picks up half a JPEG.

The folder is a bounded window. When it already holds --minifi-window frames
(the agent is behind or down), the oldest is deleted before a new one goes in,
so the agent always works near the playhead and nothing piles up in RAM.

A dashcam clip has one keyframe, so the sampler cannot jump ahead: it decodes
every frame from the start of a clip, about a quarter of one core at play
speed, and only paces itself (it waits whenever it is lead seconds ahead).
At a start it decodes fast to build its lead. If the playhead jumps (a new
listing pass), it starts again at the playhead's clip.
"""
import collections
import glob
import os
import queue
import threading
import time
import urllib.parse

import cv2

from clip_reader import ClipReader
from dashcam_walker import mask_hud

FAR = 1e9


def frame_name(stem, t, n):
    return f"{stem}@{t:07.2f}@{n}.jpg"


def parse_name(name):
    """(clip, t_s, frame) from a frame file name; the inverse of frame_name."""
    base = os.path.basename(name)
    if base.endswith(".jpg"):
        base = base[:-4]
    clip, t, n = base.rsplit("@", 2)
    return clip, float(t), int(n)


class Sampler:
    def __init__(self, out_dir, log, fps=0.25, lead=20.0, window=6, zones=None, quality=85,
                 reader=ClipReader):
        self.out_dir = out_dir
        self.log = log
        self.step = 1.0 / fps
        self.lead = lead
        self.window = window
        self.zones = zones
        self.quality = quality
        self._reader = reader
        self.playhead = ((), 0, 0.0, 0.0)     # (clips, index, t on screen, that clip's duration)
        self.written = self.dropped = 0
        self._waiting = collections.deque()  # the frames written and not yet taken, oldest first
        self.position = None                  # (clip index, t) the sampler has decoded to
        self._stop = threading.Event()
        os.makedirs(out_dir, exist_ok=True)
        for p in glob.glob(os.path.join(out_dir, "*.jpg")) + glob.glob(os.path.join(out_dir, "*.part")):
            try:
                os.remove(p)                  # frames left by an earlier run are stale
            except OSError:
                pass
        self._t = threading.Thread(target=self._run, name="sampler", daemon=True)
        self._t.start()

    def follow(self, clips, i, t, duration):
        """The renderer calls this every frame: the list it is playing, the
        index of the clip on screen, the second on screen and that clip's length."""
        self.playhead = (clips, i, t, duration)

    def stop(self):
        self._stop.set()
        self._t.join(timeout=3)

    def ahead(self, j, t):
        """How far the sampler at clip j, second t, is ahead of the picture."""
        _, i, pt, pdur = self.playhead
        if j == i:
            return t - pt
        if j == i + 1:
            return max(pdur - pt, 0.0) + t
        return FAR if j > i else -FAR

    def _moved(self, clips, j):
        cl, i, _, _ = self.playhead
        return cl is not clips or i > j

    def _write(self, stem, t, n, frame):
        # in write order, not by mtime: frames written inside one clock tick share an mtime
        self._waiting = collections.deque(p for p in self._waiting if os.path.exists(p))
        while len(self._waiting) >= self.window:
            try:
                os.remove(self._waiting.popleft())   # the agent did not take it in time
                self.dropped += 1
            except OSError:
                pass                                 # the agent took it just now
        ok, jpg = cv2.imencode(".jpg", mask_hud(frame, self.zones), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        final = os.path.join(self.out_dir, frame_name(stem, t, n))
        with open(final + ".part", "wb") as f:
            f.write(jpg.tobytes())
        os.replace(final + ".part", final)
        self._waiting.append(final)
        self.written += 1

    def _run(self):
        j = None
        clips = None
        while not self._stop.is_set():
            cl, i, _, _ = self.playhead
            if not cl:
                time.sleep(0.2)
                continue
            if cl is not clips or j is None or j < i:
                clips, j = cl, i              # (re)start at the clip on screen
            if j >= len(clips):
                time.sleep(0.5)               # the end of the list: wait for the next pass
                continue
            path = clips[j]
            stem = os.path.splitext(urllib.parse.unquote(os.path.basename(path)))[0]
            r = self._reader(path, depth=8)
            if not r.wait_open(30):
                self.log(f"sampler: cannot open {path} ({r.error}); skipping it")
                r.close()
                j += 1
                continue
            fps = r.fps
            next_t, n = 0.0, 0
            while not self._stop.is_set():
                while not self._stop.is_set() and not self._moved(clips, j) and self.ahead(j, n / fps) > self.lead:
                    time.sleep(0.1)           # far enough ahead: wait for the picture
                if self._moved(clips, j):
                    break
                try:
                    frame = r.read(timeout=1.0)
                except queue.Empty:
                    continue
                if frame is None:
                    break
                t = n / fps
                self.position = (j, t)
                if t >= next_t:
                    if self.ahead(j, t) >= 0:  # a frame already on screen is no use to the bar
                        try:
                            self._write(stem, t, n, frame)
                        except OSError as e:
                            self.log(f"sampler: cannot write a frame to {self.out_dir} ({e})")
                    while next_t <= t:
                        next_t += self.step
                n += 1
            r.close()
            j = None if self._moved(clips, j) else j + 1
