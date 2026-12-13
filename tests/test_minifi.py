import json
import os
import time

import numpy as np

from minifi_bar import SLOTS, Clip, MiniFiBar, MiniFiFeed, slot_of


def rec(name, counts):
    return {"name": name, "counts": counts}


def test_clip_at_and_running_totals():
    c = Clip()
    one = [0] * len(SLOTS)
    one[1] = 2
    c.add(8.0, rec("b", one))
    c.add(4.0, rec("a", one))
    r, i, cum = c.at(9.0)
    assert r["name"] == "b" and i == 1 and cum[1] == 4
    r, i, cum = c.at(1.0)                               # nothing behind the playhead: the first one ahead
    assert r["name"] == "a" and i == 0 and cum[1] == 0
    c.add(8.0, rec("b", [0] * len(SLOTS)))              # rewritten under the same name: replaced
    assert len(c.recs) == 2 and c.at(9.0)[2][1] == 2


def test_slot_of():
    assert slot_of(0) == 0 and slot_of(2) == 1 and slot_of(3) == slot_of(1)
    assert slot_of(42) == len(SLOTS) - 1


def make_feed(tmp_path):
    meta, frames = tmp_path / "meta", tmp_path / "frames"
    meta.mkdir()
    frames.mkdir()
    logs = []
    return MiniFiFeed(str(meta), logs.append, frames_dir=str(frames)), meta, frames, logs


def test_scan_and_draw(tmp_path):
    feed, meta, _, _ = make_feed(tmp_path)
    d = {"video.clip": "c1", "video.t_s": "4.0",
         "detections": json.dumps([{"class_id": 2}, {"class_id": 2}, {"class_id": 0}]),
         "scene": json.dumps([{"class_name": "highway", "confidence": 0.5}])}
    (meta / "c1__000001.json").write_text(json.dumps(d))
    for _ in range(80):                                 # a full walk runs at least every 5 s
        feed._scan()
        v = feed.view("c1", 5.0)
        if v["rec"] is not None:
            break
        time.sleep(0.1)
    assert feed.scored("c1") == 1 and feed.scored("other") == 0
    assert v["rec"]["counts"][1] == 2 and v["rec"]["counts"][0] == 1
    assert v["rec"]["scene"][0] == ("highway", 0.5)
    frame = np.zeros((720, 1280, 3), np.uint8)
    MiniFiBar(feed).draw(frame, "c1", 5.0, 60.0)
    assert frame[-30:].any() and not frame[:600].any()  # drawn along the bottom only


def test_the_agent_is_known_before_the_first_meta_walk(tmp_path, monkeypatch):
    monkeypatch.setattr(MiniFiFeed, "_agent_pid", lambda self: 4242)
    monkeypatch.setattr(MiniFiFeed, "_scan", lambda self: time.sleep(5))     # a cold walk of a full meta folder
    feed, _, _, _ = make_feed(tmp_path)
    assert feed.agent["pid"] == 4242


def test_place_holds_every_thread(tmp_path):
    import subprocess
    import time as _t
    script = ("import threading, time\n"
              "for _ in range(3):\n"
              "    threading.Thread(target=time.sleep, args=(30,), daemon=True).start()\n"
              "time.sleep(30)\n")
    p = subprocess.Popen(["python3", "-c", script])
    try:
        _t.sleep(0.5)
        feed, _, _, _ = make_feed(tmp_path)
        feed.agent["pid"] = p.pid
        cores = sorted(os.sched_getaffinity(0))[:1]
        feed.place(cores, 10)
        tids = [int(t) for t in os.listdir(f"/proc/{p.pid}/task")]
        assert len(tids) >= 4
        for tid in tids:
            assert os.sched_getaffinity(tid) == set(cores)
            assert os.getpriority(os.PRIO_PROCESS, tid) >= 10
        feed.place(sorted(os.sched_getaffinity(0)), 5)      # widening the cores never lowers the nice
        assert all(os.getpriority(os.PRIO_PROCESS, t) >= 10 for t in tids)
    finally:
        p.kill()


def scored(feed, meta, clip, t, n=1):
    d = {"video.clip": clip, "video.t_s": str(t), "detections": "[]", "scene": "[]"}
    (meta / f"{clip}~{t:07.2f}~{n}.json").write_text(json.dumps(d))
    feed.dir_mtime = None
    feed.last_walk = 0
    feed._scan()


def chip(feed, clip, t):
    bar = MiniFiBar(feed, sync_s=5.0)
    return bar._state(feed.view(clip, t), feed.agent, clip, t)[0]


def test_the_four_states(tmp_path, monkeypatch):
    monkeypatch.setattr(MiniFiFeed, "_agent_pid", lambda self: 4242)
    monkeypatch.setattr(MiniFiFeed, "_run", lambda self: None)
    feed, meta, frames, _ = make_feed(tmp_path)
    assert chip(feed, "c1", 10.0) == "QUEUED"              # nothing of this clip scored yet
    scored(feed, meta, "c1", 8.0)
    scored(feed, meta, "c1", 28.0, 2)                      # scored ahead of the picture: not counted yet
    assert chip(feed, "c1", 10.0) == "IN SYNC"             # 2 s behind
    assert chip(feed, "c1", 13.0) == "IN SYNC"             # 5 s: the step and a second
    assert chip(feed, "c1", 20.0) == "BEHIND 12s"
    assert chip(feed, "c1", 29.0) == "IN SYNC"
    assert chip(feed, "c2", 1.0) == "QUEUED"               # the next clip, nothing scored
    feed.agent["pid"] = None
    assert chip(feed, "c1", 10.0) == "AGENT DOWN"


def test_an_agent_that_takes_nothing_reads_down(tmp_path, monkeypatch):
    monkeypatch.setattr(MiniFiFeed, "_agent_pid", lambda self: os.getpid())
    monkeypatch.setattr(MiniFiFeed, "_run", lambda self: None)
    feed, meta, frames, _ = make_feed(tmp_path)
    old = frames / "c1~0004.00~120.jpg"
    old.write_bytes(b"x")
    t = time.time() - 60
    os.utime(old, (t, t))
    feed.t_start = time.time() - 60
    feed._agent_stats()
    assert feed.agent["stalled"]
    assert chip(feed, "c1", 10.0) == "AGENT DOWN"
    old.unlink()                                           # it took the frame: working again
    feed._agent_stats()
    assert not feed.agent["stalled"]
