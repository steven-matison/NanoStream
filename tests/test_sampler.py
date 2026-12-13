import os
import time

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from dashcam_walker import HUD_MASKS  # noqa: E402
from sampler import Sampler, frame_name, parse_name  # noqa: E402

FPS, FRAMES = 10, 80          # an 8 s clip


def write_clip(path):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (160, 90))
    if not w.isOpened():
        pytest.skip("this OpenCV cannot write mp4")
    for _ in range(FRAMES):
        w.write(np.full((90, 160, 3), 200, np.uint8))
    w.release()
    return str(path)


def frames_in(d):
    return sorted(n for n in os.listdir(d) if n.endswith(".jpg"))


def wait_for(cond, timeout=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def clips(tmp_path):
    return [write_clip(tmp_path / "250120_131206_00012_.mp4"), write_clip(tmp_path / "250120_132206_00013_.mp4")]


def test_names_round_trip():
    n = frame_name("250120_131206_00012_", 124.0, 3785)
    assert n == "250120_131206_00012_@0124.00@3785.jpg"
    assert parse_name(n) == ("250120_131206_00012_", 124.0, 3785)
    assert parse_name("/dev/shm/x/a@b@0003.50@12.jpg") == ("a@b", 3.5, 12)


def test_one_frame_per_step_masked_and_named(tmp_path, clips):
    out = tmp_path / "frames"
    s = Sampler(str(out), print, fps=1.0, lead=100, window=50, zones=HUD_MASKS["pdr"])
    s.follow([clips[0]], 0, 0.0, 8.0)
    assert wait_for(lambda: len(frames_in(out)) == 8)
    s.stop()
    got = [parse_name(n) for n in frames_in(out)]
    assert [t for _, t, _ in got] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert [n for _, _, n in got] == [0, 10, 20, 30, 40, 50, 60, 70]
    assert {c for c, _, _ in got} == {"250120_131206_00012_"}
    img = cv2.imread(str(out / frames_in(out)[0]))
    assert img[5, 10].max() < 40            # the speed readout, top left: masked
    assert img[45, 80].min() > 160          # the road: untouched
    assert not [n for n in os.listdir(out) if n.endswith(".part")]


def test_the_window_is_bounded_and_drops_the_oldest(tmp_path, clips):
    out = tmp_path / "frames"
    s = Sampler(str(out), print, fps=1.0, lead=100, window=3)
    s.follow([clips[0]], 0, 0.0, 8.0)
    assert wait_for(lambda: s.written == 8)
    s.stop()
    assert [parse_name(n)[1] for n in frames_in(out)] == [5.0, 6.0, 7.0]
    assert s.dropped == 5


def test_it_stays_lead_seconds_ahead_and_skips_what_is_on_screen(tmp_path, clips):
    out = tmp_path / "frames"
    s = Sampler(str(out), print, fps=1.0, lead=2.5, window=50)
    s.follow([clips[0]], 0, 0.0, 8.0)
    assert wait_for(lambda: len(frames_in(out)) == 3)
    time.sleep(0.5)
    assert [parse_name(n)[1] for n in frames_in(out)] == [0.0, 1.0, 2.0]     # held at the lead
    for name in frames_in(out):
        os.remove(out / name)                                             # the agent took them
    s.follow([clips[0]], 0, 3.5, 8.0)                                     # the picture moves on
    assert wait_for(lambda: len(frames_in(out)) == 3)
    s.stop()
    assert [parse_name(n)[1] for n in frames_in(out)] == [4.0, 5.0, 6.0]


def test_it_crosses_into_the_next_clip_ahead_of_the_picture(tmp_path, clips):
    out = tmp_path / "frames"
    s = Sampler(str(out), print, fps=1.0, lead=4.5, window=50)
    s.follow(clips, 0, 6.0, 8.0)                                          # 2 s left in clip 1
    assert wait_for(lambda: any(n.startswith("250120_132206_00013_") for n in frames_in(out)))
    assert wait_for(lambda: len([n for n in frames_in(out) if n.startswith("250120_132206")]) == 3)
    time.sleep(0.5)
    s.stop()
    second = [parse_name(n)[1] for n in frames_in(out) if n.startswith("250120_132206")]
    assert second == [0.0, 1.0, 2.0]                                      # 2 s left + 2.5 s = the 4.5 s lead
    first = [parse_name(n)[1] for n in frames_in(out) if n.startswith("250120_131206")]
    assert first == [6.0, 7.0]                                            # nothing behind the picture


def test_stale_frames_from_an_earlier_run_are_cleared(tmp_path):
    out = tmp_path / "frames"
    out.mkdir()
    (out / "old@0001.00@1.jpg").write_bytes(b"x")
    (out / "old@0002.00@2.jpg.part").write_bytes(b"x")
    s = Sampler(str(out), print)
    s.stop()
    assert os.listdir(out) == []
