"""End-to-end: real (tiny) video files through the command line."""
import json
import shutil
import subprocess

import pytest

from animal_vision.cli import main

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def make_video(path, seconds=1, fps=10):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=320x180:r={fps}:d={seconds}",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def probe_video(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    s = json.loads(out.stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_frames"]), s["r_frame_rate"]


@needs_ffmpeg
@pytest.mark.parametrize("animal", ["human", "dog", "brown_rat", "honey_bee"])
def test_run_every_animal_on_a_video(tmp_path, animal):
    src = make_video(tmp_path / "in.mp4")
    out = tmp_path / f"{animal}.mp4"
    rc = main(["run", str(src), "--animal", animal, "--hfov", "68", "--view", "crop", "--out", str(out)])
    assert rc == 0 and out.exists()
    w, h, n, _ = probe_video(out)
    assert n == 10                                            # every frame processed, none dropped
    # Linear-in-angle grid compresses a 68 deg perspective frame's edges:
    # expected width = 320 * (68 deg in rad) / (2 tan 34 deg) = 0.88 * 320, height about 0.95 * 180.
    assert 270 <= w <= 295 and 160 <= h <= 185


@needs_ffmpeg
def test_image_output_from_a_video_keeps_only_the_first_frame(tmp_path):
    src = make_video(tmp_path / "in.mp4")
    out = tmp_path / "first.png"
    assert main(["run", str(src), "--animal", "dog", "--hfov", "68", "--view", "full", "--max-frames", "1",
                 "--canvas-width", "600", "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"       # really a PNG, not H.264 with a .png name


@needs_ffmpeg
def test_playback_retimes_the_output_frame_rate(tmp_path):
    src = make_video(tmp_path / "in.mp4", fps=10)
    out = tmp_path / "slow.mp4"
    assert main(["run", str(src), "--animal", "dog", "--hfov", "68", "--view", "crop", "--playback",
                 "--out", str(out)]) == 0
    _, _, n, rate = probe_video(out)
    num, den = rate.split("/")
    assert n == 10 and float(num) / float(den) == pytest.approx(10 * 60 / 78, rel=0.02)


@needs_ffmpeg
def test_transition_video_has_the_expected_length_and_constant_size(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=2)
    out = tmp_path / "tr.mp4"
    rc = main(["transition", str(src), "--animals", "human,dog", "--hfov", "68", "--segment-s", "1",
               "--hold-s", "0.2", "--fps", "10", "--view", "full", "--canvas-width", "400", "--out", str(out)])
    assert rc == 0
    w, h, n, _ = probe_video(out)
    assert w == 400 and n == int((0.2 + 1 + 0.2) * 10)        # initial hold + segment + closing hold


@needs_ffmpeg
def test_transition_preview_limit_and_bee_endpoint(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=1)
    out = tmp_path / "tr.mp4"
    rc = main(["transition", str(src), "--animals", "brown_rat,honey_bee", "--hfov", "68", "--segment-s", "1",
               "--hold-s", "0.2", "--fps", "10", "--view", "crop", "--max-seconds", "0.8", "--out", str(out)])
    assert rc == 0 and probe_video(out)[2] == 8


def test_unknown_animal_is_a_clean_error(tmp_path, capsys):
    rc = main(["run", "whatever.mp4", "--animal", "unicorn", "--out", str(tmp_path / "x.mp4")])
    assert rc == 2
    assert "no profile 'unicorn'" in capsys.readouterr().err


@needs_ffmpeg
def test_descent_follows_keyframes_and_retimes_the_temporal_feature(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=4, fps=10)           # 40 frames, 4 s
    out = tmp_path / "descent.mp4"
    rc = main(["descent", str(src), "--animals", "human,dog,brown_rat", "--keyframes", "0.5,2.0,3.5",
               "--hfov", "68", "--stride", "1", "--view", "full", "--canvas-width", "400",
               "--no-labels", "--out", str(out)])
    assert rc == 0
    w, h, n, _ = probe_video(out)
    assert w == 400
    # the temporal feature slows the dog segment (0.77x) and speeds the rat segment (1.18x):
    # total length differs from 40 frames by a small amount, and is not wildly off
    assert 36 <= n <= 56


@needs_ffmpeg
def test_descent_without_retime_keeps_every_frame_once(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=2, fps=10)
    out = tmp_path / "descent.mp4"
    assert main(["descent", str(src), "--animals", "human,dog", "--hfov", "68", "--stride", "1",
                 "--view", "crop", "--no-retime", "--no-labels", "--out", str(out)]) == 0
    assert probe_video(out)[2] == 20


@needs_ffmpeg
def test_descent_labels_and_compare_do_not_change_the_frame_count(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=1, fps=10)
    plain = tmp_path / "a.mp4"
    fancy = tmp_path / "b.mp4"
    base = ["descent", str(src), "--animals", "human,dog", "--hfov", "68", "--stride", "1", "--view", "crop", "--no-retime"]
    assert main(base + ["--no-labels", "--out", str(plain)]) == 0
    assert main(base + ["--compare", "--out", str(fancy)]) == 0
    wa, ha, na, _ = probe_video(plain)
    wb, hb, nb, _ = probe_video(fancy)
    assert na == nb == 10 and wb > wa                                  # original added on the left


def test_descent_needs_keyframes_for_images(tmp_path, capsys):
    import cv2
    import numpy as np
    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.zeros((90, 160, 3), np.uint8))
    rc = main(["descent", str(img), "--hfov", "68", "--out", str(tmp_path / "x.mp4")])
    assert rc == 2 and "--keyframes is required" in capsys.readouterr().err
