import shutil
import subprocess

import numpy as np
import pytest

from animal_vision.io.decode import (
    hlg_inverse_oetf,
    hlg_rgb_to_linear709,
    iter_linear_frames,
    probe,
    soft_shoulder,
)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_hlg_oetf_known_points():
    assert hlg_inverse_oetf(np.array(0.0)) == 0.0
    assert hlg_inverse_oetf(np.array(0.5)) == pytest.approx(1 / 12, abs=1e-5)     # E'=0.5 -> E=1/12
    assert hlg_inverse_oetf(np.array(1.0)) == pytest.approx(1.0, abs=1e-3)
    assert hlg_inverse_oetf(np.array(0.75)) == pytest.approx(0.265, abs=0.003)    # reference white


def test_hlg_is_monotonic():
    x = np.linspace(0, 1, 200, dtype=np.float32)
    assert np.all(np.diff(hlg_inverse_oetf(x)) >= 0)


def test_hlg_reference_white_maps_to_about_one_and_grey_stays_grey():
    px = np.full((1, 1, 3), 0.75, dtype=np.float32)
    out = hlg_rgb_to_linear709(px)[0, 0]
    assert 0.9 <= out[0] <= 1.0
    assert np.allclose(out, out[0], atol=2e-3)          # BT.2020->709 matrix rows sum to ~1


def test_soft_shoulder_is_identity_below_the_knee_and_bounded_above():
    x = np.array([0.0, 0.5, 0.8, 1.5, 5.0], dtype=np.float32)
    y = soft_shoulder(x)
    np.testing.assert_allclose(y[:3], x[:3])
    assert y[3] < 1.0                       # compressed, not hard-clipped
    assert y[4] <= 1.0 and y[4] >= y[3]     # bounded and monotonic


@needs_ffmpeg
def test_probe_and_decode_a_small_sdr_video(tmp_path):
    path = tmp_path / "t.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=0x808080:s=64x48:d=0.5:r=10",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    info = probe(path, max_long_side=32)
    assert (info.width, info.height) == (32, 24)         # downscaled, even sizes
    assert info.transfer == "sdr" and not info.is_image
    frames = list(iter_linear_frames(path, info, max_frames=3, stride=2))
    assert len(frames) == 3
    assert frames[0].shape == (24, 32, 3) and frames[0].dtype == np.float32
    # mid-grey (sRGB 0.5) is ~0.21 in linear light
    assert frames[0].mean() == pytest.approx(0.21, abs=0.03)


@needs_ffmpeg
def test_rotation_metadata_swaps_dimensions(tmp_path):
    src = tmp_path / "a.mp4"
    rot = tmp_path / "b.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x32:d=0.3:r=10",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-c", "copy", "-metadata:s:v:0", "rotate=90",
                    str(rot)], check=True)
    info = probe(rot, max_long_side=None)
    if info.rotation:                                     # container kept the rotation tag
        assert (info.width, info.height) == (32, 64)


# -- exposure ------------------------------------------------------------
def test_exposure_gain_is_in_stops_in_the_linear_region():
    sig = np.full((1, 1, 3), 0.4, dtype=np.float32)          # well below the shoulder
    base = hlg_rgb_to_linear709(sig, 0.0)[0, 0, 0]
    darker = hlg_rgb_to_linear709(sig, -1.0)[0, 0, 0]
    assert darker == pytest.approx(base / 2, rel=1e-3)


def test_exposure_never_pushes_output_above_one():
    sig = np.ones((2, 2, 3), dtype=np.float32)
    assert hlg_rgb_to_linear709(sig, 2.0).max() <= 1.0


def test_auto_exposure_puts_the_95th_percentile_at_the_target(monkeypatch):
    from animal_vision.io import decode
    from animal_vision.io.decode import SourceInfo, estimate_auto_exposure_ev

    # HLG signal 0.75 is reference white -> luminance ~1.0 -> gain log2(0.8/1.0)
    frames = [np.full((8, 8, 3), 0.75, dtype=np.float32)] * 3
    monkeypatch.setattr(decode, "_iter_signal_frames", lambda *a, **k: iter(frames))
    info = SourceInfo(8, 8, 30.0, 30, False, "hlg")
    ev = estimate_auto_exposure_ev("ignored.mov", info)
    assert ev == pytest.approx(np.log2(0.8 / 1.0), abs=0.05)


def test_auto_exposure_is_clamped(monkeypatch):
    from animal_vision.io import decode
    from animal_vision.io.decode import SourceInfo, estimate_auto_exposure_ev

    very_bright = [np.ones((8, 8, 3), dtype=np.float32)] * 2      # E=1 -> ~3.8x reference white
    monkeypatch.setattr(decode, "_iter_signal_frames", lambda *a, **k: iter(very_bright))
    ev = estimate_auto_exposure_ev("x.mov", SourceInfo(8, 8, 30.0, 10, False, "hlg"), ev_range=(-1.0, 0.5))
    assert ev == -1.0                                              # clamped, not -1.9
