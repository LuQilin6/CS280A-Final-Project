import pytest

from animal_vision.core.cameras import camera_from_config, hfov_for_frame, load_camera_config


def test_landscape_frame_horizontal_fov_equals_long_side_fov():
    assert hfov_for_frame(68, 2160, 1214) == pytest.approx(68)


def test_portrait_frame_horizontal_fov_is_narrower():
    assert hfov_for_frame(65, 1080, 1920) == pytest.approx(39.4, abs=0.2)


def test_camera_configs_load_and_are_marked_uncalibrated():
    for name, expected in [("iphone17pro_24mm", 68), ("iphone17pro_13mm", 103)]:
        cam, note = camera_from_config(name, 2160, 1214)
        assert cam.hfov_deg == pytest.approx(expected)
        assert "not calibrated" in note
        assert load_camera_config(name)["provenance"]["hfov_deg"]["kind"] == "assumed"


def test_unknown_camera_lists_the_options():
    with pytest.raises(FileNotFoundError, match="iphone17pro_24mm"):
        load_camera_config("nope")
