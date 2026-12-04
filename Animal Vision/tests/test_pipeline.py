import math

import numpy as np
import pytest

from animal_vision.core.colorspace import srgb_to_linear, linear_to_srgb
from animal_vision.core.context import CameraProfile, ProcessingContext
from animal_vision.core.profiles import AnimalProfile, MissingParameter
from animal_vision.geometry.projection import build_canvas_maps
from animal_vision.io.video import frame_to_output
from animal_vision.presets import build_pipeline
from animal_vision.temporal.response import playback_speed

CAM = CameraProfile(hfov_deg=65, width=640, height=360)


def synthetic(h=360, w=640):
    img = np.zeros((h, w, 3), np.float32)
    img[:, : w // 3] = [0.8, 0.1, 0.1]
    img[:, w // 3: 2 * w // 3] = [0.1, 0.7, 0.1]
    img[:, 2 * w // 3:] = [0.1, 0.2, 0.8]
    return srgb_to_linear(img)


def run(name, disabled=(), **options):
    prof = AnimalProfile.load_builtin(name)
    ctx = ProcessingContext(prof, CAM, AnimalProfile.load_builtin("human"), options={"canvas_width_px": 1200, **options})
    pipe = build_pipeline()
    pipe.validate(ctx, disabled)
    return pipe.run(synthetic(), ctx, disabled), ctx


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 11, dtype=np.float32)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)


# -- projection ---------------------------------------------------------
def test_canvas_geometry():
    maps = build_canvas_maps(CAM, 125, 60, ppd=8.0)
    assert maps.valid.shape == (int(2 * 60 * 8), int(2 * 125 * 8))
    h, w = maps.valid.shape
    # centre ray lands at the source centre
    assert maps.map_x[h // 2, w // 2] == pytest.approx((CAM.width - 1) / 2, abs=1.5)
    assert maps.map_y[h // 2, w // 2] == pytest.approx((CAM.height - 1) / 2, abs=1.5)
    # observed azimuth span ~ camera hfov (at elevation ~0)
    row = maps.valid[h // 2]
    span = row.sum() / maps.ppd
    assert span == pytest.approx(CAM.hfov_deg, abs=1.0)
    # behind-the-head / outside-camera rays are unobserved, never invented
    assert not maps.valid[:, :5].any() and not maps.valid[:, -5:].any()


def test_fov_mask_boundaries_follow_the_animal():
    for name, total in [("human", 200), ("dog", 250), ("brown_rat", 295)]:
        frame, _ = run(name)
        assert frame.fov_az_half_deg == total / 2                      # the animal's full FOV
        assert frame.az_half_deg == pytest.approx(CAM.hfov_deg / 2)    # processed region = camera FOV
        assert frame.valid.shape[1] == pytest.approx(CAM.hfov_deg * frame.ppd, abs=1)


def test_processing_resolution_follows_acuity_but_never_exceeds_the_source():
    human, _ = run("human")
    dog, _ = run("dog")
    assert human.ppd == pytest.approx(CAM.center_ppd)                  # 64 CPD needs more than the source has
    assert dog.ppd <= CAM.center_ppd + 1e-6


def test_full_view_shows_blind_area_unobserved_area_and_image():
    from animal_vision.io.video import compose_full

    frame, _ = run("dog", canvas_width_px=1000)
    img = compose_full(frame)
    assert img.shape[1] == 1000
    h, w = img.shape[:2]
    centre = img[h // 2, w // 2]
    assert centre.max() > 40                                           # image content in the middle
    # inside the dog's FOV but outside the camera's: a black border
    ppd_c = w / (2 * frame.fov_az_half_deg)
    inside_fov = img[h // 2, int(w / 2 + 60 * ppd_c)]
    assert inside_fov.max() == 0


def test_full_view_canvas_can_be_larger_than_the_animal_fov():
    from animal_vision.io.video import compose_full

    frame, _ = run("human", canvas_width_px=1000)
    wide = compose_full(frame, canvas_az_half_deg=147.5, canvas_width_px=800)
    assert wide.shape[1] == 800
    h, w = wide.shape[:2]
    ppd_c = w / (2 * 147.5)
    # inside the human's +-100 deg but outside the camera: black border; beyond +-100 deg: blind-area grey
    assert wide[h // 2, int(w / 2 + 80 * ppd_c)].max() == 0
    assert wide[h // 2, int(w / 2 + 120 * ppd_c)].max() > 20


# -- end to end ---------------------------------------------------------
@pytest.mark.parametrize("name", ["human", "dog", "brown_rat"])
def test_all_profiles_run_and_are_finite(name):
    frame, ctx = run(name)
    assert frame.display.shape[:2] == frame.valid.shape
    assert np.isfinite(frame.display).all()
    assert frame.display[~frame.valid].max() <= 0.02      # overlay darkens unobserved area
    assert frame.valid.any()


def test_human_is_colour_identity():
    frame, _ = run("human", disabled=("overlay",))
    np.testing.assert_allclose(frame.display[frame.valid], frame.rgb[frame.valid], atol=1e-5)


def test_rat_reports_missing_uv():
    frame, ctx = run("brown_rat")
    assert frame.missing_channels == ["UV"]
    assert any("MISSING" in n for n in ctx.notes)


def test_modules_can_be_disabled_independently():
    f1, _ = run("dog", disabled=("acuity",))
    f2, _ = run("dog")
    assert f1.display.shape == f2.display.shape
    assert not np.allclose(f1.display, f2.display)         # acuity changes the image
    with pytest.raises(ValueError):
        build_pipeline().active(["no_such_module"])


def test_missing_total_fov_falls_back_to_camera_region():
    prof = AnimalProfile.load_builtin("dog")
    prof.data["geometry"]["total_horizontal_fov_deg"] = None
    ctx = ProcessingContext(prof, CAM, options={"canvas_width_px": 800})
    frame = build_pipeline().run(synthetic(), ctx)
    assert frame.az_half_deg == pytest.approx(CAM.hfov_deg / 2)
    assert any("FOV unknown" in n for n in ctx.notes)


def test_missing_required_parameter_is_a_clear_error():
    prof = AnimalProfile.load_builtin("dog")
    prof.data["spatial_vision"]["acuity_cpd"] = None
    ctx = ProcessingContext(prof, CAM)
    with pytest.raises(MissingParameter, match="acuity_cpd"):
        build_pipeline().validate(ctx)
    build_pipeline().validate(ctx, disabled=("acuity",))    # fine once disabled


def test_stage_export():
    frame, _ = run("dog", save_stages=True)
    assert {"01_region", "02_receptor_S", "02_receptor_L", "03_acuity_S", "80_display", "90_overlay"} <= set(frame.stages)
    assert all(img.dtype == np.uint8 and img.ndim == 3 for img in frame.stages.values())


def test_crop_view_matches_source_angular_scale():
    frame, _ = run("dog")
    out = frame_to_output(frame, CAM.center_ppd, "crop")
    assert out.shape[1] == pytest.approx(CAM.width, rel=0.15)


# -- temporal -----------------------------------------------------------
def test_playback_speeds_match_the_documents():
    human = AnimalProfile.load_builtin("human")
    assert playback_speed(human, human) == 1.0
    assert playback_speed(AnimalProfile.load_builtin("dog"), human) == pytest.approx(0.77, abs=0.005)
    assert playback_speed(AnimalProfile.load_builtin("brown_rat"), human) == pytest.approx(1.18, abs=0.005)


def test_playback_unknown_fff_is_none():
    dog = AnimalProfile.load_builtin("dog")
    dog.data["temporal_vision"]["flicker_fusion_hz"] = None
    assert playback_speed(dog, AnimalProfile.load_builtin("human")) is None
