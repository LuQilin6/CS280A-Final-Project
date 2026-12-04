import math

import numpy as np
import pytest

from animal_vision.core.colorspace import srgb_to_linear
from animal_vision.core.context import CameraProfile, ProcessingContext
from animal_vision.core.profiles import AnimalProfile
from animal_vision.presets import build_pipeline
from animal_vision.transitions.interpolation import ease, lerp, log_lerp
from animal_vision.transitions.render import TransitionRenderer, applicable_features, band_ratio
from animal_vision.transitions.timeline import FEATURES, TransitionConfig, moment_at

CAM = CameraProfile(hfov_deg=68, width=1920, height=1080)     # ~24.9 px/deg: Nyquist 12.4 CPD, above dog's 8.3
PROFILES = {n: AnimalProfile.load_builtin(n) for n in ("human", "dog", "brown_rat", "honey_bee")}
ZERO = {f: 0.0 for f in FEATURES}
ONE = {f: 1.0 for f in FEATURES}


# -- interpolation -------------------------------------------------------
@pytest.mark.parametrize("kind", ["linear", "smoothstep", "cosine"])
def test_easing_endpoints_and_monotonic(kind):
    assert ease(0, kind) == 0 and ease(1, kind) == pytest.approx(1)
    xs = [ease(t / 50, kind) for t in range(51)]
    assert all(b >= a for a, b in zip(xs, xs[1:]))
    assert ease(-3, kind) == 0 and ease(7, kind) == pytest.approx(1)


def test_lerp_endpoints_and_unknowns():
    assert lerp(10, 20, 0) == 10 and lerp(10, 20, 1) == 20 and lerp(10, 20, 0.25) == 12.5
    assert lerp(None, 20, 0.3) == 20 and lerp(10, None, 0.3) == 10 and lerp(None, None, 0.3) is None


def test_log_lerp_midpoint_is_geometric_mean():
    assert log_lerp(64, 1, 0.5) == pytest.approx(8.0)
    assert log_lerp(64, 0.25, 0) == pytest.approx(64) and log_lerp(64, 0.25, 1) == pytest.approx(0.25)


# -- timeline ------------------------------------------------------------
def test_timeline_duration_and_endpoints():
    cfg = TransitionConfig(["human", "dog", "brown_rat"], segment_s=6, hold_s=1.5)
    assert cfg.duration_s == pytest.approx(1.5 + 2 * 7.5)
    start = moment_at(cfg, 0.0)
    assert start.source == "human" and all(v == 0 for v in start.progress.values())
    end = moment_at(cfg, cfg.duration_s)
    assert end.target == "brown_rat" and all(v == 1 for v in end.progress.values())


def test_sequential_mode_changes_one_feature_at_a_time_and_keeps_earlier_ones():
    cfg = TransitionConfig(["human", "dog"], segment_s=6, hold_s=1, mode="sequential", easing="linear")
    all_feats = lambda a, b: FEATURES
    # 6 features over 6 s -> feature i is active during [1+i, 2+i) s after the initial hold
    m = moment_at(cfg, 1 + 2.5, all_feats)           # inside the third stage (acuity)
    assert m.active_feature == FEATURES[2]
    assert m.progress["color"] == 1 and m.progress["fov"] == 1                 # earlier ones retained
    assert 0 < m.progress["acuity"] < 1
    assert m.progress["regional"] == 0 and m.progress["temporal"] == 0         # later ones not started


def test_sequential_mode_skips_features_that_do_not_change():
    cfg = TransitionConfig(["human", "dog"], segment_s=4, hold_s=1, mode="sequential", easing="linear")
    only = lambda a, b: ("color", "acuity")
    m = moment_at(cfg, 1 + 1.0, only)                # 2 stages x 2 s: still in colour
    assert m.active_feature == "color" and m.progress["fov"] == 0
    m = moment_at(cfg, 1 + 3.0, only)
    assert m.active_feature == "acuity" and m.progress["color"] == 1


def test_simultaneous_mode_moves_everything_together():
    cfg = TransitionConfig(["human", "dog"], segment_s=4, hold_s=1, mode="simultaneous", easing="linear")
    m = moment_at(cfg, 1 + 2.0)
    assert all(v == pytest.approx(0.5) for v in m.progress.values())


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        TransitionConfig(["dog"])
    with pytest.raises(ValueError):
        TransitionConfig(["human", "dog"], mode="weird")
    with pytest.raises(ValueError):
        TransitionConfig(["human", "dog"], features=("colour",))


# -- renderer ------------------------------------------------------------
def make_renderer():
    return TransitionRenderer(PROFILES, CAM, PROFILES["human"])


def synthetic():
    rng = np.random.default_rng(3)
    img = np.zeros((1080, 1920, 3), np.float32)
    img[:, :640] = [0.8, 0.1, 0.1]
    img[:, 640:1280] = [0.1, 0.7, 0.1]
    img[:, 1280:] = [0.1, 0.2, 0.8]
    img += 0.05 * rng.random(img.shape).astype(np.float32)
    return srgb_to_linear(np.clip(img, 0, 1))


def direct(name, src):
    prof = PROFILES[name]
    ctx = ProcessingContext(prof, CAM, PROFILES["human"], options={"process_ppd": CAM.center_ppd})
    return build_pipeline().run(src, ctx)


def test_applicable_features_between_real_animals():
    assert set(applicable_features(PROFILES["human"], PROFILES["dog"])) == {"color", "fov", "acuity", "regional", "temporal"}
    assert "eye" in applicable_features(PROFILES["brown_rat"], PROFILES["honey_bee"])
    assert applicable_features(PROFILES["dog"], PROFILES["dog"]) == []
    assert band_ratio(PROFILES["dog"]) == pytest.approx(0.5) and band_ratio(PROFILES["human"]) == 1.0


def test_transition_start_equals_the_source_animal_and_end_equals_the_target():
    src = synthetic()
    r = make_renderer()
    start = r.render(src, "dog", "brown_rat", ZERO)
    end = r.render(src, "dog", "brown_rat", ONE)
    d_dog, d_rat = direct("dog", src), direct("brown_rat", src)
    np.testing.assert_allclose(start.display, d_dog.display, atol=1e-4)
    np.testing.assert_allclose(end.display, d_rat.display, atol=1e-4)
    assert start.fov_az_half_deg == 125 and end.fov_az_half_deg == pytest.approx(147.5)


def test_colour_blend_is_linear_between_the_two_receptor_models():
    src = synthetic()
    r = make_renderer()
    c0 = r.render(src, "human", "dog", {**ZERO, "color": 0.0}).display
    c1 = r.render(src, "human", "dog", {**ZERO, "color": 1.0}).display
    mid = r.render(src, "human", "dog", {**ZERO, "color": 0.5}).display
    np.testing.assert_allclose(mid, 0.5 * c0 + 0.5 * c1, atol=1e-4)
    assert not np.allclose(c0, c1)                                  # the colour model really differs


def test_acuity_progress_blurs_progressively_and_is_capped_at_the_source_limit():
    src = synthetic()
    r = make_renderer()
    sp0 = r.spatial_params("human", "brown_rat", {**ZERO, "acuity": 0.0})
    sp1 = r.spatial_params("human", "brown_rat", {**ZERO, "acuity": 1.0})
    assert sp0["acuity"] == pytest.approx(r.src_nyquist)            # 64 CPD capped to what the footage can show
    assert sp1["acuity"] == pytest.approx(1.5)
    sharp = r.render(src, "human", "brown_rat", {**ZERO, "acuity": 0.0}).display
    soft = r.render(src, "human", "brown_rat", {**ZERO, "acuity": 1.0}).display
    gx = lambda a: np.abs(np.diff(a[..., 0], axis=1)).mean()
    assert gx(soft) < gx(sharp)


def test_fov_progress_changes_the_field_of_view_only():
    src = synthetic()
    r = make_renderer()
    a = r.render(src, "human", "brown_rat", {**ZERO, "fov": 0.0})
    b = r.render(src, "human", "brown_rat", {**ZERO, "fov": 1.0})
    assert a.fov_az_half_deg == 100 and b.fov_az_half_deg == pytest.approx(147.5)
    np.testing.assert_allclose(a.display, b.display, atol=1e-5)    # observed pixels unchanged: FOV is not observable in them


def test_rat_to_bee_blends_camera_eye_and_compound_eye():
    src = synthetic()
    r = make_renderer()
    cam_eye = r.render(src, "brown_rat", "honey_bee", {**ZERO, "eye": 0.0})
    mid = r.render(src, "brown_rat", "honey_bee", {**ZERO, "eye": 0.5})
    comp = r.render(src, "brown_rat", "honey_bee", {**ZERO, "eye": 1.0})
    assert not np.allclose(cam_eye.display, comp.display)
    assert r.notes and any("compound eye" in n for n in r.notes)
    both = (np.abs(mid.display - cam_eye.display).mean(), np.abs(mid.display - comp.display).mean())
    assert all(x > 0 for x in both)


def test_playback_speed_progress():
    r = make_renderer()
    assert r.spatial_params("human", "dog", {**ZERO})["speed"] == pytest.approx(1.0)
    assert r.spatial_params("human", "dog", {**ZERO, "temporal": 1.0})["speed"] == pytest.approx(60 / 78)
    assert r.spatial_params("dog", "honey_bee", {**ZERO, "temporal": 1.0})["speed"] == pytest.approx(60 / 220)


# -- keyframe (descent) timeline -------------------------------------------
from animal_vision.transitions.timeline import KeyframeTimeline        # noqa: E402


def make_descent(**kw):
    return KeyframeTimeline(["human", "dog", "brown_rat"], [3.0, 15.0, 21.0], easing="linear", **kw)


def test_keyframes_hold_before_the_first_and_after_the_last():
    tl = make_descent()
    before = tl.moment_at(1.0)
    assert before.source == "human" and all(v == 0 for v in before.progress.values())
    after = tl.moment_at(30.0)
    assert after.target == "brown_rat" and all(v == 1 for v in after.progress.values())


def test_each_animal_state_is_fully_reached_at_its_keyframe():
    tl = make_descent()
    feats = lambda a, b: FEATURES
    just_before_dog = tl.moment_at(15.0 - 1e-6, feats)
    assert all(v == pytest.approx(1.0, abs=1e-3) for v in just_before_dog.progress.values())
    at_dog = tl.moment_at(15.0, feats)                        # start of the dog -> rat segment
    assert at_dog.source == "dog" and all(v == 0 for v in at_dog.progress.values())


def test_features_change_one_at_a_time_during_the_descent_segment():
    tl = make_descent()
    feats = lambda a, b: ("color", "fov", "acuity", "regional", "temporal")      # 5 stages over 12 s
    # human -> dog spans 3..15 s, each stage 2.4 s. At t = 3 + 2.4*2.5 the third stage (acuity) is half done
    m = tl.moment_at(3.0 + 2.4 * 2.5, feats)
    assert m.active_feature == "acuity"
    assert m.progress["color"] == 1 and m.progress["fov"] == 1
    assert m.progress["acuity"] == pytest.approx(0.5, abs=1e-6)
    assert m.progress["regional"] == 0 and m.progress["temporal"] == 0
    # at most one feature is strictly between 0 and 1 at any moment
    for t in np.linspace(3.0, 21.0, 200):
        mid = tl.moment_at(float(t), feats).progress
        assert sum(1 for f in FEATURES if 0 < mid[f] < 1) <= 1


def test_keyframes_skip_features_that_do_not_change_between_the_two_animals():
    tl = make_descent()
    real = lambda a, b: applicable_features(PROFILES[a], PROFILES[b])
    assert "regional" not in real("dog", "brown_rat")          # both have the same band ratio
    seen = {tl.moment_at(float(t), real).active_feature for t in np.linspace(15.0, 21.0, 300)}
    assert "regional" not in seen and {"color", "fov", "acuity", "temporal"} <= seen


def test_bad_keyframes_are_rejected():
    with pytest.raises(ValueError):
        KeyframeTimeline(["human", "dog"], [5.0])                         # wrong count
    with pytest.raises(ValueError):
        KeyframeTimeline(["human", "dog", "brown_rat"], [3.0, 3.0, 9.0])  # not increasing
    with pytest.raises(ValueError):
        KeyframeTimeline(["human", "dog"], [1.0, 2.0], mode="weird")


def test_labels_report_the_real_acuity_and_flag_source_limits():
    r = make_renderer()
    human = " ".join(r.labels("human", "dog", ZERO, None))
    assert "64.0 CPD" in human and "source-limited" in human          # 64 CPD is far above what the footage resolves
    dog = " ".join(r.labels("dog", "brown_rat", ZERO, None))
    assert "8.3 CPD" in dog and "source-limited" not in dog           # 8.3 < the test camera's 12.4 CPD limit


def test_per_frame_notes_are_deduplicated():
    src = synthetic()
    r = make_renderer()
    for a in np.linspace(0, 1, 12):
        r.render(src, "dog", "brown_rat", {**ZERO, "acuity": float(a)})
    acuity_notes = [n for n in r.notes if n.startswith("acuity:")]
    assert len(acuity_notes) <= 2
