import numpy as np

from animal_vision.core.context import CameraProfile, ProcessingContext
from animal_vision.core.profiles import AnimalProfile
from animal_vision.core.context import VisionFrame
from animal_vision.spectral.color import DisplayMapping, ReceptorResponse
from animal_vision.spectral.receptors import WAVELENGTHS, govardovskii_a1, receptor_matrix
from animal_vision.spectral.uv import estimate_uv


def test_nomogram_peaks_at_lambda_max():
    for peak in (431, 509, 555):
        s = govardovskii_a1(WAVELENGTHS, peak)
        assert abs(WAVELENGTHS[np.argmax(s)] - peak) <= 4
        assert 0.95 <= s.max() <= 1.1


def test_white_gives_unit_response_and_uv_rows_are_nan():
    m = receptor_matrix([358, 509])
    assert np.all(np.isnan(m[0]))
    assert np.isclose(m[1].sum(), 1.0, atol=1e-5)
    m2 = receptor_matrix([431, 555])
    np.testing.assert_allclose(m2.sum(axis=1), 1.0, atol=1e-5)


def _run_color(profile_name, rgb_pixels, uv_method="missing"):
    prof = AnimalProfile.load_builtin(profile_name)
    ctx = ProcessingContext(prof, CameraProfile(60, 2, 2), options={"uv_method": uv_method})
    rgb = np.array(rgb_pixels, dtype=np.float32).reshape(1, -1, 3)
    f = VisionFrame(source=rgb)
    f.rgb, f.valid, f.ppd = rgb, np.ones(rgb.shape[:2], bool), 10.0
    f = ReceptorResponse()(f, ctx)
    f = DisplayMapping()(f, ctx)
    return f, ctx


def test_dog_keeps_grey_grey():
    f, _ = _run_color("dog", [[0.5, 0.5, 0.5], [1, 1, 1], [0.1, 0.1, 0.1]])
    d = f.display[0]
    np.testing.assert_allclose(d[:, 0], d[:, 2], atol=1e-4)
    np.testing.assert_allclose(d[:, 0], [0.5, 1, 0.1], atol=1e-4)


def test_dog_red_and_green_land_on_the_same_blue_yellow_plane():
    # Display basis is S->blue, L->yellow(R=G): any colour with no S response has R == G.
    f, _ = _run_color("dog", [[1, 0, 0], [0, 1, 0]])
    red, green = f.display[0]
    assert red[0] == red[1] and green[0] == green[1]          # both on the yellow axis
    assert red[0] < green[0]                                   # red is darker/duller than green
    assert red[2] < 0.1 and green[2] < 0.15                    # little blue either way


def test_dog_blue_stays_blue():
    f, _ = _run_color("dog", [[0, 0, 1]])
    r, g, b = f.display[0, 0]
    assert b > r and b > g


def test_rat_without_uv_is_greyscale_and_flagged():
    f, ctx = _run_color("brown_rat", [[1, 0, 0], [0, 1, 0], [0.3, 0.6, 0.2]])
    assert f.missing_channels == ["UV"]
    d = f.display[0]
    np.testing.assert_allclose(d[:, 0], d[:, 1], atol=1e-6)
    np.testing.assert_allclose(d[:, 1], d[:, 2], atol=1e-6)
    assert any("MISSING" in n for n in ctx.notes)


def test_rat_with_color_prior_uv_has_both_channels():
    f, ctx = _run_color("brown_rat", [[0.2, 0.5, 0.9], [0.1, 0.6, 0.1]], uv_method="color_prior")
    assert f.missing_channels == []
    assert set(f.channels) == {"UV", "M"}
    assert any("ARTISTIC" in n for n in ctx.notes)


def test_uv_missing_is_none_not_zero():
    est = estimate_uv(np.ones((4, 4, 3), np.float32), "missing")
    assert est.uv is None
