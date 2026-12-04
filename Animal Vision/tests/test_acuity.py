import math

import numpy as np
import pytest

from animal_vision.spatial.acuity import (
    apply_variable_blur,
    cutoff_map,
    sigma_deg_from_cutoff,
)

PPD = 20.0  # canvas pixels per degree -> Nyquist 10 CPD


def grating(cpd, h=64, w=1024):
    x = (np.arange(w) + 0.5) / PPD
    row = 0.5 + 0.4 * np.sin(2 * math.pi * cpd * x)
    return np.tile(row.astype(np.float32), (h, 1))


def amplitude(img):
    mid = img[img.shape[0] // 2, 200:-200]          # avoid edge effects
    return (mid.max() - mid.min()) / 2


def test_sigma_formula_gives_the_mtf_criterion_at_the_cutoff():
    cutoff, m = 3.0, 0.1
    sigma = sigma_deg_from_cutoff(cutoff, m)
    mtf = math.exp(-2 * math.pi ** 2 * sigma ** 2 * cutoff ** 2)
    assert mtf == pytest.approx(m, rel=1e-6)


def test_blur_attenuates_cutoff_frequency_to_about_the_criterion():
    cutoff = 3.0
    valid = np.ones((64, 1024), bool)
    sigma_px = sigma_deg_from_cutoff(cutoff, 0.1) * PPD
    for freq, lo, hi in [(0.5, 0.93, 1.02), (cutoff, 0.07, 0.14), (6.0, 0.0, 0.01)]:
        img = grating(freq)
        out, = apply_variable_blur([img], valid, np.full((64, 1), sigma_px))
        ratio = amplitude(out) / amplitude(img)
        assert lo <= ratio <= hi, f"{freq} CPD ratio {ratio:.3f}"


def test_uniform_field_is_preserved():
    valid = np.ones((32, 128), bool)
    out, = apply_variable_blur([np.full((32, 128), 0.37, np.float32)], valid, np.full((32, 1), 3.0))
    np.testing.assert_allclose(out, 0.37, atol=1e-4)


def test_invalid_pixels_do_not_bleed_black_into_valid_ones():
    valid = np.zeros((32, 128), bool)
    valid[:, 40:] = True
    img = np.where(valid, 0.8, 0.0).astype(np.float32)
    out, = apply_variable_blur([img], valid, np.full((32, 1), 4.0))
    np.testing.assert_allclose(out[:, 40:], 0.8, atol=1e-3)
    assert out[:, :40].max() == 0.0


def test_horizontal_band_is_sharpest_at_the_horizon():
    c = cutoff_map(200, PPD, 8.3, "horizontal_band", {"peripheral_acuity_cpd": 4.15, "band_sigma_deg": 10})
    assert c.shape == (200, 1)
    assert c[100, 0] == pytest.approx(8.3, rel=1e-2)       # centre row ~ elevation 0
    assert c[0, 0] < c[100, 0] and c[-1, 0] < c[100, 0]
    assert c.min() >= 4.15


def test_band_needs_its_parameters():
    with pytest.raises(ValueError):
        cutoff_map(10, PPD, 8.3, "horizontal_band", None)


def test_unimplemented_distribution_is_explicit():
    with pytest.raises(NotImplementedError):
        cutoff_map(10, PPD, 64, "fovea", None)
