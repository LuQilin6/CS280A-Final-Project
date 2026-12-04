import math

import numpy as np
import pytest

from animal_vision.core.context import CameraProfile, ProcessingContext
from animal_vision.core.colorspace import srgb_to_linear
from animal_vision.core.profiles import AnimalProfile
from animal_vision.presets import build_pipeline
from animal_vision.spatial.compound_eye import (
    FWHM_PER_SIGMA,
    acceptance_fwhm_deg,
    build_hex_grid,
    cell_borders,
)

CAM = CameraProfile(hfov_deg=68, width=640, height=360)


def test_acceptance_angle_derived_from_acuity_is_about_three_degrees():
    fwhm = acceptance_fwhm_deg(0.25, 0.1)
    assert fwhm == pytest.approx(3.2, abs=0.1)
    # and the Gaussian MTF at the acuity cutoff equals the criterion
    sigma = fwhm / FWHM_PER_SIGMA
    assert math.exp(-2 * math.pi ** 2 * sigma ** 2 * 0.25 ** 2) == pytest.approx(0.1, rel=1e-3)


def test_hex_lattice_density_and_spacing():
    d = 16.0
    grid = build_hex_grid(400, 600, d)
    # cell centres: the lattice has one cell per (sqrt(3)/2 * d^2) of area
    inner = (slice(60, 340), slice(60, 540))
    ids = np.unique(grid.cell_id[inner])
    area = 280 * 480
    expected = area / (math.sqrt(3) / 2 * d * d)
    assert len(ids) == pytest.approx(expected, rel=0.08)
    # nearest-neighbour spacing between distinct centres equals d
    cx = grid.sample_x[inner].ravel(); cy = grid.sample_y[inner].ravel()
    centres = np.unique(np.stack([cx, cy], axis=1).round(3), axis=0)
    pts = centres[(centres[:, 0] > 100) & (centres[:, 0] < 500) & (centres[:, 1] > 100) & (centres[:, 1] < 300)]
    from_first = np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])
    assert from_first[from_first > 1e-6].min() == pytest.approx(d, rel=0.01)


def test_every_pixel_maps_to_the_centre_of_its_own_cell():
    grid = build_hex_grid(120, 160, 12.0)
    # pixels with the same cell id share one sample position
    for cid in np.unique(grid.cell_id)[:50]:
        m = grid.cell_id == cid
        assert np.ptp(grid.sample_x[m]) < 1e-3 and np.ptp(grid.sample_y[m]) < 1e-3


def test_cell_borders_form_closed_boundaries():
    grid = build_hex_grid(100, 100, 14.0)
    edges = cell_borders(grid.cell_id)
    assert 0.02 < edges.mean() < 0.35


def _bee_frame(srgb_img, **options):
    prof = AnimalProfile.load_builtin("honey_bee")
    ctx = ProcessingContext(prof, CAM, AnimalProfile.load_builtin("human"), options=options)
    pipe = build_pipeline()
    pipe.validate(ctx)
    return pipe.run(srgb_to_linear(srgb_img), ctx), ctx


def test_bee_runs_without_total_fov_and_reports_what_is_missing():
    img = np.full((360, 640, 3), 0.5, dtype=np.float32)
    frame, ctx = _bee_frame(img)
    assert frame.az_half_deg == pytest.approx(CAM.hfov_deg / 2)
    notes = " ".join(ctx.notes)
    assert "total FOV unknown" in notes
    assert "MISSING" in notes and "NOT a claim of zero reflectance" in notes
    assert "handled by the compound-eye" in notes                      # acuity filter stepped aside
    assert "acceptance angle 3.2" in notes


def test_uniform_field_is_preserved_by_the_compound_eye():
    img = np.full((360, 640, 3), 0.5, dtype=np.float32)
    frame, _ = _bee_frame(img, process_ppd=20)
    inner = frame.valid.copy()
    inner[:30, :] = inner[-30:, :] = False
    inner[:, :30] = inner[:, -30:] = False
    g = frame.channels["G"][inner]
    b = frame.channels["B"][inner]
    assert np.ptp(g) < 0.02 and np.ptp(b) < 0.02
    # sRGB 0.5 grey is 0.214 in linear light; white-normalised receptors keep grey = 0.214
    assert g.mean() == pytest.approx(0.214, abs=0.01)
    assert b.mean() == pytest.approx(0.214, abs=0.01)


def test_hex_mode_is_piecewise_constant_per_cell_and_smooth_mode_is_not():
    rng = np.random.default_rng(1)
    img = rng.random((360, 640, 3)).astype(np.float32)
    hexf, _ = _bee_frame(img, compound_mode="hex", process_ppd=20)
    smooth, _ = _bee_frame(img, compound_mode="smooth", process_ppd=20)
    h, w = hexf.valid.shape
    grid = build_hex_grid(h, w, 0.8 * hexf.ppd)
    some = np.unique(grid.cell_id[h // 2 - 40: h // 2 + 40, w // 2 - 40: w // 2 + 40])[:10]
    for cid in some:
        m = (grid.cell_id == cid) & hexf.valid
        if m.any():
            assert np.ptp(hexf.channels["G"][m]) < 1e-6
    assert smooth.hex_edges is None and hexf.hex_edges is not None


def test_lattice_is_stable_across_frames():
    img = np.zeros((360, 640, 3), dtype=np.float32)
    img[:, 300:340] = 1.0
    f1, _ = _bee_frame(img, process_ppd=20)
    f2, _ = _bee_frame(img.copy(), process_ppd=20)
    np.testing.assert_array_equal(f1.channels["G"], f2.channels["G"])
    np.testing.assert_array_equal(f1.hex_edges, f2.hex_edges)


def test_camera_eye_animals_are_unaffected():
    img = np.full((360, 640, 3), 0.4, dtype=np.float32)
    prof = AnimalProfile.load_builtin("dog")
    ctx = ProcessingContext(prof, CAM)
    frame = build_pipeline().run(srgb_to_linear(img), ctx)
    assert frame.hex_edges is None
