"""Photoreceptor spectral sensitivities and the RGB -> receptor matrix.

Model
-----
Receptor i responds with  Q_i = integral L(l) S_i(l) dl.
An RGB pixel is a mixture of three display primaries with spectra P_j(l):
L(l) = sum_j rgb_j P_j(l)   =>   Q_i = sum_j M_ij rgb_j,  M_ij = integral S_i P_j dl.

Assumptions (all approximations, none measured):
  * S_i comes from the Govardovskii et al. (2000) A1 visual-pigment template,
    built from the peak wavelength alone (formula written from memory; verify
    against the paper before citing). Lens/ocular-media transmission is ignored.
  * Primaries are Gaussians (R 610/25, G 540/30, B 460/22 nm). Real camera and
    display spectra are unknown.
  * Each row is normalised so that white (1,1,1) gives Q_i = 1 ("white
    balance"), which keeps greys grey.
  * Receptors with a peak < 400 nm (UV) cannot be computed from RGB at all;
    their rows are NaN and the UV module must supply the channel.
"""
from __future__ import annotations

import numpy as np

WAVELENGTHS = np.arange(300.0, 701.0, 1.0)
UV_CUTOFF_NM = 400.0

PRIMARIES_NM = {"R": (610.0, 25.0), "G": (540.0, 30.0), "B": (460.0, 22.0)}


def govardovskii_a1(wavelength_nm: np.ndarray, peak_nm: float) -> np.ndarray:
    """Normalised A1-pigment sensitivity (alpha + beta band), ~1 at the peak."""
    wl = np.asarray(wavelength_nm, dtype=np.float64)
    x = peak_nm / wl
    a = 0.8795 + 0.0459 * np.exp(-((peak_nm - 300.0) ** 2) / 11940.0)
    A, B, C, D = 69.7, 28.0, -14.9, 0.674
    b, c = 0.922, 1.104
    alpha = 1.0 / (np.exp(A * (a - x)) + np.exp(B * (b - x)) + np.exp(C * (c - x)) + D)
    beta_peak = 189.0 + 0.315 * peak_nm
    beta_width = -40.5 + 0.195 * peak_nm
    beta = 0.26 * np.exp(-(((wl - beta_peak) / beta_width) ** 2))
    return alpha + beta


def primary_spectra(wavelengths: np.ndarray = WAVELENGTHS) -> np.ndarray:
    """(3, n_wavelengths) Gaussian approximations of the R, G, B primaries."""
    return np.stack(
        [np.exp(-0.5 * ((wavelengths - mu) / sd) ** 2) for mu, sd in PRIMARIES_NM.values()]
    )


def receptor_matrix(peaks_nm: list[float]) -> np.ndarray:
    """(n_receptors, 3) matrix M with Q = M @ rgb_linear. UV rows are NaN."""
    prim = primary_spectra()
    rows = []
    for peak in peaks_nm:
        if peak < UV_CUTOFF_NM:
            rows.append(np.full(3, np.nan))
            continue
        sens = govardovskii_a1(WAVELENGTHS, peak)
        row = prim @ sens                      # integral of S_i * P_j (1 nm steps)
        rows.append(row / row.sum())           # white (1,1,1) -> Q = 1
    return np.array(rows, dtype=np.float32)
