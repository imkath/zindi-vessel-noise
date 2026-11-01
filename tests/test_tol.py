import numpy as np
import pytest

from zvn.tol import CENTRES, minute_band_power


def test_tone_energy_lands_in_its_band():
    fs = 32000
    t = np.arange(fs * 120) / fs
    amp = 0.5
    x = amp * np.sin(2 * np.pi * 1000.0 * t)
    p = minute_band_power(x, fs)
    band = int(np.argmin(np.abs(CENTRES - 1000.0)))
    assert p.shape == (2, 25)
    # mean square of a sine is amp**2 / 2; Hann leakage stays inside the band
    assert 10 * np.log10(p[:, band] / (amp**2 / 2)) == pytest.approx(0.0, abs=0.1)
    others = np.delete(p[0], band)
    assert np.all(others < p[0, band] * 1e-3)


def test_white_noise_band_power_scales_with_bandwidth():
    rng = np.random.default_rng(0)
    fs = 32000
    x = rng.standard_normal(fs * 60)
    p = minute_band_power(x, fs)[0]
    width = CENTRES * (10**0.05 - 10**-0.05)
    expected = width * 2.0 / fs  # one-sided PSD of unit-variance white noise is 2/fs
    assert np.allclose(10 * np.log10(p / expected), 0.0, atol=0.5)


def test_bands_above_nyquist_are_nan():
    fs = 12000
    x = np.random.default_rng(1).standard_normal(fs * 60)
    p = minute_band_power(x, fs)[0]
    assert np.isnan(p[CENTRES * 10**0.05 > fs / 2]).all()
    assert np.isfinite(p[CENTRES * 10**0.05 <= fs / 2]).all()
