import numpy as np
from scipy.signal import periodogram

from zvn.tol import CENTRES, minute_band_power, segment_band_power


def _reference(samples, fs):
    """Starter-notebook conversion, copied as a fixed oracle."""
    seg = int(2 * fs); minutes = samples.size // (30 * seg)
    segments = samples[: minutes * 30 * seg].reshape(-1, seg)
    f, psd = periodogram(segments, fs=fs, window="hann", detrend="constant", return_onesided=True, scaling="density", axis=1)
    out = np.full((len(segments), 25), np.nan); df = f[1] - f[0]
    for b, c in enumerate(CENTRES):
        lo, hi = c / 10**0.05, c * 10**0.05; m = (f >= lo) & (f < hi)
        if hi <= fs / 2 and m.any():
            out[:, b] = psd[:, m].sum(1) * df
    return out.reshape(minutes, 30, 25).mean(1)


def test_minute_matches_reference_and_segments_average_to_minutes():
    rng = np.random.default_rng(0); fs = 16000
    x = rng.normal(size=fs * 150 + 1234)                     # 2.5 min + tail
    m = minute_band_power(x, fs); seg = segment_band_power(x, fs)
    np.testing.assert_allclose(m, _reference(x, fs), rtol=1e-12, equal_nan=True)
    assert seg.shape == (75, 25)                              # every complete 2 s segment, incl. the partial minute
    np.testing.assert_allclose(seg[:60].reshape(2, 30, 25).mean(1), m, rtol=1e-12, equal_nan=True)
