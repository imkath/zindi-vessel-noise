import numpy as np

from zvn.hmd import band_power_from_psd
from zvn.tol import CENTRES


def test_flat_psd_band_power_equals_bandwidth():
    # hybrid grid: 1 Hz bins up to 455 Hz, millidecade bins above
    low = np.arange(0, 455.0)
    high = 455.0 * 10 ** (0.001 * np.arange(1, 1800))
    freq = np.concatenate([low, high[high < 24000]])
    psd = np.zeros((2, len(freq)))                                  # 0 dB re 1 uPa^2/Hz everywhere
    db = band_power_from_psd(freq, psd)
    expected = 10 * np.log10(CENTRES * (10**0.05 - 10**-0.05))
    # with 1 Hz bins (below 455 Hz) a band of width W can gain or lose about one bin at its edges:
    # tolerance = 10*log10(1 + 1.5/W); millidecade bins above 455 Hz are fine enough for 0.05 dB
    width = CENTRES * (10**0.05 - 10**-0.05)
    tol = np.where(CENTRES < 455, 10 * np.log10(1 + 1.5 / width), 0.05)
    assert np.all(np.abs(db[0] - expected) <= tol)
