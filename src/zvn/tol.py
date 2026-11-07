"""Minute-level deci-decade band power, matching the challenge representation.

Reimplements the reference conversion published in the challenge starter
notebook: non-overlapping 2 s segments, mean removed, one-sided Hann
periodogram, band power = PSD summed inside f_c * 10**(+-0.05) times df,
then the linear mean of the 30 segments of each complete minute.
"""
import numpy as np
from scipy.signal import periodogram

CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))  # 31.6 Hz .. 7943.3 Hz
BAND_NAMES = [f"TOL_{c:.1f}".replace(".0", "") if c >= 100 else f"TOL_{c:.1f}" for c in CENTRES]


def segment_band_power(samples, sample_rate_hz):
    """One-channel audio -> band power of every complete 2 s segment, shape (segments, 25).

    Same maths as the reference conversion before the per-minute average; 30 consecutive
    segments averaged in linear units give one minute of minute_band_power.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Use one channel with finite samples.")
    fs = float(sample_rate_hz)
    if not np.isfinite(fs) or fs <= 0 or not fs.is_integer():
        raise ValueError("Use the actual integer sample rate from the recording.")
    segment_size = int(2 * fs)
    n_seg = samples.size // segment_size
    if n_seg == 0:
        raise ValueError("At least one complete 2 s segment is needed.")
    segments = samples[: n_seg * segment_size].reshape(-1, segment_size)
    frequency, psd = periodogram(
        segments, fs=fs, window="hann", detrend="constant",
        return_onesided=True, scaling="density", axis=1,
    )
    power = np.full((len(segments), 25), np.nan)
    df = frequency[1] - frequency[0]
    for band, centre in enumerate(CENTRES):
        low, high = centre / 10**0.05, centre * 10**0.05
        bins = (frequency >= low) & (frequency < high)
        if high <= fs / 2 and bins.any():
            power[:, band] = psd[:, bins].sum(axis=1) * df
    return power


def minute_band_power(samples, sample_rate_hz):
    """One-channel audio -> complete-minute mean-square values, shape (minutes, 25).

    Units follow the input (uncalibrated samples give relative power).
    Bands above Nyquist are NaN. A trailing incomplete minute is dropped.
    """
    samples = np.asarray(samples, dtype=np.float64)
    fs = float(sample_rate_hz)
    minutes = samples.size // (30 * int(2 * fs)) if np.isfinite(fs) and fs > 0 else 0
    if minutes == 0:
        raise ValueError("At least one complete minute is needed.")
    power = segment_band_power(samples[: minutes * 30 * int(2 * fs)], fs)
    return power.reshape(minutes, 30, 25).mean(axis=1)


def to_db(power):
    return 10.0 * np.log10(power)


def to_linear(db):
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 10.0)
