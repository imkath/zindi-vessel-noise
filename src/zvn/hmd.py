"""Hybrid millidecade (HMD, MANTA) daily netCDF -> minute-level deci-decade band power in dB, 25 bands.

HMD stores the mean-square pressure spectral density per frequency bin (dB re 1 uPa^2/Hz): 1 Hz bins
at low frequency and millidecade bins above. Band power = sum over bins of 10^(psd/10) * bin width,
for bins whose centre falls inside f_c * 10^(+-0.05). Minutes with < 55 s of effort or with a
compromised/unusable quality flag (>= 3) in the band range are set missing.
"""
import numpy as np
import xarray as xr

from zvn.tol import CENTRES

LOW, HIGH = CENTRES / 10**0.05, CENTRES * 10**0.05


def bin_widths(freq):
    edges = np.concatenate([[freq[0] - (freq[1] - freq[0]) / 2], (freq[1:] + freq[:-1]) / 2, [freq[-1] + (freq[-1] - freq[-2]) / 2]])
    return np.diff(edges)


def band_power_from_psd(freq, psd_db):
    """psd_db: (minutes, bins). Returns (minutes, 25) band power in dB (NaN where a band is not covered)."""
    w = bin_widths(freq)
    lin = 10 ** (psd_db / 10) * w[None, :]
    out = np.full((psd_db.shape[0], 25), np.nan)
    for b in range(25):
        m = (freq >= LOW[b]) & (freq < HIGH[b])
        if m.any() and HIGH[b] <= freq.max():
            out[:, b] = 10 * np.log10(lin[:, m].sum(axis=1))
    return out


def hmd_file_to_minutes(path):
    ds = xr.open_dataset(path, engine="h5netcdf")
    freq = ds["frequency"].values; psd = ds["psd"].values
    db = band_power_from_psd(freq, psd)
    rng = (freq >= LOW[0]) & (freq < HIGH[-1])
    bad = (ds["effort"].values < 55) | (ds["quality_flag"].values[:, rng] >= 3).any(axis=1)
    db[bad] = np.nan
    return ds["time"].values, db
