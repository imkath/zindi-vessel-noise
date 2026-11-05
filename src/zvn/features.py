"""Window-relative features for 15 x 25 dB windows (NaN = missing minute)."""
import numpy as np

from zvn.baseline import physical_share
from zvn.fastnan import nanmedian_ax1, nanpercentile_ax1


def _nan_after_gap(obs):
    prev = np.concatenate([np.ones((obs.shape[0], 1), bool), obs[:, :-1]], axis=1)
    return obs & ~prev  # observed minute whose previous position is missing


def mask_post_gap(X):
    """Fixed per-window transform: treat the first minute after a missing minute as missing (startup transient)."""
    obs = np.isfinite(X).all(axis=2)
    X = X.copy(); X[_nan_after_gap(obs)] = np.nan
    return X


def window_features(X, mask_gap=False):
    """X: (n, 15, 25) dB. Returns (n, F) float32 matrix and feature names."""
    if mask_gap:
        X = mask_post_gap(X)
    n = X.shape[0]
    obs_min = np.isfinite(X).all(axis=2)
    L = 10 ** (X / 10)
    E = np.nansum(np.where(np.isfinite(L), L, 0), axis=2)          # broadband per minute
    E = np.where(obs_min, E, np.nan)
    Edb = 10 * np.log10(E)
    ref = nanmedian_ax1(Edb[..., None])
    rel = X - ref[..., None]                                       # level relative to window median broadband
    f, names = [], []

    def add(a, nm):
        f.append(np.asarray(a, np.float64).reshape(n, -1)); names.extend(nm if isinstance(nm, list) else [nm])

    med_b = nanmedian_ax1(rel); p10_b = nanpercentile_ax1(rel, 10); max_b = np.nanmax(rel, axis=1)
    add(med_b, [f"med_b{i}" for i in range(25)])
    add(max_b - med_b, [f"exc_max_b{i}" for i in range(25)])
    add(med_b - p10_b, [f"exc_med_b{i}" for i in range(25)])
    add(np.nanstd(X, axis=1), [f"std_b{i}" for i in range(25)])
    # broadband temporal shape
    e_rel = Edb - ref
    srt = -np.sort(-np.where(np.isfinite(e_rel), e_rel, -np.inf), axis=1)
    add(srt[:, :5], [f"top{k}_bb" for k in range(5)])
    add(np.nanmax(Edb, 1) - np.nanmin(Edb, 1), "range_bb")
    add(np.nanargmax(np.where(obs_min, Edb, -np.inf), 1), "argmax_bb")
    add(np.nansum(e_rel > 3, 1), "n_min_gt3")
    add(np.nansum(e_rel > 6, 1), "n_min_gt6")
    lin = np.where(obs_min, E, 0)
    add(np.sort(lin, 1)[:, -3:].sum(1) / lin.sum(1), "frac_top3")
    # isolated one-minute spikes (recorder start or file boundary) vs smooth multi-minute passages
    Ep = np.where(np.isfinite(Edb), Edb, np.nan)
    left = np.concatenate([np.full((n, 1), np.nan), Ep[:, :-1]], axis=1)
    right = np.concatenate([Ep[:, 1:], np.full((n, 1), np.nan)], axis=1)
    neigh = np.fmax(left, right)                                    # loudest observed neighbour
    iso = Ep - neigh                                               # > 0 only for a local peak
    add(np.nanmax(np.where(np.isfinite(iso), iso, -99), 1), "iso_peak_db")
    add(np.nansum(iso > 8, 1), "n_iso_peaks_8db")
    add(np.where(np.isfinite(Ep[:, 0]) & np.isfinite(Ep[:, 1]), Ep[:, 0] - Ep[:, 1], 0), "first_minus_second_db")
    hf_iso = np.where(np.isfinite(iso), iso, -99)
    k_iso = np.argmax(hf_iso, 1)
    spec_peak = rel[np.arange(n), k_iso] - med_b                    # spectrum of the most isolated minute vs window median
    add(spec_peak[:, [3, 9, 15, 20, 24]], ["isopk_b3", "isopk_b9", "isopk_b15", "isopk_b20", "isopk_b24"])
    # startup artefact: loudest minute right after a missing position
    after = _nan_after_gap(obs_min)
    k = np.nanargmax(np.where(obs_min, Edb, -np.inf), 1)
    add(after[np.arange(n), k], "loudest_after_gap")
    add(after.sum(1), "n_after_gap")
    # low/high band energy split per minute, excess over window median
    lo = np.nansum(np.where(np.isfinite(L[:, :, :11]), L[:, :, :11], 0), 2)
    hi = np.nansum(np.where(np.isfinite(L[:, :, 15:]), L[:, :, 15:], 0), 2)
    lo_db = np.where(obs_min, 10 * np.log10(lo + 1e-30), np.nan); hi_db = np.where(obs_min, 10 * np.log10(hi + 1e-30), np.nan)
    add(np.nanmax(lo_db, 1) - nanmedian_ax1(lo_db[..., None])[:, 0], "exc_low")
    add(np.nanmax(hi_db, 1) - nanmedian_ax1(hi_db[..., None])[:, 0], "exc_high")
    add(nanmedian_ax1((lo_db - hi_db)[..., None])[:, 0], "tilt_lo_hi")
    # spectral slope per window (least squares over bands of the median spectrum)
    xb = np.arange(25) - 12
    add((med_b * xb).sum(1) / (xb ** 2).sum(), "slope_med")
    # physical baselines, with and without post-gap minutes
    for q in (10, 30):
        add(physical_share(X, q), f"m1_q{q}")
        Xc = X.copy(); Xc[after] = np.nan
        add(physical_share(Xc, q), f"m1c_q{q}")
    add(obs_min.sum(1), "n_obs")
    F = np.hstack(f).astype(np.float32)
    return F, names


def abs_shape_mask(names):
    """True for features that describe the absolute spectral shape of the window (site signature)."""
    return np.array([n.startswith("med_b") or n in ("tilt_lo_hi", "slope_med") for n in names])
