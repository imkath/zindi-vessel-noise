"""Fast NaN-aware percentiles along the minute axis (axis=1) of (n, 15, b) arrays.

Same result as np.nanpercentile(..., method="linear"); NaN-only slices give NaN.
"""
import numpy as np


def nanpercentile_ax1(X, q):
    s = np.sort(X, axis=1)                      # NaN sorted to the end
    k = np.isfinite(X).sum(axis=1)              # observed count per (window, band)
    pos = (np.maximum(k, 1) - 1) * (q / 100.0)
    lo = np.floor(pos).astype(int); hi = np.ceil(pos).astype(int)
    vlo = np.take_along_axis(s, lo[:, None, ...], axis=1)[:, 0]
    vhi = np.take_along_axis(s, hi[:, None, ...], axis=1)[:, 0]
    out = vlo + (vhi - vlo) * (pos - lo)
    return np.where(k > 0, out, np.nan)


def nanmedian_ax1(X):
    return nanpercentile_ax1(X, 50.0)
