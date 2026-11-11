"""Shared loading for the write-up scripts: non-overlapping 15-minute windows of the released recordings."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, N_MIN, site_minute_grid  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs/writeup"
SENTINEL_DB = 20.0   # band levels below this are export sentinels (-156.5 dB at Richards Bay)
SITE_NAMES = {"13_Saldhana_Bay": "13 Saldanha Bay"}   # display name as in stations.csv


def site_label(stem):
    return SITE_NAMES.get(stem, stem.replace("_", " "))


def load_windows(min_observed=10):
    """Yield (site, recorder, start times, masked windows, raw windows), windows shaped (n, 15, 25) in dB.

    Masked: every observed minute whose previous minute on the recorder's own timeline is missing is set to
    NaN (start-up transient), the first minute of a deployment included. Done on the full timeline, so it
    also catches a transient that falls on the first position of a window."""
    OUT.mkdir(parents=True, exist_ok=True)
    for f in sorted((DATA / "sa/acoustics").glob("*.parquet")):
        for g in site_minute_grid(f):
            db = g["db"].copy(); db[(db < SENTINEL_DB).any(axis=1)] = np.nan
            obs0 = np.isfinite(db).all(axis=1); raw = db.copy()
            db[obs0 & ~np.r_[False, obs0[:-1]]] = np.nan
            obs = np.isfinite(db).all(axis=1)
            idx = [s for s in range(0, len(db) - N_MIN + 1, N_MIN) if obs[s: s + N_MIN].sum() >= min_observed]
            if idx:
                yield f.stem, g["recorder"], pd.DatetimeIndex(g["time"][idx]), np.stack([db[s: s + N_MIN] for s in idx]), np.stack([raw[s: s + N_MIN] for s in idx])
