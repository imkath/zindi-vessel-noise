"""Load South African backgrounds and VTUAD passage references as 15 x 25 linear-energy arrays."""
from pathlib import Path

import numpy as np
import pandas as pd

from zvn.tol import BAND_NAMES

DATA = Path(__file__).resolve().parents[2] / "data"
N_MIN, N_BAND = 15, 25


def site_minute_grid(path, min_dur=55):
    """One row per wall-clock minute between the first and last record of each recorder.

    Minutes without a record, with dur < min_dur, or with a non-finite band are NaN,
    so duty-cycled recorders yield windows with missing minute positions.
    """
    cols = ["site", "recorder", "t", "dur"] + BAND_NAMES
    d = pd.read_parquet(path, columns=cols)
    out = []
    for rec, g in d.groupby("recorder"):
        g = g.assign(minute=g["t"].dt.floor("min")).drop_duplicates("minute").set_index("minute").sort_index()
        bad = (g["dur"] < min_dur) | ~np.isfinite(g[BAND_NAMES]).all(axis=1)
        g.loc[bad, BAND_NAMES] = np.nan
        idx = pd.date_range(g.index[0], g.index[-1], freq="min")
        lv = g[BAND_NAMES].reindex(idx).to_numpy(np.float64)
        out.append({"site": g["site"].iloc[0], "recorder": rec, "time": idx, "db": lv})
    return out


def background_windows(grids, min_observed=10, stride=5):
    """Cut 15-minute windows (stride in minutes) keeping at least `min_observed` observed minutes."""
    X, meta = [], []
    for g in grids:
        db = g["db"]
        obs = np.isfinite(db).all(axis=1)
        for s in range(0, len(db) - N_MIN + 1, stride):
            if obs[s : s + N_MIN].sum() >= min_observed:
                X.append(db[s : s + N_MIN])
                meta.append((g["site"], g["recorder"], g["time"][s]))
    return np.stack(X), pd.DataFrame(meta, columns=["site", "recorder", "start"])


def load_references(tol_file=DATA / "vtuad/tol_vessel.parquet", registry=DATA / "vtuad/registry_anonymized.csv"):
    """List of (minutes x 25) linear-power arrays plus metadata (hull_id, label) per VTUAD clip."""
    tol = pd.read_parquet(tol_file)
    reg = pd.read_csv(registry)
    reg["key"] = reg["path"].str.replace("./", "", regex=False)
    tol["key"] = tol["member"].str.split("/").str[-2:].str.join("/")
    refs, meta = [], []
    for key, g in tol.groupby("key", sort=True):
        r = reg.loc[reg["key"] == key]
        if r.empty:
            continue
        refs.append(g.sort_values("minute")[BAND_NAMES].to_numpy(np.float64))
        meta.append({"key": key, "hull_id": r["hull_id"].iloc[0], "label": r["label"].iloc[0]})
    return refs, pd.DataFrame(meta)


def load_container_refs(cont_dir=DATA / "vtuad_cont", registry=DATA / "vtuad/registry_anonymized.csv"):
    """VTUAD per-class container recordings (longer, archive-aligned view) as minute band power, with hull ids.
    Members are named '<clip>.wav' and match registry paths './vessel/<clip>.wav'."""
    import glob
    frames = [pd.read_parquet(f) for f in sorted(glob.glob(str(cont_dir / "tol_cont_*.parquet")))]
    if not frames:
        return [], pd.DataFrame(columns=["key", "hull_id", "label"])
    tol = pd.concat(frames, ignore_index=True)
    reg = pd.read_csv(registry); reg["key"] = reg["path"].str.replace("./", "", regex=False)
    tol["key"] = "vessel/" + tol["member"].str.split("/").str[-1]
    refs, meta = [], []
    for key, g in tol.groupby("key", sort=True):
        r = reg.loc[reg["key"] == key]
        if r.empty:
            continue
        refs.append(g.sort_values("minute")[BAND_NAMES].to_numpy(np.float64))
        meta.append({"key": key, "hull_id": r["hull_id"].iloc[0], "label": r["label"].iloc[0], "view": "container"})
    return refs, pd.DataFrame(meta)


def is_calm(W, max_range_db=3.0, min_observed=10):
    """Calm-background rule fixed on 05-nov (hypothesis 5): enough observed minutes and a broadband
    per-minute range of at most `max_range_db`. W: (n, 15, 25) dB."""
    with np.errstate(all="ignore"):
        bb = 10 * np.log10(np.nansum(10 ** (W / 10), 2))
        bb[np.isnan(W).all(2)] = np.nan
        obs = (~np.isnan(bb)).sum(1)
        rng = np.nanmax(np.where(np.isnan(bb), -np.inf, bb), 1) - np.nanmin(np.where(np.isnan(bb), np.inf, bb), 1)
    return (obs >= min_observed) & (rng <= max_range_db)


class SegRefs(list):
    """List of (2 s segments x 25) linear references; make_set_variant reads `seg_res` to place them."""
    seg_res = True


def load_segment_refs(seg_file=DATA / "vtuad/seg_vessel.npz", registry=DATA / "vtuad/registry_anonymized.csv"):
    """VTUAD strict clips at 2 s resolution (scripts/vtuad_to_seg.py) with hull ids, same keys as load_references."""
    z = np.load(seg_file)
    reg = pd.read_csv(registry)
    reg["key"] = reg["path"].str.replace("./", "", regex=False)
    refs, meta = SegRefs(), []
    for key in sorted(z.files):
        r = reg.loc[reg["key"] == key]
        if r.empty:
            continue
        refs.append(z[key].astype(np.float64))
        meta.append({"key": key, "hull_id": r["hull_id"].iloc[0], "label": r["label"].iloc[0]})
    return refs, pd.DataFrame(meta)
