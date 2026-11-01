"""Evaluate the physical baseline (M1) on synthetic mixtures, per held-out site."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.baseline import physical_share  # noqa: E402
from zvn.data import DATA, background_windows, load_references, site_minute_grid  # noqa: E402
from zvn.mix import make_set  # noqa: E402

SEED = 20261101
MAX_WIN_PER_SITE = 6000
rng = np.random.default_rng(SEED)

refs, rmeta = load_references()
hulls = rmeta["hull_id"].unique()
val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]
print(f"refs: {len(refs)} clips, {len(hulls)} hulls; train {len(ref_tr)} / val {len(ref_val)}")

site_bgs = {}
for f in sorted(glob.glob(str(DATA / "sa/acoustics/*.parquet"))):
    X, meta = background_windows(site_minute_grid(f), stride=5)
    if len(X) > MAX_WIN_PER_SITE:
        X = X[rng.choice(len(X), MAX_WIN_PER_SITE, replace=False)]
    site_bgs[meta["site"].iloc[0]] = X
    print(f"{meta['site'].iloc[0]:>18}: {len(X)} windows")

rows = []
for q in (5, 10, 20, 30):
    for site, bgs in site_bgs.items():
        Xs, Ys, _ = make_set(rng, bgs, ref_val, 2000)
        p = physical_share(Xs, q=q)
        z = Ys == 0
        rows.append(dict(q=q, site=site, rmse=np.sqrt(np.mean((p - Ys) ** 2)),
                         rmse_const01=np.sqrt(np.mean((0.1 - Ys) ** 2)),
                         fp_mean=p[z].mean(), fp_p90=np.percentile(p[z], 90),
                         corr=np.corrcoef(p[~z], Ys[~z])[0, 1]))
r = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print(r.round(3).to_string(index=False))
print(r.groupby("q")[["rmse", "rmse_const01", "fp_mean", "corr"]].mean().round(3))
