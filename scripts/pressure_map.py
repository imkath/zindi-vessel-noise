"""Prototype pressure map: out-of-site model predictions on all South African windows, by site, hour and weekday.

Each site is scored by a model trained without its site group (no in-sample backgrounds).
Output: outputs/pressure_windows.parquet (one row per non-overlapping 15-minute window).
"""
import glob
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, background_windows, load_references, site_minute_grid  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.variants import VARIANTS, make_set_variant  # noqa: E402

SEED = 20261101
N_TRAIN = 60_000
RECIPES = [["base", "prior_p20", "prior_p60", "ambient_pad"], ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full"]]
GROUPS = [["1 Richards Bay"], ["5 St Croix Island", "4 Bird Island"], ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"],
          ["9 Fish Hoek", "10 Sea Point"], ["13 Saldhana Bay", "2 Durban"]]
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
site_bgs = {pd.read_parquet(DATA / "sa/acoustics" / f"{cf.name.replace('_win.npy', '')}.parquet", columns=["site"]).site.iloc[0]:
            np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
refs, _ = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
files = {pd.read_parquet(f, columns=["site"]).site.iloc[0]: f for f in sorted(glob.glob(str(DATA / "sa/acoustics/*.parquet")))}

out = []
for g in GROUPS:
    tr_sites = [s for s in site_bgs if s not in g]
    models = []
    for vs in RECIPES:
        per = N_TRAIN // (len(tr_sites) * len(vs)); Xs, Ys = [], []
        for s in tr_sites:
            for v in vs:
                X, Y = make_set_variant(rng, site_bgs[s], refs, per, VARIANTS[v], amb); Xs.append(X); Ys.append(Y)
        F, _ = window_features(np.concatenate(Xs)); Y = np.concatenate(Ys); pos = Y > 0
        clf = lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600)
        reg = lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)
        models.append((clf, reg))
    for s in g:
        X, meta = background_windows(site_minute_grid(files[s]), stride=15)
        F = window_features(X)[0]
        meta["share"] = np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in models], axis=0), 0, 1)
        meta["evidence"] = np.mean([c.predict(F) for c, _ in models], axis=0)
        out.append(meta)
    print("group done", g, flush=True)

res = pd.concat(out, ignore_index=True)
Path("outputs").mkdir(exist_ok=True)
res.to_parquet("outputs/pressure_windows.parquet", index=False)
print(res.groupby("site")[["share", "evidence"]].agg(["mean", "count"]).round(3).to_string())
