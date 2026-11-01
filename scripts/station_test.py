"""Unknown-station test: does background response augmentation cut false positives on a never-seen
soundscape (VTUAD ambient, another ocean and hydrophone) without hurting held-out SA validation?"""
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.variants import VARIANTS, make_set_variant  # noqa: E402

SEED = 20261101
BG = float(os.environ.get("BG_RESP", "0"))
RECIPES = [["base", "prior_p20", "prior_p60"], ["wide_tilt", "wide_tilt_p20", "wide_tilt_full"]]
HELD = {"hard": ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"], "easy": ["13 Saldhana Bay", "2 Durban"]}
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
site_bgs = {pd.read_parquet(DATA / "sa/acoustics" / f"{cf.name.replace('_win.npy', '')}.parquet", columns=["site"]).site.iloc[0]:
            np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
tr_sites = [s for s in site_bgs if s not in sum(HELD.values(), [])]
models = []
for vs in RECIPES:
    per = 60_000 // (len(tr_sites) * len(vs)); Xs, Ys = [], []
    for s in tr_sites:
        for v in vs:
            X, Y = make_set_variant(rng, site_bgs[s], ref_tr, per, {**VARIANTS[v], "bg_resp": BG}, None); Xs.append(X); Ys.append(Y)
    F, _ = window_features(np.concatenate(Xs)); Y = np.concatenate(Ys); pos = Y > 0
    models.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                   lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)))
pred = lambda X: np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in models for F in [window_features(X)[0]]], axis=0), 0, 1)
W = np.stack([10 * np.log10(a)[s:s + 15] for a in amb for s in range(0, len(a) - 14, 3)])
pv = pred(W)
print(f"BG_RESP={BG} | ambiente VTUAD (estación nueva, y=0): media {pv.mean():.3f}, RMSE {np.sqrt(np.mean(pv**2)):.3f}")
for split, held in HELD.items():
    for v in ["base", "full_window", "hf_down", "prior_logu"]:
        Xe, Ye = [], []
        for s in held:
            X, Y = make_set_variant(rng, site_bgs[s], ref_val, 2000 // len(held), VARIANTS[v], None); Xe.append(X); Ye.append(Y)
        p = pred(np.concatenate(Xe)); Ye = np.concatenate(Ye)
        print(f"  {split:4} {v:12} rmse {np.sqrt(np.mean((p - Ye)**2)):.3f} | fp {p[Ye == 0].mean():.3f} | const {np.sqrt(np.mean((0.1 - Ye)**2)):.3f}")
