"""Compare training recipes by their worst case on generator variants (seen and unseen) and held-out sites."""
import sys
from pathlib import Path

import os

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.variants import VARIANTS, make_set_variant  # noqa: E402

SEED = 20261101
N_TRAIN, N_EVAL = 60_000, 2_000
MASK = os.environ.get("MASK", "0") == "1"
RECIPES = {
    "A_narrow": ["base", "prior_p20", "prior_p60", "ambient_pad"],
    "B_wide": ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full"],
    "C_union": ["base", "prior_p20", "ambient_pad", "full_window", "wide_tilt", "wide_tilt_amb", "snr_scaling", "centered"],
}
EVAL = ["base", "prior_p60", "ambient_pad", "full_window", "wide_tilt", "hf_down", "hf_extreme", "tilt_strong",
        "snr_scaling", "prior_logu", "centered", "no_aug"]
HELD_OUT = {"hard": ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"], "easy": ["13 Saldhana Bay", "2 Durban"]}
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
site_bgs = {pd.read_parquet(DATA / "sa/acoustics" / f"{cf.name.replace('_win.npy', '')}.parquet", columns=["site"]).site.iloc[0]:
            np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]
ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
amb_tr, amb_val = amb[:9], amb[9:]
tr_sites = [s for s in site_bgs if s not in sum(HELD_OUT.values(), [])]

models = {}
for name, vs in RECIPES.items():
    per = N_TRAIN // (len(tr_sites) * len(vs)); Xs, Ys = [], []
    for s in tr_sites:
        for v in vs:
            X, Y = make_set_variant(rng, site_bgs[s], ref_tr, per, VARIANTS[v], amb_tr); Xs.append(X); Ys.append(Y)
    F, _ = window_features(np.concatenate(Xs), mask_gap=MASK)
    models[name] = lgb.train(PARAMS, lgb.Dataset(F, np.concatenate(Ys)), 600)
    print("trained", name, flush=True)

rows = []
for split, held in HELD_OUT.items():
    for v in EVAL:
        Xe, Ye = [], []
        for s in held:
            X, Y = make_set_variant(rng, site_bgs[s], ref_val, N_EVAL // len(held), VARIANTS[v], amb_val); Xe.append(X); Ye.append(Y)
        Fe = window_features(np.concatenate(Xe), mask_gap=MASK)[0]; Ye = np.concatenate(Ye)
        P = {k: np.clip(m.predict(Fe), 0, 1) for k, m in models.items()}
        P["AB_mean"] = (P["A_narrow"] + P["B_wide"]) / 2
        for k, p in P.items():
            rows.append(dict(split=split, variant=v, model=k, rmse=np.sqrt(np.mean((p - Ye) ** 2)), fp=p[Ye == 0].mean()))
    pure = np.concatenate([site_bgs[s][rng.choice(len(site_bgs[s]), 1000)] for s in held])
    Fp = window_features(pure, mask_gap=MASK)[0]
    Pp = {k: np.clip(m.predict(Fp), 0, 1) for k, m in models.items()}; Pp["AB_mean"] = (Pp["A_narrow"] + Pp["B_wide"]) / 2
    for k, p in Pp.items():
        rows.append(dict(split=split, variant="F2_pure", model=k, rmse=np.sqrt(np.mean(p ** 2)), fp=p.mean()))
r = pd.DataFrame(rows)
piv = r[r.variant != "F2_pure"].pivot_table(index=["split", "variant"], columns="model", values="rmse")
print(piv.round(3).to_string())
summ = r[r.variant != "F2_pure"].groupby("model").rmse.agg(["mean", "max"]).round(4)
summ["F2_pure_mean_pred"] = r[r.variant == "F2_pure"].groupby("model").fp.mean().round(3)
print(summ.sort_values("max").to_string())
