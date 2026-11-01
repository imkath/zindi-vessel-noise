"""Compare model heads on the A+B recipes: direct regression, hurdle (P(y>0) * E[y|y>0]) and a larger GBDT."""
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
N_TRAIN, N_EVAL = 60_000, 2_000
RECIPES = [["base", "prior_p20", "prior_p60", "ambient_pad"], ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full"]]
EVAL = ["base", "prior_p60", "ambient_pad", "full_window", "wide_tilt", "hf_down", "hf_extreme", "tilt_strong",
        "snr_scaling", "prior_logu", "centered", "no_aug"]
HELD_OUT = {"hard": ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"], "easy": ["13 Saldhana Bay", "2 Durban"]}
BASE = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
site_bgs = {pd.read_parquet(DATA / "sa/acoustics" / f"{cf.name.replace('_win.npy', '')}.parquet", columns=["site"]).site.iloc[0]:
            np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]
ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
amb_tr, amb_val = amb[:9], amb[9:]
tr_sites = [s for s in site_bgs if s not in sum(HELD_OUT.values(), [])]

import os
ABL = os.environ.get("ABL", "")


def ablate(X):
    X = X.copy()
    if ABL == "no_low":
        X[:, :, :7] = np.nan          # bands below 100 Hz
    elif ABL == "no_high":
        X[:, :, 18:] = np.nan         # bands from 2 kHz up
    elif ABL == "shuffle_minutes":
        r = np.random.default_rng(11)
        for i in range(len(X)):
            X[i] = X[i][r.permutation(15)]
    return X


SPIKE = float(os.environ.get("SPIKE", "0")) or None
BIO = tuple(float(x) for x in os.environ["BIO"].split(",")) if os.environ.get("BIO") else None
heads = {"direct": [], "hurdle": []}
for vs in RECIPES:
    per = N_TRAIN // (len(tr_sites) * len(vs)); Xs, Ys = [], []
    for s in tr_sites:
        for v in vs:
            X, Y = make_set_variant(rng, site_bgs[s], ref_tr, per, {**VARIANTS[v], 'bio': BIO, 'spike': SPIKE}, amb_tr); Xs.append(X); Ys.append(Y)
    F, _ = window_features(ablate(np.concatenate(Xs))); Y = np.concatenate(Ys); pos = Y > 0
    heads["direct"].append(lgb.train({**BASE, "objective": "regression"}, lgb.Dataset(F, Y), 600))
    clf = lgb.train({**BASE, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600)
    reg = lgb.train({**BASE, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)
    heads["hurdle"].append((clf, reg))
    pass  # big head skipped
    if False: heads["big"].append(lgb.train({**BASE, "objective": "regression", "num_leaves": 127, "learning_rate": 0.03,
                                   "min_data_in_leaf": 50}, lgb.Dataset(F, Y), 1500))
    print("trained recipe", flush=True)


def predict(name, F):
    if name == "hurdle":
        return np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in heads[name]], axis=0)
    return np.mean([m.predict(F) for m in heads[name]], axis=0)


rows = []
for split, held in HELD_OUT.items():
    for v in EVAL:
        Xe, Ye = [], []
        for s in held:
            X, Y = make_set_variant(rng, site_bgs[s], ref_val, N_EVAL // len(held), VARIANTS[v], amb_val); Xe.append(X); Ye.append(Y)
        Fe = window_features(ablate(np.concatenate(Xe)))[0]; Ye = np.concatenate(Ye)
        for h in heads:
            p = np.clip(predict(h, Fe), 0, 1)
            rows.append(dict(split=split, variant=v, head=h, rmse=np.sqrt(np.mean((p - Ye) ** 2)), fp=p[Ye == 0].mean()))
    for s in held:
        Fs = window_features(ablate(site_bgs[s][np.random.default_rng(7).choice(len(site_bgs[s]), 1000)]))[0]
        print(f"PURE {s}: hurdle {np.clip(predict('hurdle', Fs), 0, 1).mean():.3f} direct {np.clip(predict('direct', Fs), 0, 1).mean():.3f}", flush=True)
    pure = np.concatenate([site_bgs[s][rng.choice(len(site_bgs[s]), 1000)] for s in held]); Fp = window_features(ablate(pure))[0]
    for h in heads:
        rows.append(dict(split=split, variant="F2_pure", head=h, rmse=np.nan, fp=np.clip(predict(h, Fp), 0, 1).mean()))
r = pd.DataFrame(rows); ev = r[r.variant != "F2_pure"]
summ = ev.groupby("head").rmse.agg(["mean", "max"]).round(4)
summ["fp_on_zero_targets"] = ev.groupby("head").fp.mean().round(3)
summ["F2_pure"] = r[r.variant == "F2_pure"].groupby("head").fp.mean().round(3)
print(summ.sort_values("max").to_string())
print(ev.pivot_table(index=["split", "variant"], columns="head", values="rmse").round(3).to_string())
