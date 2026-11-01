"""Stress evaluation: train on some generator variants, report worst case on unseen variants and sites.

QA controls covered: C4 (constant and M1 controls), C5/F2 (pure backgrounds), F1 (shuffled-target
negative control), F3 (unseen generator variants), F4 (bootstrap intervals).
"""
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
TRAIN_VARIANTS = ["base", "prior_p20", "prior_p60", "ambient_pad"]
import os
UNSEEN_VARIANTS = os.environ.get("UNSEEN", "prior_logu,full_window,centered,snr_scaling,no_aug").split(",")
TRAIN_VARIANTS = os.environ.get("TRAINV", ",".join(TRAIN_VARIANTS)).split(",")
HELD_OUT = {"hard": ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"], "easy": ["13 Saldhana Bay", "2 Durban"]}
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)

site_bgs = {}
for cf in sorted((DATA / "cache").glob("*_win.npy")):
    stem = cf.name.replace("_win.npy", "")
    site = pd.read_parquet(DATA / "sa/acoustics" / f"{stem}.parquet", columns=["site"]).site.iloc[0]
    site_bgs[site] = np.load(cf).astype(np.float64)

refs, rmeta = load_references()
amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique()
val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]
ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
amb_tr, amb_val = amb[: len(amb) // 2 + 1], amb[len(amb) // 2 + 1 :]


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def boot_ci(p, y, b=500):
    idx = rng.integers(0, len(y), (b, len(y)))
    v = np.sqrt(((p[idx] - y[idx]) ** 2).mean(1))
    return np.percentile(v, [2.5, 97.5])


rows = []
for split, held in HELD_OUT.items():
    tr_sites = [s for s in site_bgs if s not in sum(HELD_OUT.values(), [])]
    per = N_TRAIN // (len(tr_sites) * len(TRAIN_VARIANTS))
    Xs, Ys = [], []
    for s in tr_sites:
        for v in TRAIN_VARIANTS:
            X, Y = make_set_variant(rng, site_bgs[s], ref_tr, per, VARIANTS[v], amb_tr); Xs.append(X); Ys.append(Y)
    Xtr, Ytr = np.concatenate(Xs), np.concatenate(Ys)
    Ftr, names = window_features(Xtr)
    m2 = lgb.train(PARAMS, lgb.Dataset(Ftr, Ytr), 600)
    shuf = lgb.train(PARAMS, lgb.Dataset(Ftr, rng.permutation(Ytr)), 600)        # F1 negative control
    i_m1 = names.index("m1c_q30")
    for v in TRAIN_VARIANTS + UNSEEN_VARIANTS:
        Xe, Ye = [], []
        for s in held:
            X, Y = make_set_variant(rng, site_bgs[s], ref_val, N_EVAL // len(held), VARIANTS[v], amb_val); Xe.append(X); Ye.append(Y)
        Xe, Ye = np.concatenate(Xe), np.concatenate(Ye)
        Fe = window_features(Xe)[0]
        p2 = np.clip(m2.predict(Fe), 0, 1); ps = np.clip(shuf.predict(Fe), 0, 1)
        z = Ye == 0
        lo, hi = boot_ci(p2, Ye)
        rows.append(dict(split=split, variant=v, seen=v in TRAIN_VARIANTS, rmse_m2=rmse(p2, Ye), ci_lo=lo, ci_hi=hi,
                         rmse_const=rmse(np.full_like(Ye, 0.1), Ye), rmse_m1=rmse(Fe[:, i_m1], Ye),
                         rmse_shuffled=rmse(ps, Ye), fp_mean=p2[z].mean() if z.any() else np.nan, mean_y=Ye.mean()))
    # F2: pure real backgrounds from held-out sites (no addition at all)
    pure = np.concatenate([site_bgs[s][rng.choice(len(site_bgs[s]), 1000)] for s in held])
    pp = np.clip(m2.predict(window_features(pure)[0]), 0, 1)
    print(f"[{split}] F2 fondos puros: media {pp.mean():.3f}, p90 {np.percentile(pp, 90):.3f}", flush=True)

r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(r.round(3).to_string(index=False))
un = r[~r.seen]
print("\nPEOR CASO no visto (rmse_m2):", un.rmse_m2.max().round(3), "| constante en ese caso:", un.loc[un.rmse_m2.idxmax(), "rmse_const"].round(3))
print("Brecha visto -> no visto (media):", (un.rmse_m2.mean() - r[r.seen].rmse_m2.mean()).round(3))
print("F1 barajado vs constante (media):", r.rmse_shuffled.mean().round(3), r.rmse_const.mean().round(3))
