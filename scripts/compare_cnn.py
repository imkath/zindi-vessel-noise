"""Compare GBDT hurdle (M2), temporal CNN (M3) and their average on held-out sites/hulls and unseen variants."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import os
import subprocess
import lightgbm as lgb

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
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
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

gbdt, Xall, Yall = [], [], []
for vs in RECIPES:
    per = N_TRAIN // (len(tr_sites) * len(vs)); Xs, Ys = [], []
    for s in tr_sites:
        for v in vs:
            X, Y = make_set_variant(rng, site_bgs[s], ref_tr, per, VARIANTS[v], amb_tr); Xs.append(X); Ys.append(Y)
    X = np.concatenate(Xs); Y = np.concatenate(Ys); Xall.append(X); Yall.append(Y)
    F, _ = window_features(X); pos = Y > 0
    gbdt.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                 lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)))
# ---- eval sets (held-out sites x variants, plus pure backgrounds) ----
evals, labels = {}, {}
for split, held in HELD_OUT.items():
    for v in EVAL:
        Xe, Ye = [], []
        for s in held:
            X, Y = make_set_variant(rng, site_bgs[s], ref_val, N_EVAL // len(held), VARIANTS[v], amb_val); Xe.append(X); Ye.append(Y)
        evals[f"{split}__{v}"] = np.concatenate(Xe); labels[f"{split}__{v}"] = np.concatenate(Ye)
    for s in held:
        evals[f"pure__{s}"] = site_bgs[s][np.random.default_rng(7).choice(len(site_bgs[s]), 1000)]
tmp = DATA / "cache" / "cnn_exp"; tmp.mkdir(exist_ok=True)
np.savez(tmp / "in.npz", Xtr=np.concatenate(Xall), Ytr=np.concatenate(Yall), **{"E_" + k: v for k, v in evals.items()})
t0 = time.time()
subprocess.run([sys.executable, str(Path(__file__).with_name("cnn_worker.py")), str(tmp / "in.npz"), str(tmp / "out.npz"), os.environ.get("EPOCHS", "10"), os.environ.get("CNN_SEED", str(SEED % 10000))], check=True)
print(f"cnn trained in {time.time() - t0:.0f}s", flush=True)
cnn_out = np.load(tmp / "out.npz")

rows = []
for k, X in evals.items():
    F = window_features(X)[0]
    g = np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in gbdt], axis=0), 0, 1)
    c = np.clip(cnn_out["P_" + k], 0, 1)
    P = {"M2_gbdt": g, "M3_cnn": c, "M2+M3": (g + c) / 2}
    if k.startswith("pure__"):
        print("PURE", k[6:], {m: round(float(p.mean()), 3) for m, p in P.items()}, flush=True); continue
    split, v = k.split("__"); Ye = labels[k]
    for m, p in P.items():
        rows.append(dict(split=split, variant=v, model=m, rmse=np.sqrt(np.mean((p - Ye) ** 2)), fp=p[Ye == 0].mean()))
r = pd.DataFrame(rows)
summ = r.groupby("model").rmse.agg(["mean", "max"]).round(4); summ["fp_zero"] = r.groupby("model").fp.mean().round(3)
print(summ.sort_values("max").to_string())
print(r.pivot_table(index=["split", "variant"], columns="model", values="rmse").round(3).to_string())
