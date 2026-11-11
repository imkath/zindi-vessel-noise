"""Detectability diagnostic (11-nov): how well does a recipe detect additions built with each placement family?

Trains hurdle classifier + direct regressor on the train-period South African windows (data/cache_calm) with
training hulls, evaluates on held-out-period SA windows and on never-seen external stations with validation
hulls. Reports, per evaluation family, AUC of the classifier and of the direct regressor and RMSE (raw and
with the fixed 0.45 shrink). Test.csv is never read.
Env: TRAIN (recipe names from RECIPES), N_PER_RECIPE.
"""
import os
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.variants import get_variant, make_set_variant  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 20261111
N = int(os.environ.get("N_PER_RECIPE", 60_000))
DIV = dict(bg_resp=0.5, swell=0.15, spike=0.15)
A = ["base", "prior_p20", "prior_p60", "ambient_pad", "stretch3", "cpa", "cpa_p20", "bgrel"]
B = ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full", "stretch3", "cpa", "cpa_p20", "wide_tilt_bgrel"]
RECIPES = {
    "cur": [A, B],                                                         # bgdir3 recipe
    "fill": [["tile", "flat", "full_window", "ambient_pad", "tile_bgrel", "cpa", "base", "prior_p20"],
             ["wide_tilt_tile", "wide_tilt_flat", "wide_tilt_full", "wide_tilt_amb", "tile_bgrel", "cpa_p20", "wide_tilt", "stretch3"]],
}
RECIPES["curnull"] = [A, B]
EXTRA = {"curnull": dict(null_add=0.5)}                                  # training-only cfg additions per recipe
FAMS = ["base", "cpa", "bgrel", "ambient_pad", "full_window", "tile", "flat", "tile_bgrel"]
if os.environ.get("NULL_EVAL"):                                          # hypothesis 9: half of the zero windows carry an ambient addition
    FAMS = ["base", "base+null", "cpa", "cpa+null", "bgrel", "bgrel+null", "tile", "tile+null"]


def fam_cfg(fam):
    return {**get_variant(fam[:-5]), "null_add": 0.5} if fam.endswith("+null") else get_variant(fam)

PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True, num_threads=4)


def roc_auc_score(pos, score):
    """Mann-Whitney AUC with ties averaged."""
    r = rankdata(score); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


rng = np.random.default_rng(SEED)
sa_tr, sa_te = {}, {}
for cf in sorted((DATA / "cache_calm").glob("*.npz")):
    z = np.load(cf); tr = z["tr"].astype(np.float64); te = z["te"].astype(np.float64)
    sa_tr[cf.stem] = tr[rng.choice(len(tr), min(len(tr), 20_000), replace=False)]
    if len(te) >= 200:
        sa_te[cf.stem] = te[rng.choice(len(te), min(len(te), 3000), replace=False)]
ext = {cf.name[4:-8]: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(np.random.default_rng(20261101).choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]

ev = np.random.default_rng(7); evals = {}
for grp, pools in (("sa", sa_te), ("ext", ext)):
    for fam in FAMS:
        Xs, Ys = [], []
        for bg in pools.values():
            X, Y = make_set_variant(ev, bg, ref_val, 400, fam_cfg(fam), amb[9:]); Xs.append(X); Ys.append(Y)
        evals[(grp, fam)] = (np.concatenate(Xs), np.concatenate(Ys))

def fit(name, bgs):
    clfs, regs = [], []
    for vs in RECIPES[name]:
        per = N // (len(bgs) * len(vs)); Xs, Ys = [], []
        for bg in bgs.values():
            for v in vs:
                X, Y = make_set_variant(rng, bg, ref_tr, per, {**get_variant(v), **DIV, **EXTRA.get(name, {})}, amb[:9]); Xs.append(X); Ys.append(Y)
        F = window_features(np.concatenate(Xs))[0]; Y = np.concatenate(Ys)
        clfs.append(lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, (Y > 0).astype(int)), 600))
        regs.append(lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F, Y), 600))
    return clfs, regs


def report(tag, clfs, regs, X, Y):
    F = window_features(X)[0]
    pc = np.mean([m.predict(F) for m in clfs], axis=0); pr = np.clip(np.mean([m.predict(F) for m in regs], axis=0), 0, 1)
    a_opt = float(np.clip((pr * Y).sum() / (pr ** 2).sum(), 0, 1.5))
    print(f"RES {tag} AUC_clf={roc_auc_score(Y > 0, pc):.3f} AUC_reg={roc_auc_score(Y > 0, pr):.3f} "
          f"rmse_crudo={rmse(pr, Y):.3f} rmse_0.45={rmse(0.45 * pr, Y):.3f} a_opt={a_opt:.2f} rmse_a_opt={rmse(a_opt * pr, Y):.3f} const={rmse(np.full_like(Y, Y.mean()), Y):.3f}", flush=True)
    return pr


if os.environ.get("LOSO"):   # leave-one-external-station-out: train on SA + 4 external stations, test on the 5th
    for name in os.environ.get("TRAIN", "cur,fill").split(","):
        P = {fam: [] for fam in FAMS}; YY = {fam: [] for fam in FAMS}
        for st in ext:
            clfs, regs = fit(name, {**sa_tr, **{k: v for k, v in ext.items() if k != st}})
            for fam in FAMS:
                X, Y = make_set_variant(np.random.default_rng(11), ext[st], ref_val, 500, fam_cfg(fam), amb[9:])
                F = window_features(X)[0]
                P[fam].append((np.mean([m.predict(F) for m in clfs], axis=0), np.clip(np.mean([m.predict(F) for m in regs], axis=0), 0, 1))); YY[fam].append(Y)
            print("fold", name, st, flush=True)
        for fam in FAMS:
            pc = np.concatenate([a for a, _ in P[fam]]); pr = np.concatenate([b for _, b in P[fam]]); Y = np.concatenate(YY[fam])
            a_opt = float(np.clip((pr * Y).sum() / (pr ** 2).sum(), 0, 1.5))
            print(f"RES LOSO train={name:5s} {fam:12s} AUC_clf={roc_auc_score(Y > 0, pc):.3f} AUC_reg={roc_auc_score(Y > 0, pr):.3f} "
                  f"rmse_crudo={rmse(pr, Y):.3f} rmse_0.45={rmse(0.45 * pr, Y):.3f} a_opt={a_opt:.2f} rmse_a_opt={rmse(a_opt * pr, Y):.3f} const={rmse(np.full_like(Y, Y.mean()), Y):.3f}", flush=True)
        # shrink by the fixed rule: minimax over evaluation families of RMSE(a * p), station held out of training
        best = min(((max(rmse(a * np.concatenate([b for _, b in P[f]]), np.concatenate(YY[f])) for f in FAMS), a) for a in np.round(np.arange(0.30, 1.001, 0.05), 2)))
        print(f"CALIB LOSO train={name}: peor={best[0]:.4f} a={best[1]}", flush=True)
else:
    for name in os.environ.get("TRAIN", "cur,fill").split(","):
        clfs, regs = fit(name, sa_tr)
        for (grp, fam), (X, Y) in evals.items():
            report(f"train={name:5s} {grp:3s} {fam:12s}", clfs, regs, X, Y)
