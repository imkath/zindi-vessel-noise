"""Spectral and temporal ablations plus feature attribution for the final recipe (bgdir3).

Models are trained on train-period South African windows with training hulls and evaluated on (a) held-out
periods of the same stations and (b) five external stations never used for training, with validation hulls.
Ablations are applied to the INPUT of both training and evaluation, the target stays the full-band share:
  no_low   : bands below 100 Hz set to a negligible constant level
  no_high  : bands above 2 kHz set to a negligible constant level
  shuffle  : minutes of each window randomly permuted (same permutation for all bands)
Attribution: mean absolute LightGBM contribution (pred_contrib) by feature group, on both evaluation groups.
Outputs: outputs/writeup/ablations.csv, attribution.csv. Test.csv is never read.
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.tol import CENTRES  # noqa: E402
from zvn.variants import get_variant, make_set_variant  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "outputs/writeup"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261111; N = 45_000
DIV = dict(bg_resp=0.5, swell=0.15, spike=0.15)
A = ["base", "prior_p20", "prior_p60", "ambient_pad", "stretch3", "cpa", "cpa_p20", "bgrel"]
Bv = ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full", "stretch3", "cpa", "cpa_p20", "wide_tilt_bgrel"]
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True, num_threads=4)
LOW = CENTRES < 100; HIGH = CENTRES > 2000


def ablate(X, kind, rng):
    X = X.copy()
    if kind == "no_low":
        X[:, :, LOW] = np.where(np.isfinite(X[:, :, LOW]), 0.0, np.nan)
    elif kind == "no_high":
        X[:, :, HIGH] = np.where(np.isfinite(X[:, :, HIGH]), 0.0, np.nan)
    elif kind == "shuffle":
        for i in range(len(X)):
            X[i] = X[i, rng.permutation(X.shape[1])]
    return X


def auc(pos, s):
    r = rankdata(s); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def group(name):
    for pre, g in (("med_b", "absolute spectral shape"), ("exc_max_b", "per-band peak excess"), ("exc_med_b", "per-band median excess"), ("std_b", "per-band variability"),
                   ("isopk", "isolated-spike features"), ("iso_", "isolated-spike features"), ("n_iso", "isolated-spike features"), ("first_minus", "isolated-spike features"),
                   ("m1", "physical baseline"), ("top", "broadband temporal shape"), ("range_bb", "broadband temporal shape"), ("argmax", "broadband temporal shape"),
                   ("n_min_gt", "broadband temporal shape"), ("frac_top", "broadband temporal shape"), ("loudest_after", "gaps and start-up"), ("n_after", "gaps and start-up"),
                   ("n_obs", "gaps and start-up"), ("exc_low", "low/high band excess"), ("exc_high", "low/high band excess"), ("tilt_lo_hi", "absolute spectral shape"), ("slope_med", "absolute spectral shape")):
        if name.startswith(pre):
            return g
    return "other"


rng = np.random.default_rng(SEED)
sa_tr, sa_te = {}, {}
for cf in sorted((DATA / "cache_calm").glob("*.npz")):
    z = np.load(cf); tr = z["tr"].astype(np.float64); te = z["te"].astype(np.float64)
    sa_tr[cf.stem] = tr[rng.choice(len(tr), min(len(tr), 20_000), replace=False)]
    if len(te) >= 200:
        sa_te[cf.stem] = te[rng.choice(len(te), min(len(te), 3000), replace=False)]
ext = {cf.name[4:-8]: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); vh = set(np.random.default_rng(20261101).choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in vh]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in vh]

train_sets = []
for vs in (A, Bv):
    per = N // (len(sa_tr) * len(vs)); XY = [make_set_variant(rng, bg, ref_tr, per, {**get_variant(v), **DIV}, amb[:9]) for bg in sa_tr.values() for v in vs]
    train_sets.append((np.concatenate([a for a, _ in XY]), np.concatenate([b for _, b in XY])))
ev = np.random.default_rng(7); evals = {}
for grp, pools in (("released stations, held-out periods", sa_te), ("external stations", ext)):
    XY = [make_set_variant(ev, bg, ref_val, 500, get_variant(f), amb[9:]) for bg in pools.values() for f in ("base", "bgrel")]
    evals[grp] = (np.concatenate([a for a, _ in XY]), np.concatenate([b for _, b in XY]))

rows, attr = [], []
for kind in ("full", "no_low", "no_high", "shuffle"):
    ar = np.random.default_rng(3)
    models = [lgb.train(PARAMS, lgb.Dataset(window_features(ablate(X, kind, ar))[0], Y), 600) for X, Y in train_sets]
    for grp, (X, Y) in evals.items():
        F, names = window_features(ablate(X, kind, ar))
        p = np.clip(np.mean([m.predict(F) for m in models], axis=0), 0, 1)
        rows.append(dict(ablation=kind, evaluation=grp, n=len(Y), rmse=float(np.sqrt(np.mean((p - Y) ** 2))), rmse_scale_045=float(np.sqrt(np.mean((0.45 * p - Y) ** 2))),
                         auc=auc(Y > 0, p), rmse_constant=float(np.sqrt(np.mean((Y.mean() - Y) ** 2)))))
        print(rows[-1], flush=True)
        if kind == "full":
            c = np.mean([np.abs(m.predict(F, pred_contrib=True)[:, :-1]) for m in models], axis=0).mean(axis=0)
            g = pd.Series(c, index=names).groupby(group).sum()
            attr.append((g / g.sum()).rename(grp))
pd.DataFrame(rows).to_csv(OUT / "ablations.csv", index=False)
T = pd.concat(attr, axis=1).sort_values(attr[0].name, ascending=False); T.to_csv(OUT / "attribution.csv")
print(T.round(3).to_string())
