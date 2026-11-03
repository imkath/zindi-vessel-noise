"""Does training with external (SoundCoop) backgrounds help on never-seen stations? Leave-stations-out:
train on South Africa (+ the other external stations), evaluate on held-out external stations.
Shrink for each model is calibrated by minimax on its own training-side external stations only."""
import itertools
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
A = ["base", "prior_p20", "prior_p60", "ambient_pad", "stretch3"]; B = ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full", "stretch3"]
DIV = dict(bg_resp=0.5, swell=0.15, spike=0.15)
FOLDS = [["SB01", "SB03"], ["PManan", "Monh"], ["ARKF05"]]
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
sa = {cf.name: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
ext = {cf.name[4:-8]: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]


def train(bgs):
    ms = []
    for vs in [A, B]:
        per = 60_000 // (len(bgs) * len(vs)); Xs, Ys = [], []
        for bg in bgs:
            for v in vs:
                X, Y = make_set_variant(rng, bg, ref_tr, per, {**VARIANTS[v], **DIV}, amb[:9]); Xs.append(X); Ys.append(Y)
        F, _ = window_features(np.concatenate(Xs)); Y = np.concatenate(Ys); pos = Y > 0
        ms.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                   lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)))
    return ms


def predict(ms, X):
    F = window_features(X)[0]
    return np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in ms], axis=0), 0, 1)


def eval_sets(stations, seed):
    r = np.random.default_rng(seed); out = []
    for st in stations:
        X, Y = make_set_variant(r, ext[st], ref_val, 1000, VARIANTS["base"], amb[9:])
        P = ext[st][r.choice(len(ext[st]), 300, replace=False)]
        out.append((st, np.concatenate([X, P]), np.concatenate([Y, np.zeros(len(P))])))
    return out


def minimax_shrink(ms, sets):
    preds = [(predict(ms, X), y) for _, X, y in sets]
    best = None
    for a, c in itertools.product(np.round(np.arange(0.3, 1.01, 0.05), 2), [0.0, 0.025, 0.05, 0.1]):
        w = max(np.sqrt(np.mean((a * p + (1 - a) * c - y) ** 2)) for p, y in preds)
        if best is None or w < best[0] - 1e-9:
            best = (w, a, c)
    return best[1], best[2]


rows = []
for held in FOLDS:
    others = [s for s in ext if s not in held]
    calib_st, train_ext = others[:1], others[1:]          # nested: calibration station never used for training
    calib = eval_sets(calib_st, 11); test = eval_sets(held, 13)
    for name, bgs in [("solo_SA", list(sa.values())), ("SA+externas", list(sa.values()) + [ext[s] for s in train_ext])]:
        ms = train(bgs); a, c = minimax_shrink(ms, calib)
        for st, X, y in test:
            p = predict(ms, X)
            rows.append(dict(held=",".join(held), model=name, station=st, a=a, c=c,
                             rmse_raw=np.sqrt(np.mean((p - y) ** 2)), rmse_shr=np.sqrt(np.mean((a * p + (1 - a) * c - y) ** 2)),
                             const01=np.sqrt(np.mean((0.1 - y) ** 2)), fp_pure=p[-300:].mean()))
        print("fold", held, name, "a", a, "c", c, flush=True)
r = pd.DataFrame(rows)
print(r.round(3).to_string(index=False))
print(r.groupby("model")[["rmse_raw", "rmse_shr", "const01", "fp_pure"]].agg(["mean", "max"]).round(4).to_string())
