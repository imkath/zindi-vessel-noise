"""Affine calibration for the regime where the model cannot detect the addition (hypothesis 12, 13-nov).

The public diagnostic says detection is at chance. In that regime the least-squares answer is close to the prior
mean, so shrinking towards zero (a * p) is the wrong shape; a * p + (1 - a) * c with c > 0 may be better.
This script chooses (a, c) on OWN validation only, by the fixed rule (minimax over evaluation sets), on the
family matrix that reproduced chance-level detection: never-seen external stations x window-filling additions
(clip repeated, constant spectrum) x five energy priors, all satisfying the benchmark constraint.
It also reports the chosen pair on the standard matrix (short passages) as a guard. Test.csv is never read.
"""
import itertools
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.variants import get_variant, make_set_variant  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 20261113; N = 60_000
DIV = dict(bg_resp=0.5, swell=0.15, spike=0.15)
A = ["base", "prior_p20", "prior_p60", "ambient_pad", "stretch3", "cpa", "cpa_p20", "bgrel"]
B = ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full", "stretch3", "cpa", "cpa_p20", "wide_tilt_bgrel"]
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True, num_threads=4)
ENERGY = {"p47": dict(prior="p47_unif"), "p20": dict(prior="p20_unif"), "p60": dict(prior="p60_unif"), "logu": dict(prior="p15_logu"),
          "bgrel": dict(scaling="bgrel", p0=0.47, snr_db=(-20.0, 11.5))}


def fam(placement, energy):
    cfg = {**get_variant(placement), **ENERGY[energy]}
    if cfg["scaling"] == "bgrel":
        cfg.pop("prior", None)
    return cfg


rng = np.random.default_rng(SEED); sa_tr = {}
for cf in sorted((DATA / "cache_calm").glob("*.npz")):
    tr = np.load(cf)["tr"].astype(np.float64); sa_tr[cf.stem] = tr[rng.choice(len(tr), min(len(tr), 20_000), replace=False)]
ext = {cf.name[4:-8]: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); vh = set(np.random.default_rng(20261101).choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in vh]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in vh]

models = []
for vs in (A, B):
    per = N // (len(sa_tr) * len(vs)); XY = [make_set_variant(rng, bg, ref_tr, per, {**get_variant(v), **DIV}, amb[:9]) for bg in sa_tr.values() for v in vs]
    models.append(lgb.train(PARAMS, lgb.Dataset(window_features(np.concatenate([a for a, _ in XY]))[0], np.concatenate([b for _, b in XY])), 600))
predict = lambda X: np.clip(np.mean([m.predict(window_features(X)[0]) for m in models], axis=0), 0, 1)

ev = np.random.default_rng(7)
blind, std = {}, {}
for st, bg in ext.items():
    for e in ENERGY:
        for pl in ("tile", "flat"):
            X, Y = make_set_variant(ev, bg, ref_val, 400, fam(pl, e), amb[9:]); blind[(st, pl, e)] = (predict(X), Y)
        X, Y = make_set_variant(ev, bg, ref_val, 400, fam("base", e), amb[9:]); std[(st, "base", e)] = (predict(X), Y)


def worst(sets, a, c):
    return max(float(np.sqrt(np.mean((a * p + (1 - a) * c - y) ** 2))) for p, y in sets.values())


def mean_(sets, a, c):
    return float(np.mean([np.sqrt(np.mean((a * p + (1 - a) * c - y) ** 2)) for p, y in sets.values()]))


grid = list(itertools.product(np.round(np.arange(0.0, 1.001, 0.05), 2), np.round(np.arange(0.0, 0.301, 0.025), 3)))
a, c = min(grid, key=lambda g: (round(worst(blind, *g), 6), g[0], g[1]))
print(f"REGLA (matriz ciega, {len(blind)} conjuntos): a={a} c={c} peor={worst(blind, a, c):.4f} media={mean_(blind, a, c):.4f}")
a0, c0 = min(((g, 0.0) for g in np.round(np.arange(0.0, 1.001, 0.05), 2)), key=lambda g: worst(blind, *g))
print(f"solo escala (c=0) en la matriz ciega: a={a0} peor={worst(blind, a0, 0.0):.4f}")
for nm, (aa, cc) in (("regla nueva", (a, c)), ("actual 0,45 / 0", (0.45, 0.0))):
    print(f"{nm:16s} matriz ciega: peor={worst(blind, aa, cc):.4f} media={mean_(blind, aa, cc):.4f} | matriz estándar (guarda): peor={worst(std, aa, cc):.4f} media={mean_(std, aa, cc):.4f}")
print("media del objetivo por prior (generador propio):", {e: round(float(np.mean([y.mean() for (s, p, ee), (_, y) in blind.items() if ee == e])), 3) for e in ENERGY})
print("media de la predicción cruda en la matriz ciega:", round(float(np.mean([p.mean() for p, _ in blind.values()])), 3))
