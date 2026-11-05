"""Pre-registered calm-background validation (hypothesis 5, 05-nov).

Hypothesis: test backgrounds (protected periods) are calmer than the released South African windows.
Calm rule, fixed before any result: >= 10 observed minutes and broadband per-minute range <= 3 dB.
South African windows are split in time per recorder: the last 25 % of each recorder's span is held out
(with a 15-minute buffer), so evaluation backgrounds come from periods the model never saw.
Evaluation = calm held-out SA windows + calm external SoundCoop windows, VTUAD validation hulls.
Candidates: "cur" (cpa_shr_v1 recipe, trained on all train-period windows) and "calm_tr" (same recipe,
trained only on calm train-period windows). Shrink calibrated by minimax over calm sets x priors.
Reference rows: constant 0.1 and, if ZVN_KEVIN points to the forum-shared solver, that rule (diagnostic only).
Test.csv is never read.
"""
import itertools
import os
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, N_MIN, is_calm, load_references, site_minute_grid  # noqa: E402
from zvn.features import abs_shape_mask, window_features  # noqa: E402
from zvn.variants import VARIANTS, make_set_variant  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 20261105
N_PER_RECIPE = int(os.environ.get("N_PER_RECIPE", 60_000))
A = ["base", "prior_p20", "prior_p60", "ambient_pad", "stretch3", "cpa", "cpa_p20"]
B = ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full", "stretch3", "cpa", "cpa_p20"]
DIV = dict(bg_resp=0.5, swell=0.15, spike=0.15)
PRIORS_EVAL = ["base", "prior_p20", "prior_p60", "prior_logu"]
SENTINEL_DB = 20.0  # band levels below this are export sentinels (e.g. -156.5 dB at Richards Bay)
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True, num_threads=4)


def split_windows(path, stride=5, min_observed=10, hold=0.25):
    tr, te = [], []
    for g in site_minute_grid(path):
        db = g["db"].copy()
        db[(db < SENTINEL_DB).any(axis=1)] = np.nan
        obs = np.isfinite(db).all(axis=1)
        cut = int(len(db) * (1 - hold))
        for s in range(0, len(db) - N_MIN + 1, stride):
            if obs[s: s + N_MIN].sum() < min_observed:
                continue
            if s + N_MIN <= cut - N_MIN:
                tr.append(db[s: s + N_MIN])
            elif s >= cut:
                te.append(db[s: s + N_MIN])
    tr = np.stack(tr) if tr else np.empty((0, N_MIN, 25)); te = np.stack(te) if te else np.empty((0, N_MIN, 25))
    return tr, te


rng = np.random.default_rng(SEED)
cache = DATA / "cache_calm"; cache.mkdir(exist_ok=True)
sa_tr, sa_te = {}, {}
for f in sorted((DATA / "sa/acoustics").glob("*.parquet")):
    cf = cache / f"{f.stem}.npz"
    if not cf.exists():
        tr, te = split_windows(f)
        np.savez(cf, tr=tr.astype(np.float32), te=te.astype(np.float32))
    z = np.load(cf); tr, te = z["tr"].astype(np.float64), z["te"].astype(np.float64)
    if len(tr) > 40_000:
        tr = tr[rng.choice(len(tr), 40_000, replace=False)]
    sa_tr[f.stem], sa_te[f.stem] = tr, te
    print(f"{f.stem:22s} train={len(tr):6d} (tranquilas {is_calm(tr).mean():.0%}) held-out={len(te):6d} (tranquilas {is_calm(te).sum() if len(te) else 0})", flush=True)
ext = {cf.name[4:-8]: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy"))}

refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(np.random.default_rng(20261101).choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]
ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]

# fixed evaluation sets: calm held-out SA (sites with >= 30 calm held-out windows) and calm external windows
ev_rng = np.random.default_rng(7)
pools = {f"sa:{k}": v[is_calm(v)] for k, v in sa_te.items() if len(v) and is_calm(v).sum() >= 30}
pools.update({f"ext:{k}": v[is_calm(v)] for k, v in ext.items()})
evals, labels = {}, {}
for st, bg in pools.items():
    for pv in PRIORS_EVAL:
        X, Y = make_set_variant(ev_rng, bg, ref_val, 600, VARIANTS[pv], amb[9:])
        pure = bg[ev_rng.choice(len(bg), min(200, len(bg)), replace=False)]
        evals[(st, pv)] = np.concatenate([X, pure]); labels[(st, pv)] = np.concatenate([Y, np.zeros(len(pure))])
print("conjuntos de evaluación:", sorted(pools), flush=True)
# guard set (hypothesis 5 wrong): all held-out SA and all external windows, calm or not
pools_all = {f"sa:{k}": v for k, v in sa_te.items() if len(v) >= 30}
pools_all.update({f"ext:{k}": v for k, v in ext.items()})
evals_all, labels_all = {}, {}
for st, bg in pools_all.items():
    for pv in PRIORS_EVAL:
        X, Y = make_set_variant(ev_rng, bg, ref_val, 400, VARIANTS[pv], amb[9:])
        pure = bg[ev_rng.choice(len(bg), min(150, len(bg)), replace=False)]
        evals_all[(st, pv)] = np.concatenate([X, pure]); labels_all[(st, pv)] = np.concatenate([Y, np.zeros(len(pure))])


_, FEAT_NAMES = window_features(np.full((1, N_MIN, 25), 70.0))
ABS_SHAPE = abs_shape_mask(FEAT_NAMES)


def train(bgs, cols=None):
    cols = np.ones(len(FEAT_NAMES), bool) if cols is None else cols
    feats = lambda X: window_features(X)[0][:, cols]
    gb = []
    for vs in (A, B):
        per = N_PER_RECIPE // (len(bgs) * len(vs)); Xs, Ys = [], []
        for bg in bgs.values():
            for v in vs:
                X, Y = make_set_variant(rng, bg, ref_tr, per, {**VARIANTS[v], **DIV}, amb[:9]); Xs.append(X); Ys.append(Y)
        Xr = np.concatenate(Xs); Yr = np.concatenate(Ys); F = feats(Xr); pos = Yr > 0
        gb.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                   lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Yr[pos]), 600)))
    return lambda X: np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in gb for F in [feats(X)]], axis=0), 0, 1)


def calib(P):
    best = None
    for a, c in itertools.product(np.round(np.arange(0.3, 1.01, 0.05), 2), [0.0, 0.025, 0.05, 0.075, 0.1, 0.15]):
        errs = [np.sqrt(np.mean((a * P[k] + (1 - a) * c - labels[k]) ** 2)) for k in evals]
        if best is None or max(errs) < best[0] - 1e-9:
            best = (max(errs), float(np.mean(errs)), a, c)
    return best


def report(name, P, a=1.0, c=0.0):
    e = {k: np.sqrt(np.mean((a * P[k] + (1 - a) * c - labels[k]) ** 2)) for k in evals}
    sa_e = [v for k, v in e.items() if k[0].startswith("sa:")]; ex_e = [v for k, v in e.items() if k[0].startswith("ext:")]
    print(f"RES {name:28s} peor={max(e.values()):.4f} media={np.mean(list(e.values())):.4f} | SA media={np.mean(sa_e):.4f} ext media={np.mean(ex_e):.4f}", flush=True)


report("const_0.1", {k: np.full(len(v), 0.1) for k, v in labels.items()})
if os.environ.get("ZVN_KEVIN"):
    sys.path.insert(0, os.environ["ZVN_KEVIN"]); import ks  # noqa: E402
    report("regla_foro_kevin (diagnóstico)", {k: np.array([ks.estimate_vessel_energy_and_score(x)[0] for x in X]) for k, X in evals.items()})

cands = {"cur": (sa_tr, None), "calm_tr": ({k: v[is_calm(v)] for k, v in sa_tr.items() if is_calm(v).sum() >= 100}, None),
         "rel_only": (sa_tr, ~ABS_SHAPE),
         "calm_rel": ({k: v[is_calm(v)] for k, v in sa_tr.items() if is_calm(v).sum() >= 100}, ~ABS_SHAPE)}
for name in os.environ.get("ONLY", "cur,calm_tr").split(","):
    predict = train(*cands[name])
    P = {k: predict(X) for k, X in evals.items()}
    report(f"{name} crudo", P)
    report(f"{name} contracción 0.45/0 (actual)", P, 0.45, 0.0)
    w, m, a, c = calib(P)
    print(f"CALIB {name}: peor={w:.4f} media={m:.4f} a={a} c={c}", flush=True)
    for nm, (aa, cc) in (("calibrada", (a, c)), ("actual 0.45", (0.45, 0.0))):
        e = {k: np.sqrt(np.mean((aa * predict(X) + (1 - aa) * cc - labels_all[k]) ** 2)) for k, X in evals_all.items()}
        print(f"GUARD {name} contracción {nm}: peor={max(e.values()):.4f} media={np.mean(list(e.values())):.4f} | SA media={np.mean([v for k, v in e.items() if k[0].startswith('sa:')]):.4f} ext media={np.mean([v for k, v in e.items() if k[0].startswith('ext:')]):.4f}", flush=True)
