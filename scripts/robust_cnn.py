"""Conservative model: compare training recipes and pick a global shrinkage p' = a*p + (1-a)*c by
minimax RMSE over our own scenarios, including out-of-domain ones. No test data or scores are used
(staff: a global coefficient is allowed if calibrated on own training/validation data)."""
import itertools
import subprocess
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
RECIPES = [["base", "prior_p20", "prior_p60", "ambient_pad"], ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full"]]
TRAIN_OPTS = {"diverse": dict(bg_resp=0.5, swell=0.15, spike=0.15)}
EXTRA_RECIPE = {"diverse": ["stretch3"]}
HELD = {"hard": ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"], "easy": ["13 Saldhana Bay", "2 Durban"]}
STRONG = dict(bg_resp=1.0, bg_resp_kw=dict(max_tilt=20.0, max_ripple=10.0))
SCEN = {
    "base": VARIANTS["base"], "full_window": VARIANTS["full_window"], "prior_logu": VARIANTS["prior_logu"], "hf_down": VARIANTS["hf_down"],
    "ood_station": {**VARIANTS["base"], **STRONG},
    "ood_swell": {**VARIANTS["base"], "swell": 0.5, "swell_db": 15.0},
    "ood_both": {**VARIANTS["base"], **STRONG, "swell": 0.5, "swell_db": 15.0},
    "ood_both_p60": {**VARIANTS["prior_p60"], **STRONG, "swell": 0.5, "swell_db": 15.0},
    "ood_spikes": {**VARIANTS["base"], "spike": 0.6},
    "ood_all_stretch": {**VARIANTS["base"], **STRONG, "swell": 0.5, "swell_db": 15.0, "spike": 0.4, "stretch": (1.0, 3.0)},
}
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
site_bgs = {pd.read_parquet(DATA / "sa/acoustics" / f"{cf.name.replace('_win.npy', '')}.parquet", columns=["site"]).site.iloc[0]:
            np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
tr_sites = [s for s in site_bgs if s not in sum(HELD.values(), [])]

models = {}
Xcnn, Ycnn = [], []
for name, opt in TRAIN_OPTS.items():
    ms = []
    for vs in [r + EXTRA_RECIPE.get(name, []) for r in RECIPES]:
        per = 60_000 // (len(tr_sites) * len(vs)); Xs, Ys = [], []
        for s in tr_sites:
            for v in vs:
                X, Y = make_set_variant(rng, site_bgs[s], ref_tr, per, {**VARIANTS[v], **opt}, amb[:9]); Xs.append(X); Ys.append(Y)
        Xr = np.concatenate(Xs); F, _ = window_features(Xr); Y = np.concatenate(Ys); pos = Y > 0
        Xcnn.append(Xr.astype(np.float32)); Ycnn.append(Y)
        ms.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                   lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)))
    models[name] = ms
    print("trained", name, flush=True)

evals, labels = {}, {}
for split, held in HELD.items():
    for sc, cfg in SCEN.items():
        Xe, Ye = [], []
        for s in held:
            X, Y = make_set_variant(rng, site_bgs[s], ref_val, 2000 // len(held), cfg, amb[9:]); Xe.append(X); Ye.append(Y)
        key = f"{split}/{sc}"; evals[key] = np.concatenate(Xe); labels[key] = np.concatenate(Ye)
tmp = DATA / "cache" / "robust_cnn"; tmp.mkdir(exist_ok=True)
np.savez(tmp / "in.npz", Xtr=np.concatenate(Xcnn), Ytr=np.concatenate(Ycnn), **{"E_" + k.replace("/", "__"): v.astype(np.float32) for k, v in evals.items()})
subprocess.run([sys.executable, str(Path(__file__).with_name("cnn_worker.py")), str(tmp / "in.npz"), str(tmp / "out.npz"), "10", "1"], check=True)
co = np.load(tmp / "out.npz")
preds = {"diverse": {}, "cnn": {}, "diverse+cnn": {}}
for key, X in evals.items():
    F = window_features(X)[0]
    g = np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in models["diverse"]], axis=0), 0, 1)
    c = np.clip(co["P_" + key.replace("/", "__")], 0, 1)
    preds["diverse"][key] = g; preds["cnn"][key] = c; preds["diverse+cnn"][key] = (g + c) / 2
models = preds

rows = []
for k in models:
    for key, y in labels.items():
        p = preds[k][key]
        rows.append(dict(model=k, scenario=key, rmse=np.sqrt(np.mean((p - y) ** 2)), const01=np.sqrt(np.mean((0.1 - y) ** 2)), fp=p[y == 0].mean()))
r = pd.DataFrame(rows)
print(r.pivot_table(index="scenario", columns="model", values=["rmse", "const01"]).round(3).to_string())

print("\nMinimax shrinkage p' = a*p + (1-a)*c over all scenarios:")
for k in models:
    best = None
    for a, c in itertools.product(np.round(np.arange(0, 1.01, 0.05), 2), [0.05, 0.1, 0.15, 0.2, 0.25]):
        worst = max(np.sqrt(np.mean((a * preds[k][key] + (1 - a) * c - y) ** 2)) for key, y in labels.items())
        mean = np.mean([np.sqrt(np.mean((a * preds[k][key] + (1 - a) * c - y) ** 2)) for key, y in labels.items()])
        if best is None or worst < best[0] - 1e-9:
            best = (worst, mean, a, c)
    raw_worst = max(np.sqrt(np.mean((preds[k][key] - y) ** 2)) for key, y in labels.items())
    print(f"  {k}: sin contracción peor={raw_worst:.3f} | mejor a={best[2]}, c={best[3]} -> peor={best[0]:.3f}, media={best[1]:.3f}")
