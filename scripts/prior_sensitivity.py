"""Which target priors consistent with the published benchmark (E[(y-0.1)^2] = 0.0606) would make
our model worse than the 0.1 constant? Uses only training data and the published constraint."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.variants import PRIORS, VARIANTS, _solve_upper, make_set_variant, prior_moment  # noqa: E402

SEED = 20261101
RECIPES = [["base", "prior_p20", "prior_p60", "ambient_pad"], ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full"]]
HELD = {"hard": ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"], "easy": ["13 Saldhana Bay", "2 Durban"]}
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
for p0, low in [(0.70, 0.05), (0.80, 0.05), (0.85, 0.05), (0.80, 0.30)]:
    name = f"p{int(p0*100)}_low{int(low*100)}"
    PRIORS[name] = dict(p0=p0, low=low, log=False); PRIORS[name]["high"] = _solve_upper(p0, low)
    print(name, "high", round(PRIORS[name]["high"], 3), "moment", round(prior_moment(PRIORS[name]), 4), flush=True)
rng = np.random.default_rng(SEED)
site_bgs = {pd.read_parquet(DATA / "sa/acoustics" / f"{cf.name.replace('_win.npy', '')}.parquet", columns=["site"]).site.iloc[0]:
            np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
tr_sites = [s for s in site_bgs if s not in sum(HELD.values(), [])]
models = []
for vs in RECIPES:
    per = 60_000 // (len(tr_sites) * len(vs)); Xs, Ys = [], []
    for s in tr_sites:
        for v in vs:
            X, Y = make_set_variant(rng, site_bgs[s], ref_tr, per, VARIANTS[v], amb[:9]); Xs.append(X); Ys.append(Y)
    F, _ = window_features(np.concatenate(Xs)); Y = np.concatenate(Ys); pos = Y > 0
    models.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                   lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)))
rows = []
for split, held in HELD.items():
    for pr in ["p47_unif", "p60_unif", "p70_low5", "p80_low5", "p85_low5", "p80_low30"]:
        for place in ["random", "full"]:
            cfg = dict(scaling="share", prior=pr, placement=place, ambient_pad=place == "full")
            Xe, Ye = [], []
            for s in held:
                X, Y = make_set_variant(rng, site_bgs[s], ref_val, 2000 // len(held), cfg, amb[9:]); Xe.append(X); Ye.append(Y)
            F = window_features(np.concatenate(Xe))[0]; Ye = np.concatenate(Ye)
            p = np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in models], axis=0), 0, 1)
            z = Ye == 0
            rows.append(dict(split=split, prior=pr, placement=place, rmse_model=np.sqrt(np.mean((p - Ye) ** 2)),
                             rmse_c01=np.sqrt(np.mean((0.1 - Ye) ** 2)), err_zero=np.sqrt(np.mean(p[z] ** 2)),
                             err_pos=np.sqrt(np.mean((p[~z] - Ye[~z]) ** 2)), bias_pos=(p[~z] - Ye[~z]).mean()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
