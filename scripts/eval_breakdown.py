"""QA C6: hurdle A+B error by vessel type and target bin, on held-out sites and hulls (base variant)."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.mix import mix  # noqa: E402
from zvn.variants import VARIANTS, build_reference, make_set_variant, sample_prior  # noqa: E402

SEED = 20261101
RECIPES = [["base", "prior_p20", "prior_p60", "ambient_pad"], ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full"]]
HELD = ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks", "13 Saldhana Bay", "2 Durban"]
SMALL = {"pleasurecraft", "sailing", "fishing", "pilotvessel", "rescue"}
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
site_bgs = {pd.read_parquet(DATA / "sa/acoustics" / f"{cf.name.replace('_win.npy', '')}.parquet", columns=["site"]).site.iloc[0]:
            np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
tr_idx = [i for i, h in enumerate(rmeta["hull_id"]) if h not in val_hulls]
va_idx = [i for i, h in enumerate(rmeta["hull_id"]) if h in val_hulls]
tr_sites = [s for s in site_bgs if s not in HELD]

models = []
for vs in RECIPES:
    per = 60_000 // (len(tr_sites) * len(vs)); Xs, Ys = [], []
    for s in tr_sites:
        for v in vs:
            X, Y = make_set_variant(rng, site_bgs[s], [refs[i] for i in tr_idx], per, VARIANTS[v], amb[:9]); Xs.append(X); Ys.append(Y)
    F, _ = window_features(np.concatenate(Xs)); Y = np.concatenate(Ys); pos = Y > 0
    models.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                   lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Y[pos]), 600)))

rows = []; cfg = VARIANTS["base"]
for s in HELD:
    for _ in range(1500):
        j = va_idx[rng.integers(len(va_idx))]
        b = site_bgs[s][rng.integers(len(site_bgs[s]))]
        x, y = mix(b, build_reference(rng, refs[j], cfg, amb[9:]), sample_prior(rng, cfg["prior"]))
        lab = rmeta.label[j]
        rows.append(dict(site=s, x=x, y=y, tipo="menor" if lab in SMALL else ("desconocido" if lab == "background" else "grande"), label=lab))
df = pd.DataFrame(rows)
F = window_features(np.stack(df.x.to_numpy()))[0]
df["p"] = np.clip(np.mean([c.predict(F) * np.clip(r.predict(F), 0, 1) for c, r in models], axis=0), 0, 1)
df["err2"] = (df.p - df.y) ** 2
df["bin"] = pd.cut(df.y, [-0.001, 0.0, 0.1, 0.3, 0.6, 1.0], labels=["0", "0-0.1", "0.1-0.3", "0.3-0.6", ">0.6"])
pos = df[df.y > 0]
print("RMSE por tipo (solo y>0):"); print(pos.groupby("tipo").agg(n=("y", "size"), rmse=("err2", lambda e: np.sqrt(e.mean())), sesgo=("p", "mean"), y_medio=("y", "mean")).round(3))
print("\nRMSE y sesgo por tramo de y:"); print(df.groupby("bin", observed=True).apply(lambda g: pd.Series(dict(n=len(g), rmse=np.sqrt(g.err2.mean()), pred_media=g.p.mean(), y_media=g.y.mean())), include_groups=False).round(3))
print("\nRMSE por etiqueta (y>0, n>=40):"); t = pos.groupby("label").agg(n=("y", "size"), rmse=("err2", lambda e: np.sqrt(e.mean()))); print(t[t.n >= 40].round(3).sort_values("rmse"))
