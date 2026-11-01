"""Leave-site-group-out validation of M2 (LightGBM on window features) with synthetic mixtures."""
import glob
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, background_windows, load_references, site_minute_grid  # noqa: E402
from zvn.features import window_features  # noqa: E402
from zvn.mix import make_set  # noqa: E402

SEED = 20261101
N_TRAIN, N_VAL = 120_000, 3_000
GROUPS = [["1 Richards Bay"], ["5 St Croix Island", "4 Bird Island"], ["7 St_Francis", "3 Cape_Recife", "6 Riy_Banks"],
          ["9 Fish Hoek", "10 Sea Point"], ["13 Saldhana Bay", "2 Durban"]]
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)

rng = np.random.default_rng(SEED)
cache = DATA / "cache"; cache.mkdir(exist_ok=True)
site_bgs = {}
for f in sorted(glob.glob(str(DATA / "sa/acoustics/*.parquet"))):
    cf = cache / (Path(f).stem + "_win.npy")
    if not cf.exists():
        X, meta = background_windows(site_minute_grid(f), stride=5)
        if len(X) > 40_000:
            X = X[np.random.default_rng(SEED).choice(len(X), 40_000, replace=False)]
        np.save(cf, X.astype(np.float32))
    site_bgs[pd.read_parquet(f, columns=["site"]).site.iloc[0]] = np.load(cf).astype(np.float64)

refs, rmeta = load_references()
hulls = rmeta["hull_id"].unique()
val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]
ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]


def balanced_pool(sites, n):
    """Equal number of mixtures per site so Richards Bay does not dominate."""
    per = n // len(sites); Xs, Ys = [], []
    for s in sites:
        X, Y, _ = make_set(rng, site_bgs[s], ref_tr, per); Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)


rows = []
for g in GROUPS:
    t0 = time.time()
    tr_sites = [s for s in site_bgs if s not in g]
    Xtr, Ytr = balanced_pool(tr_sites, N_TRAIN)
    Ftr, names = window_features(Xtr)
    model = lgb.train(PARAMS, lgb.Dataset(Ftr, Ytr), num_boost_round=600)
    for s in g:
        Xv, Yv, _ = make_set(rng, site_bgs[s], ref_val, N_VAL)
        p = np.clip(model.predict(window_features(Xv)[0]), 0, 1)
        z = Yv == 0
        rows.append(dict(site=s, rmse=np.sqrt(np.mean((p - Yv) ** 2)), rmse_c01=np.sqrt(np.mean((0.1 - Yv) ** 2)),
                         fp_mean=p[z].mean(), fp_p90=np.percentile(p[z], 90), rmse_pos=np.sqrt(np.mean((p[~z] - Yv[~z]) ** 2))))
    print(f"fold {g} done in {time.time() - t0:.0f}s", flush=True)

r = pd.DataFrame(rows)
print(r.round(3).to_string(index=False))
print("mean:", r[["rmse", "rmse_c01", "fp_mean", "rmse_pos"]].mean().round(3).to_dict())
imp = pd.Series(model.feature_importance("gain"), index=names).sort_values(ascending=False)
print(imp.head(15).round(0).to_string())
