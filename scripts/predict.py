"""Train the final M2 on all South African sites and VTUAD hulls, then predict Test.csv.

This is the only script that reads Test.csv, and only for inference (QA E1).
Outputs submissions/<name>.csv with ID, share_added_vessel, score_added_vessel.
"""
import argparse
import os
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, is_calm, load_references, load_segment_refs  # noqa: E402
from zvn.features import abs_shape_mask, window_features  # noqa: E402
from zvn.variants import get_variant, VARIANTS, make_set_variant  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--n-train", type=int, default=150_000)
ap.add_argument("--recipes", default="base,prior_p20,prior_p60,ambient_pad;wide_tilt,wide_tilt_p20,wide_tilt_amb,wide_tilt_full",
                help="semicolon-separated variant lists; one model per recipe, predictions averaged")
ap.add_argument("--seed", type=int, default=20261101)
ap.add_argument("--rounds", type=int, default=600)
ap.add_argument("--head", choices=["direct", "hurdle"], default="hurdle")
ap.add_argument("--cnn-seeds", default="1,2", help="comma-separated CNN seeds; empty string disables the CNN")
ap.add_argument("--cnn-epochs", type=int, default=10)
ap.add_argument("--shrink", default="", help="a,c: final share = a*share + (1-a)*c, calibrated on own validation (robust_eval.py)")
ap.add_argument("--ext-bg", action="store_true", help="also train on declared external backgrounds in data/cache_ext (NOAA SoundCoop HMD)")
ap.add_argument("--aug", default="", help="extra background augmentations, e.g. swell=0.15,spike=0.15")
ap.add_argument("--seg-refs", action="store_true", help="2 s VTUAD references (data/vtuad/seg_vessel.npz); needed for variants ending in @seg")
ap.add_argument("--calm-train", action="store_true", help="train only on calm background windows (zvn.data.is_calm; sites with >= 100 calm windows)")
ap.add_argument("--drop-abs-shape", action="store_true", help="drop absolute spectral-shape features (zvn.features.abs_shape_mask)")
ap.add_argument("--bg-resp", type=float, default=0.0, help="probability of the unknown-station background response augmentation")
args = ap.parse_args()

t0 = time.time()
# preflight: refuse to start a long run when the Mac is already swapping heavily (avoids multi-hour stalls)
import subprocess as _sp
_swap = _sp.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
_used = float(_swap.split("used = ")[1].split("M")[0]) if "used = " in _swap else 0.0
# stale swap lingers after pressure is gone, so only abort when free RAM is also low
_mp = _sp.run(["memory_pressure"], capture_output=True, text=True).stdout
_free = float(_mp.rsplit("percentage:", 1)[1].strip().rstrip("%")) if "percentage:" in _mp else 0.0
if _used > 3500 and _free < 25 and not os.environ.get("ZVN_IGNORE_SWAP"):
    sys.exit(f"Swap en uso {_used:.0f} MB y RAM libre {_free:.0f} %: el Mac está sin memoria. Cerrar navegadores o sesiones antes de correr (o ZVN_IGNORE_SWAP=1).")
rng = np.random.default_rng(args.seed)
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=args.seed, deterministic=True,
              force_row_wise=True, num_threads=4)
recipes = [r.split(",") for r in args.recipes.split(";")]
cnn_seeds = [int(x) for x in args.cnn_seeds.split(",") if x.strip()]
AUG = {k: float(v) for k, v in (kv.split("=") for kv in args.aug.split(",") if kv)}

site_bgs = {}
for cf in sorted((DATA / "cache").glob("*_win.npy")):
    assert cf.name[:2].isdigit(), f"unexpected background cache {cf.name}: only the 10 South African sites may train"
    site_bgs[cf.name] = np.load(cf).astype(np.float64)
assert len(site_bgs) == 10, f"expected 10 South African sites, found {len(site_bgs)}"
if args.ext_bg:
    for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy")):
        site_bgs[cf.name] = np.load(cf).astype(np.float64)
    assert len(site_bgs) == 15, f"expected 10 SA + 5 external stations, found {len(site_bgs)}"
if args.calm_train:
    site_bgs = {k: v[is_calm(v)] for k, v in site_bgs.items() if is_calm(v).sum() >= 100}
    print("fondos tranquilos:", {k[:-8]: len(v) for k, v in site_bgs.items()}, flush=True)
refs = load_segment_refs()[0] if args.seg_refs else load_references()[0]
amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
_, FEAT_NAMES = window_features(np.full((1, 15, 25), 70.0))
KEEP = ~abs_shape_mask(FEAT_NAMES) if args.drop_abs_shape else np.ones(len(FEAT_NAMES), bool)

regs, clfs, n_rows = [], [], 0
X_cnn, Y_cnn = [], []
for variants in recipes:
    per = args.n_train // (len(site_bgs) * len(variants))
    Xs, Ys = [], []
    for bg in site_bgs.values():
        for v in variants:
            X, Y = make_set_variant(rng, bg, refs, per, {**get_variant(v), "bg_resp": args.bg_resp, **AUG}, amb); Xs.append(X); Ys.append(Y)
    Xr = np.concatenate(Xs); Ftr, names = window_features(Xr); Ftr = Ftr[:, KEEP]; names = [n for n, k in zip(names, KEEP) if k]; Ytr = np.concatenate(Ys); n_rows += len(Ytr)
    if cnn_seeds:
        X_cnn.append(Xr.astype(np.float32)); Y_cnn.append(Ytr)
    del Xr, Xs
    import gc; gc.collect()
    pos = Ytr > 0
    clfs.append(lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(Ftr, pos.astype(int)), args.rounds))
    if args.head == "hurdle":   # E[y] = P(y > 0) * E[y | y > 0]; no threshold applied
        regs.append(lgb.train(PARAMS, lgb.Dataset(Ftr[pos], Ytr[pos]), args.rounds))
    else:
        regs.append(lgb.train(PARAMS, lgb.Dataset(Ftr, Ytr), args.rounds))
t_train = time.time() - t0

# ---- inference only ----
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
cols = [c for c in test.columns if c != "ID"]
Xte = test[cols].to_numpy(np.float64).reshape(-1, 15, 25)
t1 = time.time()
Fte = window_features(Xte)[0][:, KEEP]
if args.head == "hurdle":
    share = np.clip(np.mean([c.predict(Fte) * np.clip(r.predict(Fte), 0, 1) for c, r in zip(clfs, regs)], axis=0), 0, 1)
else:
    share = np.clip(np.mean([m.predict(Fte) for m in regs], axis=0), 0, 1)
score = np.clip(np.mean([m.predict(Fte) for m in clfs], axis=0), 0, 1)
t_inf = time.time() - t1

# ---- M3 temporal CNN in its own process (OpenMP clash with LightGBM), averaged with M2 ----
cnn_seeds = [int(x) for x in args.cnn_seeds.split(",") if x.strip()]
out = Path(__file__).resolve().parents[1] / "submissions"; out.mkdir(exist_ok=True)
if cnn_seeds:
    tmp = DATA / "cache" / "predict_cnn"; tmp.mkdir(exist_ok=True)
    np.savez(tmp / "in.npz", Xtr=np.concatenate(X_cnn), Ytr=np.concatenate(Y_cnn), E_test=Xte.astype(np.float32))
    cs, cq = [], []
    for sd in cnn_seeds:
        subprocess.run([sys.executable, str(Path(__file__).with_name("cnn_worker.py")), str(tmp / "in.npz"), str(tmp / f"out_{sd}.npz"),
                        str(args.cnn_epochs), str(sd), str(out / f"{args.name}_cnn{sd}.pt")], check=True)
        o = np.load(tmp / f"out_{sd}.npz"); cs.append(o["P_test"]); cq.append(o["Q_test"])
    share = np.clip((share + np.clip(np.mean(cs, axis=0), 0, 1)) / 2, 0, 1)
    score = np.clip((score + np.clip(np.mean(cq, axis=0), 0, 1)) / 2, 0, 1)

np.save(out / f"{args.name}_raw.npy", share)
if args.shrink:
    a_, c_ = (float(x) for x in args.shrink.split(","))
    share = np.clip(a_ * share + (1 - a_) * c_, 0, 1)

sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
sub = sample[["ID"]].merge(pd.DataFrame({"ID": test["ID"], "share_added_vessel": share, "score_added_vessel": score}), on="ID", how="left")
assert sub.shape[0] == 1500 and sub.notna().all().all() and sub.ID.is_unique
assert sub[["share_added_vessel", "score_added_vessel"]].apply(lambda c: c.between(0, 1).all()).all()
sub.to_csv(out / f"{args.name}.csv", index=False)
t_total = time.time() - t0
meta = dict(seg_refs=bool(args.seg_refs), calm_train=bool(args.calm_train), drop_abs_shape=bool(args.drop_abs_shape), ext_bg=bool(args.ext_bg), n_background_sources=len(site_bgs), aug=AUG, shrink=args.shrink, bg_resp=args.bg_resp, name=args.name, total_wall_seconds=round(t_total, 1), cnn_device=os.environ.get("ZVN_DEVICE", "cpu"), head=args.head, cnn_seeds=cnn_seeds, cnn_epochs=args.cnn_epochs, seed=args.seed, n_train=n_rows, recipes=recipes, rounds=args.rounds,
            gbdt_train_seconds=round(t_train, 1), gbdt_inference_seconds=round(t_inf, 2), machine=platform.platform(),
            )
(out / f"{args.name}.json").write_text(json.dumps(meta, indent=1))
for i, (r_, c_) in enumerate(zip(regs, clfs)):
    r_.save_model(str(out / f"{args.name}_reg{i}.txt")); c_.save_model(str(out / f"{args.name}_clf{i}.txt"))
print(json.dumps(meta, indent=1))
