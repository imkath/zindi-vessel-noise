"""M1 as a complete model (11-nov): untrained physical estimator, share = a * physical_share(window).

physical_share = 1 - sum(min(E, floor_q)) / sum(E), floor_q = q-th percentile per band over the window's
observed minutes; optionally the first minute after a gap is masked (startup transient). No training data
enters the estimator; only the percentile q, the masking and the global scale a are chosen, all on own
validation (held-out South African periods and never-seen external stations, validation hulls).

Without arguments: validation table and the scale by the fixed rule (minimax over evaluation sets).
With --predict NAME --q Q --mask 0|1 --a A: write submissions/NAME.csv (Test.csv read for inference only).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.baseline import physical_share  # noqa: E402
from zvn.data import DATA, load_references  # noqa: E402
from zvn.features import mask_post_gap  # noqa: E402
from zvn.variants import get_variant, make_set_variant  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--predict"); ap.add_argument("--q", type=int, default=30); ap.add_argument("--mask", type=int, default=1); ap.add_argument("--a", type=float)
args = ap.parse_args()


def estimate(X, q, mask):
    return physical_share(mask_post_gap(X) if mask else X, q)


def auc(pos, s):
    r = rankdata(s); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


if args.predict:
    assert args.a is not None
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})                      # inference only
    cols = [c for c in test.columns if c != "ID"]
    p = estimate(test[cols].to_numpy(np.float64).reshape(-1, 15, 25), args.q, args.mask)
    p = np.where(np.isfinite(p), p, 0.0)
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
    sub = sample[["ID"]].merge(pd.DataFrame({"ID": test["ID"], "share_added_vessel": np.clip(args.a * p, 0, 1), "score_added_vessel": np.clip(p, 0, 1)}), on="ID", how="left")
    assert not sub.isna().any().any() and len(sub) == len(sample)
    out = Path(__file__).resolve().parents[1] / "submissions"
    sub.to_csv(out / f"{args.predict}.csv", index=False)
    (out / f"{args.predict}.json").write_text(json.dumps(dict(name=args.predict, model="physical_share", q=args.q, mask_post_gap=bool(args.mask), a=args.a, trained=False), indent=1))
    print("escrito", args.predict)
    sys.exit()

rng = np.random.default_rng(20261111); pools = {}
for cf in sorted((DATA / "cache_calm").glob("*.npz")):
    te = np.load(cf)["te"].astype(np.float64)
    if len(te) >= 200:
        pools[f"sa:{cf.stem}"] = te[rng.choice(len(te), min(len(te), 3000), replace=False)]
pools.update({f"ext:{cf.name[4:-8]}": np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy"))})
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); vh = set(np.random.default_rng(20261101).choice(hulls, size=len(hulls) // 4, replace=False))
ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in vh]
ev = np.random.default_rng(7); sets = {}
for st, bg in pools.items():
    for fam in ("base", "prior_p20", "prior_p60", "prior_logu", "bgrel"):                 # the fixed rule's five families
        X, Y = make_set_variant(ev, bg, ref_val, 300, get_variant(fam), amb[9:])
        pure = bg[ev.choice(len(bg), min(100, len(bg)), replace=False)]
        sets[(st, fam)] = (np.concatenate([X, pure]), np.concatenate([Y, np.zeros(len(pure))]))
rows = []
for q in (10, 30, 50):
    for mask in (0, 1):
        P = {k: estimate(X, q, mask) for k, (X, _) in sets.items()}
        P = {k: np.where(np.isfinite(v), v, 0.0) for k, v in P.items()}
        A = {g: np.mean([auc(sets[k][1] > 0, P[k]) for k in sets if k[0].startswith(g)]) for g in ("sa", "ext")}
        best = min(((max(float(np.sqrt(np.mean((a * P[k] - sets[k][1]) ** 2))) for k in sets), a) for a in np.round(np.arange(0.05, 1.001, 0.05), 2)))
        mean_at = float(np.mean([np.sqrt(np.mean((best[1] * P[k] - sets[k][1]) ** 2)) for k in sets]))
        print(f"q={q:2d} mask={mask} AUC sa={A['sa']:.3f} ext={A['ext']:.3f} | regla: a={best[1]} peor={best[0]:.4f} media={mean_at:.4f}", flush=True)
print("constante en la media (referencia): peor", round(max(float(np.sqrt(np.mean((y.mean() - y) ** 2))) for _, y in sets.values()), 4))
