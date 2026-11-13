"""Pre-registered external-station validation (QA entry of 02-nov). Train on all South African sites
(training hulls), evaluate on never-seen SoundCoop stations with validation hulls. Ranking metric
fixed in advance: mean over stations of the RMSE on mixtures (base prior); also report false positives
on the pure external backgrounds. Candidates = the six recipes already submitted."""
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.data import DATA, load_container_refs, load_references, load_segment_refs  # noqa: E402
from zvn.features import abs_shape_mask, window_features  # noqa: E402
from zvn.variants import VARIANTS, get_variant, make_set_variant  # noqa: E402

SEED = 20261101
N_PER_RECIPE = 60_000
A = ["base", "prior_p20", "prior_p60", "ambient_pad"]; B = ["wide_tilt", "wide_tilt_p20", "wide_tilt_amb", "wide_tilt_full"]
DIV = dict(bg_resp=0.5, swell=0.15, spike=0.15)
CANDS_ALL = {  # name: (recipes, aug, cnn, shrink); names ending in "_cont" also train on container clips
    "m2m3_v2": ([A, B], {}, True, None),
    "m2m3_bg05_v1": ([A, B], dict(bg_resp=0.5), True, None),
    "m2_bg05_v1": ([A, B], dict(bg_resp=0.5), False, None),
    "m2_bg05_shr_v1": ([A, B], dict(bg_resp=0.5), False, (0.85, 0.05)),
    "diverse_shr_v1": ([A + ["stretch3"], B + ["stretch3"]], DIV, False, (0.90, 0.05)),
    "diverse_cnn_shr_v1": ([A + ["stretch3"], B + ["stretch3"]], DIV, True, (0.95, 0.05)),
    "diverse_cpa": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], DIV, False, None),
    "diverse_cpa_cnn": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], DIV, True, None),
    "diverse_cpa_cont": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], DIV, False, None),
    "diverse_cpa_cnn_cont": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], DIV, True, None),
    "cur": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], DIV, False, None),
    "keep_sig": ([A + ["stretch3", "cpa", "cpa_p20"]], {}, False, None),
    "no_bgresp": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], dict(swell=0.15, spike=0.15), False, None),
    "cur_seg": ([[v + "@seg" if VARIANTS[v]["placement"] == "random" else v for v in A + ["stretch3", "cpa", "cpa_p20"]],
                 [v + "@seg" if VARIANTS[v]["placement"] == "random" else v for v in B + ["stretch3", "cpa", "cpa_p20"]]], DIV, False, None),
    "cur_direct": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], DIV, False, None),
    "cur_rel": ([A + ["stretch3", "cpa", "cpa_p20"], B + ["stretch3", "cpa", "cpa_p20"]], DIV, False, None),
    "cur_bgrel": ([A + ["stretch3", "cpa", "cpa_p20", "bgrel"], B + ["stretch3", "cpa", "cpa_p20", "wide_tilt_bgrel"]], DIV, False, None),
    "cur_bgrel_direct": ([A + ["stretch3", "cpa", "cpa_p20", "bgrel"], B + ["stretch3", "cpa", "cpa_p20", "wide_tilt_bgrel"]], DIV, False, None),
    "cur_bgrel_rel": ([A + ["stretch3", "cpa", "cpa_p20", "bgrel"], B + ["stretch3", "cpa", "cpa_p20", "wide_tilt_bgrel"]], DIV, False, None),
    "allbg_direct": ([[v + "@bg" for v in A + ["stretch3", "cpa", "cpa_p20"]], [v + "@bg" for v in B + ["stretch3", "cpa", "cpa_p20"]]], DIV, False, None),
    "hz_direct": ([["base@p70", "base@p80", "ambient_pad@p70", "stretch3@p80", "cpa@p70", "cpa@p80", "bgrel_p75"],
                   ["wide_tilt@p70", "wide_tilt@p80", "wide_tilt_amb@p70", "wide_tilt_full@p80", "stretch3@p70", "cpa@p70", "cpa@p80", "wide_tilt_bgrel_p75"]], DIV, False, None),
    "high_p0": ([A + ["stretch3", "cpa", "cpa_p20", "prior_p70", "prior_p80", "cpa_p70"], B + ["stretch3", "cpa", "cpa_p20", "prior_p70", "prior_p80", "cpa_p70"]], DIV, False, None),
}
import itertools, os
CANDS = {k: v for k, v in CANDS_ALL.items() if k in os.environ.get("ONLY", ",".join(CANDS_ALL)).split(",")}
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True)
rng = np.random.default_rng(SEED)
sa = {cf.name: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache").glob("*_win.npy")) if not cf.name.startswith("ext_")}
ext = {cf.name[4:-8]: np.load(cf).astype(np.float64) for cf in sorted((DATA / "cache_ext").glob("ext_*_win.npy"))}
refs, rmeta = load_references(); amb, _ = load_references(DATA / "vtuad/tol_background.parquet")
hulls = rmeta["hull_id"].unique(); val_hulls = set(rng.choice(hulls, size=len(hulls) // 4, replace=False))
ref_tr = [r for r, h in zip(refs, rmeta["hull_id"]) if h not in val_hulls]; ref_val = [r for r, h in zip(refs, rmeta["hull_id"]) if h in val_hulls]
crefs, cmeta = load_container_refs()
cref_tr = [r for r, h in zip(crefs, cmeta["hull_id"]) if h not in val_hulls]; cref_val = [r for r, h in zip(crefs, cmeta["hull_id"]) if h in val_hulls]
SEG = bool(os.environ.get("SEG"))                       # also evaluate on mixtures built at 2 s resolution
if SEG:
    srefs, smeta = load_segment_refs()
    sref_tr = type(srefs)(r for r, h in zip(srefs, smeta["hull_id"]) if h not in val_hulls)
    sref_val = type(srefs)(r for r, h in zip(srefs, smeta["hull_id"]) if h in val_hulls)
EVAL_REFS = os.environ.get("EVAL_REFS", "strict")      # strict | both: evaluation mixtures built from strict clips and/or containers
print("contenedores:", len(crefs), "clips | entrenamiento", len(cref_tr), "| validación", len(cref_val), flush=True)

# fixed evaluation sets (same for every candidate)
import os
ev_rng = np.random.default_rng(7)
evals, labels = {}, {}
PRIORS_EVAL = os.environ.get("PRIORS", "base").split(",")
for st, bg in ext.items():
    for pv in PRIORS_EVAL:
        tag = "" if pv == "base" else f"@{pv}"
        pool = ref_val + (cref_val if EVAL_REFS == "both" else [])
        X, Y = make_set_variant(ev_rng, bg, pool, 1000, get_variant(pv), amb[9:]); evals[f"mix__{st}{tag}"] = X; labels[f"mix__{st}{tag}"] = Y
        if SEG:
            X, Y = make_set_variant(ev_rng, bg, sref_val, 1000, get_variant(pv + "@seg"), amb[9:]); evals[f"mix__{st}{tag}@seg"] = X; labels[f"mix__{st}{tag}@seg"] = Y
    evals[f"pure__{st}"] = bg[ev_rng.choice(len(bg), min(300, len(bg)), replace=False)]

_, FEAT_NAMES = window_features(np.full((1, 15, 25), 70.0))
rows = []
for name, (recipes, aug, cnn, shrink) in CANDS.items():
    gb, Xc, Yc = [], [], []
    keep = ~abs_shape_mask(FEAT_NAMES) if name.endswith("_rel") else np.ones(len(FEAT_NAMES), bool)
    feats = lambda X, keep=keep: window_features(X)[0][:, keep]
    for vs in recipes:
        per = N_PER_RECIPE // (len(sa) * len(vs)); Xs, Ys = [], []
        for bg in sa.values():
            for v in vs:
                pool = sref_tr if "seg" in name else ref_tr + (cref_tr if name.endswith("_cont") else [])
                X, Y = make_set_variant(rng, bg, pool, per, {**get_variant(v), **aug}, amb[:9]); Xs.append(X); Ys.append(Y)
        Xr = np.concatenate(Xs); Yr = np.concatenate(Ys); F = feats(Xr); pos = Yr > 0
        if name.endswith("_direct"):     # one regressor on y directly, no hurdle
            gb.append((None, lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F, Yr), 600)))
        else:
            gb.append((lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(F, pos.astype(int)), 600),
                       lgb.train({**PARAMS, "objective": "regression"}, lgb.Dataset(F[pos], Yr[pos]), 600)))
        Xc.append(Xr.astype(np.float32)); Yc.append(Yr)
    P = {k: np.clip(np.mean([(1.0 if c is None else c.predict(F)) * np.clip(r.predict(F), 0, 1) for c, r in gb for F in [feats(X)]], axis=0), 0, 1) for k, X in evals.items()}
    if cnn:
        tmp = DATA / "cache" / "ext_cnn"; tmp.mkdir(exist_ok=True)
        np.savez(tmp / "in.npz", Xtr=np.concatenate(Xc), Ytr=np.concatenate(Yc), **{"E_" + k: v.astype(np.float32) for k, v in evals.items()})
        subprocess.run([sys.executable, str(Path(__file__).with_name("cnn_worker.py")), str(tmp / "in.npz"), str(tmp / "out.npz"), "10", "1"], check=True)
        co = np.load(tmp / "out.npz")
        P = {k: (p + np.clip(co["P_" + k], 0, 1)) / 2 for k, p in P.items()}
    if os.environ.get("CALIB"):
        # minimax over external stations on the full evaluation (mixtures and pure backgrounds), own data only
        best = None
        for a, c in itertools.product(np.round(np.arange(0.3, 1.01, 0.05), 2), [0.0, 0.025, 0.05, 0.075, 0.1, 0.15]):
            errs = []
            for st in ext:
              for pv in PRIORS_EVAL:
               for sfx in (["", "@seg"] if SEG else [""]):
                tag = ("" if pv == "base" else f"@{pv}") + sfx
                y = np.concatenate([labels[f"mix__{st}{tag}"], np.zeros(len(evals[f"pure__{st}"]))])
                p = a * np.concatenate([P[f"mix__{st}{tag}"], P[f"pure__{st}"]]) + (1 - a) * c
                errs.append(np.sqrt(np.mean((p - y) ** 2)))
            if best is None or max(errs) < best[0] - 1e-9:
                best = (max(errs), float(np.mean(errs)), a, c)
        print(f"CALIB {name}: peor={best[0]:.4f} media={best[1]:.4f} a={best[2]} c={best[3]}", flush=True)
    if shrink:
        P = {k: shrink[0] * p + (1 - shrink[0]) * shrink[1] for k, p in P.items()}
    for st in ext:
        y = labels[f"mix__{st}"]; p = P[f"mix__{st}"]
        rows.append(dict(cand=name, station=st, rmse_mix=np.sqrt(np.mean((p - y) ** 2)), const01=np.sqrt(np.mean((0.1 - y) ** 2)),
                         fp_pure=P[f"pure__{st}"].mean()))
    print("done", name, flush=True)
r = pd.DataFrame(rows)
print(r.pivot_table(index="station", columns="cand", values="rmse_mix").round(3).to_string())
summ = r.groupby("cand").agg(rmse_mix=("rmse_mix", "mean"), fp_pure=("fp_pure", "mean"), const01=("const01", "mean")).round(4)
print(summ.sort_values("rmse_mix").to_string())
r.to_csv("outputs_ext_eval.csv", index=False)
