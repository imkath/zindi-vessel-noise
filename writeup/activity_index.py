"""Relative transient acoustic activity by site and time, from the released South African recordings.

Index (per non-overlapping 15-minute window with at least 10 observed minutes):
    TAA = 1 - sum(min(E, floor)) / sum(E)
with floor the median per band over the window's observed minutes and the first minute after a recording
gap masked on the recorder's own timeline (start-up transient). It is the untrained physical estimator of scripts/physical_model.py
(q = 50, mask = 1). It measures energy that stands out inside the window; it is not vessel pressure.

Outputs (outputs/writeup/): activity_by_site.csv, activity_by_hour.csv, weekday_weekend.csv and two figures.
Uncertainty: block bootstrap over recording days (2000 resamples), which respects within-day autocorrelation.
Multiple comparisons across sites: Holm. Clock: export timestamps as released (time zone unverified).
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_windows, site_label  # noqa: E402
from zvn.baseline import physical_share  # noqa: E402

warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261111)
B = 2000

rows = []
for site, recorder, start, X, R in load_windows():
    lin = np.where(np.isfinite(X), 10 ** (X / 10), np.nan)
    rows.append(pd.DataFrame({"site": site, "recorder": recorder, "start": start, "taa": physical_share(X, 50), "taa_unmasked": physical_share(R, 50),
                              "level_db": 10 * np.log10(np.nanmedian(np.nansum(lin, axis=2), axis=1)),   # median broadband level, dB (export convention)
                              "n_obs": np.isfinite(X).all(axis=2).sum(axis=1)}))
d = pd.concat(rows, ignore_index=True)
d["day"] = d["start"].dt.floor("D"); d["hour"] = d["start"].dt.hour; d["weekend"] = d["start"].dt.dayofweek >= 5
d.to_parquet(OUT / "activity_windows.parquet", index=False)


def day_boot(g, stat):
    """Block bootstrap over days: stat(frame) recomputed on resampled days."""
    days = g["day"].unique(); by = {k: v for k, v in g.groupby("day")}
    out = np.empty(B)
    for b in range(B):
        out[b] = stat(pd.concat([by[k] for k in rng.choice(days, len(days), replace=True)]))
    return np.nanpercentile(out, [2.5, 97.5]), out


site_rows, wk_rows = [], []
for site, g in d.groupby("site"):
    ci, _ = day_boot(g, lambda x: x["taa"].mean())
    rho = g[["taa", "level_db"]].corr(method="spearman").iloc[0, 1]
    site_rows.append(dict(site=site, windows=len(g), days=g["day"].nunique(), first=str(g["start"].min())[:10], last=str(g["start"].max())[:10],
                          hours_covered=g["hour"].nunique(), taa_mean=g["taa"].mean(), ci_lo=ci[0], ci_hi=ci[1], taa_median=g["taa"].median(),
                          taa_unmasked_mean=g["taa_unmasked"].mean(), share_windows_gt_0_2=(g["taa"] > 0.2).mean(), spearman_taa_vs_level=rho))
    if g["weekend"].nunique() == 2 and g.loc[g["weekend"], "day"].nunique() >= 4:
        diff = lambda x: x.loc[~x["weekend"], "taa"].mean() - x.loc[x["weekend"], "taa"].mean()
        ci, boot = day_boot(g, diff)
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        wk_rows.append(dict(site=site, weekdays=g.loc[~g["weekend"], "day"].nunique(), weekend_days=g.loc[g["weekend"], "day"].nunique(),
                            diff_weekday_minus_weekend=diff(g), ci_lo=ci[0], ci_hi=ci[1], p_boot=max(p, 1 / B)))
S = pd.DataFrame(site_rows); W = pd.DataFrame(wk_rows).sort_values("p_boot").reset_index(drop=True)
m = len(W); W["p_holm"] = np.minimum(1, np.maximum.accumulate(W["p_boot"] * (m - np.arange(m))))
S.to_csv(OUT / "activity_by_site.csv", index=False); W.to_csv(OUT / "weekday_weekend.csv", index=False)
H = d.groupby(["site", "hour"]).agg(taa_mean=("taa", "mean"), windows=("taa", "size"), days=("day", "nunique")).reset_index()
H.to_csv(OUT / "activity_by_hour.csv", index=False)

pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False)); print(); print(W.round(4).to_string(index=False))

sites = list(S["site"])
piv = H.pivot(index="site", columns="hour", values="taa_mean").reindex(sites).reindex(columns=range(24))
cov = H.pivot(index="site", columns="hour", values="days").reindex(sites).reindex(columns=range(24))
fig, ax = plt.subplots(figsize=(10, 4.2))
im = ax.imshow(np.where(cov.to_numpy() >= 5, piv.to_numpy(), np.nan), aspect="auto", cmap="viridis")
ax.set_yticks(range(len(sites))); ax.set_yticklabels([site_label(s) for s in sites]); ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("Hour of day (export clock, time zone unverified)"); ax.set_title("Relative transient acoustic activity by site and hour")
fig.colorbar(im, ax=ax, label="mean TAA"); fig.tight_layout(); fig.savefig(OUT / "activity_site_hour.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 3.8))
Wp = W.sort_values("site")
ax.errorbar(Wp["diff_weekday_minus_weekend"], range(len(Wp)), xerr=[Wp["diff_weekday_minus_weekend"] - Wp["ci_lo"], Wp["ci_hi"] - Wp["diff_weekday_minus_weekend"]], fmt="o", color="black", capsize=3)
ax.axvline(0, color="grey", lw=1); ax.set_yticks(range(len(Wp))); ax.set_yticklabels([site_label(s) for s in Wp["site"]])
ax.set_xlabel("TAA on working days minus weekends (95 % interval, block bootstrap over days)"); fig.tight_layout(); fig.savefig(OUT / "weekday_weekend.png", dpi=160); plt.close(fig)
print("figuras escritas en", OUT)
