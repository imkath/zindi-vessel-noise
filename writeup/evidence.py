"""Acoustic evidence over the whole released sample: what kind of energy stands out inside each window.

Every window gets a purely descriptive label from two measured quantities (no model involved):
  n_hot  = minutes whose broadband level is more than 3 dB above the window median
  where  = mean excess relative to each band's own floor, below 200 Hz, 200 Hz to 2 kHz, and above 2 kHz
           (a rise is "above 2 kHz" when that group has the largest relative excess)
Labels: quiet (TAA < 0.10), diffuse (no hot minute), single-minute event, multi-minute rise dominated by
bands below 2 kHz, multi-minute rise dominated by bands above 2 kHz. They describe the signal, not its source.
Outputs: outputs/writeup/event_types_by_site.csv and evidence_examples.png (one deterministic example per label).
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
from zvn.tol import CENTRES  # noqa: E402

warnings.filterwarnings("ignore")
LOW, MID, HIGH = CENTRES < 200, (CENTRES >= 200) & (CENTRES <= 2000), CENTRES > 2000
LABELS = ["quiet", "diffuse", "single-minute event", "multi-minute rise, below 2 kHz", "multi-minute rise, above 2 kHz"]


def describe(X):
    lin = np.where(np.isfinite(X), 10 ** (X / 10), np.nan)
    floor = np.nanmedian(lin, axis=1, keepdims=True)
    exc = np.clip(lin - floor, 0, None)
    # excess relative to each band's own floor, so that quiet high bands are not swamped by loud low bands
    rel = np.nansum(exc, axis=1) / (floor[:, 0, :] * np.isfinite(lin).sum(axis=1) + 1e-30)
    frac = np.stack([rel[:, m].mean(axis=1) for m in (LOW, MID, HIGH)], axis=1)
    bb = 10 * np.log10(np.nansum(lin, axis=2)); bb[np.isnan(X).all(axis=2)] = np.nan
    n_hot = np.nansum(bb > np.nanmedian(bb, axis=1, keepdims=True) + 3, axis=1)
    taa = physical_share(X, 50)
    lab = np.where(taa < 0.10, 0, np.where(n_hot == 0, 1, np.where(n_hot == 1, 2, np.where(frac[:, 2] > np.maximum(frac[:, 0], frac[:, 1]), 4, 3))))
    return taa, n_hot, frac, lab


rows, keep = [], {}
for site, recorder, start, X, R in load_windows():
    taa, n_hot, frac, lab = describe(X)
    rows.append(pd.DataFrame({"site": site, "start": start, "taa": taa, "n_hot": n_hot, "label": lab}))
    for k in range(5):                                       # deterministic example per recorder: window closest to the label's 90th percentile of TAA
        m = np.where(lab == k)[0]
        if len(m) >= 20:
            j = m[np.argmin(np.abs(taa[m] - np.quantile(taa[m], 0.9)))]
            keep.setdefault(k, []).append((len(m), site, start[j], X[j], float(taa[j]), recorder))
d = pd.concat(rows, ignore_index=True)
T = (d.groupby("site")["label"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(5), fill_value=0))
T.columns = LABELS; T.insert(0, "windows", d.groupby("site").size())
T.loc["all sites (window-weighted)"] = [len(d)] + [float((d["label"] == k).mean()) for k in range(5)]
T.to_csv(OUT / "event_types_by_site.csv")
pd.set_option("display.width", 220); print(T.round(3).to_string())

fig, axes = plt.subplots(2, 5, figsize=(16, 5.6), gridspec_kw={"height_ratios": [3, 1.3]})
shown = []
for k in range(5):
    n, site, t0, X, taa, rec = max(keep[k], key=lambda z: z[0])   # example from the recorder with most windows of this label
    shown.append(dict(label=LABELS[k], site=site, recorder=rec, window_start=str(t0)[:16], taa=round(taa, 3), windows_with_label_at_recorder=n))
    rel = X - np.nanmedian(X, axis=0, keepdims=True)
    im = axes[0, k].imshow(rel.T, origin="lower", aspect="auto", cmap="magma", vmin=-3, vmax=15)
    axes[0, k].set_title(f"{LABELS[k]}\n{site_label(site)}\n{str(t0)[:16]}, TAA {taa:.2f}", fontsize=8)
    axes[0, k].set_yticks([0, 5, 10, 15, 20, 24]); axes[0, k].set_yticklabels([f"{CENTRES[i]:.0f}" for i in (0, 5, 10, 15, 20, 24)], fontsize=7)
    bb = 10 * np.log10(np.nansum(np.where(np.isfinite(X), 10 ** (X / 10), np.nan), axis=1)); bb[np.isnan(X).all(axis=1)] = np.nan
    axes[1, k].plot(range(15), bb - np.nanmedian(bb), marker="o", ms=3, color="black"); axes[1, k].axhline(3, color="grey", lw=0.8, ls="--")
    axes[1, k].set_xlabel("minute", fontsize=8); axes[1, k].tick_params(labelsize=7)
axes[0, 0].set_ylabel("band centre (Hz)", fontsize=8); axes[1, 0].set_ylabel("broadband, dB re window median", fontsize=8)
fig.colorbar(im, ax=axes[0, :], label="dB above the band's window median", shrink=0.9, pad=0.01)
fig.savefig(OUT / "evidence_examples.png", dpi=150, bbox_inches="tight"); plt.close(fig)
pd.DataFrame(shown).to_csv(OUT / "evidence_examples.csv", index=False)   # identifies the windows of the figure (appendix)
print(pd.DataFrame(shown).to_string(index=False)); print("figura escrita")
