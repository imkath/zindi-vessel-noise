"""Generator variants: plausible ways the organisers may have built the test mixtures.

The organisers only state that VTUAD passages were converted to minute bands, that absolute gain
was discarded and that time trajectories, relative channel and energy were varied. Everything else
(scaling rule, ambient padding, placement, target prior) is unknown, so models are trained on some
variants and judged by their worst case on variants they never saw.
"""
import numpy as np

from zvn.bioaug import augment_artifacts, augment_background, loudness_swell, station_response
from zvn.mix import N_MIN, mix, mix_bg_relative, place_reference, place_segments, segments_to_minutes, stretch_time
from zvn.tol import CENTRES


def _solve_upper(p0, low, target=0.0606, c=0.1, log=False):
    """Upper bound b of the positive-target distribution so that E[(y - c)^2] == target."""
    def moment(b):
        y = np.exp(np.linspace(np.log(low), np.log(b), 4001)) if log else np.linspace(low, b, 4001)
        return p0 * c**2 + (1 - p0) * np.mean((y - c) ** 2)
    lo, hi = low + 1e-4, 0.999
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if moment(mid) < target else (lo, mid)
    return (lo + hi) / 2


PRIORS = {
    "p47_unif": dict(p0=0.47, low=0.02, log=False),
    "p20_unif": dict(p0=0.20, low=0.02, log=False),
    "p60_unif": dict(p0=0.60, low=0.02, log=False),
    "p15_logu": dict(p0=0.15, low=0.01, log=True),
    "p70_u05": dict(p0=0.70, low=0.05, log=False),
    "p80_u30": dict(p0=0.80, low=0.30, log=False),
}
def prior_moment(p, c=0.1):
    y = np.exp(np.linspace(np.log(p["low"]), np.log(p["high"]), 4001)) if p["log"] else np.linspace(p["low"], p["high"], 4001)
    return p["p0"] * c**2 + (1 - p["p0"]) * np.mean((y - c) ** 2)


for _k, _p in PRIORS.items():
    _p["high"] = _solve_upper(_p["p0"], _p["low"], log=_p["log"])
    # every prior must actually satisfy the published benchmark constraint (QA B7)
    assert abs(prior_moment(_p) - 0.0606) < 5e-4, f"prior {_k} cannot meet E[(y-0.1)^2]=0.0606"


def sample_prior(rng, name):
    p = PRIORS[name]
    if rng.random() < p["p0"]:
        return 0.0
    if p["log"]:
        return float(np.exp(rng.uniform(np.log(p["low"]), np.log(p["high"]))))
    return float(rng.uniform(p["low"], p["high"]))


def ambient_segment(rng, ambient_refs, n=N_MIN):
    a = ambient_refs[rng.integers(len(ambient_refs))]
    s = rng.integers(0, max(1, a.shape[0] - n + 1))
    seg = a[s : s + n]
    if seg.shape[0] < n:
        seg = np.vstack([seg, seg[-1:].repeat(n - seg.shape[0], 0)])
    return seg


def cpa_passage(rng, ref):
    """Synthetic passage with a physical closest-point-of-approach envelope (15 x 25 linear power).

    Spectral template = mean spectrum of a real VTUAD passage. Received level relative to the CPA:
    -10*k*log10(1 + ((t - t0)/tau)^2), tau = CPA distance / speed in minutes, k = 1.5 (shallow) to 2
    (spherical). Away from the CPA low frequencies lose more (range-dependent low-frequency cutoff),
    so the envelope is coherent across bands but not identical in every band.
    """
    template = ref.mean(axis=0)
    t = np.arange(N_MIN, dtype=float)
    t0 = rng.uniform(-3, N_MIN + 2); tau = np.exp(rng.uniform(np.log(1.0), np.log(8.0))); k = rng.uniform(1.5, 2.0)
    rel_r2 = 1 + ((t - t0) / tau) ** 2                                      # (range / CPA range)^2
    env_db = -5 * k * np.log10(rel_r2)                                     # = -10*k*log10(r/d), r/d = sqrt(rel_r2)
    lf_db = -rng.uniform(0, 6) * np.log10(rel_r2)[:, None] * np.clip(np.log10(150.0 / CENTRES), 0, None)[None, :]
    out = template[None, :] * 10 ** ((env_db[:, None] + lf_db) / 10)
    tilt = rng.uniform(-15.0, 12.0)
    return out * 10 ** (tilt * np.log10(CENTRES / 1000.0) / 10)


# upper SNR bound (dB) per zero fraction so that E[(y - 0.1)^2] ~= 0.0606 on training backgrounds (11-nov)
BG_SNR_HI = {0.20: 8.0, 0.47: 11.5, 0.60: 14.0}


def get_variant(name):
    """VARIANTS lookup; a trailing "@seg" switches random placement to 2 s resolution (place_segments)."""
    if name.endswith("@bg"):   # same placement and channel, energy set relative to the typical background (dB-uniform)
        cfg = dict(VARIANTS[name[:-3]])
        assert cfg["scaling"] == "share", f"@bg replaces share scaling, not {cfg['scaling']}"
        p0 = PRIORS[cfg.pop("prior")]["p0"]
        return {**cfg, "scaling": "bgrel", "p0": p0, "snr_db": (-20.0, BG_SNR_HI[p0])}
    for sfx, prior in (("@p70", "p70_u05"), ("@p80", "p80_u30")):   # same placement and channel, high-zero prior
        if name.endswith(sfx):
            cfg = dict(VARIANTS[name[: -len(sfx)]])
            assert cfg["scaling"] == "share", f"{sfx} replaces a share prior, not {cfg['scaling']} scaling"
            return {**cfg, "prior": prior}
    if name.endswith("@seg"):
        cfg = dict(VARIANTS[name[:-4]])
        assert cfg["placement"] == "random", f"@seg only replaces random placement, not {cfg['placement']}"
        return {**cfg, "placement": "seg"}
    return VARIANTS[name]


def build_reference(rng, ref, cfg, ambient_refs, seg_res=False):
    """15 x 25 linear reference following the variant's placement and padding rules.

    With seg_res the reference is a (2 s segments x 25) array; placements other than "seg" use its minute means."""
    if cfg["placement"] == "seg":
        assert seg_res, "placement 'seg' needs 2 s segment references"
        out = place_segments(rng, ref, stretch=cfg.get("stretch", (0.6, 1.6)), p_cut=cfg.get("p_cut", 0.5), tilt_range=cfg.get("tilt_range"))
        ref = None
    elif seg_res:
        ref = segments_to_minutes(ref)
    if cfg["placement"] == "seg":
        pass
    elif cfg["placement"] == "cpa":
        out = cpa_passage(rng, ref)
    elif cfg["placement"] == "tile":           # clip repeated cyclically: fills the window, keeps its real minute-to-minute variation
        k = ref.shape[0]; r = ref[(rng.integers(k) + np.arange(N_MIN)) % k]
        out = place_reference(rng, r, stretch=None, p_cut=cfg.get("p_cut", 0.5), tilt_range=cfg.get("tilt_range"))
    elif cfg["placement"] == "flat":           # clip mean spectrum held constant over the whole window
        out = place_reference(rng, np.tile(ref.mean(axis=0), (N_MIN, 1)), stretch=None, p_cut=cfg.get("p_cut", 0.5), tilt_range=cfg.get("tilt_range"))
    elif cfg["placement"] == "full":           # passage stretched over the whole window
        r = stretch_time(ref, N_MIN / ref.shape[0])[:N_MIN]
        out = place_reference(rng, r, stretch=None, p_cut=cfg.get("p_cut", 0.5), tilt_range=cfg.get("tilt_range"))
    elif cfg["placement"] == "center":
        out = place_reference(rng, ref, stretch=cfg.get("stretch", (0.6, 1.6)), p_cut=cfg.get("p_cut", 0.5), tilt_range=cfg.get("tilt_range"))
        k = int((out.sum(1) > 0).sum())
        if 0 < k < N_MIN:
            rows = out[out.sum(1) > 0]; out = np.zeros_like(out); s = (N_MIN - k) // 2; out[s : s + k] = rows
    else:                                     # random offset (default)
        out = place_reference(rng, ref, stretch=cfg.get("stretch", (0.6, 1.6)), p_cut=cfg.get("p_cut", 0.5), tilt_range=cfg.get("tilt_range"))
    if cfg.get("ambient_pad") and ambient_refs:
        on = out.sum(1) > 0
        if on.any() and (~on).any():
            amb = ambient_segment(rng, ambient_refs)
            floor = np.min(out[on], axis=0)                       # quietest passage minute ~ its own ambient
            amb = amb * (floor / np.maximum(np.median(amb, axis=0), 1e-30))
            out[~on] = amb[~on]
    return out


def null_reference(rng, cfg, ambient_refs):
    """Non-vessel addition (hypothesis 9): a VTUAD ambient recording treated like a passage reference.
    Half the time the whole recording (it then fills the window), half a 2-10 minute excerpt."""
    a = ambient_refs[rng.integers(len(ambient_refs))]
    if rng.random() < 0.5:
        k = int(rng.integers(2, 11)); s0 = int(rng.integers(0, max(1, a.shape[0] - k + 1))); a = a[s0: s0 + k]
    return build_reference(rng, a, {**cfg, "ambient_pad": False}, None)


def make_set_variant(rng, bgs, refs, n, cfg, ambient_refs=None):
    """cfg["null_add"]: probability that a zero-target window carries a non-vessel ONC addition (same energy
    rule as a passage, target stays 0), so the target distribution is unchanged."""
    null = cfg.get("null_add", 0.0) if ambient_refs else 0.0
    X = np.empty((n, N_MIN, bgs.shape[2])); Y = np.empty(n)
    for i in range(n):
        b = bgs[rng.integers(len(bgs))]
        if cfg.get("bio"):
            b = augment_background(rng, b, *cfg["bio"])
        if cfg.get("bg_resp") and rng.random() < cfg["bg_resp"]:
            b = station_response(rng, b, **cfg.get("bg_resp_kw", {}))
        if cfg.get("swell") and rng.random() < cfg["swell"]:
            b = loudness_swell(rng, b, cfg.get("swell_db", 10.0))
        if cfg.get("spike"):
            b = augment_artifacts(rng, b, cfg["spike"])
        r = build_reference(rng, refs[rng.integers(len(refs))], cfg, ambient_refs, seg_res=getattr(refs, "seg_res", False))
        if cfg["scaling"] == "snr":           # absolute ratio of reference to background energy
            if rng.random() < cfg.get("p0", 0.4):
                X[i], Y[i] = b.copy(), 0.0; continue
            B = 10 ** (b / 10); obs = np.isfinite(B)
            snr = 10 ** (rng.uniform(*cfg.get("snr_db", (-20.0, 5.0))) / 10)
            y = snr * B[obs].sum() / (snr * B[obs].sum() + B[obs].sum())  # share implied by the SNR
            X[i], Y[i] = mix(b, r, y)
        elif cfg["scaling"] == "bgrel":       # vessel level relative to the window's typical background, share follows
            if rng.random() < cfg["p0"]:
                if null and rng.random() < null:      # zero-target window carrying a non-vessel ONC addition
                    X[i] = mix_bg_relative(b, null_reference(rng, cfg, ambient_refs), 10 ** (rng.uniform(*cfg["snr_db"]) / 10))[0]; Y[i] = 0.0
                else:
                    X[i], Y[i] = b.copy(), 0.0
                continue
            X[i], Y[i] = mix_bg_relative(b, r, 10 ** (rng.uniform(*cfg["snr_db"]) / 10))
        else:
            y = sample_prior(rng, cfg["prior"])
            if y == 0 and null and rng.random() < null:
                ys = 0.0
                while ys == 0:
                    ys = sample_prior(rng, cfg["prior"])
                X[i] = mix(b, null_reference(rng, cfg, ambient_refs), ys)[0]; Y[i] = 0.0
            else:
                X[i], Y[i] = mix(b, r, y)
    return X, Y


VARIANTS = {
    "base":        dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=False),
    "prior_p20":   dict(scaling="share", prior="p20_unif", placement="random", ambient_pad=False),
    "prior_p60":   dict(scaling="share", prior="p60_unif", placement="random", ambient_pad=False),
    "prior_logu":  dict(scaling="share", prior="p15_logu", placement="random", ambient_pad=False),
    "ambient_pad": dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=True),
    "full_window": dict(scaling="share", prior="p47_unif", placement="full", ambient_pad=False),
    "tile":        dict(scaling="share", prior="p47_unif", placement="tile", ambient_pad=False),
    "flat":        dict(scaling="share", prior="p47_unif", placement="flat", ambient_pad=False),
    "wide_tilt_tile": dict(scaling="share", prior="p47_unif", placement="tile", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    "wide_tilt_flat": dict(scaling="share", prior="p47_unif", placement="flat", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    "tile_bgrel":  dict(scaling="bgrel", p0=0.47, snr_db=(-20.0, 11.5), placement="tile", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    "centered":    dict(scaling="share", prior="p47_unif", placement="center", ambient_pad=False),
    # vessel level relative to the window's typical background (share follows); SNR range set on training
    # backgrounds so that E[(y - 0.1)^2] ~= 0.0606, the benchmark constraint (07-nov)
    "bgrel":       dict(scaling="bgrel", p0=0.47, snr_db=(-20.0, 11.5), placement="random", ambient_pad=False),
    "wide_tilt_bgrel": dict(scaling="bgrel", p0=0.47, snr_db=(-20.0, 11.5), placement="random", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    # 75 % zeros, level relative to the background; range set on training backgrounds for the benchmark constraint (13-nov)
    "bgrel_p75":   dict(scaling="bgrel", p0=0.75, snr_db=(-10.0, 15.0), placement="random", ambient_pad=False),
    "wide_tilt_bgrel_p75": dict(scaling="bgrel", p0=0.75, snr_db=(-10.0, 15.0), placement="random", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    "snr_scaling": dict(scaling="snr", p0=0.4, snr_db=(-20.0, 5.0), placement="random", ambient_pad=False),
    "tilt_strong": dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=False, tilt_range=(-12.0, 12.0)),
    "hf_down":     dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=False, tilt_range=(-15.0, -8.0)),
    "wide_tilt":   dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    "wide_tilt_p20": dict(scaling="share", prior="p20_unif", placement="random", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    "wide_tilt_amb": dict(scaling="share", prior="p60_unif", placement="random", ambient_pad=True, tilt_range=(-15.0, 12.0)),
    "wide_tilt_full": dict(scaling="share", prior="p47_unif", placement="full", ambient_pad=False, tilt_range=(-15.0, 12.0)),
    "stretch3":    dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=False, stretch=(1.0, 3.0), tilt_range=(-15.0, 12.0)),
    "cpa":         dict(scaling="share", prior="p47_unif", placement="cpa", ambient_pad=False),
    "cpa_p20":     dict(scaling="share", prior="p20_unif", placement="cpa", ambient_pad=False),
    "prior_p70":   dict(scaling="share", prior="p70_u05", placement="random", ambient_pad=False),
    "prior_p80":   dict(scaling="share", prior="p80_u30", placement="random", ambient_pad=False),
    "cpa_p70":     dict(scaling="share", prior="p70_u05", placement="cpa", ambient_pad=False),
    "hf_extreme":  dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=False, tilt_range=(-20.0, -12.0)),
    "no_aug":      dict(scaling="share", prior="p47_unif", placement="random", ambient_pad=False, stretch=None, p_cut=0.0),
}
