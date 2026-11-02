"""Background augmentation with biological-like sound that is NOT part of the target.

Fish choruses: band-limited energy (centre 300 Hz-2 kHz, ~0.3 decade wide) that rises and falls
over minutes; snapping shrimp: broadband 2-8 kHz with minute-to-minute jitter (see Paisaje_Sonoro
note). The augmented sound is added to the background before mixing, so it counts in the mixture
denominator but never in the added-vessel numerator.
"""
import numpy as np

from zvn.tol import CENTRES

LOGF = np.log10(CENTRES)


def chorus(rng, bg_db):
    B = 10 ** (bg_db / 10)
    fc = rng.uniform(np.log10(300), np.log10(2000)); bw = rng.uniform(0.15, 0.35)
    shape_f = np.exp(-0.5 * ((LOGF - fc) / bw) ** 2)
    t = np.arange(15)
    kind = rng.integers(3); tau = rng.uniform(3, 20); t0 = rng.uniform(-5, 20)
    if kind == 0:   env = 1 / (1 + np.exp(-(t - t0) / (tau / 4)))          # rising
    elif kind == 1: env = 1 / (1 + np.exp((t - t0) / (tau / 4)))           # falling
    else:           env = np.exp(-0.5 * ((t - t0) / (tau / 2)) ** 2)        # bump
    level = 10 ** (rng.uniform(0, 15) / 10)                                 # peak vs band median
    band_med = np.nanmedian(B, axis=0)
    add = level * band_med[None, :] * shape_f[None, :] * env[:, None]
    return 10 * np.log10(np.where(np.isfinite(B), B + add, np.nan))


def shrimp(rng, bg_db):
    B = 10 ** (bg_db / 10)
    hf = (CENTRES >= 2000).astype(float)
    jitter = 10 ** (rng.normal(0, rng.uniform(1, 4), (15, 1)) / 10)
    level = 10 ** (rng.uniform(-5, 10) / 10)
    add = level * np.nanmedian(B, axis=0)[None, :] * hf[None, :] * jitter
    return 10 * np.log10(np.where(np.isfinite(B), B + add, np.nan))


def augment_background(rng, bg_db, p_chorus=0.3, p_shrimp=0.2):
    if rng.random() < p_chorus:
        bg_db = chorus(rng, bg_db)
    if rng.random() < p_shrimp:
        bg_db = shrimp(rng, bg_db)
    return bg_db


def startup_spike(rng, bg_db):
    """Recorder start / file-boundary transient seen in the South African data: an isolated minute
    15-30 dB above its neighbours across most bands (weaker in the top bands), often at position 0."""
    out = bg_db.copy()
    obs = np.where(np.isfinite(bg_db).all(axis=1))[0]
    if len(obs) == 0:
        return out
    n_sp = 1 if rng.random() < 0.7 else 2
    for _ in range(n_sp):
        k = obs[0] if rng.random() < 0.5 else rng.choice(obs)
        gain_db = rng.uniform(15, 30) - np.clip((LOGF - np.log10(3000)) * rng.uniform(0, 40), 0, None)
        out[k] = 10 * np.log10(10 ** (bg_db[k] / 10) * (1 + 10 ** (gain_db / 10)))
    return out


def augment_artifacts(rng, bg_db, p_spike=0.25):
    return startup_spike(rng, bg_db) if rng.random() < p_spike else bg_db


def station_response(rng, bg_db, max_tilt=12.0, max_ripple=6.0):
    """Unknown-station augmentation: a random smooth frequency response applied to the background only
    (in the test the added passage keeps the ONC hydrophone response; the background comes from a
    station whose response and soundscape we may never have seen)."""
    x = (LOGF - LOGF.mean()) / (LOGF.max() - LOGF.min())          # -0.5..0.5 across the 25 bands
    tilt = rng.uniform(-max_tilt, max_tilt) * (LOGF - 3.0)          # dB per decade around 1 kHz
    ripple = sum(rng.uniform(-max_ripple, max_ripple) / 2 * np.cos(2 * np.pi * rng.uniform(0.5, 2.0) * x + rng.uniform(0, 2 * np.pi))
                 for _ in range(2))
    return bg_db + (tilt + ripple)[None, :]


def loudness_swell(rng, bg_db, max_db=10.0):
    """Nuisance with zero target: the background itself swells and fades over minutes (wind, choruses,
    distant traffic), broadband, so a temporal rise alone is not evidence of an added passage.
    Idea taken from the public pilot shared on the challenge forum (blucca, thread 35443)."""
    t = np.arange(15)
    env = np.exp(-0.5 * ((t - rng.uniform(0, 14)) / rng.uniform(1.5, 6.0)) ** 2)
    return bg_db + rng.uniform(0, max_db) * env[:, None]
