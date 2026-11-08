"""Synthetic mixtures: South African background + scaled VTUAD passage, target on observed cells."""
import numpy as np

from zvn.tol import CENTRES

N_MIN = 15


def sample_target(rng, p0, low, high):
    return 0.0 if rng.random() < p0 else rng.uniform(low, high)


def stretch_time(ref, factor):
    """Resample a passage along time (linear interpolation of log power), keeping at least one minute."""
    k = ref.shape[0]
    n = max(1, int(round(k * factor)))
    if n == k:
        return ref
    src = np.linspace(0, k - 1, n)
    logp = np.log(np.maximum(ref, 1e-30))  # guard against exact zeros
    out = np.empty((n, ref.shape[1]))
    for b in range(ref.shape[1]):
        out[:, b] = np.interp(src, np.arange(k), logp[:, b])
    return np.exp(out)


def low_cut(fc_hz, slope_db_oct=12.0):
    """Gain per band of a smooth high-pass (shallow-water modal cutoff), 1 above fc."""
    octs = np.log2(np.maximum(fc_hz / CENTRES, 1.0))
    return 10 ** (-slope_db_oct * octs / 10)


def place_reference(rng, ref, max_tilt_db=6.0, stretch=(0.6, 1.6), p_cut=0.5, cut_hz=(30.0, 150.0), tilt_range=None):
    """Put a passage (k x 25 linear power) at a random offset inside 15 minute slots.

    Varies the time trajectory (stretch, offset, crop) and the relative channel
    (spectral tilt around 1 kHz and, with probability p_cut, a low-frequency cutoff).
    """
    if stretch is not None:
        ref = stretch_time(ref, np.exp(rng.uniform(np.log(stretch[0]), np.log(stretch[1]))))
    k = ref.shape[0]
    if k > N_MIN:
        s = rng.integers(0, k - N_MIN + 1)
        ref, k = ref[s : s + N_MIN], N_MIN
    out = np.zeros((N_MIN, ref.shape[1]))
    off = rng.integers(0, N_MIN - k + 1)
    lo, hi = tilt_range if tilt_range is not None else (-max_tilt_db, max_tilt_db)
    tilt = rng.uniform(lo, hi)  # dB per decade around 1 kHz
    gain_f = 10 ** (tilt * np.log10(CENTRES / 1000.0) / 10)
    if rng.random() < p_cut:
        gain_f = gain_f * low_cut(rng.uniform(*cut_hz))
    out[off : off + k] = ref * gain_f
    return out


def mix(bg_db, ref_lin, y, eps=1e-30):
    """Scale ref so that sum(added)/sum(mixture) == y over cells observed in the background."""
    B = 10 ** (bg_db / 10)
    obs = np.isfinite(B)
    sb, sr = B[obs].sum(), ref_lin[obs].sum()
    if y <= 0 or sr <= eps:
        return bg_db.copy(), 0.0
    g = y * sb / ((1 - y) * sr)
    M = np.where(obs, B + g * ref_lin, np.nan)
    y_true = (g * ref_lin[obs]).sum() / M[obs].sum()
    return 10 * np.log10(M), float(y_true)


def make_set(rng, bgs, refs, n, p0=0.47, low=0.02, high=0.7, max_tilt_db=6.0):
    X = np.empty((n, N_MIN, bgs.shape[2])); Y = np.empty(n); src = np.empty(n, dtype=int)
    for i in range(n):
        b = bgs[rng.integers(len(bgs))]
        j = rng.integers(len(refs)); src[i] = j
        y = sample_target(rng, p0, low, high)
        X[i], Y[i] = mix(b, place_reference(rng, refs[j], max_tilt_db), y)
    return X, Y, src


SEG_PER_MIN = 30


def segments_to_minutes(seg):
    """(segments x 25) 2 s band power -> complete-minute means, as in the reference conversion."""
    m = seg.shape[0] // SEG_PER_MIN
    return seg[: m * SEG_PER_MIN].reshape(m, SEG_PER_MIN, seg.shape[1]).mean(axis=1)


def place_segments(rng, seg, max_tilt_db=6.0, stretch=(0.6, 1.6), p_cut=0.5, cut_hz=(30.0, 150.0), tilt_range=None,
                   min_inside=SEG_PER_MIN):
    """Place a passage at 2 s resolution inside the 15-minute window, then average to minutes.

    The time trajectory varies below the minute: stretch and offset act on 2 s segments, the passage
    may be cut by either window edge (at least `min_inside` segments stay inside), so edge minutes
    hold only part of a minute of passage energy. Relative channel as in place_reference.
    """
    if stretch is not None:
        seg = stretch_time(seg, np.exp(rng.uniform(np.log(stretch[0]), np.log(stretch[1]))))
    L, W = seg.shape[0], N_MIN * SEG_PER_MIN
    keep = min(min_inside, L)
    start = int(rng.integers(-(L - keep), W - keep + 1))
    out = np.zeros((W, seg.shape[1]))
    a, b = max(0, start), min(W, start + L)
    out[a:b] = seg[a - start: b - start]
    minutes = out.reshape(N_MIN, SEG_PER_MIN, seg.shape[1]).mean(axis=1)
    lo, hi = tilt_range if tilt_range is not None else (-max_tilt_db, max_tilt_db)
    gain_f = 10 ** (rng.uniform(lo, hi) * np.log10(CENTRES / 1000.0) / 10)
    if rng.random() < p_cut:
        gain_f = gain_f * low_cut(rng.uniform(*cut_hz))
    return minutes * gain_f


def mix_bg_relative(bg_db, ref_lin, snr, eps=1e-30):
    """Scale ref to `snr` times the window's typical background energy (per-band median over minutes,
    robust to transients), then add it; the share is whatever results. Returns (mixture dB, share)."""
    B = 10 ** (bg_db / 10)
    obs = np.isfinite(B)
    typ = np.nanmedian(np.where(obs, B, np.nan), axis=0)                 # per band
    btyp = (np.where(obs, typ[None, :], 0.0)).sum()
    sr = ref_lin[obs].sum()
    if snr <= 0 or sr <= eps or not np.isfinite(btyp):
        return bg_db.copy(), 0.0
    g = snr * btyp / sr
    M = np.where(obs, B + g * ref_lin, np.nan)
    return 10 * np.log10(M), float((g * ref_lin[obs]).sum() / M[obs].sum())
