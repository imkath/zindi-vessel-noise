"""Synthetic mixtures: South African background + scaled VTUAD passage, target on observed cells."""
import numpy as np

from zvn.tol import CENTRES

N_MIN = 15


def sample_target(rng, p0, low, high):
    return 0.0 if rng.random() < p0 else rng.uniform(low, high)


def place_reference(rng, ref, max_tilt_db=6.0):
    """Put a passage (k x 25 linear power) at a random offset inside 15 minute slots, with a spectral tilt."""
    k = ref.shape[0]
    if k > N_MIN:
        s = rng.integers(0, k - N_MIN + 1)
        ref, k = ref[s : s + N_MIN], N_MIN
    out = np.zeros((N_MIN, ref.shape[1]))
    off = rng.integers(0, N_MIN - k + 1)
    tilt = rng.uniform(-max_tilt_db, max_tilt_db)  # dB per decade around 1 kHz
    gain_f = 10 ** (tilt * np.log10(CENTRES / 1000.0) / 10)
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
