"""M1: physics baseline, share = 1 - sum(background estimate) / sum(mixture)."""
import numpy as np


def physical_share(X_db, q=10):
    """Background per band = q-th percentile over the window's observed minutes (linear power)."""
    M = 10 ** (X_db / 10)
    Bq = np.nanpercentile(M, q, axis=1, keepdims=True)
    Bhat = np.minimum(np.broadcast_to(Bq, M.shape), M)
    obs = np.isfinite(M)
    num = np.where(obs, Bhat, 0).sum(axis=(1, 2))
    den = np.where(obs, M, 0).sum(axis=(1, 2))
    return np.clip(1 - num / den, 0, 1)
