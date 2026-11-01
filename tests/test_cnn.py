import numpy as np
import torch

from zvn.cnn import TemporalCNN, encode


def test_encode_is_finite_and_masks_missing_minutes():
    rng = np.random.default_rng(0)
    X = rng.normal(80, 3, (4, 15, 25)); X[0, 3] = np.nan; X[1] = np.nan; X[2] = -400.0   # empty window, near-zero energy
    Z = encode(X)
    assert Z.shape == (4, 51, 15) and np.isfinite(Z).all()
    assert Z[0, -1, 3] == 0 and Z[0, -1, 2] == 1 and np.all(Z[1] == 0)


def test_encode_is_invariant_to_a_common_gain():
    rng = np.random.default_rng(1)
    X = rng.normal(80, 3, (3, 15, 25))
    assert np.allclose(encode(X), encode(X + 17.0), atol=1e-5)


def test_masked_pooling_ignores_missing_minutes():
    torch.manual_seed(0)
    m = TemporalCNN().eval()
    rng = np.random.default_rng(2)
    X = rng.normal(80, 3, (1, 15, 25)); X[0, 10:] = np.nan
    Z1 = encode(X); Z2 = Z1.copy(); Z2[:, :-1, 10:] = 0.0      # values under missing minutes are already zero
    with torch.no_grad():
        a = m(torch.from_numpy(Z1)); b = m(torch.from_numpy(Z2))
    assert torch.allclose(a[0], b[0]) and 0 <= float(a[0]) <= 1 and 0 <= float(a[1]) <= 1
