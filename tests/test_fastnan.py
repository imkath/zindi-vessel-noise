import numpy as np
import pytest

from zvn.fastnan import nanmedian_ax1, nanpercentile_ax1


@pytest.mark.parametrize("q", [0, 10, 30, 50, 90, 100])
def test_matches_numpy_with_missing_minutes(q):
    rng = np.random.default_rng(q)
    X = rng.normal(80, 10, (300, 15, 25))
    X[rng.random((300, 15)) < 0.3] = np.nan          # whole missing minutes
    X[0, :, 3] = np.nan                               # an all-missing column
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        ref = np.nanpercentile(X, q, axis=1)
    got = nanpercentile_ax1(X, q)
    assert np.array_equal(np.isnan(ref), np.isnan(got))
    assert np.allclose(ref[np.isfinite(ref)], got[np.isfinite(got)], atol=1e-9)


def test_median_shape_for_single_band():
    X = np.arange(30, dtype=float).reshape(2, 15, 1)
    assert nanmedian_ax1(X).shape == (2, 1)
    assert np.allclose(nanmedian_ax1(X)[:, 0], [7.0, 22.0])
