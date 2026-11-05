import numpy as np

from zvn.data import is_calm
from zvn.features import abs_shape_mask, window_features


def _old_rule(W):
    bb = 10 * np.log10(np.nansum(10 ** (W / 10), 2)); bb[np.isnan(W).all(2)] = np.nan
    obs = (~np.isnan(bb)).sum(1)
    return (obs >= 10) & ((np.nanmax(bb, 1) - np.nanmin(bb, 1)) <= 3)


def test_is_calm_matches_preregistered_rule_on_real_cache():
    W = np.load("data/cache/01_Richards_Bay_win.npy")[:3000].astype(np.float64)
    with np.errstate(all="ignore"):
        assert (is_calm(W) == _old_rule(W)).all()


def test_is_calm_cases():
    flat = np.full((1, 15, 25), 70.0)
    jump = flat.copy(); jump[0, 7] += 10
    gaps = flat.copy(); gaps[0, :6] = np.nan
    assert is_calm(flat)[0] and not is_calm(jump)[0] and not is_calm(gaps)[0]


def test_abs_shape_mask_selects_27():
    _, names = window_features(np.full((1, 15, 25), 70.0))
    m = abs_shape_mask(names)
    assert m.sum() == 27 and all(n.startswith("med_b") or n in ("tilt_lo_hi", "slope_med") for n, k in zip(names, m) if k)
