import numpy as np

from zvn.variants import VARIANTS, make_set_variant


def _data():
    rng = np.random.default_rng(0)
    bgs = 60 + rng.normal(0, 1, (50, 15, 25))
    refs = [rng.random((4, 25)) + 0.5 for _ in range(6)]
    amb = [rng.random((30, 25)) + 0.5 for _ in range(3)]
    return bgs, refs, amb


def test_null_additions_keep_target_distribution_and_change_zero_windows():
    bgs, refs, amb = _data()
    for v in ("base", "bgrel", "cpa"):
        X0, Y0 = make_set_variant(np.random.default_rng(1), bgs, refs, 600, VARIANTS[v], amb)
        X1, Y1 = make_set_variant(np.random.default_rng(1), bgs, refs, 600, {**VARIANTS[v], "null_add": 0.5}, amb)
        assert abs((Y0 == 0).mean() - (Y1 == 0).mean()) < 0.08            # same share of zero targets
        z = Y1 == 0
        raised = np.array([np.nanmax(x) for x in X1[z]]) > 60 + 6          # zero-target windows that clearly carry an addition
        assert 0.15 < raised.mean() < 0.75
        assert np.isfinite(X1).all() and ((Y1 >= 0) & (Y1 < 1)).all()


def test_null_add_off_by_default_and_without_ambient():
    bgs, refs, amb = _data()
    Xa, Ya = make_set_variant(np.random.default_rng(2), bgs, refs, 200, VARIANTS["base"], amb)
    Xb, Yb = make_set_variant(np.random.default_rng(2), bgs, refs, 200, {**VARIANTS["base"], "null_add": 0.5}, None)
    np.testing.assert_array_equal(Ya, Yb); np.testing.assert_array_equal(Xa, Xb)
