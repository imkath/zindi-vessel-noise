import numpy as np

from zvn.mix import make_set, mix, place_reference


def test_mix_hits_requested_share_on_observed_cells():
    rng = np.random.default_rng(0)
    bg = rng.normal(80, 5, (15, 25)); bg[3] = np.nan; bg[7] = np.nan
    ref = np.zeros((15, 25)); ref[2:8] = rng.uniform(1e7, 1e9, (6, 25))
    for y in (0.05, 0.3, 0.8):
        M, yt = mix(bg, ref, y)
        assert abs(yt - y) < 1e-9
        assert np.isnan(M[3]).all() and np.isnan(M[7]).all()
        B, Ml = 10 ** (bg / 10), 10 ** (M / 10)
        obs = np.isfinite(B)
        # A1/A2: share recomputed independently in linear energy
        assert abs(((Ml - B)[obs].sum() / Ml[obs].sum()) - y) < 1e-9


def test_reference_only_in_missing_minutes_gives_zero():
    bg = np.full((15, 25), 80.0); bg[:5] = np.nan
    ref = np.zeros((15, 25)); ref[:5] = 1e9
    M, yt = mix(bg, ref, 0.4)
    assert yt == 0.0 and np.allclose(M[5:], 80.0)


def test_placement_keeps_shape_and_energy_order():
    rng = np.random.default_rng(1)
    r = rng.uniform(1, 2, (20, 25))
    out = place_reference(rng, r, max_tilt_db=0.0)
    assert out.shape == (15, 25) and (out > 0).sum(axis=1).max() == 25 and (out.sum(1) > 0).sum() == 15


def test_zero_targets_present_in_sets():
    rng = np.random.default_rng(2)
    bgs = rng.normal(80, 3, (50, 15, 25)); refs = [rng.uniform(1e7, 1e8, (4, 25))]
    _, Y, _ = make_set(rng, bgs, refs, 2000, p0=0.47)
    assert 0.42 < (Y == 0).mean() < 0.52
