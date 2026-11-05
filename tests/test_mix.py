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


def test_stretch_changes_duration_and_keeps_levels():
    from zvn.mix import stretch_time
    r = np.tile(np.array([1.0, 4.0, 16.0, 4.0, 1.0])[:, None], (1, 25))
    s = stretch_time(r, 2.0)
    assert s.shape == (10, 25)
    # the peak can fall between resampled minutes; it must stay the loudest region and not exceed the original
    assert 0.6 * 16.0 <= s.max() <= 16.0 and np.isclose(s.min(), 1.0)
    assert 3 <= int(np.argmax(s[:, 0])) <= 6
    assert stretch_time(r, 0.1).shape == (1, 25)


def test_low_cut_attenuates_only_below_cutoff():
    from zvn.mix import low_cut
    from zvn.tol import CENTRES
    g = low_cut(100.0, 12.0)
    assert np.all(g[CENTRES >= 100.0] == 1.0)
    i = int(np.argmin(np.abs(CENTRES - 50.1)))  # one octave below 100 Hz -> about -12 dB
    assert abs(10 * np.log10(g[i]) + 12.0 * np.log2(100.0 / CENTRES[i])) < 1e-9


def test_features_survive_nearly_empty_windows():
    import warnings
    from zvn.features import window_features
    X = np.full((3, 15, 25), np.nan)
    X[0, 4] = 80.0                     # one observed minute
    X[1, ::2] = 75.0                   # alternate minutes
    X[2] = 70.0                        # complete
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        F, names = window_features(X)
    assert F.shape == (3, len(names)) and np.isfinite(F[2]).all()


def test_mix_with_partial_overlap_of_reference_and_missing_minutes():
    rng = np.random.default_rng(5)
    bg = rng.normal(80, 3, (15, 25)); bg[[4, 5, 6]] = np.nan
    ref = np.zeros((15, 25)); ref[3:9] = 1e9          # half of the passage falls on missing minutes
    M, yt = mix(bg, ref, 0.25)
    B, Ml = 10 ** (bg / 10), 10 ** (M / 10); obs = np.isfinite(B)
    assert abs(((Ml - B)[obs].sum() / Ml[obs].sum()) - 0.25) < 1e-9 and np.isnan(M[[4, 5, 6]]).all()


def test_bio_augmentation_only_raises_background_and_keeps_missing():
    from zvn.bioaug import augment_background
    rng = np.random.default_rng(3)
    bg = rng.normal(80, 2, (15, 25)); bg[2] = np.nan
    out = augment_background(rng, bg, 1.0, 1.0)
    assert np.isnan(out[2]).all()
    assert np.all(out[np.isfinite(bg)] >= bg[np.isfinite(bg)] - 1e-9)


def test_startup_spike_raises_one_or_two_minutes_only():
    from zvn.bioaug import startup_spike
    rng = np.random.default_rng(4)
    bg = rng.normal(80, 1, (15, 25))
    out = startup_spike(rng, bg)
    raised = (out - bg).max(axis=1) > 10
    assert 1 <= raised.sum() <= 2 and np.all(out >= bg - 1e-9)


def test_station_response_is_smooth_and_keeps_missing():
    from zvn.bioaug import station_response
    rng = np.random.default_rng(9)
    bg = np.full((15, 25), 80.0); bg[4] = np.nan
    out = station_response(rng, bg)
    d = out[0] - bg[0]
    assert np.isnan(out[4]).all() and np.allclose(out[0], out[1])        # same response every minute
    assert np.abs(np.diff(d)).max() < 6.0                                  # smooth across bands


def test_loudness_swell_raises_levels_smoothly():
    from zvn.bioaug import loudness_swell
    rng = np.random.default_rng(12)
    bg = np.full((15, 25), 80.0)
    out = loudness_swell(rng, bg)
    d = out[:, 0] - 80.0
    assert np.all(d >= 0) and np.allclose(out - bg, d[:, None])     # same rise in every band


def test_cpa_passage_peaks_at_cpa_and_follows_spreading_loss():
    from zvn.variants import cpa_passage
    class FixedRng:
        """Deterministic stand-in: t0 = 7, tau = 2 min, k = 2, no low-frequency loss, no tilt."""
        def __init__(self): self.vals = iter([7.0, np.log(2.0), 2.0, 0.0, 0.0])
        def uniform(self, *a): return next(self.vals)
    ref = np.ones((3, 25))
    out = cpa_passage(FixedRng(), ref)
    lvl = 10 * np.log10(out[:, 10])
    assert int(np.argmax(lvl)) == 7 and abs(lvl[7]) < 1e-9
    # 4 minutes from CPA with tau = 2: r/d = sqrt(1 + 4) -> loss 10*2*log10(sqrt(5)) = 6.99 dB
    assert abs(lvl[11] + 20 * np.log10(np.sqrt(5))) < 1e-9
    assert np.allclose(lvl[3], lvl[11])                     # symmetric around the CPA
