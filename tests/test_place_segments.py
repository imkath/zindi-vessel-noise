import numpy as np

from zvn.mix import N_MIN, place_segments, segments_to_minutes
from zvn.variants import VARIANTS, build_reference, get_variant


def test_segments_to_minutes_and_full_window_energy():
    rng = np.random.default_rng(1)
    seg = np.ones((450, 25))                                   # exactly 15 minutes, flat
    out = place_segments(rng, seg, max_tilt_db=0.0, stretch=None, p_cut=0.0)
    assert out.shape == (N_MIN, 25)
    np.testing.assert_allclose(segments_to_minutes(np.ones((95, 25))), np.ones((3, 25)))
    # a passage longer than the window can be placed anywhere; mean minute power never exceeds the source
    assert out.max() <= 1 + 1e-12


def test_partial_edge_minutes_and_minimum_inside():
    rng = np.random.default_rng(2)
    seg = np.ones((45, 25))                                    # 1.5 minutes
    fracs = set()
    for _ in range(300):
        out = place_segments(rng, seg, max_tilt_db=0.0, stretch=None, p_cut=0.0)
        inside = out[:, 0].sum() * 30                          # segments inside the window
        assert inside >= 30 - 1e-9                             # at least one minute of passage stays inside
        fracs |= set(np.round(out[:, 0][out[:, 0] > 0], 3))
    assert any(0 < f < 1 for f in fracs)                       # partial minutes do occur


def test_get_variant_and_minute_fallback():
    cfg = get_variant("base@seg")
    assert cfg["placement"] == "seg" and VARIANTS["base"]["placement"] == "random"
    rng = np.random.default_rng(3)
    seg = np.random.default_rng(4).random((90, 25)) + 0.1
    r_min = build_reference(rng, seg, VARIANTS["cpa"], None, seg_res=True)     # non-seg placement uses minute means
    r_seg = build_reference(rng, seg, cfg, None, seg_res=True)
    assert r_min.shape == r_seg.shape == (N_MIN, 25)
