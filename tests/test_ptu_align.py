"""Detector alignment on load (``PTU(align_detectors=..., detector_delays=...)``)."""

import warnings

import numpy as np
import pytest
from ptu_writer import (
    GENERIC_T2,
    GENERIC_T3,
    PICOHARP_T2,
    antibunching_events,
    delayed_decays,
    encode_t2,
    encode_t3,
    write_ptu,
)

from kpfm_pl import PTU, rising_edge_position

RES = 5e-12            # native resolution / time-tag unit (MultiHarp)
PERIOD = 20000         # 100 ns in native units
DELAY = 580            # detector 2 is 2.9 ns late


def _t3(tmp_path, rng, name="t3.ptu", **kwargs):
    kwargs.setdefault("delays", {1: 0, 2: DELAY})
    n_pulses = kwargs.setdefault("n_pulses", 400000)
    events, photons = delayed_decays(rng, period=PERIOD, **kwargs)
    path = write_ptu(tmp_path / name, encode_t3(events, "generic"), record_type=GENERIC_T3,
                     global_resolution=PERIOD * RES, resolution=RES,
                     acquisition_ms=int(np.ceil(n_pulses * PERIOD * RES * 1e3)),
                     sync_rate=int(round(1 / (PERIOD * RES))))
    return path, photons


def _edge(p, channel):
    """Rising edge (ns) of one detector's lifetime histogram, as loaded."""
    hist = np.bincount(p._all_raw_dtime[p._all_channel == channel].astype(int),
                       minlength=p.n_lt_bins)
    coarse, fine = 1e-9 / p.resolution, 200e-12 / p.resolution
    return rising_edge_position(hist, coarse, fine) * p.resolution * 1e9


# ------------------------------------------------------------------ helper
def test_rising_edge_position_finds_the_half_height_of_the_rise():
    n = 4000
    t = np.arange(n, dtype=float)
    decay = np.where(t >= 1000, np.exp(-(t - 1000) / 800.0), 0.0) * 1000 + 50
    assert rising_edge_position(decay, 40, 4) == pytest.approx(999.5, abs=3)
    # a shift moves it by the same amount, also across the end of the window
    assert rising_edge_position(np.roll(decay, 250), 40, 4) == pytest.approx(1249.5, abs=3)
    wrapped = rising_edge_position(np.roll(decay, 3100), 40, 4)
    assert wrapped == pytest.approx((999.5 + 3100) % n, abs=3)
    assert np.isnan(rising_edge_position(np.full(n, 7.0), 40, 4))
    with pytest.raises(ValueError, match="too wide"):
        rising_edge_position(decay, 600, 4)
    with pytest.raises(ValueError, match="positive"):
        rising_edge_position(decay, 40, 0)


# ------------------------------------------------------------------ T3
def test_t3_detectors_are_aligned_on_load(tmp_path):
    rng = np.random.default_rng(1)
    path, photons = _t3(tmp_path, rng)
    raw = PTU(path, align_detectors=False, lifetime_binning=1)
    assert raw.detector_delays == {1: 0.0, 2: 0.0} and raw.detector_alignment is None
    assert _edge(raw, 2) - _edge(raw, 1) == pytest.approx(DELAY * RES * 1e9, abs=0.05)

    p = PTU(path, lifetime_binning=1)
    error = p.detector_delay_errors[2]
    assert p.detector_alignment == "rising edges" and 0 < error < 0.05e-9
    assert p.detector_delays[1] == 0.0
    assert p.detector_delays[2] == pytest.approx(DELAY * RES, abs=max(4 * error, 2 * RES))
    assert _edge(p, 2) - _edge(p, 1) == pytest.approx(0.0, abs=0.05)
    # the same photons, and every photon of detector 2 moved by the applied delay
    assert len(p.get_events()) == len(raw.get_events())
    np.testing.assert_array_equal(p.photon_times(1), raw.photon_times(1))
    moved = np.sort(raw.photon_times(2) - p.detector_delays[2])
    np.testing.assert_allclose(np.sort(p.photon_times(2)), moved, atol=1.5 * RES)
    # results record the correction
    assert p.time_trace(bintime=1e-3).meta["detector_delays_ns"][2] == \
        pytest.approx(p.detector_delays[2] * 1e9)
    assert p.lifetime_histogram().meta["detector_delays_ns"][1] == 0.0


def test_g2_delay_comes_from_the_decays(tmp_path):
    rng = np.random.default_rng(2)
    path, _ = _t3(tmp_path, rng)
    aligned = PTU(path).g2(max_lag=2e-7)
    assert aligned.meta["delay_from"] == "decay histograms"
    assert aligned.meta["delay"] == pytest.approx(0.0, abs=0.05e-9)
    assert aligned.meta["detector_delays_ns"][2] == pytest.approx(DELAY * RES * 1e9, abs=0.1)
    raw = PTU(path, align_detectors=False).g2(max_lag=2e-7)
    assert raw.meta["delay"] == pytest.approx(DELAY * RES, abs=0.05e-9)
    assert "detector_delays_ns" not in raw.meta
    given = PTU(path).g2(max_lag=2e-7, delay=1e-9)
    assert given.meta["delay_from"] == "given" and given.meta["delay"] == 1e-9


def test_a_decay_wrapping_around_the_period_is_aligned(tmp_path):
    rng = np.random.default_rng(3)
    # detector 2's rise sits 1 ns before the end of the period, its tail wraps
    path, _ = _t3(tmp_path, rng, rise=1000, delays={1: 0, 2: PERIOD - 1200})
    raw = PTU(path, align_detectors=False, lifetime_binning=1)
    p = PTU(path, lifetime_binning=1)
    expected = -1200 * RES                       # the shortest way round: 6 ns early
    assert p.detector_delays[2] == pytest.approx(expected, abs=0.05e-9)
    assert _edge(p, 2) == pytest.approx(_edge(p, 1), abs=0.05)
    # moved 6 ns later: photons near the end of the period go to the next pulse
    moved = np.sort(raw.photon_times(2) - p.detector_delays[2])
    np.testing.assert_allclose(np.sort(p.photon_times(2)), moved, atol=1.5 * RES)
    assert p.get_events()[:, 1].max() < p.n_lt_bins


def test_given_delays_and_no_alignment(tmp_path):
    rng = np.random.default_rng(4)
    path, _ = _t3(tmp_path, rng, n_photons=40000)
    raw = PTU(path, align_detectors=False)
    given = PTU(path, align_detectors=False, detector_delays={2: 2.5e-9, 7: 1e-9})
    assert given.detector_alignment == "given"
    assert given.detector_delays == {1: 0.0, 2: pytest.approx(2.5e-9)}   # 7: no photons
    assert given.detector_delay_errors == {}
    moved = np.sort(raw.photon_times(2) - 2.5e-9)
    np.testing.assert_allclose(np.sort(given.photon_times(2)), moved,
                               atol=1.5 * given.resolution)
    for bad in ({"2": 1e-9}, {2: np.nan}, [2.5e-9]):
        with pytest.raises(ValueError, match="detector_delays"):
            PTU(path, detector_delays=bad)


def test_equal_detectors_and_few_photons_are_left_alone(tmp_path):
    rng = np.random.default_rng(5)
    path, _ = _t3(tmp_path, rng, delays={1: 0, 2: 0})
    p = PTU(path)
    raw = PTU(path, align_detectors=False)
    # not significant: nothing moves
    assert p.detector_delays[2] == 0.0 and p.detector_delay_errors[2] > 0
    np.testing.assert_array_equal(p.get_events(), raw.get_events())
    small, _ = _t3(tmp_path, rng, "small.ptu", n_photons=1500)
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # a note only, no warning
        q = PTU(small)
    assert q.detector_delays[2] == 0.0


def test_single_detector_files_are_unchanged(tmp_path):
    rng = np.random.default_rng(6)
    events, _ = delayed_decays(rng, period=PERIOD, n_pulses=100000, n_photons=20000)
    events = [(n, kind, 1, d) for n, kind, _, d in events]
    path = write_ptu(tmp_path / "one.ptu", encode_t3(events, "generic"),
                     record_type=GENERIC_T3, global_resolution=PERIOD * RES, resolution=RES)
    p = PTU(path)
    assert p.detector_delays == {1: 0.0} and p.detector_alignment is None


# ------------------------------------------------------------------ T2
def test_t2_with_laser_sync_is_aligned_in_time_tags(tmp_path):
    rng = np.random.default_rng(7)
    n_pulses = 100000
    _, photons = delayed_decays(rng, period=PERIOD, n_pulses=n_pulses, n_photons=60000,
                                delays={1: 0, 2: DELAY})
    events = [(int(t), "photon", int(d)) for t, d in photons]
    events += [(k * PERIOD, "sync", 0) for k in range(n_pulses)]
    events.sort(key=lambda event: (event[0], event[1] != "sync"))
    path = write_ptu(tmp_path / "t2.ptu", encode_t2(events, "generic", 2),
                     record_type=GENERIC_T2, global_resolution=RES, acquisition_ms=10,
                     sync_rate=int(round(1 / (PERIOD * RES))))
    raw = PTU(path, align_detectors=False)
    p = PTU(path)
    assert p.detector_delays[2] == pytest.approx(DELAY * RES, abs=0.06e-9)
    shift = round(p.detector_delays[2] / RES) * RES
    np.testing.assert_allclose(p.photon_times(2), raw.photon_times(2) - shift, atol=1e-15)
    np.testing.assert_array_equal(p.photon_times(1), raw.photon_times(1))
    assert _edge(p, 2) == pytest.approx(_edge(p, 1), abs=0.06)


def test_t2_without_sync_takes_given_delays_only(tmp_path):
    rng = np.random.default_rng(8)
    events, ticks = antibunching_events(rng, period=PERIOD, n_pulses=20000, brightness=0.1,
                                        sync=False)
    path = write_ptu(tmp_path / "ph.ptu", encode_t2(events, "picoharp"),
                     record_type=PICOHARP_T2, global_resolution=RES, acquisition_ms=2)
    auto = PTU(path)
    assert not auto.has_lifetime and auto.detector_delays == {1: 0.0, 2: 0.0}
    assert auto.detector_alignment is None
    given = PTU(path, detector_delays={2: 1e-9})
    expected = np.maximum(ticks[2] - 200, 0) * RES
    np.testing.assert_allclose(np.sort(given.photon_times(2)), np.sort(expected), atol=1e-15)
