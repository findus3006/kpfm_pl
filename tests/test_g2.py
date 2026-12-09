"""Second-order correlation (g2, antibunching) of T2 and T3 files and its helpers."""

import numpy as np
import pytest
from ptu_writer import (
    GENERIC_T2,
    GENERIC_T3,
    PICOHARP_T2,
    antibunching_events,
    cascade_events,
    encode_t2,
    encode_t3,
    t3_photon_events,
    write_ptu,
)

from kpfm_pl import PTU, peak_delay, photon_correlation, pulsed_g2_zero

TICK = 1e-11          # 10 ps time tags
PERIOD = 10000        # 100 ns laser period, in ticks


# ------------------------------------------------------------------ helpers
def test_photon_correlation_matches_brute_force():
    rng = np.random.default_rng(1)
    a = np.sort(rng.integers(0, 100000, 400))
    b = np.sort(rng.integers(0, 100000, 500))
    lags, counts = photon_correlation(a, b, max_lag=2000, bin_width=50)
    assert lags[0] == -2000 and lags[-1] == 2000 and lags.size == 81
    diff = (b[None, :] - a[:, None]).ravel()
    k = (diff + 25) // 50
    expected = np.bincount(k[np.abs(k) <= 40] + 40, minlength=81)
    np.testing.assert_array_equal(counts, expected)
    # the result does not depend on how the pairs are split into blocks
    _, small = photon_correlation(a, b, max_lag=2000, bin_width=50, max_pairs=7)
    np.testing.assert_array_equal(small, counts)


def test_photon_correlation_sorts_reports_progress_and_validates():
    calls = []
    lags, counts = photon_correlation([30, 10, 20], [21, 11], 15, 10,
                                      progress=lambda d, t: calls.append((d, t)))
    assert calls[-1] == (3, 3)
    # pairs b - a: 11-10=1, 21-20=1, 11-20=-9, 21-10=11, 21-30=-9, 11-30=-19; the
    # range is rounded up to whole bins (-25 ... 24), so -19 is in the -20 bin
    assert dict(zip(lags.tolist(), counts.tolist())) == {-20: 1, -10: 2, 0: 2, 10: 1, 20: 0}
    with pytest.raises(ValueError, match="bin_width"):
        photon_correlation([1], [2], 10, 0)
    with pytest.raises(ValueError, match="max_lag"):
        photon_correlation([1], [2], 0, 1)


def _comb(centre_area, side_area, period=100.0, delay=12.0, n_side=4, step=1.0):
    """A correlogram of Gaussian peaks at delay + k * period."""
    lags = np.arange(-n_side * period - 50, n_side * period + 50 + step, step)
    counts = np.zeros(lags.size)
    for k in range(-n_side, n_side + 1):
        area = centre_area if k == 0 else side_area
        counts += area * step / (3 * np.sqrt(2 * np.pi)) * np.exp(
            -0.5 * ((lags - delay - k * period) / 3.0) ** 2)
    return lags, counts


def test_pulsed_g2_zero_from_peak_areas():
    lags, counts = _comb(20.0, 100.0)
    assert peak_delay(lags, counts, 100.0) == pytest.approx(12.0, abs=1.0)
    out = pulsed_g2_zero(lags, counts, 100.0)
    assert out["g2_0"] == pytest.approx(0.2, abs=1e-3)
    assert out["delay"] == pytest.approx(12.0, abs=1.0)
    assert sorted(out["side_areas"]) == [-4, -3, -2, -1, 1, 2, 3]   # k=4 window not whole
    assert out["n_side_peaks"] == 7 and out["window"] == 50.0
    narrow = pulsed_g2_zero(lags, counts, 100.0, delay=12.0, window=10.0)
    assert narrow["g2_0"] == pytest.approx(0.2, abs=1e-3)
    assert 4 in narrow["side_areas"]                                 # fits with a narrow window
    # an antibunched comb (no centre peak) is still located by its side peaks
    lags, counts = _comb(0.0, 100.0, delay=-30.0)
    assert peak_delay(lags, counts, 100.0) == pytest.approx(-30.0, abs=1.0)
    with pytest.raises(ValueError, match="side peak"):
        pulsed_g2_zero(lags[np.abs(lags) < 120], counts[np.abs(lags) < 120], 100.0)
    with pytest.raises(ValueError, match="window"):
        pulsed_g2_zero(lags, counts, 100.0, window=60.0)


def test_pulsed_g2_zero_error_is_poisson_and_finite_for_an_empty_centre():
    lags, counts = _comb(20.0, 100.0)
    out = pulsed_g2_zero(lags, counts, 100.0, delay=12.0)
    c, s = out["centre_area"], sum(out["side_areas"].values())
    assert out["g2_0_err"] == pytest.approx(out["g2_0"] * np.sqrt(1 / c + 1 / s))
    # no coincidence in the centre peak: one count's worth, not zero
    lags, counts = _comb(0.0, 100.0, delay=12.0)
    out = pulsed_g2_zero(lags, counts, 100.0, delay=12.0)
    assert out["g2_0"] == pytest.approx(0.0, abs=1e-12)
    assert out["g2_0_err"] == pytest.approx(1.0 / out["mean_side_area"])


# ------------------------------------------------------------------ files
def _multiharp(tmp_path, rng, name="mh.ptu", **kwargs):
    events, ticks = antibunching_events(rng, period=PERIOD, **kwargs)
    n_pulses = kwargs.get("n_pulses", 200000)
    path = write_ptu(tmp_path / name, encode_t2(events, "generic", 2),
                     record_type=GENERIC_T2, global_resolution=TICK,
                     acquisition_ms=int(np.ceil(n_pulses * PERIOD * TICK * 1e3)),
                     sync_rate=int(round(1 / (PERIOD * TICK))))
    return PTU(path), ticks


def test_single_emitter_is_antibunched_and_poisson_light_is_not(tmp_path):
    rng = np.random.default_rng(2)
    single, _ = _multiharp(tmp_path, rng, "single.ptu", single=True, brightness=0.1)
    assert single.has_lifetime and single.channels == (1, 2)
    g2 = single.g2()
    meta = g2.meta
    assert meta["method"] == "pulsed" and meta["period"] == pytest.approx(PERIOD * TICK)
    assert meta["g2_0"] < 0.1 and meta["mean_side_area"] > 200
    assert meta["delay"] == pytest.approx(0.0, abs=2e-9)           # no cable delay simulated
    assert g2.units == {"x": "s", "y": "coincidences"}
    assert g2.x[0] == pytest.approx(-5.5 * PERIOD * TICK, rel=0.01)
    assert meta["lag_bin"] == pytest.approx(PERIOD * TICK / 200)
    # normalised: side peaks of uncorrelated pulses integrate to about one period
    side = np.abs(g2.x - PERIOD * TICK) < PERIOD * TICK / 2
    assert np.sum(meta["g2"][side]) * meta["lag_bin"] / (PERIOD * TICK) == \
        pytest.approx(1.0, rel=0.1)

    poisson, _ = _multiharp(tmp_path, rng, "poisson.ptu", single=False, brightness=0.1)
    assert poisson.g2().meta["g2_0"] == pytest.approx(1.0, abs=0.15)


def test_g2_counts_every_pair_of_the_two_detectors(tmp_path):
    rng = np.random.default_rng(3)
    p, ticks = _multiharp(tmp_path, rng, single=False, brightness=0.05, n_pulses=20000)
    g2 = p.g2(max_lag=2e-7, lag_bin=1e-9)
    lags, counts = photon_correlation(ticks[1], ticks[2], 2e-7 / TICK, 100)
    np.testing.assert_array_equal(g2.y, counts)
    np.testing.assert_allclose(g2.x, lags * TICK)
    assert g2.meta["photons"] == {1: ticks[1].size, 2: ticks[2].size}
    swapped = p.g2(channels=(2, 1), max_lag=2e-7, lag_bin=1e-9)
    np.testing.assert_array_equal(swapped.y, counts[::-1])        # lag sign flips


def test_g2_of_the_on_state_and_an_roi(tmp_path):
    rng = np.random.default_rng(4)
    n_pulses = 400000                                               # 40 ms
    dark = (np.arange(n_pulses) // 50000) % 2 == 1                 # off every other 5 ms
    p, _ = _multiharp(tmp_path, rng, single=True, brightness=0.2, background=0.004,
                      n_pulses=n_pulses, dark_pulses=dark)
    trace = p.detector_trace(bintime=1e-3, channels=(1, 2))
    assert trace.y.size == 40 and trace.meta["channels"] == [1, 2]
    whole = p.g2(bintime=1e-3)
    on = p.g2(bintime=1e-3, y_min=0.5 * trace.y.max())
    assert on.meta["selected_bins"] == 20
    assert on.meta["duration"] == pytest.approx(0.02, rel=1e-6)
    # the background of the off state fills the centre peak of the whole file
    assert on.meta["g2_0"] < whole.meta["g2_0"]
    box = p.g2({"x_min": 0.0, "x_max": 0.005, "y_min": None, "y_max": None}, bintime=1e-3)
    assert box.meta["selected_bins"] == 5 and box.meta["roi"]["x_max"] == 0.005
    with pytest.raises(ValueError, match="no time bins"):
        p.g2(bintime=1e-3, y_min=1e9)
    # the lifetime analysis state is untouched
    assert p.selected_channels is None and p._tt_cache == {}


def test_picoharp_t2_needs_the_period_from_the_user(tmp_path):
    rng = np.random.default_rng(5)
    events, _ = antibunching_events(rng, period=PERIOD * 4, n_pulses=100000, single=True,
                                    brightness=0.1, sync=False)
    # PicoHarp 300 T2: 4 ps time tags; here 10 ps ticks for the same events
    path = write_ptu(tmp_path / "ph.ptu", encode_t2(events, "picoharp"),
                     record_type=PICOHARP_T2, global_resolution=TICK, acquisition_ms=40)
    p = PTU(path)
    assert not p.has_lifetime
    continuous = p.g2(max_lag=1e-6)
    assert continuous.meta["method"] == "continuous" and continuous.meta["period"] is None
    pulsed = p.g2(period=PERIOD * 4 * TICK)
    assert pulsed.meta["method"] == "pulsed" and pulsed.meta["g2_0"] < 0.1


def _multiharp_t3(tmp_path, rng, name="mh_t3.ptu", **kwargs):
    """The same light as :func:`_multiharp`, recorded in T3 mode (delays in ticks)."""
    _, ticks = antibunching_events(rng, period=PERIOD, sync=False, **kwargs)
    n_pulses = kwargs.get("n_pulses", 200000)
    path = write_ptu(tmp_path / name, encode_t3(t3_photon_events(ticks, PERIOD), "generic"),
                     record_type=GENERIC_T3, global_resolution=PERIOD * TICK,
                     resolution=TICK, acquisition_ms=int(np.ceil(n_pulses * PERIOD * TICK * 1e3)),
                     sync_rate=int(round(1 / (PERIOD * TICK))))
    return path, ticks


def test_g2_of_a_t3_file_matches_the_time_tags(tmp_path):
    rng = np.random.default_rng(7)
    path, ticks = _multiharp_t3(tmp_path, rng, single=False, brightness=0.05, n_pulses=20000)
    # native delay bins: pulse x period + delay reproduces every time tag exactly
    p = PTU(path, lifetime_binning=1)
    assert p.measurement_mode == "T3" and p.channels == (1, 2)
    g2 = p.g2(max_lag=2e-7, lag_bin=1e-9)
    lags, counts = photon_correlation(ticks[1], ticks[2], 2e-7 / TICK, 100)
    np.testing.assert_array_equal(g2.y, counts)
    np.testing.assert_allclose(g2.x, lags * TICK)
    assert g2.meta["period"] == pytest.approx(PERIOD * TICK)       # from the header
    assert g2.meta["photons"] == {1: ticks[1].size, 2: ticks[2].size}


def test_t3_single_emitter_is_antibunched_and_poisson_light_is_not(tmp_path):
    rng = np.random.default_rng(8)
    path, _ = _multiharp_t3(tmp_path, rng, "single.ptu", single=True, brightness=0.1)
    p = PTU(path)                                                   # binned lifetime axis
    assert p.lifetime_binning > 1
    meta = p.g2().meta
    assert meta["method"] == "pulsed" and meta["g2_0"] < 0.1 and meta["mean_side_area"] > 200
    assert meta["delay"] == pytest.approx(0.0, abs=2e-9)
    # lag bins are whole lifetime bins of the T3 file
    assert meta["lag_bin"] / p.resolution == pytest.approx(round(meta["lag_bin"] / p.resolution))
    # the lifetime analysis state is untouched
    assert p.selected_channels is None and p._tt_cache == {}
    path, _ = _multiharp_t3(tmp_path, rng, "poisson.ptu", single=False, brightness=0.1)
    assert PTU(path).g2().meta["g2_0"] == pytest.approx(1.0, abs=0.15)


def test_g2_rejects_bad_channels(tmp_path):
    t3 = PTU(write_ptu(tmp_path / "t3.ptu",
                       encode_t3([(5, "photon", 1, 100), (9, "photon", 1, 7)], "generic"),
                       record_type=GENERIC_T3, global_resolution=25e-9, resolution=5e-12))
    with pytest.raises(ValueError, match="no photons on channel"):
        t3.g2()                                                     # one detector only
    rng = np.random.default_rng(6)
    p, _ = _multiharp(tmp_path, rng, n_pulses=20000)
    with pytest.raises(ValueError, match="no photons on channel"):
        p.g2(channels=(1, 3))
    with pytest.raises(ValueError, match="two different"):
        p.g2(channels=(1, 1))


# ------------------------------------------------------------ microtime gate
def _cascade_t3(tmp_path, seed=31, **kwargs):
    """T3 file of a saturated quantum dot whose biexciton emits now and then."""
    rng = np.random.default_rng(seed)
    # an 8 ns exciton: its side peaks hardly reach the centre window (±50 ns)
    kwargs = {"n_pulses": 150000, "p_x": 0.9, "p_xx": 0.1, "tau_x": 800.0, **kwargs}
    ticks = cascade_events(rng, period=PERIOD, **kwargs)
    path = write_ptu(tmp_path / "cascade.ptu",
                     encode_t3(t3_photon_events(ticks, PERIOD), "generic"),
                     record_type=GENERIC_T3, global_resolution=PERIOD * TICK, resolution=TICK,
                     acquisition_ms=int(np.ceil(kwargs["n_pulses"] * PERIOD * TICK * 1e3)),
                     sync_rate=int(round(1 / (PERIOD * TICK))))
    return PTU(path)


def test_gate_separates_early_biexciton_from_late_exciton_photons(tmp_path):
    p = _cascade_t3(tmp_path)
    whole = p.g2().meta
    assert whole["gate"] is None and "decay" not in whole
    # 2 p_x p_xx / (p_x (1 + p_xx))^2 for photons of the whole decay
    assert whole["g2_0"] == pytest.approx(0.184, abs=0.03)
    early = p.g2(gate=(-0.5e-9, 1.5e-9)).meta
    late = p.g2(gate=(5e-9, 60e-9)).meta
    assert early["g2_0"] > 2 * whole["g2_0"]                    # the fast biexciton photons
    assert late["g2_0"] < 0.05                                   # the exciton alone
    # the zero is the rising edge (10 ns after the pulse here), the decay peaks just after it
    assert early["gate"] == (-0.5e-9, 1.5e-9)
    assert early["gate_edge"] == pytest.approx(10e-9, abs=0.3e-9)
    decay = early["decay"]
    assert decay["x"][np.argmax(decay["y"])] == pytest.approx(0.0, abs=0.5e-9)
    assert decay["y"].sum() == sum(early["photons_ungated"].values())
    # only gated photons are counted and normalised
    assert early["photons_ungated"] == whole["photons"]
    assert all(early["photons"][c] < whole["photons"][c] for c in (1, 2))
    # default window: every pair of one gate (width + |delay| + 2 lag bins), at most P/2
    assert early["window"] == pytest.approx(2e-9 + abs(early["delay"]) + 2 * early["lag_bin"])
    assert late["window"] == pytest.approx(PERIOD * TICK / 2)
    assert p.g2(gate=(-0.5e-9, 1.5e-9), window=10e-9).meta["window"] == 10e-9
    # the lifetime analysis state is untouched
    assert p.selected_channels is None and p._tt_cache == {}


def test_full_period_gate_equals_no_gate_and_gates_wrap(tmp_path):
    p = _cascade_t3(tmp_path, n_pulses=50000)
    whole = p.g2()
    full = p.g2(gate=(-10e-9, 90e-9))
    np.testing.assert_array_equal(full.y, whole.y)
    assert full.meta["g2_0"] == whole.meta["g2_0"]
    # a gate across the end of the period is one window: (80 ... 90) + (-10 ... 20) ns
    # of the microtimes after the edge, which run from -10 to 90 ns (the decay axis)
    meta = p.g2(gate=(80e-9, 120e-9)).meta
    x, y = meta["decay"]["x"], meta["decay"]["y"]
    inside = (x >= 80e-9) | (x < 20e-9)
    assert x[0] == pytest.approx(-10e-9, abs=0.1e-9) and x[-1] < 90e-9
    assert sum(meta["photons"].values()) == y[inside].sum()
    assert 0 < y[x >= 80e-9].sum()                               # both parts hold photons


def test_gate_is_validated_and_needs_lifetimes(tmp_path):
    p = _cascade_t3(tmp_path, n_pulses=20000)
    with pytest.raises(ValueError, match="end after it starts"):
        p.g2(gate=(2e-9, 1e-9))
    with pytest.raises(ValueError, match="longer than the laser period"):
        p.g2(gate=(0.0, 150e-9))
    with pytest.raises(ValueError, match="pair"):
        p.g2(gate=(1e-9,))
    rng = np.random.default_rng(32)
    events, _ = antibunching_events(rng, period=PERIOD, n_pulses=20000, sync=False)
    path = write_ptu(tmp_path / "ph.ptu", encode_t2(events, "picoharp"),
                     record_type=PICOHARP_T2, global_resolution=TICK, acquisition_ms=2)
    with pytest.raises(ValueError, match="no lifetime"):
        PTU(path).g2(period=PERIOD * TICK, gate=(0.0, 2e-9))


def test_gate_works_on_t2_files_with_a_laser_sync(tmp_path):
    rng = np.random.default_rng(33)
    single, _ = _multiharp(tmp_path, rng, single=True, brightness=0.2, n_pulses=100000)
    meta = single.g2(gate=(-0.5e-9, 10e-9)).meta
    assert meta["method"] == "pulsed" and meta["g2_0"] < 0.1
    assert meta["gate_edge"] == pytest.approx(10e-9, abs=0.5e-9)     # rise = 1000 ticks
    assert all(meta["photons"][c] < meta["photons_ungated"][c] for c in (1, 2))


def test_gate_scan_slides_the_gate_along_the_decay(tmp_path):
    p = _cascade_t3(tmp_path)
    calls = []
    scan = p.g2_gate_scan(width=1e-9, start=-1e-9, stop=20e-9,
                          progress=lambda d, t: calls.append((d, t)))
    assert scan.x.size == 21 and calls[-1] == (21, 21)
    np.testing.assert_allclose(scan.x, np.arange(21) * 1e-9 - 0.5e-9, atol=1e-15)
    assert scan.units == {"x": "s", "y": ""}
    meta = scan.meta
    np.testing.assert_allclose(meta["gate_ends"] - meta["gate_starts"], 1e-9)
    assert meta["window"] == pytest.approx(1e-9 + abs(meta["delay"]) + 2 * meta["lag_bin"])
    # biexciton photons in the first nanoseconds, the exciton alone in the tail
    whole = p.g2().meta["g2_0"]
    assert np.nanmax(scan.y[1:3]) > 1.5 * whole
    assert np.nanmean(scan.y[10:]) < 0.2 * whole
    # every gate is the gated g2 with the same delay and window
    one = p.g2(gate=(1e-9, 2e-9), delay=meta["delay"], window=meta["window"]).meta
    assert scan.y[2] == pytest.approx(one["g2_0"])
    assert meta["photons"][1][2] == one["photons"][1]
    # overlapping gates, and stop defaults to one period
    assert p.g2_gate_scan(width=2e-9, step=1e-9, stop=4e-9).x.size == 4
    assert p.g2_gate_scan(width=10e-9).x.size == 10
    with pytest.raises(ValueError, match="room for at least one gate"):
        p.g2_gate_scan(width=5e-9, start=0.0, stop=2e-9)

    def cancel(done, total):
        if done == 3:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        p.g2_gate_scan(width=1e-9, progress=cancel)
