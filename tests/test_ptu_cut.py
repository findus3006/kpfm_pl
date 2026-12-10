"""``cut_ptu``: shortened copies of PTU files of every record format."""

import numpy as np
import pytest
from ptu_writer import (
    GENERIC_T2,
    GENERIC_T3,
    HYDRA1_T3,
    PICOHARP_T2,
    PICOHARP_T3,
    bright_then_dark_t3,
    decay_events,
    encode_t2,
    encode_t3,
    write_ptu,
)

import kpfm_pl
import kpfm_pl.ptu as ptu_module
from kpfm_pl.ptu import PTU, cut_ptu


def _t3_file(tmp_path, layout, version, record_type, period, resolution, max_dtime):
    rng = np.random.default_rng(3)
    n_sync = int(1.0 / period)                       # 1 s, many overflows
    sync = np.sort(rng.integers(0, n_sync, 3000))
    events = [(int(s), "photon", int(rng.integers(1, 3)), int(rng.integers(0, max_dtime)))
              for s in sync]
    events += [(int(f * n_sync), "marker", 4, 0) for f in (0.2, 0.5, 0.8)]
    events.sort(key=lambda event: event[0])
    return write_ptu(tmp_path / "src.ptu", encode_t3(events, layout, version),
                     record_type=record_type, global_resolution=period,
                     resolution=resolution, acquisition_ms=1000,
                     int_tags={("TTResult_StopAfter", -1): 1000}), period


def _t2_picoharp(tmp_path):
    rng = np.random.default_rng(4)
    ticks = np.sort(rng.integers(0, int(1.0 / 4e-12), 3000))
    events = [(int(t), "photon", int(rng.integers(1, 3))) for t in ticks]
    events += [(int(f / 4e-12) // 16 * 16, "marker", 4) for f in (0.2, 0.5, 0.8)]
    events.sort(key=lambda event: event[0])
    return write_ptu(tmp_path / "src.ptu", encode_t2(events, "picoharp"),
                     record_type=PICOHARP_T2, global_resolution=4e-12,
                     acquisition_ms=1000), 4e-12


def _t2_generic_with_sync(tmp_path):
    events, _ = decay_events(np.random.default_rng(5), period=20000, n_pulses=400000,
                             n_photons=5000)
    # 400000 pulses of 100 ns: 40 ms
    return write_ptu(tmp_path / "src.ptu", encode_t2(events, "generic", 2),
                     record_type=GENERIC_T2, global_resolution=5e-12,
                     acquisition_ms=40), 5e-12


FILES = {
    "picoharp T3": lambda p: _t3_file(p, "picoharp", 1, PICOHARP_T3, 1e-7, 1e-10, 900),
    "hydraharp V1 T3": lambda p: _t3_file(p, "generic", 1, HYDRA1_T3, 25e-9, 5e-12, 4900),
    "multiharp T3": lambda p: _t3_file(p, "generic", 2, GENERIC_T3, 25e-9, 5e-12, 4900),
    "picoharp T2": _t2_picoharp,
    "multiharp T2 with laser": _t2_generic_with_sync,
}


def _counter_times(p: PTU, unit: float) -> np.ndarray:
    """Time of each photon's record (T3: its laser pulse; T2: its time tag)."""
    if p.measurement_mode == "T3":
        return p.get_events()[:, 0] * unit
    return p.photon_times()


@pytest.mark.parametrize("name", list(FILES))
def test_cut_keeps_exactly_the_records_before_t_end(tmp_path, name):
    src, unit = FILES[name](tmp_path)
    original = PTU(src, align_detectors=False)
    t_end = 0.6 * original.acquisition_time
    steps = []
    info = cut_ptu(src, tmp_path / "cut.ptu", t_end,
                   progress=lambda done, total: steps.append((done, total)))
    cut = PTU(tmp_path / "cut.ptu", align_detectors=False)

    keep = _counter_times(original, unit) <= t_end
    assert 0 < keep.sum() < keep.size
    np.testing.assert_array_equal(cut.photon_times(), original.photon_times()[keep])
    np.testing.assert_array_equal(cut.photon_channel, original.photon_channel[keep])
    np.testing.assert_array_equal(cut.get_events(), original.get_events()[keep])
    for bits, counts in original.marker.items():
        expected = [c for c in counts if c * unit <= t_end]
        assert cut.marker.get(bits, []) == expected
    assert cut.acquisition_time == pytest.approx(t_end)
    assert cut.num_records == info["records"] < info["records_total"] == original.num_records
    if "TTResult_StopAfter" in original.tags:
        assert cut.tags["TTResult_StopAfter"] == round(t_end * 1e3)
    assert info["last_record_time"] <= t_end and info["t_end"] == t_end
    assert info["acquisition_time"] == pytest.approx(original.acquisition_time)
    assert steps[-1][0] == steps[-1][1]
    # the original is untouched and the bytes before the cut are copied verbatim
    assert PTU(src, align_detectors=False).num_records == original.num_records
    data_start = src.stat().st_size - 4 * original.num_records
    raw_src = src.read_bytes()[data_start:]
    raw_cut = (tmp_path / "cut.ptu").read_bytes()[data_start:]
    assert raw_src.startswith(raw_cut)


def test_cut_does_not_depend_on_the_block_size(tmp_path, monkeypatch):
    src, _ = FILES["multiharp T3"](tmp_path)
    cut_ptu(src, tmp_path / "whole.ptu", 0.55)
    monkeypatch.setattr(ptu_module, "_CHUNK_RECORDS", 7)
    steps = []
    cut_ptu(src, tmp_path / "blocks.ptu", 0.55, progress=lambda d, t: steps.append(d))
    assert (tmp_path / "whole.ptu").read_bytes() == (tmp_path / "blocks.ptu").read_bytes()
    assert len(steps) > 10                           # stops soon after the cut


def test_cut_removes_dark_tail_and_keeps_markers(tmp_path):
    src = bright_then_dark_t3(tmp_path / "src.ptu", np.random.default_rng(0))
    cut_ptu(src, tmp_path / "cut.ptu", 8.0)
    p = PTU(tmp_path / "cut.ptu", align_detectors=False)
    assert p.acquisition_time == 8.0 and p.photon_times().max() <= 8.0
    np.testing.assert_allclose(p.get_markers(4), [1.0, 5.9], atol=1e-6)


def test_cut_rejects_bad_requests_and_leaves_no_file(tmp_path):
    src, _ = FILES["picoharp T3"](tmp_path)
    dst = tmp_path / "cut.ptu"
    with pytest.raises(ValueError, match="destination other than"):
        cut_ptu(src, src, 0.5)
    with pytest.raises(ValueError, match="nothing to cut"):
        cut_ptu(src, dst, 1.0)
    with pytest.raises(ValueError, match="positive time"):
        cut_ptu(src, dst, -1.0)
    with pytest.raises(ValueError, match="No record"):
        cut_ptu(src, dst, 1e-9)

    def cancel(done, total):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cut_ptu(src, dst, 0.5, progress=cancel)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["src.ptu"]


def test_cut_overwrites_an_existing_destination(tmp_path):
    src, _ = FILES["picoharp T3"](tmp_path)
    dst = tmp_path / "cut.ptu"
    dst.write_bytes(b"old")
    cut_ptu(src, dst, 0.5)
    assert PTU(dst, align_detectors=False).acquisition_time == 0.5


def test_continuous_wave_file_cannot_be_cut(tmp_path):
    records = encode_t3([(5, "photon", 1, 0), (10, "photon", 1, 0)], "picoharp")
    src = write_ptu(tmp_path / "cw.ptu", records, record_type=PICOHARP_T3,
                    global_resolution=float("inf"), resolution=1e-10)
    with pytest.raises(ValueError, match="continuous-wave"):
        cut_ptu(src, tmp_path / "cut.ptu", 0.5)


def test_cut_ptu_is_public():
    assert kpfm_pl.cut_ptu is cut_ptu
