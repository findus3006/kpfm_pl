"""Antibunching tab and its model (synthetic T2 and T3 files, offscreen)."""

from pathlib import Path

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

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QSettings  # noqa: E402

from kpfm_pl.gui.app import MainWindow  # noqa: E402
from kpfm_pl.gui.export import write_payload_csv  # noqa: E402
from kpfm_pl.gui.models import g2 as model  # noqa: E402
from kpfm_pl.gui.models.files import load_ptu  # noqa: E402
from kpfm_pl.gui.tabs.g2_tab import G2Tab  # noqa: E402

DATA_DIR = Path(__file__).parents[1] / "examples" / "Test data"
PULSE = DATA_DIR / "ptu_test2_LaserPulse(DR1_800nW_1200_ChargeAccu_000).ptu"
TICK, PERIOD = 1e-11, 10000


@pytest.fixture
def emitter_file(tmp_path):
    """MultiHarp T2, laser sync on channel 0: a blinking single emitter, 40 ms."""
    rng = np.random.default_rng(21)
    n_pulses = 400000
    dark = (np.arange(n_pulses) // 50000) % 2 == 1               # off every other 5 ms
    events, _ = antibunching_events(rng, period=PERIOD, n_pulses=n_pulses, brightness=0.2,
                                    background=0.004, dark_pulses=dark)
    return write_ptu(tmp_path / "emitter.ptu", encode_t2(events, "generic", 2),
                     record_type=GENERIC_T2, global_resolution=TICK, acquisition_ms=40,
                     sync_rate=10_000_000)


@pytest.fixture
def picoharp_file(tmp_path):
    rng = np.random.default_rng(22)
    events, _ = antibunching_events(rng, period=PERIOD, n_pulses=100000, brightness=0.1,
                                    sync=False)
    return write_ptu(tmp_path / "picoharp.ptu", encode_t2(events, "picoharp"),
                     record_type=PICOHARP_T2, global_resolution=TICK, acquisition_ms=10)


@pytest.fixture
def t3_file(tmp_path):
    """MultiHarp T3 (laser pulse number + delay) of a single emitter, 20 ms."""
    rng = np.random.default_rng(23)
    _, ticks = antibunching_events(rng, period=PERIOD, n_pulses=200000, brightness=0.1,
                                   sync=False)
    return write_ptu(tmp_path / "emitter_t3.ptu",
                     encode_t3(t3_photon_events(ticks, PERIOD), "generic"),
                     record_type=GENERIC_T3, global_resolution=PERIOD * TICK,
                     resolution=TICK, acquisition_ms=20, sync_rate=10_000_000)


@pytest.fixture
def cascade_file(tmp_path):
    """MultiHarp T3 of a saturated quantum dot with a weak biexciton cascade, 10 ms."""
    rng = np.random.default_rng(24)
    ticks = cascade_events(rng, period=PERIOD, n_pulses=100000, p_x=0.9, p_xx=0.1,
                           tau_x=800.0)
    return write_ptu(tmp_path / "cascade.ptu",
                     encode_t3(t3_photon_events(ticks, PERIOD), "generic"),
                     record_type=GENERIC_T3, global_resolution=PERIOD * TICK,
                     resolution=TICK, acquisition_ms=10, sync_rate=10_000_000)


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    yield win
    win.runner.cancel_all()
    win.runner.wait(10000)


def _tab(window) -> G2Tab:
    return next(t for t in window.tab_widgets if isinstance(t, G2Tab))


def _load(window, qtbot, path, bintime=1e-3) -> G2Tab:
    tab = _tab(window)
    tab.trace_form.set_value("bintime", bintime)
    window.ctx.load_file("ptu", path)
    qtbot.waitUntil(lambda: tab.trace is not None and not window.runner.busy, timeout=60000)
    return tab


def _compute(window, qtbot, tab):
    previous = tab.result
    tab.run_g2()
    qtbot.waitUntil(lambda: tab.result is not previous and not window.runner.busy,
                    timeout=60000)
    return tab.result


# ---------------------------------------------------------------------- model
def test_model_regions_and_availability(emitter_file, picoharp_file):
    handle = load_ptu(emitter_file)
    assert model.unavailable_reason(handle) is None
    assert "laser period 100 ns from the sync" in model.describe_g2_file(handle)
    assert "enter the laser period" in model.describe_g2_file(load_ptu(picoharp_file))
    trace = model.compute_detector_trace(handle, model.G2TraceParams(bintime=1e-3))
    assert trace.y.size == 40
    # the on state: at least 60 % of the largest count in the window
    bounds, name = model.selection(model.G2Params(region="on"), trace, [])
    assert bounds["y_min"] == pytest.approx(0.6 * trace.y.max()) and "on state" in name
    roi = {"x_min": 0.0, "x_max": 0.005, "y_min": 0.0, "y_max": 1e9}
    bounds, name = model.selection(model.G2Params(region="roi", roi=0), trace, [roi])
    assert bounds == roi and name == "ROI 1"
    with pytest.raises(ValueError, match="does not exist"):
        model.selection(model.G2Params(region="roi", roi=1), trace, [roi])
    assert [v for v, _ in model.region_options([roi])] == ["all", "on", "roi:1", "each"]
    assert model.G2Params(period_ns=50.0, delay_ns=-2.0).g2_kwargs() == \
        pytest.approx({"period": 5e-8, "delay": -2e-9})
    with pytest.raises(ValueError, match="threshold"):
        model.G2Params(on_percent=0).validate()


def test_model_compute_and_export(emitter_file, tmp_path):
    handle = load_ptu(emitter_file)
    result = model.compute_g2(handle, model.G2TraceParams(bintime=1e-3),
                              model.G2Params(region="on"))
    assert result.signal.meta["g2_0"] < 0.2 and result.signal.meta["method"] == "pulsed"
    rows = dict((label, value) for label, value, _ in model.result_rows(result))
    assert "±" in rows["g2(0)"] and rows["Method"].startswith("pulsed")
    payload = model.g2_payload(result)
    path = write_payload_csv(tmp_path / "g2.csv", payload)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# analysis: PTU second-order correlation g2")
    assert "g2_0" in text and "x (ns)" in text
    # the lifetime state of the shared reader is untouched
    assert handle.reader.selected_channels is None and handle.reader._tt_cache == {}


def test_model_accepts_t3_files_with_two_detectors(t3_file):
    handle = load_ptu(t3_file)
    assert model.unavailable_reason(handle) is None
    text = model.describe_g2_file(handle)
    assert "T3 mode" in text and "laser period 100 ns from the header" in text
    result = model.compute_g2(handle, model.G2TraceParams(bintime=1e-3), model.G2Params())
    assert result.signal.meta["method"] == "pulsed" and result.signal.meta["g2_0"] < 0.15


def test_single_detector_files_are_refused():
    if not PULSE.exists():
        pytest.skip("PTU test file missing")
    reason = model.unavailable_reason(load_ptu(PULSE))
    assert "T3 file" in reason and "one detector" in reason


# ---------------------------------------------------------------------- tab
def test_tab_computes_g2_of_the_on_state_and_an_roi(window, qtbot, emitter_file):
    tab = _load(window, qtbot, emitter_file)
    signal, params = tab.trace
    assert params.channels() == (1, 2) and signal.y.size == 40
    assert "laser period" in tab.info_label.text()
    tab.g2_form.set_value("region", "on")
    assert tab.g2_form.fields["on_percent"].isVisibleTo(tab)
    result = _compute(window, qtbot, tab)
    assert result.region_name.startswith("on state") and result.signal.meta["g2_0"] < 0.2
    rows = {tab.result_table.item(r, 0).text(): tab.result_table.item(r, 1).text()
            for r in range(tab.result_table.rowCount())}
    assert "±" in rows["g2(0)"] and rows["Laser period"] == "100 ns"
    ax = tab.g2_plot.figure.axes[0]
    assert "g2(0) = " in ax.get_title()
    assert {p.get_label() for p in ax.patches} >= {"Centre peak", "Side peaks"}
    tab.g2_form.set_value("plot", "normalised")
    assert "normalised" in tab.g2_plot.figure.axes[0].get_ylabel()

    tab.set_rois([{"x_min": 0.0, "x_max": 0.005, "y_min": 0.0, "y_max": 1e9}])
    tab.g2_form.set_value("region", "roi:1")
    assert not tab.g2_form.fields["tstart"].isVisibleTo(tab)
    result = _compute(window, qtbot, tab)
    assert result.region_name == "ROI 1" and result.signal.meta["selected_bins"] == 5


def test_tab_needs_two_detectors(window, qtbot):
    if not PULSE.exists():
        pytest.skip("PTU test file missing")
    tab = _tab(window)
    window.ctx.load_file("ptu", PULSE)
    qtbot.waitUntil(lambda: window.ctx.state.ptu is not None and not window.runner.busy,
                    timeout=60000)
    assert not tab.g2_button.isEnabled() and tab.trace is None
    assert "one detector" in " ".join(t.get_text() for t in tab.g2_plot.figure.texts)


def test_tab_uses_an_entered_period_for_picoharp_files(window, qtbot, picoharp_file):
    tab = _load(window, qtbot, picoharp_file)
    result = _compute(window, qtbot, tab)
    assert result.signal.meta["method"] == "continuous"
    tab.g2_form.set_value("period_ns", 100.0)
    result = _compute(window, qtbot, tab)
    assert result.signal.meta["method"] == "pulsed" and result.signal.meta["g2_0"] < 0.2


# ------------------------------------------------------------ ROIs per region
def test_model_imports_rois_rescaled_and_warns_on_other_detectors():
    target = model.G2TraceParams(bintime=0.01, channel_a=1, channel_b=2)
    roi = {"x_min": 1.0, "x_max": 2.0, "y_min": 100.0, "y_max": 500.0}
    source = model.RoiSource([roi], bintime=0.05, channels=(2, 1))
    rois, warnings = model.import_rois(source, target)
    assert rois == [pytest.approx({"x_min": 1.0, "x_max": 2.0, "y_min": 20.0,
                                   "y_max": 100.0})]
    assert warnings == []
    rois, warnings = model.import_rois(model.RoiSource([roi], 0.01, (1,)), target)
    assert rois[0]["y_max"] == 500.0
    assert len(warnings) == 1 and "detector(s) 1" in warnings[0]
    with pytest.raises(ValueError, match="no ROIs"):
        model.import_rois(None, target)
    with pytest.raises(ValueError, match="Laser pulse"):
        model.import_rois(model.RoiSource([roi], 0.05, (1, 2), centred=True), target)


def test_model_computes_each_roi_and_skips_empty_ones(emitter_file, tmp_path):
    handle = load_ptu(emitter_file)
    trace_params = model.G2TraceParams(bintime=1e-3)
    rois = [{"x_min": 0.0, "x_max": 0.005, "y_min": 0.0, "y_max": 1e9},
            {"x_min": 0.005, "x_max": 0.010, "y_min": 0.0, "y_max": 1e9},
            {"x_min": 0.0, "x_max": 0.040, "y_min": 1e8, "y_max": 1e9}]   # no bins
    assert model.region_options(rois)[-1][0] == "each"
    assert all(v != "each" for v, _ in model.region_options([]))
    with pytest.raises(ValueError, match="one region per ROI"):
        model.selection(model.G2Params(region="each"), None, rois)
    calls = []
    multi = model.compute_each_roi(handle, trace_params, model.G2Params(region="each"),
                                   rois, progress=lambda d, t: calls.append((d, t)))
    assert [r.roi_index for r in multi.results] == [0, 1]
    assert [r.region_name for r in multi.results] == ["ROI 1", "ROI 2"]
    assert multi.skipped[0][0] == 2 and "no time bins" in multi.skipped[0][1]
    assert calls and all(t == 3000 for _, t in calls)
    # the bright first 5 ms (single emitter) show antibunching
    assert multi.results[0].signal.meta["g2_0"] < 0.3
    rows = {label: values for label, values, _ in model.multi_result_rows(multi)}
    assert "Region" not in rows and len(rows["g2(0)"]) == 2
    assert "each ROI" in model.multi_title(multi)
    path = write_payload_csv(tmp_path / "each.csv", model.multi_payload(multi))
    text = path.read_text(encoding="utf-8")
    assert "each ROI" in text and "ROI 2 g2 normalised" in text and "skipped" in text
    with pytest.raises(ValueError, match="None of the ROIs"):
        model.compute_each_roi(handle, trace_params, model.G2Params(region="each"),
                               rois[2:])


def test_tab_copies_ptu_rois_and_overlays_each_roi(window, qtbot, emitter_file):
    from kpfm_pl.gui.tabs.ptu_tab import PTUTab

    ptu_tab = next(t for t in window.tab_widgets if isinstance(t, PTUTab))
    ptu_tab.trace_form.set_value("bintime", 2e-3)
    tab = _load(window, qtbot, emitter_file)
    qtbot.waitUntil(lambda: ptu_tab.trace is not None and not window.runner.busy,
                    timeout=60000)
    tab.copy_ptu_rois()                       # nothing drawn yet: only a warning
    assert tab.rois == [] and window.ctx.state.ptu_rois is None
    ptu_tab.set_rois([{"x_min": 0.0, "x_max": 0.005, "y_min": 0.0, "y_max": 1e6},
                      {"x_min": 0.010, "x_max": 0.015, "y_min": 0.0, "y_max": 1e6}])
    source = window.ctx.state.ptu_rois
    assert source.bintime == 2e-3 and source.channels == (1, 2)
    tab.copy_ptu_rois()
    assert len(tab.rois) == 2
    assert tab.rois[0]["y_max"] == pytest.approx(5e5)       # 1 ms / 2 ms bins
    tab.g2_form.set_value("region", "each")
    assert not tab.g2_form.fields["tstart"].isVisibleTo(tab)
    multi = _compute(window, qtbot, tab)
    assert isinstance(multi, model.G2MultiResult) and len(multi.results) == 2
    assert tab.result_table.columnCount() == 3
    assert tab.result_table.horizontalHeaderItem(2).text() == "ROI 2"
    ax = tab.g2_plot.figure.axes[0]
    assert [line.get_label().split(":")[0] for line in ax.lines] == ["ROI 1", "ROI 2"]
    tab.g2_form.set_value("plot", "normalised")
    assert "normalised" in tab.g2_plot.figure.axes[0].get_ylabel()
    assert tab._g2_payload().default_name.endswith("_rois")
    # a single region afterwards gives the two-column table again
    tab.g2_form.set_value("region", "roi:1")
    _compute(window, qtbot, tab)
    assert tab.result_table.columnCount() == 2


# ------------------------------------------------------------ microtime gate
def test_model_gate_kwargs_rows_and_export(cascade_file, tmp_path):
    assert "gate" not in model.G2Params().g2_kwargs()
    params = model.G2Params(gate=True, gate_start_ns=-0.5, gate_end_ns=1.5, period_ns=100.0)
    assert params.g2_kwargs()["gate"] == pytest.approx((-0.5e-9, 1.5e-9))
    assert "gate" not in params.scan_kwargs() and "period" not in params.scan_kwargs()
    with pytest.raises(ValueError, match="gate must end"):
        model.G2Params(gate=True, gate_start_ns=2.0, gate_end_ns=1.0).validate()
    model.G2Params(gate=False, gate_start_ns=2.0, gate_end_ns=1.0).validate()  # unused

    handle = load_ptu(cascade_file)
    trace_params = model.G2TraceParams(bintime=1e-3)
    whole = model.compute_g2(handle, trace_params, model.G2Params())
    early = model.compute_g2(handle, trace_params,
                             model.G2Params(gate=True, gate_start_ns=-0.5, gate_end_ns=1.5))
    assert early.signal.meta["g2_0"] > 1.5 * whole.signal.meta["g2_0"]
    rows = {label: value for label, value, _ in model.result_rows(early)}
    assert rows["Gate"] == "-0.5 to 1.5 ns after the rise"
    assert rows["Gated photons"].count("%") == 2 and "after the pulse" in rows["Rising edge"]
    assert "Gate" not in {label for label, _, _ in model.result_rows(whole)}
    text = write_payload_csv(tmp_path / "g2.csv", model.g2_payload(early)).read_text(
        encoding="utf-8")
    assert "gate_edge" in text and "photons_ungated" in text
    decay = model.decay_payload([early])
    assert decay.signals[0].units == {"x": "ns", "y": "counts"}
    assert decay.default_name.endswith("_gate")
    assert model.decay_payload([whole]) is None


def test_model_gate_scan_of_a_region_and_of_each_roi(cascade_file, tmp_path):
    handle = load_ptu(cascade_file)
    trace_params = model.G2TraceParams(bintime=1e-3)
    scan = model.G2ScanParams(width_ns=1.0, start_ns=-1.0, stop_ns=10.0)
    assert scan.kwargs() == pytest.approx({"width": 1e-9, "start": -1e-9, "stop": 1e-8})
    with pytest.raises(ValueError, match="one gate width"):
        model.G2ScanParams(width_ns=5.0, start_ns=0.0, stop_ns=2.0).validate()
    result = model.compute_gate_scan(handle, trace_params, model.G2Params(), scan)
    assert len(result.results) == 1 and result.results[0].signal.x.size == 11
    rows = model.scan_rows(result)
    assert len(rows) == 11 and rows[0][0] == "-1 … 0 ns" and len(rows[0][1]) == 1
    assert "gates of 1 ns" in model.scan_title(result)

    rois = [{"x_min": 0.0, "x_max": 0.005, "y_min": 0.0, "y_max": 1e9},
            {"x_min": 0.005, "x_max": 0.010, "y_min": 0.0, "y_max": 1e9},
            {"x_min": 0.0, "x_max": 0.010, "y_min": 1e8, "y_max": 1e9}]   # no bins
    calls = []
    each = model.compute_gate_scan(handle, trace_params, model.G2Params(region="each"), scan,
                                   rois, progress=lambda d, t: calls.append((d, t)))
    assert [r.roi_index for r in each.results] == [0, 1] and each.skipped[0][0] == 2
    assert calls and all(t == 3000 for _, t in calls)
    assert len(model.scan_rows(each)[0][1]) == 2
    payload = model.scan_payload(each)
    labels = [sig.label for sig in payload.signals]
    assert labels[:4] == ["ROI 1 g2(0)", "ROI 1 g2(0) error", "ROI 1 photons 1",
                          "ROI 1 photons 2"]
    text = write_payload_csv(tmp_path / "scan.csv", payload).read_text(encoding="utf-8")
    assert "sliding microtime gate" in text and "skipped" in text
    assert payload.default_name.endswith("_gate_scan")


def test_tab_gates_g2_and_scans_the_gate(window, qtbot, cascade_file):
    tab = _load(window, qtbot, cascade_file)
    assert not tab.g2_form.fields["gate_start_ns"].isVisibleTo(tab)
    assert tab._gate_payload() is None
    tab.g2_form.set_value("gate", True)
    assert tab.g2_form.fields["gate_start_ns"].isVisibleTo(tab)
    tab.g2_form.set_value("gate_end_ns", 1.5)
    result = _compute(window, qtbot, tab)
    assert result.signal.meta["gate"] == pytest.approx((-0.5e-9, 1.5e-9))
    rows = {tab.result_table.item(r, 0).text(): tab.result_table.item(r, 1).text()
            for r in range(tab.result_table.rowCount())}
    assert rows["Gate"].startswith("-0.5 to 1.5 ns")
    ax = tab.gate_plot.figure.axes[0]
    assert ax.get_yscale() == "log"
    assert any(p.get_label().startswith("Gate (") for p in ax.patches)
    assert tab._gate_payload().default_name.endswith("_gate")
    # without the gate the decay plot explains how to get it
    tab.g2_form.set_value("gate", False)
    _compute(window, qtbot, tab)
    assert tab.gate_view is None and tab._gate_payload() is None

    tab.scan_form.set_value("width_ns", 2.0)
    tab.scan_form.set_value("stop_ns", 11.0)
    tab.run_scan()
    qtbot.waitUntil(lambda: isinstance(tab.gate_view, model.G2ScanResult)
                    and not window.runner.busy, timeout=60000)
    assert tab.result_table.rowCount() == 6 and tab.result_table.columnCount() == 2
    assert tab.result_table.horizontalHeaderItem(1).text().startswith("g2(0) whole")
    assert len(tab.gate_plot.figure.axes) == 2
    assert tab.plots.currentWidget() is tab.gate_plot
    assert tab._gate_payload().default_name.endswith("_gate_scan")
