"""Intensity histogram of the PL time trace: Qt-free model and the PL lifetime tab."""

from pathlib import Path

import numpy as np
import pytest

from kpfm_pl.core import Signal
from kpfm_pl.gui.models import intensity as im
from kpfm_pl.gui.models import ptu as model


def _trace(y, bintime=0.1, durations=None) -> model.TraceResult:
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y)) * bintime
    meta = {"bintime": bintime,
            "bin_durations": np.full(len(y), bintime) if durations is None
            else np.asarray(durations, dtype=float)}
    signal = Signal(x, y, label="sample time trace", units={"x": "s", "y": "counts"},
                    meta=meta)
    return model.TraceResult(signal, None, None, model.TraceParams(bintime=bintime),
                             source="sample.ptu")


def test_whole_window_only_without_rois():
    result = im.compute_intensity(_trace([0, 1, 1, 2, 2, 2]))
    assert [h.name for h in result.histograms] == ["Whole time window"]
    hist = result.histograms[0]
    assert result.width == 1.0
    np.testing.assert_allclose(result.centres, [0, 1, 2])
    np.testing.assert_array_equal(hist.occurrences, [1, 2, 3])
    np.testing.assert_allclose(hist.values("fraction"), [1 / 6, 2 / 6, 3 / 6])
    np.testing.assert_allclose(hist.values("number"), [1, 2, 3])
    assert hist.mean == pytest.approx(8 / 6)
    assert hist.std == pytest.approx(np.std([0, 1, 1, 2, 2, 2]))


def test_one_histogram_per_roi_with_time_and_count_range():
    y = [10, 10, 50, 50, 10, 50, 50, 50]
    trace = _trace(y, bintime=1.0)
    rois = [{"x_min": 0.0, "x_max": 4.0, "y_min": 0.0, "y_max": 100.0},
            # second ROI: only the bright bins in its time window
            {"x_min": 4.0, "x_max": 8.0, "y_min": 30.0, "y_max": 100.0}]
    result = im.compute_intensity(trace, rois, im.IntensityParams(window=False))
    assert [(h.name, h.roi) for h in result.histograms] == [("ROI 1", 0), ("ROI 2", 1)]
    assert sorted(result.histograms[0].counts) == [10, 10, 50, 50]
    assert list(result.histograms[1].counts) == [50, 50, 50]
    with_window = im.compute_intensity(trace, rois)
    assert [h.name for h in with_window.histograms] == ["Whole time window", "ROI 1",
                                                         "ROI 2"]
    # all panels share the edges
    assert with_window.histograms[0].occurrences.shape == (len(with_window.edges) - 1,)


def test_incomplete_bins_are_left_out():
    trace = _trace([5, 5, 1], bintime=1.0, durations=[1.0, 1.0, 0.2])
    result = im.compute_intensity(trace)
    assert result.skipped == 1
    assert list(result.histograms[0].counts) == [5, 5]


def test_auto_and_manual_width():
    assert im.auto_width(np.array([0.0, 50.0])) == 1.0
    assert im.auto_width(np.array([0.0, 1000.0])) == 11.0
    trace = _trace(np.arange(0, 1000, 7))
    result = im.compute_intensity(trace, params=im.IntensityParams(width=50))
    assert result.width == 50.0
    assert np.allclose(np.diff(result.edges), 50.0)
    assert result.edges[0] <= 0 and result.edges[-1] > 994
    assert result.histograms[0].occurrences.sum() == len(trace.signal)


def test_state_thresholds_match_the_trace_lines():
    trace = _trace([0, 50, 100])
    assert im.state_thresholds(trace, model.StateParams()) == {}
    assert im.state_thresholds(trace, model.StateParams(off=0.2, on=0.8)) == {
        "on": 80.0, "off": 20.0}
    assert im.state_thresholds(trace, model.StateParams(off=0.0, on=0.5)) == {"on": 50.0}


def test_payload_has_number_and_fraction_per_region():
    trace = _trace([1, 2, 2, 3], bintime=1.0)
    rois = [{"x_min": 0.0, "x_max": 2.0, "y_min": 0.0, "y_max": 10.0}]
    result = im.compute_intensity(trace, rois, states=model.StateParams(off=0.5, on=0.9))
    payload = im.intensity_payload(result, trace, rois)
    assert payload.default_name == "sample_intensity_histogram"
    row = payload.table[1]   # count level 2
    assert row["counts_centre"] == 2.0
    assert row["window_n_bins"] == 2 and row["window_fraction"] == 0.5
    assert row["roi1_n_bins"] == 1 and row["roi1_fraction"] == 0.5
    regions = payload.metadata["results"]["regions"]
    assert regions[1]["roi"] == rois[0] and regions[1]["n_time_bins"] == 2
    assert "ROI 1\nmean 1.5" in im.stats_text(result.histograms[1])


# --------------------------------------------------------------- the tab
DATA_DIR = Path(__file__).parents[1] / "examples" / "Test data"
PULSE = DATA_DIR / "ptu_test2_LaserPulse(DR1_800nW_1200_ChargeAccu_000).ptu"


def _settings(tmp_path):
    from PySide6.QtCore import QSettings

    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def window(qtbot, tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("pytestqt")
    if not PULSE.exists():
        pytest.skip("PTU test file missing")
    from kpfm_pl.gui.app import MainWindow

    win = MainWindow(settings=_settings(tmp_path))
    qtbot.addWidget(win)
    tab = win.tab_widgets[0]
    tab.trace_form.set_value("bintime", 1.0)
    win.ctx.load_file("ptu", PULSE)
    qtbot.waitUntil(lambda: tab.trace is not None and not win.runner.busy, timeout=60000)
    yield win
    win.runner.cancel_all()
    win.runner.wait(10000)


@pytest.fixture
def tab(window):
    return window.tab_widgets[0]


def test_tab_draws_one_panel_per_roi_lazily(tab, tmp_path, monkeypatch):
    assert tab.plots.tabText(1) == "Intensity histogram"
    rois = [{"x_min": 100.0 * k, "x_max": 100.0 * k + 50, "y_min": 0.0, "y_max": 1e6}
            for k in range(1, 6)]
    tab.set_rois(rois)
    assert tab._intensity_dirty          # not drawn while another plot is shown
    tab.plots.setCurrentWidget(tab.int_plot)
    assert not tab._intensity_dirty
    assert [h.name for h in tab.intensity.histograms][1:] == [f"ROI {i}" for i in range(1, 6)]
    visible = [ax for ax in tab.int_plot.figure.axes if ax.get_visible()]
    assert len(visible) == 6
    assert visible[0].get_ylabel() == "Fraction of time bins"

    tab.int_form.set_values({"window": False, "scale": "number", "log": True})
    assert len([ax for ax in tab.int_plot.figure.axes if ax.get_visible()]) == 5
    assert tab.int_plot.figure.axes[0].get_yscale() == "log"
    assert tab.intensity.histograms[0].name == "ROI 1"

    tab.state_form.set_values({"on": 80.0, "off": 20.0})
    assert set(tab.intensity.thresholds) == {"on", "off"}

    target = tmp_path / "intensity.csv"
    monkeypatch.setattr(tab.ctx, "save_file_dialog", lambda *a, **k: str(target))
    tab.int_plot.export_csv_dialog()
    text = target.read_text(encoding="utf-8")
    assert text.startswith("# analysis: PTU intensity histogram")
    assert "roi5_fraction" in text


def test_pop_out_keeps_its_histogram_and_own_settings(tab, qtbot, tmp_path, monkeypatch):
    rois = [{"x_min": 100.0, "x_max": 300.0, "y_min": 0.0, "y_max": 1e6},
            {"x_min": 400.0, "x_max": 600.0, "y_min": 0.0, "y_max": 1e6}]
    tab.set_rois(rois)
    assert [tab.int_region.itemText(i) for i in range(tab.int_region.count())] == [
        "Whole time window", "ROI 1", "ROI 2"]
    tab.int_region.setCurrentIndex(2)
    win = tab.pop_out_selected_intensity()       # computes first if needed
    qtbot.addWidget(win)
    assert win in tab._popouts
    assert win.result.histograms[0].name == "ROI 2"
    assert win.result.histograms[0].counts.tolist() ==         tab.intensity.histograms[2].counts.tolist()

    win.form.set_values({"width": 5.0, "scale": "number", "log": True})
    assert win.result.width == 5.0
    assert win.ax.get_yscale() == "log"
    assert win.ax.get_ylabel() == "Number of time bins"
    # later ROI edits do not change the open window
    n = win.result.histograms[0].n_bins
    tab.set_rois(rois[:1])
    assert win.result.histograms[0].n_bins == n

    target = tmp_path / "roi2.csv"
    monkeypatch.setattr(tab.ctx, "save_file_dialog", lambda *a, **k: str(target))
    win.panel.export_csv_dialog()
    text = target.read_text(encoding="utf-8")
    assert "roi2_n_bins" in text and "window_n_bins" not in text

    # double-click on a panel of the main plot
    tab.plots.setCurrentWidget(tab.int_plot)
    ax = next(iter(tab._int_axes))
    from matplotlib.backend_bases import MouseEvent

    canvas = tab.int_plot.canvas
    x, y = ax.transAxes.transform((0.5, 0.5))
    before = len(tab._popouts)
    event = MouseEvent("button_press_event", canvas, x, y, button=1, dblclick=True)
    canvas.callbacks.process("button_press_event", event)
    assert len(tab._popouts) == before + 1
    for w in list(tab._popouts):
        qtbot.addWidget(w)


def test_auto_compute_settings_toggle_and_are_remembered(window, tab, qtbot, tmp_path):
    actions = window.settings_toggles
    intensity = actions["Auto-compute intensity histograms"]
    lifetime = actions["Auto-compute lifetime histogram"]
    assert intensity.isChecked() and lifetime.isChecked()
    assert tab.int_compute_button.isHidden()

    intensity.setChecked(False)
    assert not tab.int_compute_button.isHidden()
    tab.set_rois([{"x_min": 100.0, "x_max": 300.0, "y_min": 0.0, "y_max": 1e6}])
    tab.plots.setCurrentWidget(tab.int_plot)
    assert tab.intensity is None                 # nothing computed automatically
    tab.int_compute_button.click()
    assert [h.name for h in tab.intensity.histograms] == ["Whole time window", "ROI 1"]
    tab.int_form.set_value("log", True)          # a change hides the outdated panels
    assert tab.intensity is None

    lifetime.setChecked(False)
    assert not tab.preview_button.isHidden()
    tab.update_trace()
    qtbot.waitUntil(lambda: not window.runner.busy, timeout=60000)
    assert tab.preview_hist is None and tab.preview_payload is None
    tab.preview_button.click()
    qtbot.waitUntil(lambda: tab.preview_hist is not None and not window.runner.busy,
                    timeout=60000)
    assert tab.preview_payload is not None

    # remembered for the next start
    window.ctx.settings.sync()
    from kpfm_pl.gui.app import MainWindow

    other = MainWindow(settings=_settings(tmp_path))
    qtbot.addWidget(other)
    assert not other.tab_widgets[0].auto_intensity
    assert not other.tab_widgets[0].auto_lifetime_histogram
    assert not other.settings_toggles["Auto-compute intensity histograms"].isChecked()
