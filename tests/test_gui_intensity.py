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


@pytest.fixture
def tab(qtbot, tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("pytestqt")
    if not PULSE.exists():
        pytest.skip("PTU test file missing")
    from PySide6.QtCore import QSettings

    from kpfm_pl.gui.app import MainWindow

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    tab = win.tab_widgets[0]
    tab.trace_form.set_value("bintime", 1.0)
    win.ctx.load_file("ptu", PULSE)
    qtbot.waitUntil(lambda: tab.trace is not None and not win.runner.busy, timeout=60000)
    yield tab
    win.runner.cancel_all()
    win.runner.wait(10000)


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
