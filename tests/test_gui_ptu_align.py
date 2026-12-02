"""Detector alignment in the GUI: file line, controls, reload, results (offscreen)."""

import numpy as np
import pytest
from ptu_writer import GENERIC_T3, delayed_decays, encode_t3, write_ptu

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QSettings  # noqa: E402

from kpfm_pl.gui.app import MainWindow  # noqa: E402
from kpfm_pl.gui.models import g2 as g2_model  # noqa: E402
from kpfm_pl.gui.models import ptu as model  # noqa: E402
from kpfm_pl.gui.models.files import load_ptu  # noqa: E402

RES, PERIOD, DELAY = 5e-12, 20000, 580          # detector 2 is 2.9 ns late


@pytest.fixture
def delayed_file(tmp_path):
    """MultiHarp T3, two detectors behind a beam splitter, detector 2 2.9 ns late."""
    rng = np.random.default_rng(31)
    events, _ = delayed_decays(rng, period=PERIOD, n_pulses=400000, n_photons=60000,
                               delays={1: 0, 2: DELAY})
    return write_ptu(tmp_path / "delayed.ptu", encode_t3(events, "generic"),
                     record_type=GENERIC_T3, global_resolution=PERIOD * RES,
                     resolution=RES, acquisition_ms=40, sync_rate=10_000_000)


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    yield win
    win.runner.cancel_all()
    win.runner.wait(10000)


def _load(window, qtbot, path=None):
    tab = window.tab_widgets[0]
    previous = tab.trace
    if path is None:
        tab.reload_alignment()
    else:
        window.ctx.load_file("ptu", path)
    qtbot.waitUntil(lambda: tab.trace is not None and tab.trace is not previous
                    and not window.runner.busy, timeout=60000)
    return tab


# ---------------------------------------------------------------------- model
def test_model_options_and_description(delayed_file):
    assert model.alignment_options("auto") == {}
    assert model.alignment_options("off") == {"align_detectors": False}
    given = model.alignment_options("given", {2: 2.5})
    assert given == {"detector_delays": {2: pytest.approx(2.5e-9)}}
    for mode, options in (("auto", {}), ("off", {"align_detectors": False}), ("given", given)):
        assert model.alignment_mode(options) == mode
    with pytest.raises(ValueError, match="Unknown"):
        model.alignment_options("sideways")

    handle = load_ptu(delayed_file)
    text = model.describe_file(handle)
    assert "aligned to detector 1 on the rising edges: 2: +2.9" in text
    assert "not aligned" in model.describe_file(load_ptu(delayed_file, align_detectors=False))
    assert "as given: 2: +2.500 ns" in model.describe_file(
        load_ptu(delayed_file, detector_delays={2: 2.5e-9}))
    # fit results and g2 record the correction
    fit = handle.reader.fit_lifetime(handle.reader.lifetime_histogram(), n_exp=1)
    assert model.fit_summary(fit)["detector_delays"].startswith("2: +2.9")
    trace = handle.reader.detector_trace(1e-3)
    assert trace.y.sum() == len(handle.reader.get_events())
    result = g2_model.compute_g2(handle, g2_model.G2TraceParams(bintime=1e-3),
                                 g2_model.G2Params())
    rows = {label: value for label, value, _ in g2_model.result_rows(result)}
    assert rows["Delay"].endswith("(decay histograms)")
    assert rows["Detectors aligned"].startswith("2: +2.9")


# ---------------------------------------------------------------------- tab
def test_tab_shows_and_reloads_the_alignment(window, qtbot, delayed_file):
    tab = _load(window, qtbot, delayed_file)
    assert tab.align_form.isVisibleTo(tab) and tab.align_button.isVisibleTo(tab)
    assert tab.align_form.value("mode") == "auto"
    assert not tab.align_box.isVisibleTo(tab)             # delays only for "given"
    assert "rising edges" in tab.info_label.text()
    applied = window.ctx.state.ptu.reader.detector_delays[2]
    assert applied == pytest.approx(DELAY * RES, abs=0.1e-9)
    # the delay fields are prefilled with the applied delay
    tab.align_form.set_value("mode", "given")
    assert tab.align_box.isVisibleTo(tab)
    assert tab.align_delays.value("d2") == pytest.approx(applied * 1e9, abs=1e-3)

    tab.align_form.set_value("mode", "off")
    tab = _load(window, qtbot)
    reader = window.ctx.state.ptu.reader
    assert reader.detector_alignment is None and reader.detector_delays[2] == 0.0
    assert window.ctx.load_options["ptu"] == {"align_detectors": False}
    assert tab.align_form.value("mode") == "off" and "not aligned" in tab.info_label.text()

    tab.align_form.set_value("mode", "given")
    tab.align_delays.set_value("d2", 1.25)
    tab = _load(window, qtbot)
    reader = window.ctx.state.ptu.reader
    assert reader.detector_alignment == "given"
    assert reader.detector_delays[2] == pytest.approx(1.25e-9)
    assert tab.align_form.value("mode") == "given"
    assert tab.align_delays.value("d2") == pytest.approx(1.25)


def test_controls_are_hidden_for_one_detector(window, qtbot, tmp_path):
    rng = np.random.default_rng(32)
    events, _ = delayed_decays(rng, period=PERIOD, n_pulses=100000, n_photons=20000)
    events = [(n, kind, 1, d) for n, kind, _, d in events]
    path = write_ptu(tmp_path / "one.ptu", encode_t3(events, "generic"),
                     record_type=GENERIC_T3, global_resolution=PERIOD * RES,
                     resolution=RES, acquisition_ms=10)
    tab = _load(window, qtbot, path)
    assert not tab.align_form.isVisibleTo(tab) and not tab.align_button.isVisibleTo(tab)
    assert tab.align_delays is None
