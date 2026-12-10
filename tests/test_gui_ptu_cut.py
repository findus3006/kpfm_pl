"""Cutting the end of a PTU file: suggestion (model) and File group (tab)."""

import numpy as np
import pytest
from ptu_writer import bright_then_dark_t3

from kpfm_pl.gui.models import ptu as model
from kpfm_pl.gui.models.files import load_ptu


@pytest.fixture
def dark_tail(tmp_path):
    """Emission for 6 s, then 14 s of dark counts (20 s file)."""
    return bright_then_dark_t3(tmp_path / "sweep.ptu", np.random.default_rng(0))


def _load(path):
    return load_ptu(path, align_detectors=False)


# ------------------------------------------------------------------ model
def test_suggestion_finds_the_end_of_the_emission(dark_tail):
    handle = _load(dark_tail)
    s = model.suggest_cut(handle, margin=2.0)
    assert s.emission_end == pytest.approx(6.0, abs=0.11)
    assert s.t_end == pytest.approx(s.emission_end + 2.0) and s.can_cut
    assert s.dark_rate == pytest.approx(0.0, abs=5.0) and s.acquisition_time == 20.0
    assert "Emission ends at about 6" in model.cut_text(s)
    # the margin never reaches past the end of the file
    assert model.suggest_cut(handle, margin=1e4).t_end == 20.0


def test_no_dark_tail_means_nothing_to_cut(tmp_path):
    path = bright_then_dark_t3(tmp_path / "bright.ptu", np.random.default_rng(1),
                               bright_s=20.0, total_s=20.0)
    s = model.suggest_cut(_load(path))
    assert s.emission_end is None and s.t_end == 20.0 and not s.can_cut
    assert "No dark tail" in model.cut_text(s)


def test_cut_file_writes_the_shortened_copy(dark_tail, tmp_path):
    handle = _load(dark_tail)
    assert model.cut_name(handle) == tmp_path / "sweep_cut.ptu"
    info = model.cut_file(handle, model.cut_name(handle), 8.0)
    cut = _load(info["path"])
    assert cut.reader.acquisition_time == 8.0
    assert cut.reader.photon_times().max() <= 8.0


# ------------------------------------------------------------------ tab
@pytest.fixture
def window(request, tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("pytestqt")
    from PySide6.QtCore import QSettings

    from kpfm_pl.gui.app import MainWindow

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    win.ctx.load_options["ptu"] = {"align_detectors": False}
    request.getfixturevalue("qtbot").addWidget(win)
    yield win
    win.runner.cancel_all()
    win.runner.wait(10000)


def _wait(window, qtbot, condition, timeout=60000):
    qtbot.waitUntil(lambda: condition() and not window.runner.busy, timeout=timeout)


def test_tab_suggests_saves_and_opens_the_cut_file(window, qtbot, dark_tail, tmp_path,
                                                   monkeypatch):
    tab = window.tab_widgets[0]
    window.ctx.load_file("ptu", dark_tail)
    _wait(window, qtbot, lambda: tab.trace is not None)
    form = tab.cut_form
    assert form.value("t_end") == 20.0 and tab.cut_save_button.isEnabled()
    assert tab._cut_artists == []                     # nothing to cut yet

    # saving the whole file is refused without a dialog
    monkeypatch.setattr(window.ctx, "save_file_dialog",
                        lambda *a, **k: pytest.fail("no dialog expected"))
    tab.save_cut()
    assert "nothing to cut" in tab.cut_label.text()

    form.set_value("margin", 2.0)
    tab.cut_suggest_button.click()
    _wait(window, qtbot, lambda: form.value("t_end") < 20.0)
    assert form.value("t_end") == pytest.approx(8.0, abs=0.2)
    assert "Emission ends" in tab.cut_label.text()
    assert len(tab._cut_artists) == 3                 # shading, line, label on the trace
    form.set_value("t_end", 10.0)
    assert len(tab._cut_artists) == 3
    assert tab._cut_artists[1].get_xdata()[0] == 10.0

    target = tmp_path / "short.ptu"
    asked = {}

    def dialog(title, default, file_filter):
        asked["default"] = default
        return str(target)

    monkeypatch.setattr(window.ctx, "save_file_dialog", dialog)
    tab.cut_save_button.click()
    _wait(window, qtbot, lambda: window.ctx.state.ptu.path == target and tab.trace is not None)
    assert asked["default"].endswith("sweep_cut.ptu")
    assert window.ctx.state.ptu.reader.acquisition_time == 10.0
    assert form.value("t_end") == 10.0 and tab.cut_label.text() == ""
    assert dark_tail.exists()                         # the original stays


def test_tab_refuses_to_overwrite_the_open_file(window, qtbot, dark_tail, monkeypatch):
    tab = window.tab_widgets[0]
    window.ctx.load_file("ptu", dark_tail)
    _wait(window, qtbot, lambda: tab.trace is not None)
    tab.cut_form.set_value("t_end", 5.0)
    monkeypatch.setattr(window.ctx, "save_file_dialog", lambda *a, **k: str(dark_tail))
    tab.save_cut()
    assert "cannot replace the open file" in tab.cut_label.text()
    assert window.ctx.state.ptu.reader.acquisition_time == 20.0
