"""Pop-out window for one intensity histogram, and the shared panel drawing.

:class:`IntensityWindow` shows the intensity histogram of one region (the
whole time window or one ROI) in its own top-level window with the full
navigation toolbar (pan/zoom tools, wheel zoom, middle-drag pan) and its own
histogram bin width, y axis and log scale. Figure and CSV export work as in
the main plots. :func:`draw_intensity_panel` draws one histogram panel and is
used by the *Intensity histogram* plot of the PL lifetime tab as well.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..canvas import PlotPanel
from ..forms import ParamForm
from ..models import intensity as intensity_model
from .rois import roi_colour

__all__ = ["IntensityWindow", "draw_intensity_panel", "region_colour"]

_THRESHOLD_STYLES = {"on": "--", "off": ":"}


def region_colour(hist: intensity_model.IntensityHistogram) -> str:
    """Grey for the whole time window, the ROI colour for an ROI."""
    return "0.35" if hist.roi is None else roi_colour(hist.roi)


def draw_intensity_panel(ax, result: intensity_model.IntensityResult, index: int = 0, *,
                         legend: bool = True, title_size: str = "small") -> None:
    """Draw ``result.histograms[index]`` with the on/off thresholds into ``ax``."""
    hist = result.histograms[index]
    colour = region_colour(hist)
    values = hist.values(result.params.scale)
    ax.stairs(values, result.edges, fill=True, color=colour, alpha=0.3)
    ax.stairs(values, result.edges, color=colour, linewidth=1.0)
    ax.set_title(intensity_model.stats_text(hist), fontsize=title_size, color=colour)
    for key, value in result.thresholds.items():
        ax.axvline(value, color="k", linestyle=_THRESHOLD_STYLES.get(key, "-"),
                   linewidth=1.0, label=f"{key} threshold ({value:g})")
    if result.params.log:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    if legend and result.thresholds:
        ax.legend(loc="upper right", fontsize="x-small")


class IntensityWindow(QWidget):
    """The intensity histogram of one region in its own window.

    Parameters
    ----------
    ctx :
        Application context (file dialogs and log of the export buttons).
    result :
        The histograms of the PL lifetime tab; the window keeps a copy of the
        one it shows, so later ROI edits do not change it.
    index :
        Which of ``result.histograms`` to show.
    title :
        Window title (region and file).
    source :
        Label of the time trace, shown above the plot (the panel title names
        the region).
    payload_builder :
        Callable turning the window's current single-region result into an
        :class:`~kpfm_pl.gui.export.ExportPayload`.
    """

    def __init__(self, ctx, result: intensity_model.IntensityResult, index: int,
                 title: str,
                 payload_builder: Callable[[intensity_model.IntensityResult], object]
                 | None = None,
                 parent: QWidget | None = None, *, source: str = "") -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self.resize(900, 650)
        self.title = title
        self.source_label = source
        self.source = intensity_model.single_region(result, index)
        self.result = self.source

        self.panel = PlotPanel(ctx, figsize=(7, 5))
        if payload_builder is not None:
            self.panel.set_export_provider(lambda: payload_builder(self.result))
        params = result.params
        f = self.form = ParamForm()
        f.add_optional_float("width", "Histogram bin width", params.width, default=1.0,
                             minimum=1.0, maximum=1e9, step=1, decimals=0,
                             suffix=" counts", auto_text="auto (this region)",
                             tooltip="Range of counts per time bin in one histogram bin. "
                                     "Unchecked: a whole number chosen for this region's "
                                     f"counts (about {intensity_model.AUTO_BINS} bins).")
        f.add_choice("scale", "Y axis", intensity_model.INTENSITY_SCALES, params.scale,
                     tooltip="Fraction of time bins (sums to 1) or number of time bins.")
        f.add_bool("log", "Log scale", params.log, text="logarithmic y axis",
                   tooltip="Shows rare count levels (e.g. short on or off periods).")
        f.changed.connect(self.draw)
        hint = QLabel("Toolbar: pan/zoom tools and Home (reset view).\nWheel: zoom "
                      "(Shift: x only, Ctrl: y only). Middle-drag: pan.\nThe window "
                      "keeps this histogram; later ROI changes do not alter it.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(placeholder-text);")
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: palette(placeholder-text);")

        side = QVBoxLayout()
        side.addWidget(f)
        side.addWidget(self.note)
        side.addWidget(hint)
        side.addStretch(1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(280)
        layout = QHBoxLayout(self)
        layout.addWidget(self.panel, 1)
        layout.addWidget(side_widget)
        self.draw()

    def params(self) -> intensity_model.IntensityParams:
        v = self.form.values()
        return intensity_model.IntensityParams(width=v["width"], scale=v["scale"],
                                               log=v["log"], window=False)

    def draw(self) -> None:
        result = self.result = intensity_model.single_region(self.source, 0, self.params())
        self.note.setText(f"Bin time {result.bintime * 1e3:g} ms, histogram bin width "
                          f"{result.width:g} counts.")
        panel = self.panel
        panel.clear()
        ax = self.ax = panel.figure.add_subplot()
        draw_intensity_panel(ax, result, title_size="medium")
        ax.set_ylabel(dict(intensity_model.INTENSITY_SCALES)[result.params.scale])
        ax.set_xlabel(f"Counts / {result.bintime * 1e3:g} ms")
        panel.figure.suptitle(f"Intensity histogram: {self.source_label}"
                              if self.source_label else "Intensity histogram",
                              fontsize="small")
        panel.draw()
