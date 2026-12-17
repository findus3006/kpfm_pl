"""PL lifetime tab: time trace with ROIs, lifetime fits, lifetime trace and FLIDs.

All analyses work on the time trace shown in the *Time trace & ROIs* plot.
ROIs drawn there can be fitted (one, all combined or each separately),
restrict the lifetime trace and define the FLID maps. Because an ROI's count
range only has a meaning at the bin time it was drawn at, everything that
uses ROIs runs with the trace's bin time.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
from matplotlib.widgets import SpanSelector
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..canvas import PlotPanel
from ..fit_options import FitOptionsDialog, describe_options
from ..forms import ParamForm
from ..models import flid as flid_model
from ..models import files as files_model
from ..models import g2 as g2_model
from ..models import intensity as intensity_model
from ..models import ptu as model
from .base import BaseTab
from .flid_window import FlidWindow
from .intensity_window import IntensityWindow, draw_intensity_panel
from .rois import RoiEditor, roi_colour

__all__ = ["PTUTab"]

#: Settings keys of the IRF file and its checkbox (remembered across sessions).
_IRF_PATH_KEY = "ptu/irf_path"
_IRF_USE_KEY = "ptu/irf_use"
_AUTO_INTENSITY_KEY = "ptu/auto_intensity_histogram"
_AUTO_LIFETIME_KEY = "ptu/auto_lifetime_histogram"
_AUTO_INTENSITY_TEXT = "Auto-compute &intensity histograms"
_AUTO_LIFETIME_TEXT = "Auto-compute &lifetime histogram"
_INTENSITY_STALE = ("Intensity histograms are not computed automatically (Settings menu).\n"
                    "Press 'Compute intensity histogram'.")
_LIFETIME_STALE = ("The lifetime histogram is not computed automatically (Settings menu).\n"
                   "Press 'Compute lifetime histogram' or 'Fit lifetime'.")

_START_KINDS = (("time", "Time"), ("trigger", "Trigger"))
_SHIFT_KINDS = (("off", "Off"), ("auto", "Auto (peak at 5 ns)"), ("manual", "Manual"))
_END_KINDS = (("end", "End of file"), ("time", "Time"), ("trigger", "Trigger"))

#: Row labels of the fit-results table (keys of ``models.ptu.fit_summary``).
_SUMMARY_LABELS = {
    "offset": "Offset",
    "statistic": "Fit statistic",
    "reduced_chi_squared": "χ²ᵣ (Poisson)",
    "bic": "BIC",
    "r_squared": "R²",
    "success": "Converged",
    "zero": "Time zero (lifetime axis)",
    "fit_start_ns": "Fit start (ns after the rise)",
    "fit_end_ns": "Fit end (ns)",
    "fit_points": "Fit points",
    "prerise_bins": "Bins before the rise",
    "seam_bins": "Seam bins (not fitted)",
    "lifetime_shift_ns": "Lifetime shift (ns)",
    "channels": "Detector channel(s)",
    "detector_delays": "Detector delays (corrected)",
    "irf_shift_ns": "IRF shift δ (ns)",
    "irf_fwhm_ns": "IRF FWHM (ns)",
    "irf_detectors": "IRF detectors (weights)",
    "scatter": "Scatter s (counts)",
}
_TAU_INT_TOOLTIP = ("Intensity-weighted mean lifetime Σ Aᵢτᵢ² / Σ Aᵢτᵢ (equal to τ1 for one "
                    "exponential): the mean photon arrival time, as used by the lifetime "
                    "trace and the FLID maps. Switch to τ_amp in Settings → Advanced fit settings.\n"
                    "± standard error propagated from the fit covariance.")
_TAU_AMP_TOOLTIP = ("Amplitude-weighted mean lifetime Σ Aᵢτᵢ / Σ Aᵢ (equal to τ1 for one "
                    "exponential): weighted by the share of emitters, e.g. for quenching "
                    "or FRET. Also used by the lifetime trace and the FLID maps. Switch "
                    "to τ_int in Settings → Advanced fit settings.\n"
                    "± standard error propagated from the fit covariance.")
_A_PCT_TOOLTIP = ("Amplitude fraction Aᵢ / Σ Aⱼ in %: share of the emitters in this "
                  "component at the excitation time. ± propagated standard error.")
_I_PCT_TOOLTIP = ("Intensity fraction Aᵢτᵢ / Σ Aⱼτⱼ in %: share of the emitted photons in "
                  "this component. ± propagated standard error.")
_TAU_TOOLTIP = "Fitted lifetime. ± standard error from the fit covariance."
_CHI_TOOLTIP = ("Reduced chi-squared with Poisson weights (counts - fit)² / counts.\n"
                "≈ 1: the fit describes the data within photon noise.\n"
                "Clearly > 1: systematic deviations (try more exponentials or another "
                "fit window; see the residuals below the histogram).\n"
                "< 1: suspiciously good, e.g. overfitting or few photons.")


_BIC_TOOLTIP = ("Bayesian information criterion χ² + k·ln n (Poisson deviance instead of χ² "
                "for the MLE); k free parameters, n fitted bins. Lower is better.\n"
                "In brackets: ΔBIC against the previous fit of the same histogram, window "
                "and weighting. Green: better by more than the threshold (Advanced fit "
                "settings), red: worse (e.g. an extra component that only fits noise), "
                "gray: about the same or not comparable.")
_A_TOOLTIP = ("Amplitude in counts per bin. With the incomplete-decay correction (Advanced "
              "fit settings) it is the per-pulse amplitude: the fitted amplitude corrected "
              "for the photons of all earlier laser pulses that had not decayed yet, "
              "A = A_fit·(1 − exp(−T/τ)) with the laser period T. The percentages and the "
              "mean lifetime use it.")
_PRERISE_TOOLTIP = ("Tail fit: also fit the bins before the rising edge. With periodic "
                    "excitation they hold the tail of the previous laser pulse, so they "
                    "enter the fit at their time since that pulse (t + laser period) and "
                    "extend the observed decay to the whole period. Useful for decays "
                    "that have not reached the background within one period.")
_BINTIME_TOOLTIP = ("Width of the time bins that are fitted (one lifetime each). Longer "
                    "bins hold more photons, so the lifetimes are less noisy, but blinking "
                    "is averaged over more time.\nUnticked: the bin time of the displayed "
                    "time trace.\nThe ROIs are drawn in counts per time-trace bin; with "
                    "another bin time their count ranges are scaled by the ratio of the "
                    "bin times (approximate for blinking: a longer bin mixes on and off "
                    "periods). The displayed time trace keeps its bin time.")
#: Shared part of every *Fit start* tooltip: the zero and the two modes.
_FIT_START_TOOLTIP = (
    "Times are measured from the rising edge of the histogram (0 ns = half height of "
    "the rise, the moment of excitation); the fitted amplitudes refer to it.\n"
    "Falling edge: start where the decay has fallen to 'Edge fraction' of its maximum. "
    "Depends on the shape of the peak: on a flat, noisy top it moves from one histogram "
    "to the next.\n"
    "Manual: start/end in ns after the rise (default 1 ns). The same start for every "
    "histogram keeps fits of several ROIs (e.g. a power series) comparable.")
#: Appended to every *Fit start* tooltip: what the modes do with the IRF.
_FIT_START_IRF_TOOLTIP = (
    "\n\nWith 'use IRF (reconvolution)' only Manual matters: 'Falling edge' fits the "
    "whole laser period (rising edge included), Manual fits only start…end. With the IRF "
    "the start defaults to -2 ns, so the rising edge and some bins before it are fitted "
    "(switching the IRF on or off changes a default start, not one you entered).")
#: Appended to the *Edge fraction* / *Smoothing* tooltips.
_EDGE_IRF_TOOLTIP = "\nNot used with the IRF."
_PRERISE_GAP_TOOLTIP = ("The fitted bins before the rise end this far before the rising "
                        "edge (half height), which keeps the rise itself out of the fit.")
_SEAM_TOOLTIP = ("Leave out the lifetime bins that are not fully inside one laser period: "
                 "bins past the period, its partly covered last bin (the period is not a "
                 "whole number of bins) and bins that never fill. They sit at the end of "
                 "the histogram, or inside the decay after a lifetime shift, and are "
                 "marked in the fit plot. Applies to the tail fit, the bins before the "
                 "rise and the IRF fit alike.")
_NO_LIFETIME_MESSAGE = ("This T2 file holds no laser pulses (no laser sync on channel 0), "
                        "so its photons have no lifetime information. The time trace, "
                        "the laser triggers and 'Correlate' work; lifetime fits, the "
                        "lifetime trace and FLIDs need the laser pulses.")
_A_FIT_TOOLTIP = ("Amplitude of the fitted curve, before the incomplete-decay correction "
                  "(includes the tails of earlier pulses).")
#: Header tooltips of the component table (titles of ``model.COMPONENT_COLUMNS``).
_COLUMN_TOOLTIPS = {"τ (ns)": _TAU_TOOLTIP + "\nThe last row holds the mean lifetime.",
                    "A (%)": _A_PCT_TOOLTIP, "I (%)": _I_PCT_TOOLTIP,
                    "A (counts)": _A_TOOLTIP, "A fitted (counts)": _A_FIT_TOOLTIP}
#: Colours of the BIC verdicts (``BicComparison.colour``).
_VERDICT_COLOURS = {"good": "#2e7d32", "bad": "#c00000", "neutral": "#707070"}


def _is_amplitude(key: str) -> bool:
    return key.startswith("A") and key[1:].isdigit()


def _is_fitted_amplitude(key: str) -> bool:
    return key.startswith("A") and key.endswith("_fit") and key[1:-4].isdigit()


def _is_fraction(key: str) -> bool:
    """``A1_pct`` / ``I1_pct``: amplitude or intensity fraction in %."""
    return key[:1] in "AI" and key.endswith("_pct") and key[1:-4].isdigit()


def _summary_label(key: str) -> str:
    if key == "tau_int_ns":
        return "τ_int (ns)"
    if key == "tau_amp_ns":
        return "τ_amp (ns)"
    if key.startswith("tau") and key.endswith("_ns"):
        return f"τ{key[3:-3]} (ns)"
    if _is_fraction(key):
        return f"{key[:-4]} (%)"
    if _is_amplitude(key):
        return f"{key} (counts)"
    if _is_fitted_amplitude(key):
        return f"{key[:-4]} (fitted)"
    return _SUMMARY_LABELS.get(key, key)


def _summary_tooltip(key: str) -> str:
    fixed = {"reduced_chi_squared": _CHI_TOOLTIP, "tau_int_ns": _TAU_INT_TOOLTIP,
             "tau_amp_ns": _TAU_AMP_TOOLTIP, "bic": _BIC_TOOLTIP}
    if key in fixed:
        return fixed[key]
    if _is_fraction(key):
        return _A_PCT_TOOLTIP if key.startswith("A") else _I_PCT_TOOLTIP
    if _is_amplitude(key):
        return _A_TOOLTIP
    if _is_fitted_amplitude(key):
        return _A_FIT_TOOLTIP
    if key.startswith("tau") and key.endswith("_ns"):
        return _TAU_TOOLTIP
    return ""


def _add_count_check(f: ParamForm, auto_tooltip: str) -> None:
    """Photons-per-bin check fields (lifetime trace and FLID; coverage in %)."""
    f.add_heading("Photons per time bin")
    f.add_float("min_counts", "At least", 100.0, maximum=1e7, step=10, decimals=0,
                suffix=" photons", tooltip="Photons a time bin should hold for a "
                                           "reliable lifetime. 0 disables the check.")
    f.add_float("coverage", "in", 90.0, minimum=1.0, maximum=100.0, step=5, decimals=0,
                suffix=" % of the bins",
                tooltip="Fraction of the fitted time bins (per ROI) that must reach the "
                        "photon number (50 % = the median). Otherwise the log suggests a "
                        "larger bin time.")
    f.add_bool("auto_bintime", "Bin time", False, text="automatic (per ROI)",
               tooltip=auto_tooltip)


def _chi_colour(chi: float) -> QColor | None:
    if not np.isfinite(chi):
        return None
    return QColor("#2e7d32") if chi <= 1.5 else QColor("#b36b00")


class PTUTab(BaseTab):
    """Explore one ``.ptu`` file: trace, ROIs, lifetime fits, lifetime trace, FLIDs."""

    title = "PL lifetime (PTU)"

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(ctx, parent)
        self.trace: model.TraceResult | None = None
        self.preview_hist = None          # (x_ns, y, label) shown before a fit
        self.preview_payload = None       # CSV export of the histogram before a fit
        self.fits: list[model.FitResult] = []
        # The fits of the previous Fit click, for the BIC comparison. Kept when a
        # new trace clears self.fits; compare_bic checks that the data is the same.
        self._previous_fits: list[model.FitResult] = []
        self.lifetime: tuple | None = None  # (signal, payload arguments...) of the last trace
        self.flid_result: flid_model.FlidResult | None = None
        self.intensity: intensity_model.IntensityResult | None = None
        # The intensity histogram is redrawn lazily, when its plot tab is shown.
        self._intensity_dirty = False
        # Whether the histograms follow every change (Settings menu, remembered).
        self.auto_intensity = self._setting_bool(_AUTO_INTENSITY_KEY, True)
        self.auto_lifetime_histogram = self._setting_bool(_AUTO_LIFETIME_KEY, True)
        self._popouts: list[QWidget] = []      # open pop-out windows (FLID, intensity)
        self._int_axes: dict = {}              # intensity panel axes -> histogram index
        self._flid_axes: dict = {}             # FLID map axes -> (entry, method)
        self.fit_options = model.FitOptions()
        self.irf = None                        # LoadedFile of the IRF recording
        self._span = None
        self._hist_ax = None
        self._trace_ax = None
        self._cut_artists: list = []     # cut line + shading on the trace
        # Chosen window triggers survive a new file, whose list is still empty.
        self._chosen_triggers: dict[str, int | None] = {"start_trigger": None,
                                                        "end_trigger": None}

        self.add_hint(
            "1. Open a .ptu file. The time trace is computed automatically; choose its "
            "time window by time or by laser trigger.\n"
            "2. Optionally draw regions (ROIs) on the trace: left-drag draws a box, "
            "drag inside moves it, drag a handle resizes it, Delete removes the "
            "selected box. The 'Intensity histogram' tab shows how often each count "
            "level occurs, for the window and every ROI.\n"
            "3. Fit the lifetime of the whole trace, an on/off state or the ROIs.\n"
            "4. Optionally fit every time bin (lifetime trace) or build FLID maps.\n"
            "Click a group title to fold it. Hover over a field for an explanation."
        )
        self.plots = QTabWidget()
        self.trace_plot = PlotPanel(ctx, navigation="minimal")
        self.int_plot = PlotPanel(ctx)
        self.hist_plot = PlotPanel(ctx)
        self.lt_plot = PlotPanel(ctx)
        self.flid_plot = PlotPanel(ctx)

        self._build_file_group()
        self._build_trace_group()
        self._build_roi_group()
        self._build_state_group()
        self._build_intensity_group()
        self._build_fit_group()
        self._build_lifetime_group()
        self._build_flid_group()
        self._sync_manual_starts()

        self.plots.addTab(self.trace_plot, "Time trace && ROIs")
        self.plots.addTab(self.int_plot, "Intensity histogram")
        self.plots.addTab(self.hist_plot, "Lifetime histogram")
        self.plots.addTab(self.lt_plot, "Lifetime trace")
        self.plots.addTab(self.flid_plot, "FLID maps")
        self.content_layout.addWidget(self.plots)
        self.trace_plot.set_export_provider(self._trace_payload)
        self.int_plot.set_export_provider(self._intensity_payload)
        self.plots.currentChanged.connect(self._plot_tab_changed)
        self.int_plot.canvas.mpl_connect("button_press_event", self._intensity_clicked)
        self.hist_plot.set_export_provider(self._histogram_payload)
        self.lt_plot.set_export_provider(self._lifetime_payload)
        self.flid_plot.set_export_provider(self._flid_payload)
        # Save figure names the panel of all maps "..._FLID_overview", not after
        # the ROI selected for the CSV export.
        self.flid_plot.set_figure_provider(self._flid_figure_info)
        self.flid_plot.canvas.mpl_connect("button_press_event", self._flid_clicked)
        for panel in (self.trace_plot, self.int_plot, self.hist_plot, self.lt_plot,
                      self.flid_plot):
            panel.show_message("Open a .ptu file to start.")
        self._set_enabled(False)

    @property
    def fit(self) -> model.FitResult | None:
        """The (first) current lifetime fit."""
        return self.fits[0] if self.fits else None

    @property
    def rois(self) -> list[dict[str, float]]:
        return self.roi_editor.rois

    def set_rois(self, rois) -> None:
        """Replace all ROIs (list of ``{x_min, x_max, y_min, y_max}`` dicts)."""
        self.roi_editor.set_rois(rois)

    # ------------------------------------------------------------- controls
    def _build_file_group(self) -> None:
        layout = self.add_group("File")
        self.file_label = QLabel("No PTU file loaded.")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)
        self.info_label = self._small("")
        layout.addWidget(self.info_label)
        self.add_button(layout, "Open PTU file…", lambda: self.ctx.open_and_load("ptu"))
        c = self.channel_form = ParamForm()
        c.add_choice("channels", "Detector", model.channel_options(None), "all",
                     tooltip="Which detector's photons are analysed: all detectors "
                             "together or one of them. Applies to the time trace and "
                             "everything computed from it (also in 'Correlate').\n"
                             "Applied with 'Update time trace'; resets to all detectors "
                             "for every new file.")
        layout.addWidget(c)
        c.setVisible(False)                 # only for files with several detectors
        self._applied_channels = None
        self._build_alignment(layout)
        f = self.shift_form = ParamForm()
        tip = ("Salvage for recordings with a wrong sync offset, where the decay starts "
               "late in the lifetime window and its tail continues at the window start. "
               "The lifetime axis is rotated by one shift (circularly, within one laser "
               "period) so the whole decay can be fitted.\nAuto: the histogram peak is "
               "moved to 5 ns. Manual: shift to earlier times by the given ns.\n"
               "Applied with 'Update time trace'; resets to Off for every new file.")
        f.add_choice("kind", "Lifetime shift", _SHIFT_KINDS, "off", tooltip=tip)
        f.add_float("shift_ns", "  Shift by", 0.0, maximum=1e4, step=0.5, decimals=3,
                    suffix=" ns", tooltip=tip)
        f.changed.connect(self._update_shift_fields)
        layout.addWidget(f)
        self.shift_label = self._small("")
        layout.addWidget(self.shift_label)
        self._applied_shift = None
        self._update_shift_fields()
        self._build_cut(layout)

    def _build_cut(self, layout) -> None:
        """Cutting off the end of the file (e.g. dark counts after the experiment)."""
        f = self.cut_form = ParamForm()
        f.add_heading("Cut the file", tooltip="Save a copy of the file that ends earlier, "
                      "e.g. without the dark counts recorded after the experiment ended. "
                      "The original file is not changed; the copy is opened afterwards.")
        f.add_float("t_end", "Keep until", 0.0, maximum=1e9, step=1.0, decimals=1,
                    suffix=" s",
                    tooltip="Everything recorded up to this time is copied unchanged "
                            "(photons, markers, lifetimes, times); later records are left "
                            "out. Shown on the time trace as a dashed line, with the part "
                            "that is cut away shaded.")
        f.add_float("margin", "Dark kept after", 60.0, maximum=1e6, step=10.0,
                    decimals=1, suffix=" s",
                    tooltip="Used by 'Suggest end': how much of the dark counts after the "
                            "end of the emission is kept, e.g. as a dark-count reference.")
        f.changed.connect(self._draw_cut)
        layout.addWidget(f)
        row = QHBoxLayout()
        self.cut_suggest_button = self.add_button(
            row, "Suggest end", self.suggest_cut,
            tooltip="Find where the emission ends for good: the last stretch whose count "
                    "rate is clearly above the dark level at the end of the file (all "
                    "detectors). 'Keep until' is set to that time plus 'Dark kept after' "
                    "emission'.")
        self.cut_save_button = self.add_button(
            row, "Save cut file…", self.save_cut,
            tooltip="Write the records up to 'Keep until' to a new .ptu file (the header "
                    "is corrected for the shorter length) and open it.")
        layout.addLayout(row)
        self.cut_label = self._small("")
        layout.addWidget(self.cut_label)

    def suggest_cut(self) -> None:
        """Find the end of the emission in the background and propose a cut."""
        handle = self._handle()
        if handle is None:
            return
        margin = self.cut_form.value("margin")

        def done(suggestion: model.CutSuggestion) -> None:
            if self._handle() is not handle:
                return
            self.cut_form.set_value("t_end", suggestion.t_end)
            self.cut_label.setText(model.cut_text(suggestion))
            self.ctx.log.info(f"{handle.name}: {model.cut_text(suggestion)}")

        self.run_job(f"Finding the end of the emission in {handle.name}",
                     lambda progress: model.suggest_cut(handle, margin), done,
                     disable=[self.cut_suggest_button, self.cut_save_button])

    def save_cut(self) -> None:
        """Ask where to save the shortened copy, write it and open it."""
        handle = self._handle()
        if handle is None:
            return
        t_end = self.cut_form.value("t_end")
        total = handle.reader.acquisition_time
        if t_end >= total:
            self.cut_label.setText(f"'Keep until' ({t_end:g} s) is not before the end of "
                                   f"the measurement ({total:g} s): nothing to cut. Press "
                                   "'Suggest end' or enter an earlier time.")
            return
        path = self.ctx.save_file_dialog("Save cut PTU file", str(model.cut_name(handle)),
                                         files_model.KINDS["ptu"])
        if not path:
            return
        if Path(path).resolve() == handle.path.resolve():
            self.cut_label.setText("The cut file cannot replace the open file: choose "
                                   "another name.")
            return

        def done(info: dict) -> None:
            self.ctx.log.info(
                f"Saved {Path(info['path']).name}: {info['records']} of "
                f"{info['records_total']} records, up to {info['t_end']:g} s of "
                f"{info['acquisition_time']:g} s.")
            self.ctx.load_file("ptu", info["path"])

        self.run_job(f"Cutting {handle.name}",
                     lambda progress: model.cut_file(handle, path, t_end, progress), done,
                     disable=[self.cut_suggest_button, self.cut_save_button],
                     cancellable=True)

    def _fill_cut(self, handle) -> None:
        """Reset the cut controls for a new file (keep until: the whole file)."""
        usable = handle is not None and not handle.reader.is_cw
        total = handle.reader.acquisition_time if usable else 0.0
        self.cut_form.fields["t_end"].setMaximum(max(total, 0.0))
        self.cut_form.set_value("t_end", total)
        self.cut_label.setText("")
        for button in (self.cut_suggest_button, self.cut_save_button):
            button.setEnabled(usable)

    def _draw_cut(self) -> None:
        """Show 'Keep until' on the time trace: dashed line, cut part shaded."""
        ax, handle = self._trace_ax, self._handle()
        live = ax is not None and ax in self.trace_plot.figure.axes
        if live:
            for artist in self._cut_artists:
                artist.remove()
        self._cut_artists = []
        if not live or handle is None:
            return
        t_end = self.cut_form.value("t_end")
        total = handle.reader.acquisition_time
        if t_end < total:
            limits = ax.get_xlim()
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            self._cut_artists = [
                ax.axvspan(t_end, total, color="0.5", alpha=0.2, linewidth=0),
                ax.axvline(t_end, color="tab:purple", linestyle="--", linewidth=1.0),
                ax.text(t_end, 0.0, " cut ", transform=trans, color="tab:purple",
                        va="bottom", ha="right", fontsize=8, fontweight="bold",
                        clip_on=True),
            ]
            ax.set_xlim(limits)
        self.trace_plot.canvas.draw_idle()

    def _build_alignment(self, layout) -> None:
        """Detector alignment of files with several detectors (applied by reloading)."""
        a = self.align_form = ParamForm()
        a.add_choice("mode", "Align detectors", model.ALIGN_MODES, "auto",
                     tooltip="How the detectors are lined up in time when the file is "
                             "loaded.\nAuto: each detector is shifted onto detector 1 by "
                             "the delay between the rising edges of their decays (cables, "
                             "trigger edges), so the summed decay has one sharp rise and "
                             "g2 is centred at zero. Delays below three times their "
                             "uncertainty are not applied.\nOff: the recorded times.\n"
                             "Given delays: correct the delays entered below (positive: "
                             "the detector is late).\nApplied with 'Reload with this "
                             "alignment' and kept for the files opened afterwards.")
        a.changed.connect(self._update_align_fields)
        layout.addWidget(a)
        self.align_box = QWidget()
        box = QVBoxLayout(self.align_box)
        box.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.align_box)
        self.align_delays: ParamForm | None = None
        self.align_button = self.add_button(
            layout, "Reload with this alignment", self.reload_alignment,
            tooltip="Read the file again with the chosen alignment. Fits, ROIs and the "
                    "lifetime shift are reset.")
        for widget in (a, self.align_box, self.align_button):
            widget.setVisible(False)        # only for files with several detectors

    def _fill_alignment(self, handle) -> None:
        """Show the alignment controls for a file with several detectors."""
        ptu = None if handle is None else handle.reader
        several = (ptu is not None and not ptu.is_cw and len(ptu.channels) > 1)
        self.align_form.setVisible(several)
        self.align_button.setVisible(several)
        if self.align_delays is not None:
            self.align_box.layout().removeWidget(self.align_delays)
            self.align_delays.deleteLater()
            self.align_delays = None
        if several:
            options = self.ctx.load_options.get("ptu", {})
            mode = model.alignment_mode(options)
            given = options.get("detector_delays") or {}
            f = self.align_delays = ParamForm()
            for c in ptu.channels[1:]:
                value = given.get(c, ptu.detector_delays.get(c, 0.0)) * 1e9
                f.add_float(f"d{c}", f"  Detector {c} delay", value, minimum=-1e4,
                            maximum=1e4, step=0.01, decimals=3, suffix=" ns",
                            tooltip=f"How much later detector {c} sees the photons than "
                                    f"detector {ptu.channels[0]}; its photons are moved "
                                    "that much earlier. Prefilled with the delay applied "
                                    "on load.")
            self.align_box.layout().addWidget(f)
            self.align_form.set_value("mode", mode)
        self._update_align_fields()

    def _update_align_fields(self) -> None:
        self.align_box.setVisible(self.align_delays is not None
                                  and self.align_form.isVisibleTo(self)
                                  and self.align_form.value("mode") == "given")

    def reload_alignment(self) -> None:
        """Read the PTU file again with the chosen detector alignment."""
        handle = self.ctx.state.ptu
        if handle is None:
            return
        mode = self.align_form.value("mode")
        delays = {}
        if self.align_delays is not None:
            delays = {int(k[1:]): v for k, v in self.align_delays.values().items()}
        options = {k: v for k, v in self.ctx.load_options.get("ptu", {}).items()
                   if k not in ("align_detectors", "detector_delays")}
        options.update(model.alignment_options(mode, delays))
        self.ctx.load_options["ptu"] = options
        self.ctx.log.info(f"Detector alignment: {dict(model.ALIGN_MODES)[mode]}; "
                          f"reloading {handle.name}.")
        self.ctx.load_file("ptu", handle.path)
        if self.irf is not None:
            # The IRF's detectors must be aligned like the sample's.
            self.load_irf(self.irf.path, use=bool(self.irf_form.value("use")))

    def _build_trace_group(self) -> None:
        layout = self.add_group("Time trace", collapsible=True)
        f = self.trace_form = ParamForm()
        f.add_float("bintime", "Bin time", 0.05, minimum=1e-4, maximum=600, step=0.01,
                    decimals=4, suffix=" s",
                    tooltip="Width of one time bin. Photons are counted per bin. ROIs, "
                            "ROI lifetime traces and FLIDs use this bin time; changing "
                            "it rescales the count range of existing ROIs.")
        f.add_choice("start_kind", "Start at", _START_KINDS, "time",
                     tooltip="Begin the trace at a time or at a laser trigger.")
        f.add_float("tstart", "  Time", 0.0, maximum=1e6, step=1, decimals=3, suffix=" s",
                    tooltip="Only use photons after this time.")
        f.add_choice("start_trigger", "  Trigger", [],
                     tooltip="Begin at this laser trigger (numbers as in the plot). "
                             "The list is filled once a trace was computed.")
        f.add_choice("end_kind", "End at", _END_KINDS, "end",
                     tooltip="End the trace at the end of the file, a time or a laser "
                             "trigger.")
        f.add_float("tend", "  Time", 60.0, maximum=1e6, step=1, decimals=3, suffix=" s",
                    tooltip="Only use photons before this time.")
        f.add_choice("end_trigger", "  Trigger", [],
                     tooltip="End at this laser trigger (numbers as in the plot).")
        f.add_float("dark_counts", "Dark counts", 2.25, maximum=1e9, step=0.25, decimals=3,
                    suffix=" /s", tooltip="Detector dark counts per second. Subtracted "
                                          "as a constant offset in the lifetime fits, the "
                                          "lifetime trace and the FLID fits, and from every "
                                          "lifetime channel before the mean arrival time "
                                          "is taken (FLID 'Mean arrival time'), where a "
                                          "wrong value biases the lifetime strongly.\n"
                                          "Applies without 'Update time trace'.")
        f.add_bool("laser_pulse", "Laser markers", True,
                   text="recorded in marker channel",
                   tooltip="Checked (default, current recordings): laser on/off triggers "
                           "are read from the PTU marker channel.\nUnchecked: legacy files "
                           "without markers. The non-zero part of the trace is centred and "
                           "its two edges are used as triggers.")
        f.add_int("marker_channel", "Marker channel", 4, minimum=1, maximum=15,
                  tooltip="PicoHarp marker channel carrying the laser trigger.")
        f.changed.connect(self._update_trace_fields)
        layout.addWidget(f)
        self._update_trace_fields()
        self.trace_button = self.add_button(layout, "Update time trace", self.update_trace,
                                            primary=True)

    def _build_roi_group(self) -> None:
        layout = self.add_group("Regions of interest (ROIs)", collapsible=True)
        layout.addWidget(self._small("Draw boxes on the time trace, or type them in "
                                     "below. Used by the lifetime fit, the lifetime "
                                     "trace and the FLIDs."))
        self.roi_editor = RoiEditor(self.ctx, self.trace_plot, layout, self)
        self.roi_editor.changed.connect(self._rois_changed)
        self.roi_list = self.roi_editor.list
        f = self.trigger_roi_form = ParamForm()
        f.add_heading("ROIs between laser triggers",
                      tooltip="Add ROIs that run from one laser trigger to another, "
                              "repeated over the trace (e.g. trigger 2 to 3, 4 to 5, ...). "
                              "They take all count levels. Numbers as in the plot.")
        f.add_choice("first", "From trigger", [],
                     tooltip="Opening trigger of the first ROI.")
        f.add_choice("last", "To trigger", [],
                     tooltip="Closing trigger of the first ROI.")
        f.add_int("step", "Repeat every", 2, minimum=0, maximum=100000, suffix=" triggers",
                  tooltip="The next ROI starts this many triggers later (2: trigger 2–3, "
                          "4–5, 6–7, ...), up to the last trigger in the trace. "
                          "0: only the first ROI.")
        f.add_float("start_offset", "Skip after opening", 0.0, maximum=1e5, step=0.1,
                    decimals=3, suffix=" s",
                    tooltip="Every ROI starts this long after its opening trigger, e.g. "
                            "to leave out a switching transient.")
        f.add_float("end_offset", "Stop before closing", 0.0, maximum=1e5, step=0.1,
                    decimals=3, suffix=" s",
                    tooltip="Every ROI ends this long before its closing trigger.")
        f.changed.connect(self._update_trigger_roi_note)
        layout.addWidget(f)
        self.trigger_roi_note = self._small("")
        layout.addWidget(self.trigger_roi_note)
        self.trigger_roi_button = self.add_button(
            layout, "Add ROIs from triggers", self.add_trigger_rois,
            tooltip="Add the ROIs described above to the list (existing ROIs are kept; "
                    "'Clear all' removes them).")
        self._chosen_roi_triggers: dict[str, int | None] = {"first": None, "last": None}

    def _build_state_group(self) -> None:
        layout = self.add_group("On/off states", collapsible=True, collapsed=True)
        f = self.state_form = ParamForm()
        f.add_float("on", "On state above", 100.0, maximum=100.0, step=5, decimals=1,
                    suffix=" %", tooltip="Time bins with at least this fraction of the "
                                         "maximum count form the 'on' state.\n100 % together "
                                         "with off = 0 % uses every bin as 'on'.")
        f.add_float("off", "Off state below", 0.0, maximum=100.0, step=5, decimals=1,
                    suffix=" %", tooltip="Time bins below this fraction of the maximum "
                                         "count form the 'off' state.")
        layout.addWidget(f)
        f.changed.connect(self._draw_trace)
        f.changed.connect(self._update_intensity)

    def _build_intensity_group(self) -> None:
        layout = self.add_group("Intensity histogram", collapsible=True, collapsed=True)
        layout.addWidget(self._small(
            "How often each count level occurs in the time trace: one panel for the "
            "whole time window and one per ROI. Uses the bin time of the displayed "
            "trace; ROIs select bins by time window and count range."))
        f = self.int_form = ParamForm()
        f.add_optional_float("width", "Histogram bin width", None, default=1.0,
                             minimum=1.0, maximum=1e9, step=1, decimals=0,
                             suffix=" counts", auto_text="auto",
                             tooltip="Range of counts per time bin collected in one "
                                     "histogram bin. Unchecked: a whole number chosen "
                                     f"for about {intensity_model.AUTO_BINS} histogram "
                                     "bins (1 for low count rates). All panels share "
                                     "the same bins.")
        f.add_choice("scale", "Y axis", intensity_model.INTENSITY_SCALES, "fraction",
                     tooltip="Fraction of time bins: every histogram sums to 1, so ROIs "
                             "of different length can be compared.\nNumber of time "
                             "bins: how many time bins have that count level.")
        f.add_bool("log", "Log scale", False, text="logarithmic y axis",
                   tooltip="Shows rare count levels (e.g. short on or off periods).")
        f.add_bool("window", "Whole time window", True, text="show also with ROIs",
                   tooltip="Show the histogram of the whole time window above the ROI "
                           "histograms. Without ROIs it is always shown.")
        f.changed.connect(self._update_intensity)
        layout.addWidget(f)
        self.int_note = self._small("")
        layout.addWidget(self.int_note)
        self.int_compute_button = self.add_button(
            layout, "Compute intensity histogram", self.compute_intensity,
            tooltip="Compute and show the intensity histograms with the current trace, "
                    "ROIs and settings. Only shown when 'Auto-compute intensity "
                    "histograms' (Settings menu) is off.")
        self.int_compute_button.setVisible(not self.auto_intensity)
        self.int_compute_button.setEnabled(False)
        form = QFormLayout()
        self.int_region = QComboBox()
        self.int_region.setToolTip("Which histogram 'Pop out histogram' opens.")
        form.addRow("Region", self.int_region)
        layout.addLayout(form)
        self.int_popout_button = self.add_button(
            layout, "Pop out histogram", self.pop_out_selected_intensity,
            tooltip="Open the histogram of the selected region in its own window, with "
                    "zoom/pan and its own bin width, y axis and log scale. "
                    "Double-clicking a panel does the same.")
        self.int_popout_button.setEnabled(False)

    def _build_fit_group(self) -> None:
        layout = self.add_group("Lifetime fit", collapsible=True)
        f = self.fit_form = ParamForm()
        f.add_choice("source", "Histogram of", self._source_options(), "all",
                     tooltip="Which time bins contribute to the fitted lifetime histogram: "
                             "the whole trace, an on/off state, one ROI, all ROIs "
                             "combined, or one fit per ROI.")
        f.add_int("n_exp", "Exponentials", 2, minimum=1, maximum=model.MAX_COMPONENTS,
                  tooltip="Number of exponential decay components.")
        f.add_choice("mode", "Fit start", model.FIT_MODES, "fraction",
                     tooltip="How the start of the fit window is chosen (the lifetime "
                             "trace and the FLID have their own fit windows).\n"
                             + _FIT_START_TOOLTIP + " Drag on the histogram plot or "
                             "enter start/end." + _FIT_START_IRF_TOOLTIP)
        f.add_float("fraction", "Edge fraction", 0.95, maximum=1.0, step=0.05, decimals=2,
                    tooltip="Fit starts after the maximum, where the decay has fallen "
                            "to this fraction of the maximum." + _EDGE_IRF_TOOLTIP)
        f.add_float("smoothing", "Smoothing", 2.0, maximum=50, step=0.5, decimals=1,
                    tooltip="Smoothing applied to the histogram before locating the start."
                            + _EDGE_IRF_TOOLTIP)
        f.add_float("start", "Start", model.MANUAL_START, minimum=-1000, maximum=1000,
                    step=0.5,
                    decimals=2, suffix=" ns", tooltip="Fit window start in ns after the "
                                                      "rising edge (half height of the rise).")
        f.add_optional_float("end", "End", None, maximum=1000, step=1, decimals=2,
                             suffix=" ns", auto_text="end of histogram",
                             tooltip="Fit window end in ns after the rising edge.")
        f.add_bool("prerise", "Before the rise", False, text="also fit these bins",
                   tooltip=_PRERISE_TOOLTIP + "\nNot used with the IRF, which fits the "
                                              "whole period anyway.")
        f.add_float("prerise_gap", "Gap before rise", 2.0, maximum=1000, step=0.5,
                    decimals=2, suffix=" ns", tooltip=_PRERISE_GAP_TOOLTIP)
        f.add_bool("exclude_seam", "Seam bins", True, text="leave out (auto-detected)",
                   tooltip=_SEAM_TOOLTIP)
        layout.addWidget(f)
        f.changed.connect(self._update_fit_fields)
        self._update_fit_fields()
        self._build_irf_controls(layout)
        # The advanced fit settings are edited via Settings -> Advanced fit
        # settings in the main window; this line shows what is active.
        self.options_label = self._small("")
        self.options_label.setToolTip(
            "Initial guesses and bounds of lifetimes and amplitudes, weighting and robust "
            "losses, shared by the lifetime fit, the lifetime trace and the FLID fits. "
            "Change them via Settings → Advanced fit settings.")
        layout.addWidget(self.options_label)
        self._show_options()
        self.preview_button = self.add_button(
            layout, "Compute lifetime histogram", self.compute_lifetime_histogram,
            tooltip="Show the lifetime histogram chosen under 'Histogram of' without "
                    "fitting. Only shown when 'Auto-compute lifetime histogram' "
                    "(Settings menu) is off.")
        self.preview_button.setVisible(not self.auto_lifetime_histogram)
        self.fit_button = self.add_button(layout, "Fit lifetime", self.run_fit, primary=True)
        # Results: one row per component (τ, fractions, amplitudes), then a
        # parameter/value list of the fit quality, background and window.
        layout.addWidget(QLabel("<b>Components</b>"))
        self.component_table = QTableWidget(0, 1)
        self.component_table.setHorizontalHeaderLabels(["Component"])
        self.component_table.verticalHeader().setVisible(False)
        self.component_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.component_table)
        layout.addWidget(QLabel("<b>Fit</b>"))
        self.fit_table = QTableWidget(0, 2)
        self.fit_table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.fit_table.horizontalHeader().setStretchLastSection(True)
        self.fit_table.verticalHeader().setVisible(False)
        self.fit_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.fit_table.setMinimumHeight(160)
        layout.addWidget(self.fit_table)
        self._fit_height(self.component_table)

    def _build_lifetime_group(self) -> None:
        layout = self.add_group("Lifetime trace", collapsible=True, collapsed=True)
        f = self.lt_form = ParamForm()
        f.add_choice("region", "Region", self._region_options(), "all",
                     tooltip="Region of the lifetime trace only (FLID has its own): the "
                             "whole time window of the trace, only the time bins inside "
                             "one ROI, or all ROIs (each fitted on its own and shown on "
                             "the real time axis; time outside the ROIs is left out).")
        f.add_optional_float("bintime", "Bin time", 0.5, default=0.5, minimum=1e-3,
                             maximum=600, step=0.1, decimals=3, suffix=" s",
                             auto_text="as the time trace", tooltip=_BINTIME_TOOLTIP)
        f.add_int("n_exp", "Exponentials", 1, minimum=1, maximum=model.MAX_COMPONENTS,
                  tooltip="Components per bin fit. The plotted lifetime is their "
                          "intensity-weighted mean.")
        f.add_int("bins", "Lifetime binning", 1, minimum=1, maximum=64,
                  tooltip="Merge this many lifetime channels before fitting "
                          "(helps with few photons per bin).")
        f.add_heading("Fit window", tooltip="Which part of every decay (ns after the "
                                            "rising edge) is fitted, independent of "
                                            "'Lifetime fit' and the FLID.")
        f.add_choice("mode", "Fit start", model.FIT_MODES, "fraction",
                     tooltip="How the start of the lifetime trace's fit window is chosen, "
                             "on the summed histogram of the fitted time bins (its rise is "
                             "the zero of every bin).\n" + _FIT_START_TOOLTIP
                             + _FIT_START_IRF_TOOLTIP)
        f.add_float("fraction", "Edge fraction", 0.95, maximum=1.0, step=0.05, decimals=2,
                    tooltip="Window starts after the maximum, where the decay has fallen "
                            "to this fraction of the maximum." + _EDGE_IRF_TOOLTIP)
        f.add_float("smoothing", "Edge smoothing", 2.0, maximum=50, step=0.5, decimals=1,
                    tooltip="Smoothing applied to the histogram before locating the start."
                            + _EDGE_IRF_TOOLTIP)
        f.add_float("start", "Start", model.MANUAL_START, minimum=-1000, maximum=1000,
                    step=0.5,
                    decimals=2, suffix=" ns", tooltip="Window start in ns after the rising "
                                                      "edge (half height of the rise).")
        f.add_optional_float("end", "End", None, maximum=1000, step=1, decimals=2,
                             suffix=" ns", auto_text="end of histogram",
                             tooltip="Window end in ns after the rising edge.")
        f.add_bool("prerise", "Before the rise", False, text="also fit these bins",
                   tooltip=_PRERISE_TOOLTIP + "\nNot used with the IRF.")
        f.add_float("prerise_gap", "Gap before rise", 2.0, maximum=1000, step=0.5,
                    decimals=2, suffix=" ns", tooltip=_PRERISE_GAP_TOOLTIP)
        f.add_bool("exclude_seam", "Seam bins", True, text="leave out (auto-detected)",
                   tooltip=_SEAM_TOOLTIP)
        _add_count_check(f, "When an ROI (or the window) fails the check, fit it with "
                            "the suggested larger bin time (an ROI's count range is "
                            "scaled along). The displayed trace keeps its bin time.")
        f.changed.connect(self._update_lt_fields)
        layout.addWidget(f)
        self.lt_note = self._small("")
        layout.addWidget(self.lt_note)
        self.lt_same = self._small("")
        layout.addWidget(self.lt_same)
        self._update_lt_fields()
        self.add_button(layout, "Copy fit window from 'Lifetime fit'", self.copy_lt_window,
                        tooltip="Use the fit start, edge fraction, smoothing, start/end, the "
                                "'before the rise' and the seam setting of the 'Lifetime "
                                "fit' group for the lifetime trace.")
        self.add_button(layout, "Copy settings from 'FLID'", self.copy_lt_from_flid,
                        tooltip="Use the bin time, exponentials, lifetime binning, fit "
                                "window and photon-count check of the FLID group. With "
                                "equal settings the per-bin fits of an ROI are computed "
                                "once and shared by the lifetime trace and the FLID.")
        self.lt_button = self.add_button(layout, "Compute lifetime trace",
                                         self.run_lifetime_trace)

    def _build_flid_group(self) -> None:
        layout = self.add_group("FLID", collapsible=True, collapsed=True)
        self.flid_note = self._small("")
        layout.addWidget(self.flid_note)
        f = self.flid_form = ParamForm()
        f.add_choice("region", "Region", self._flid_region_options(), "each",
                     tooltip="Which time bins of the trace are mapped (time window and "
                             "count range), independent of the lifetime trace's region:\n"
                             "Each ROI: one map per ROI; without ROIs the window between "
                             "the first and last laser trigger.\nWhole time window: one "
                             "map of the displayed trace, all count levels.\nROI n: only "
                             "that ROI.")
        f.add_optional_float("bintime", "Bin time", None, default=0.1, minimum=1e-3,
                             maximum=600, step=0.1, decimals=3, suffix=" s",
                             auto_text="as the time trace", tooltip=_BINTIME_TOOLTIP)
        f.add_choice("method", "Lifetime from", flid_model.METHODS, "fit",
                     tooltip="Fit: fit every time bin with exponentials (their mean "
                             "lifetime, intensity- or amplitude-weighted as chosen in "
                             "Settings → Advanced fit settings).\nMean arrival time: average delay "
                             "of the photons in the fit window, no fitting (fast sanity "
                             "check; comparable to the fit's intensity-weighted mean).\n"
                             "Both: the two maps side by side on identical bins.")
        f.add_int("n_exp", "Exponentials", 1, minimum=1, maximum=model.MAX_COMPONENTS,
                  tooltip="Exponential components fitted per time bin. With more than "
                          "one, the map uses their mean lifetime (τ_int or τ_amp, see "
                          "Settings → Advanced fit settings).")
        f.add_int("bins", "Lifetime binning", 1, minimum=1, maximum=64,
                  tooltip="Merge this many lifetime channels before fitting "
                          "(helps with few photons per bin).")
        f.add_bool("truncation_correction", "Window correction", True,
                   text="correct the finite window",
                   tooltip="The fit window cuts off late photons, so their mean arrival "
                           "time is shorter than the lifetime: τ − T/(exp(T/τ) − 1) for a "
                           "window of length T. Checked: this is inverted (exact for one "
                           "exponential). Negligible for τ below about T/7.")

        f.add_heading("Fit window", tooltip="Which part of every decay (ns after the "
                                            "rising edge) is fitted or averaged.")
        f.add_choice("mode", "Fit start", model.FIT_MODES, "fraction",
                     tooltip="How the start of the FLID's fit window is chosen, on the "
                             "summed histogram of all mapped time bins (its rise is the "
                             "zero of every bin).\n" + _FIT_START_TOOLTIP
                             + _FIT_START_IRF_TOOLTIP)
        f.add_float("fraction", "Edge fraction", 0.95, maximum=1.0, step=0.05, decimals=2,
                    tooltip="Window starts after the maximum, where the decay has fallen "
                            "to this fraction of the maximum." + _EDGE_IRF_TOOLTIP)
        f.add_float("smoothing", "Edge smoothing", 2.0, maximum=50, step=0.5, decimals=1,
                    tooltip="Smoothing applied to the histogram before locating the "
                            "start (not the map smoothing)." + _EDGE_IRF_TOOLTIP)
        f.add_float("start", "Start", model.MANUAL_START, minimum=-1000, maximum=1000,
                    step=0.5,
                    decimals=2, suffix=" ns", tooltip="Window start in ns after the rising "
                                                      "edge (half height of the rise).")
        f.add_optional_float("end", "End", None, maximum=1000, step=1, decimals=2,
                             suffix=" ns", auto_text="end of histogram",
                             tooltip="Window end in ns after the rising edge.")
        f.add_bool("prerise", "Before the rise", False, text="also fit these bins",
                   tooltip=_PRERISE_TOOLTIP + "\nOnly for 'Fit' (not the mean arrival "
                                              "time) and not used with the IRF.")
        f.add_float("prerise_gap", "Gap before rise", 2.0, maximum=1000, step=0.5,
                    decimals=2, suffix=" ns", tooltip=_PRERISE_GAP_TOOLTIP)
        f.add_bool("exclude_seam", "Seam bins", True, text="leave out (auto-detected)",
                   tooltip=_SEAM_TOOLTIP)

        _add_count_check(f, "When an ROI fails the check, compute its FLID with the "
                            "suggested larger bin time (the ROI's count range and the "
                            "counts axis are scaled along). The displayed trace keeps its "
                            "bin time.")

        f.add_heading("Map", tooltip="These settings redraw the maps instantly, without "
                                     "fitting again.")
        f.add_float("lifetime_min", "Lifetime from", 0.0, maximum=1000, step=1, decimals=2,
                    suffix=" ns", tooltip="Lower edge of the lifetime axis of all maps.")
        f.add_optional_float("lifetime_max", "Lifetime to", 20.0, default=20.0, maximum=1000,
                             step=1, decimals=2, suffix=" ns", auto_text="per map",
                             tooltip="Upper edge of the lifetime axis, shared by all maps "
                                     "so they can be compared directly. Lifetimes outside "
                                     "are dropped.\nUnchecked: every map spans its own "
                                     "data (maps are then not comparable).")
        f.add_choice("intensity_scale", "Counts axis", flid_model.INTENSITY_SCALES, "trace",
                     tooltip="Upper end of the counts axis (it starts at 0).\n"
                             "Trace maximum: maximum of the time trace + 1, shared by all "
                             "maps, so they can be compared directly.\n"
                             "Maximum of each ROI: every map spans up to the highest count "
                             "of its own time bins + 1, so a dim ROI fills its map (maps "
                             "are then not comparable on the counts axis).\n"
                             "Manual: the value of 'Counts to'.")
        f.add_float("intensity_max", "Counts to", 1000.0, minimum=1.0, maximum=1e9, step=10,
                    decimals=1,
                    tooltip="Upper edge of the counts axis of all maps, at the FLID's "
                            "bin time; maps with an automatic bin time scale it along.")
        f.add_int("lifetime_bins", "Lifetime bins", 100, minimum=1, maximum=1024,
                  tooltip="Number of histogram bins along the lifetime axis.")
        f.add_int("intensity_bins", "Count bins", 100, minimum=1, maximum=1024,
                  tooltip="Number of histogram bins along the counts axis.")
        f.add_float("sigma", "Map smoothing", 1.5, maximum=20, step=0.5, decimals=1,
                    suffix=" bins", tooltip="Gaussian smoothing of the 2-D histogram "
                                            "(0 disables it). It widens the map: set 0 "
                                            "before reading the spread of the lifetimes "
                                            "(e.g. against the shot-noise width).")
        f.changed.connect(self._flid_form_changed)
        layout.addWidget(f)
        self.flid_same = self._small("")
        layout.addWidget(self.flid_same)
        self.add_button(layout, "Copy fit window from 'Lifetime fit'", self.copy_fit_window,
                        tooltip="Use the fit start, edge fraction, smoothing, start/end, the "
                                "'before the rise' and the seam setting of the 'Lifetime "
                                "fit' group for the FLIDs.")
        self.add_button(layout, "Copy settings from 'Lifetime trace'", self.copy_flid_from_lt,
                        tooltip="Use the bin time, exponentials, lifetime binning, fit "
                                "window and photon-count check of the lifetime trace. With "
                                "equal settings the per-bin fits of an ROI are computed "
                                "once and shared by the lifetime trace and the FLID.")
        self.flid_button = self.add_button(
            layout, "Compute FLIDs", self.run_flids, primary=True,
            tooltip="Compute the lifetime of every time bin of every ROI and build the "
                    "FLID maps. Fitting can take a while; use Cancel in the status bar "
                    "to stop.")
        form = QFormLayout()
        self.export_roi = QComboBox()
        self.export_roi.setToolTip("Which ROI's FLID 'Export data (CSV)' writes and "
                                   "'Pop out' opens.")
        self.export_content = QComboBox()
        self.export_content.setToolTip("FLID map: the 2-D histogram.\nPer-bin results: "
                                       "time, counts and lifetimes of every bin.")
        form.addRow("ROI", self.export_roi)
        form.addRow("CSV: content", self.export_content)
        layout.addLayout(form)
        self.popout_button = self.add_button(
            layout, "Pop out map(s)", self.pop_out_selected,
            tooltip="Open the map(s) of the selected ROI in their own window, with "
                    "zoom/pan and colour-scale controls. Double-clicking a map does the "
                    "same.")
        self._refresh_export_rois()
        self._update_flid_fields()
        self._update_flid_note()
        self._update_same_note()

    # ------------------------------------------------------------------ IRF
    def _build_irf_controls(self, layout) -> None:
        self.irf_label = self._small("")
        layout.addWidget(self.irf_label)
        self.irf_choose_button = self.add_button(
            layout, "Choose IRF file…", self.choose_irf,
            tooltip="The .ptu file of the instrument response function (e.g. scattered "
                    "laser light), recorded with the same detector, TCSPC resolution and "
                    "laser period. It is remembered and loaded again at the next start.")
        self.irf_clear_button = self.add_button(layout, "Clear IRF", self.clear_irf,
                                                tooltip="Forget the IRF file.")
        g = self.irf_form = ParamForm()
        g.add_bool("use", "IRF", False, text="use IRF (reconvolution)",
                   tooltip="Fit the decay convolved with the measured IRF over the whole "
                           "laser period, including the rising edge, instead of a tail fit. "
                           "The IRF shift δ is fitted. Needed for lifetimes comparable to "
                           "the IRF width and for unbiased amplitudes.\nThe lifetime trace "
                           "and the FLIDs then reuse δ, the background and the scatter of "
                           "the last lifetime fit.")
        g.add_bool("fit_background", "Background", False, text="fit background B",
                   tooltip="Fit the constant background per bin instead of fixing it from "
                           "the dark counts (ambient light, afterpulsing, emission much "
                           "slower than the laser period). Works with and without the "
                           "IRF.\nThe lifetime trace and the FLIDs cannot fit it per time "
                           "bin (too few photons): they reuse the background of the last "
                           "lifetime fit.\nA fitted background and a lifetime above half "
                           "the laser period are barely separable; the log warns then.")
        g.add_bool("fit_scatter", "Scatter", False, text="fit scatter s",
                   tooltip="Fit a contribution of scattered laser light, shaped like the "
                           "IRF. Only if scatter is expected: it correlates strongly with "
                           "very short lifetimes.")
        layout.addWidget(g)
        self.irf_note = self._small("")
        layout.addWidget(self.irf_note)
        use = str(self.ctx.settings.value(_IRF_USE_KEY, "false")).lower() == "true"
        g.set_value("use", use)
        g.changed.connect(self._update_irf_fields)
        self._update_irf_fields()
        saved = str(self.ctx.settings.value(_IRF_PATH_KEY, "") or "")
        if saved and Path(saved).is_file():
            self.load_irf(saved, use=use)

    def irf_params(self) -> model.IRFParams:
        return model.IRFParams(**self.irf_form.values())

    def choose_irf(self) -> None:
        path = self.ctx.open_file_dialog("Choose the IRF recording", "PicoQuant PTU (*.ptu)")
        if path:
            self.load_irf(path)

    def load_irf(self, path, use: bool = True) -> None:
        """Load the IRF ``.ptu`` in the background and remember it."""
        path = Path(path)

        def done(handle) -> None:
            self.irf = handle
            self.ctx.settings.setValue(_IRF_PATH_KEY, str(handle.path))
            self.ctx.log.info(f"IRF loaded: {handle.name}")
            self.irf_form.set_value("use", use)
            self._update_irf_fields()

        options = dict(self.ctx.load_options.get("ptu", {}))
        self.run_job(f"Loading IRF {path.name}",
                     lambda progress: model.load_irf(path, options), done,
                     disable=[self.irf_choose_button])

    def clear_irf(self) -> None:
        self.irf = None
        self.ctx.settings.remove(_IRF_PATH_KEY)
        self.irf_form.set_value("use", False)
        self._update_irf_fields()

    def _update_irf_fields(self) -> None:
        has = self.irf is not None
        form = self.irf_form
        if not has and form.value("use"):
            form.set_value("use", False)
        use = bool(form.value("use"))
        form.fields["use"].setEnabled(has)
        self.irf_clear_button.setEnabled(has)
        # The background can be fitted with and without the IRF.
        form.set_row_visible("fit_scatter", use)
        text = (f"IRF file: {self.irf.name}" if has else
                "IRF file: none (optional, for reconvolution fits)")
        aligned = model.alignment_text(self.irf) if has else None
        if aligned:
            text += (f"\nIRF {aligned}. With several detectors the IRF is built from the "
                     "detectors of the fitted photons, weighted by their share of the photons.")
        self.irf_label.setText(text)
        if use:
            note = ("Reconvolution: the whole laser period is fitted ('Manual' fit start: "
                    "only start…end). Lifetime trace and FLIDs reuse δ, B and s of the "
                    "last lifetime fit.")
        elif form.value("fit_background"):
            note = ("Fitted background: the lifetime trace and the FLIDs reuse the "
                    "background of the last lifetime fit.")
        else:
            note = ""
        self.irf_note.setText(note)
        self.irf_note.setVisible(bool(note))
        if has:
            self.ctx.settings.setValue(_IRF_USE_KEY, "true" if use else "false")
        self._sync_manual_starts()

    def _sync_manual_starts(self) -> None:
        """Default manual window start: 1 ns after the rise, -2 ns with the IRF.

        A reconvolution fit must include the rising edge and some bins before
        it. Only a start that still holds the other default is changed, so a
        value typed by the user is kept.
        """
        if not hasattr(self, "irf_form"):
            return
        use = bool(self.irf_form.value("use"))
        new, old = ((model.MANUAL_START_IRF, model.MANUAL_START) if use
                    else (model.MANUAL_START, model.MANUAL_START_IRF))
        for name in ("fit_form", "lt_form", "flid_form"):
            form = getattr(self, name, None)
            if form is not None and form.value("start") == old:
                form.set_value("start", new)

    def _irf_for_bins(self, handle):
        """Per-bin settings from the last lifetime fit, or ``None`` (with a warning).

        With *use IRF*: the IRF shift, background and scatter for per-bin
        reconvolution fits. Otherwise, with *fit background*: the background
        rate of the per-bin tail fits.
        """
        if self.irf_form.value("use"):
            kwargs, reason = model.irf_trace_kwargs(self.fit, str(handle.path), self.irf)
            if kwargs is None:
                self.ctx.log.warning(f"IRF not used for the per-bin fits: {reason}. Run the "
                                     "lifetime fit with the IRF first; using the tail fit "
                                     "now.")
            return kwargs
        if not self.irf_form.value("fit_background"):
            return None
        kwargs, reason = model.background_trace_kwargs(self.fit, str(handle.path))
        if kwargs is None:
            self.ctx.log.warning(f"Fitted background not used for the per-bin fits: "
                                 f"{reason}. Run the lifetime fit with 'fit background B' "
                                 "first; using the dark counts now.")
        return kwargs

    @staticmethod
    def _small(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color: palette(placeholder-text);")
        return label

    # ----------------------------------------------------------- field state
    def _update_shift_fields(self) -> None:
        self.shift_form.set_row_visible("shift_ns",
                                        self.shift_form.value("kind") == "manual")

    def channel_value(self) -> tuple[int, ...] | None:
        """The requested detector selection: ``None`` (all) or one channel."""
        value = self.channel_form.value("channels")
        return None if value in (None, "all") else (int(value),)

    def shift_value(self) -> float | str | None:
        """The requested lifetime shift: ``None`` (off), ``"auto"`` or ns."""
        kind = self.shift_form.value("kind")
        if kind == "auto":
            return "auto"
        if kind == "manual" and self.shift_form.value("shift_ns"):
            return self.shift_form.value("shift_ns")
        return None

    def _update_trace_fields(self) -> None:
        f = self.trace_form
        start, end = f.value("start_kind"), f.value("end_kind")
        f.set_row_visible("tstart", start == "time")
        f.set_row_visible("start_trigger", start == "trigger")
        f.set_row_visible("tend", end == "time")
        f.set_row_visible("end_trigger", end == "trigger")

    def _update_fit_fields(self) -> None:
        mode = self.fit_form.value("mode")
        self.fit_form.set_row_visible("fraction", mode == "fraction")
        self.fit_form.set_row_visible("smoothing", mode == "fraction")
        self.fit_form.set_row_visible("start", mode == "manual")
        self.fit_form.set_row_visible("end", mode == "manual")
        self.fit_form.set_row_visible("prerise_gap", bool(self.fit_form.value("prerise")))
        self._install_span()

    def _update_lt_fields(self) -> None:
        f = self.lt_form
        mode = f.value("mode")
        f.set_row_visible("fraction", mode == "fraction")
        f.set_row_visible("smoothing", mode == "fraction")
        f.set_row_visible("start", mode == "manual")
        f.set_row_visible("end", mode == "manual")
        f.set_row_visible("prerise_gap", bool(f.value("prerise")))
        f.set_row_visible("coverage", bool(f.value("min_counts")))
        f.set_row_visible("auto_bintime", bool(f.value("min_counts")))
        self._update_same_note()
        self.lt_note.setText(
            "Region, bin time and fit window apply to the lifetime trace only. "
            + self._bintime_text(f.value("bintime"))
            + "Uses the advanced fit settings (Settings menu) and the time window of the "
              "displayed trace.")

    def _bintime_text(self, bintime: float | None) -> str:
        """Which bin time is used and how the ROIs' count ranges follow."""
        trace = self._trace_bintime()
        if not bintime or bintime == trace:
            return f"Bin time: as the time trace ({trace:g} s). "
        return (f"Bin time {bintime:g} s: the ROIs' count ranges are scaled by "
                f"{bintime / trace:g} from the time trace's {trace:g} s. ")

    def _update_flid_note(self) -> None:
        self.flid_note.setText(
            self._bintime_text(self.flid_form.value("bintime") if hasattr(self, "flid_form")
                               else None)
            + "The automatic bin time can raise it. Uses the fit window below and the "
              "advanced fit settings (Settings menu: guesses, bounds, weighting). "
              "'Region' selects the time bins, the fit window the part of each decay. "
              "FLIDs usually need ≥ 100 photons per bin.")

    def _update_flid_fields(self) -> None:
        f = self.flid_form
        method = f.value("method")
        f.set_row_visible("n_exp", method != "mean_arrival")
        f.set_row_visible("bins", method != "mean_arrival")
        f.set_row_visible("truncation_correction", method != "fit")
        mode = f.value("mode")
        f.set_row_visible("fraction", mode == "fraction")
        f.set_row_visible("smoothing", mode == "fraction")
        f.set_row_visible("start", mode == "manual")
        f.set_row_visible("end", mode == "manual")
        f.set_row_visible("prerise", method != "mean_arrival")
        f.set_row_visible("prerise_gap", method != "mean_arrival" and bool(f.value("prerise")))
        f.set_row_visible("intensity_max", f.value("intensity_scale") == "manual")

    def _flid_form_changed(self) -> None:
        """Map settings redraw the FLIDs at once; other settings need 'Compute FLIDs'."""
        self._update_flid_fields()
        self._update_flid_note()
        self._update_same_note()
        result = self.flid_result
        if result is None:
            return
        try:
            params = self.flid_params()
            params.lifetime_range()
        except ValueError:
            return
        if params != result.params and params.same_lifetimes(result.params):
            self.flid_result = flid_model.remap_flids(result, params)
            self._draw_flids()

    def copy_fit_window(self) -> None:
        self.flid_form.set_values(self.fit_params().window_values())

    def copy_lt_window(self) -> None:
        self.lt_form.set_values(self.fit_params().window_values())

    def copy_lt_from_flid(self) -> None:
        """Give the lifetime trace the per-bin fit settings of the FLID."""
        values = self.flid_params().bin_fit_values()
        values["coverage"] *= 100.0
        self.lt_form.set_values(values)

    def copy_flid_from_lt(self) -> None:
        """Give the FLID the per-bin fit settings of the lifetime trace."""
        values = self.lt_params().bin_fit_values()
        values["coverage"] *= 100.0
        if self.flid_form.value("method") == "mean_arrival":
            self.flid_form.set_value("method", "fit")
        self.flid_form.set_values(values)

    def _update_same_note(self) -> None:
        """Green note when the lifetime trace and the FLID fit the time bins alike."""
        if not hasattr(self, "flid_same"):
            return
        try:
            differ = model.bin_fit_differences(self.lt_params(), self.flid_params(),
                                               self._trace_params_for_note())
        except (ValueError, TypeError):
            differ = ["invalid settings"]
        if not differ:
            text = ("✓ Same fit settings as the {}: the per-bin fits of an ROI are "
                    "computed once and reused by both.")
            style = f"color: {_VERDICT_COLOURS['good']}; font-weight: bold;"
        else:
            text = ("Fit settings differ from the {}: " + ", ".join(differ) + ". "
                    "'Copy settings from …' makes them equal, so the fits can be reused.")
            style = "color: palette(placeholder-text);"
        for label, other in ((self.lt_same, "FLID"), (self.flid_same, "lifetime trace")):
            label.setText(text.format(other))
            label.setStyleSheet(style)

    def _trace_params_for_note(self) -> model.TraceParams:
        """Bin time of the displayed trace (the ROIs' reference) for comparisons."""
        if self.trace is not None:
            return self.trace.params
        return model.TraceParams(bintime=float(self.trace_form.value("bintime")))

    def _trace_bintime(self) -> float:
        return self.trace.params.bintime if self.trace else self.trace_form.value("bintime")

    def _source_options(self) -> list[tuple[str, str]]:
        rois = self.roi_editor.rois if hasattr(self, "roi_editor") else []
        options = list(model.HISTOGRAM_SOURCES)
        options += [(f"roi:{i + 1}", f"ROI {i + 1}") for i in range(len(rois))]
        if rois:
            options += list(model.ROI_SOURCES)
        return options

    def _region_options(self) -> list[tuple[str, str]]:
        rois = self.roi_editor.rois if hasattr(self, "roi_editor") else []
        options = [("all", "Whole time window")]
        if rois:
            options.append(("rois", "All ROIs (each fitted on its own)"))
        return options + [(f"roi:{i + 1}", f"ROI {i + 1}") for i in range(len(rois))]

    def _flid_region_options(self) -> list[tuple[str, str]]:
        rois = self.roi_editor.rois if hasattr(self, "roi_editor") else []
        return ([("each", "Each ROI (one map per ROI)"), ("window", "Whole time window")]
                + [(f"roi:{i + 1}", f"ROI {i + 1}") for i in range(len(rois))])

    def _rois_changed(self) -> None:
        self.fit_form.set_choices("source", self._source_options())
        self.lt_form.set_choices("region", self._region_options())
        self.flid_form.set_choices("region", self._flid_region_options())
        self._publish_rois()
        self._update_intensity()

    def _publish_rois(self) -> None:
        """Offer the ROIs of the displayed trace to the *Antibunching* tab."""
        handle = self._handle()
        if self.trace is None or handle is None or not self.rois:
            self.ctx.state.ptu_rois = None
            return
        channels = (self._applied_channels if self._applied_channels is not None
                    else tuple(int(c) for c in handle.reader.channels))
        self.ctx.state.ptu_rois = g2_model.RoiSource(
            rois=[dict(r) for r in self.rois], bintime=float(self.trace.params.bintime),
            channels=tuple(channels), centred=not self.trace.params.laser_pulse)

    def _fill_triggers(self) -> None:
        f = self.trace_form
        for key in self._chosen_triggers:
            if f.value(key) is not None:
                self._chosen_triggers[key] = f.value(key)
        options = model.trigger_options(self.trace.trigger_times if self.trace else None)
        numbers = [n for n, _ in options]
        defaults = {"start_trigger": numbers[0] if numbers else None,
                    "end_trigger": numbers[-1] if numbers else None}
        for key in self._chosen_triggers:
            f.set_choices(key, options)
            chosen = self._chosen_triggers[key]
            f.set_value(key, chosen if chosen in numbers else defaults[key])

    def _set_enabled(self, enabled: bool) -> None:
        for button in (self.trace_button, self.fit_button, self.lt_button,
                       self.flid_button, self.roi_editor.add_button,
                       self.trigger_roi_button, self.preview_button):
            button.setEnabled(enabled)

    # ---------------------------------------------------------- trigger ROIs
    def _fill_roi_triggers(self) -> None:
        """Offer the triggers of the displayed trace for ROIs between triggers."""
        f = self.trigger_roi_form
        for key in self._chosen_roi_triggers:
            if f.value(key) is not None:
                self._chosen_roi_triggers[key] = f.value(key)
        numbers = [n for n, _ in self._trigger_numbers()] if self.trace else []
        options = [(n, f"Trigger {n}") for n in numbers]
        defaults = {"first": numbers[0] if numbers else None,
                    "last": numbers[1] if len(numbers) > 1 else None}
        for key in self._chosen_roi_triggers:
            f.set_choices(key, options)
            chosen = self._chosen_roi_triggers[key]
            f.set_value(key, chosen if chosen in numbers else defaults[key])
        self._update_trigger_roi_note()

    def _trigger_roi_args(self) -> dict:
        v = self.trigger_roi_form.values()
        if v["first"] is None or v["last"] is None:
            raise ValueError("The displayed time trace has fewer than two laser triggers.")
        return {"first": int(v["first"]), "last": int(v["last"]), "step": int(v["step"]),
                "start_offset": float(v["start_offset"]),
                "end_offset": float(v["end_offset"])}

    def _trigger_rois(self) -> tuple[list[dict[str, float]], int]:
        if self.trace is None:
            raise ValueError("Compute the time trace first.")
        return model.trigger_rois(self._trigger_numbers(), **self._trigger_roi_args(),
                                  y_max=model.all_counts_top(self.trace.signal))

    def _update_trigger_roi_note(self) -> None:
        if not hasattr(self, "trigger_roi_note"):
            return
        try:
            rois, skipped = self._trigger_rois()
        except ValueError as exc:
            self.trigger_roi_note.setText(str(exc))
            return
        text = f"{len(rois)} ROI(s): " + ", ".join(
            f"{r['x_min']:.1f}–{r['x_max']:.1f} s" for r in rois[:4])
        if len(rois) > 4:
            text += ", …"
        if skipped:
            text += f" ({skipped} window(s) shorter than the offsets left out)"
        self.trigger_roi_note.setText(text)

    def add_trigger_rois(self) -> None:
        """Add the ROIs between laser triggers to the ROI list."""
        try:
            rois, skipped = self._trigger_rois()
        except ValueError as exc:
            self.ctx.log.warning(f"No ROIs added: {exc}")
            return
        if not rois:
            self.ctx.log.warning("No ROIs added: every window is shorter than the offsets.")
            return
        self.set_rois([*self.rois, *rois])
        a = self._trigger_roi_args()
        self.ctx.log.info(f"Added {len(rois)} ROI(s) from trigger {a['first']} to "
                          f"{a['last']}, every {a['step']} trigger(s)"
                          + (f"; {skipped} too short window(s) left out." if skipped
                             else "."))

    def _show_options(self) -> None:
        self.options_label.setText(f"Advanced: {describe_options(self.fit_options)}")

    def _log_weighting_fallback(self, per_bin: bool = False) -> None:
        """Say in the log when the chosen weighting is replaced (MLE with a robust loss)."""
        note = self.fit_options.fallback_note(per_bin)
        if note:
            self.ctx.log.warning(note)

    def settings_actions(self) -> list[tuple[str, Callable[[], None], str]]:
        return [("&Advanced fit settings…", self.edit_fit_options,
                 "Initial guesses and bounds of lifetimes and amplitudes, weighting and "
                 "robust losses of the PL lifetime tab (lifetime fit, lifetime trace and "
                 "FLIDs).")]

    def settings_toggles(self) -> list[tuple[str, bool, Callable[[bool], None], str]]:
        return [(_AUTO_INTENSITY_TEXT, self.auto_intensity, self.set_auto_intensity,
                 "PL lifetime tab: redraw the intensity histograms after every change of "
                 "the trace, the ROIs, the on/off states or their settings. Off: press "
                 "'Compute intensity histogram'. Remembered between sessions."),
                (_AUTO_LIFETIME_TEXT, self.auto_lifetime_histogram,
                 self.set_auto_lifetime_histogram,
                 "PL lifetime tab: compute the lifetime histogram with every 'Update time "
                 "trace'. Off: press 'Compute lifetime histogram' (or fit). Remembered "
                 "between sessions.")]

    def _setting_bool(self, key: str, default: bool) -> bool:
        value = self.ctx.settings.value(key, "true" if default else "false")
        return str(value).lower() == "true"

    def set_auto_intensity(self, on: bool) -> None:
        self.auto_intensity = bool(on)
        self.ctx.settings.setValue(_AUTO_INTENSITY_KEY, "true" if on else "false")
        self.int_compute_button.setVisible(not on)
        if on:
            self._update_intensity()

    def set_auto_lifetime_histogram(self, on: bool) -> None:
        self.auto_lifetime_histogram = bool(on)
        self.ctx.settings.setValue(_AUTO_LIFETIME_KEY, "true" if on else "false")
        self.preview_button.setVisible(not on)

    def edit_fit_options(self) -> None:
        dialog = FitOptionsDialog(self.fit_options, self)
        if dialog.exec():
            self.set_fit_options(dialog.options())

    def set_fit_options(self, options: model.FitOptions) -> None:
        options.validate()
        self.fit_options = options
        self._show_options()
        self.ctx.log.info(f"Advanced fit settings: {describe_options(options)}.")

    # ------------------------------------------------------------ parameters
    def trace_params(self) -> model.TraceParams:
        """Time-trace parameters as entered (raises ``ValueError`` if incomplete)."""
        v = self.trace_form.values()
        for key, chosen in self._chosen_triggers.items():
            if v[key] is None:  # list not filled yet (new file): keep the choice
                v[key] = chosen
        start = v["start_trigger"] if v["start_kind"] == "trigger" else None
        end = v["end_trigger"] if v["end_kind"] == "trigger" else None
        if (v["start_kind"] == "trigger" and start is None) or (
                v["end_kind"] == "trigger" and end is None):
            raise ValueError("No laser triggers are known for this file, so the time "
                             "window cannot start or end at a trigger.")
        return model.TraceParams(
            bintime=v["bintime"], tstart=v["tstart"] if v["start_kind"] == "time" else 0.0,
            tend=v["tend"] if v["end_kind"] == "time" else None,
            laser_pulse=v["laser_pulse"], marker_channel=v["marker_channel"],
            dark_counts=v["dark_counts"], start_trigger=start, end_trigger=end)

    def analysis_params(self) -> model.TraceParams | None:
        """Parameters of the displayed trace (the ROIs belong to it).

        Only the dark counts are taken from the form, since they do not change
        the trace. Other edits need 'Update time trace' first; a warning says so.
        """
        if self.trace is None:
            return None
        dark = self.trace_form.value("dark_counts")
        params = dataclasses.replace(self.trace.params, dark_counts=dark)
        try:
            entered = self.trace_params()
        except ValueError:
            entered = None
        if (entered != params or self.shift_value() != self._applied_shift
                or self.channel_value() != self._applied_channels):
            self.ctx.log.warning("The time-trace, detector or lifetime-shift settings differ "
                                 "from the displayed trace; the displayed trace is analysed. "
                                 "Press 'Update time trace' to apply them.")
        return params

    def intensity_params(self) -> intensity_model.IntensityParams:
        return intensity_model.IntensityParams(**self.int_form.values())

    def state_params(self) -> model.StateParams:
        v = self.state_form.values()
        return model.StateParams(off=v["off"] / 100.0, on=v["on"] / 100.0)

    def fit_params(self) -> model.FitParams:
        v = self.fit_form.values()
        source = v.pop("source") or "all"
        roi = 0
        if source.startswith("roi:"):
            source, roi = "roi", int(source[4:]) - 1
        return model.FitParams(source=source, roi=roi, **v)

    def lt_params(self) -> model.LifetimeTraceParams:
        v = self.lt_form.values()
        region = v.pop("region") or "all"
        roi = int(region[4:]) - 1 if region.startswith("roi:") else None
        v["coverage"] = v["coverage"] / 100.0
        return model.LifetimeTraceParams(roi=roi, all_rois=region == "rois", **v)

    def flid_params(self) -> flid_model.FlidParams:
        v = self.flid_form.values()
        region = v.pop("region") or "each"
        roi = 0
        if region.startswith("roi:"):
            region, roi = "roi", int(region[4:]) - 1
        v["coverage"] = v["coverage"] / 100.0
        return flid_model.FlidParams(**v, region=region, roi=roi)

    # -------------------------------------------------------------- actions
    def on_file_changed(self, kind: str, handle) -> None:
        if kind != "ptu":
            return
        self.trace = self.lifetime = self.preview_hist = self.flid_result = None
        self.intensity = None
        self.int_note.setText("")
        self._int_axes = {}
        self.preview_payload = None
        self.fits = []
        self._clear_fit_tables()
        # The lifetime shift is a per-file salvage: every file starts without it.
        self.shift_form.set_value("kind", "off")
        self._applied_shift = None
        self.shift_label.setText("")
        # So is the detector selection; the selector only shows for several detectors.
        options = model.channel_options(handle)
        self.channel_form.set_choices("channels", options)
        self.channel_form.set_value("channels", "all")
        self.channel_form.setVisible(len(options) > 1)
        self._applied_channels = None
        self.info_label.setText("" if handle is None else model.describe_file(handle))
        self._fill_alignment(handle)
        self._trace_ax = None
        self._cut_artists = []
        self._fill_cut(handle)
        self.shift_form.setEnabled(handle is None or handle.reader.has_lifetime)
        self.roi_editor.detach()
        self.roi_editor.set_rois([])
        self._fill_triggers()
        self._fill_roi_triggers()
        self._refresh_export_rois()
        if handle is None:
            self.file_label.setText("No PTU file loaded.")
            self._set_enabled(False)
            for panel in (self.trace_plot, self.int_plot, self.hist_plot, self.lt_plot,
                      self.flid_plot):
                panel.show_message("Open a .ptu file to start.")
            return
        self.file_label.setText(handle.name)
        if handle.reader.is_cw:
            self._set_enabled(False)
            for panel in (self.trace_plot, self.int_plot, self.hist_plot, self.lt_plot,
                      self.flid_plot):
                panel.show_message("This is a continuous-wave file: it has no lifetime "
                                   "axis, so time-binned and lifetime analysis are not "
                                   "possible.")
            return
        self._set_enabled(True)
        self.lt_plot.show_message("Press 'Compute lifetime trace' to fit every time bin.")
        self.flid_plot.show_message("Draw ROIs on the time trace and press 'Compute FLIDs'.")
        self.update_trace()

    def _handle(self):
        return self.ctx.state.ptu

    def update_trace(self) -> None:
        handle = self._handle()
        if handle is None:
            return
        try:
            params = self.trace_params()
        except ValueError as exc:
            self.ctx.log.warning(str(exc))
            return
        states, fit, shift = self.state_params(), self.fit_params(), self.shift_value()
        channels = self.channel_value()
        preview = self.auto_lifetime_histogram
        # Counts per bin grow with the bin time, so ROI count ranges are rescaled.
        factor = (params.bintime / self.trace.params.bintime
                  if self.trace is not None and self.rois else 1.0)
        rois = flid_model.scale_rois(self.rois, factor)

        def job(progress):
            model.apply_channels(handle, channels)
            model.apply_lifetime_shift(handle, shift)
            result = model.compute_trace(handle, params)
            if not result.has_lifetime:
                # T2 file without laser pulses: a time trace, but no histogram.
                return result, None, None, factor, shift, channels
            if not preview:
                return result, None, None, factor, shift, channels
            hist = model.preview_histogram(handle, params, fit, states, rois)
            payload = model.histogram_payload(hist, str(handle.path), params, states, rois)
            return result, hist, payload, factor, shift, channels

        self.run_job(f"Time trace of {handle.name}", job, self._trace_done,
                     disable=[self.trace_button])

    def _trace_done(self, value) -> None:
        (self.trace, hist, self.preview_payload, factor, self._applied_shift,
         self._applied_channels) = value
        shift_ns = self.trace.lifetime_shift_ns
        self.shift_label.setText(f"Lifetime axis shifted by {shift_ns:.3f} ns (circular)."
                                 if shift_ns else "")
        if factor != 1.0 and self.rois:
            self.roi_editor.set_rois(flid_model.scale_rois(self.rois, factor))
            self.ctx.log.info(f"Bin time changed: ROI count ranges scaled by {factor:g}.")
        self._fill_triggers()
        self._draw_trace()
        self._update_intensity()
        self._fill_roi_triggers()
        self._update_same_note()
        self._publish_rois()
        # A new trace (other bin time or window) invalidates the previous fit.
        self.fits = []
        self._clear_fit_tables()
        lifetime = self.trace.has_lifetime
        for button in (self.fit_button, self.lt_button, self.flid_button,
                       self.preview_button):
            button.setEnabled(lifetime)
        if not lifetime:
            self.preview_hist = None
            for panel in (self.hist_plot, self.lt_plot, self.flid_plot):
                panel.show_message(_NO_LIFETIME_MESSAGE)
            return
        if hist is None:   # not computed automatically
            self.preview_hist = None
            self.hist_plot.show_message(_LIFETIME_STALE)
        else:
            self.preview_hist = (model.shifted_histogram_x(hist),
                                 np.asarray(hist.y, dtype=float), hist.label)
            self._draw_histogram()
        self._update_lt_fields()
        self._update_flid_note()

    def compute_lifetime_histogram(self) -> None:
        """Show the lifetime histogram of 'Histogram of' for the displayed trace."""
        handle = self._handle()
        params = self.analysis_params()
        if handle is None or params is None:
            return
        states, fit, rois = self.state_params(), self.fit_params(), list(self.rois)
        shift, channels = self._applied_shift, self._applied_channels

        def job(progress):
            model.apply_channels(handle, channels)
            model.apply_lifetime_shift(handle, shift)
            hist = model.preview_histogram(handle, params, fit, states, rois)
            return hist, model.histogram_payload(hist, str(handle.path), params, states, rois)

        self.run_job(f"Lifetime histogram of {handle.name}", job, self._preview_done,
                     disable=[self.preview_button, self.fit_button])

    def _preview_done(self, value) -> None:
        hist, self.preview_payload = value
        # The histogram replaces the fit in the plot (the BIC comparison keeps it).
        self.fits = []
        self._clear_fit_tables()
        self.preview_hist = (model.shifted_histogram_x(hist), np.asarray(hist.y, dtype=float),
                             hist.label)
        self._draw_histogram()
        self.plots.setCurrentWidget(self.hist_plot)

    def run_fit(self) -> None:
        handle = self._handle()
        params = self.analysis_params()
        if handle is None or params is None:
            return
        states, fit = self.state_params(), self.fit_params()
        rois, options = list(self.rois), self.fit_options
        irf, irf_params = self.irf, self.irf_params()
        self._log_weighting_fallback()

        def job(progress):
            if fit.source == "each":
                return model.compute_roi_fits(handle, params, fit, states, rois, options,
                                              irf, irf_params)
            return [model.compute_fit(handle, params, fit, states, rois, options,
                                      irf, irf_params)], []

        self.run_job(f"Lifetime fit of {handle.name}", job, self._fit_done,
                     disable=[self.fit_button])

    def _fit_done(self, value) -> None:
        results, skipped = value
        for index, message in skipped:
            self.ctx.log.warning(f"ROI {index + 1} not fitted: {message}")
        if not results:
            self.ctx.log.warning("No ROI could be fitted.")
            return
        threshold = self.fit_options.bic_threshold
        for result in results:
            name = self._fit_name(result)
            comparison = model.compare_bic(result, self._previous_fits, threshold)
            if comparison is not None:
                result.extra["bic_comparison"] = comparison
                self.ctx.log.log(f"{name}, {result.params.n_exp} exp: {comparison.text()}",
                                 comparison.colour)
            for warning in result.fit.get("warnings", []):
                self.ctx.log.warning(f"{name}, {result.params.n_exp} exp: {warning}")
            fallback = model.mle_fallback_text(result.fit)
            if fallback:
                self.ctx.log.warning(f"{name}, {result.params.n_exp} exp: {fallback}")
        self._previous_fits = list(results)
        self.fits = results
        first = results[0]
        self.preview_hist = (first.fit["shifted_histogram_x"],
                             np.asarray(first.histogram.y, dtype=float), first.histogram.label)
        self._show_fit_table()
        self._draw_histogram()
        self.plots.setCurrentWidget(self.hist_plot)
        for result in results:
            if not result.fit.get("success", False):
                self.ctx.log.warning(f"The lifetime fit of {result.histogram.label} did not "
                                     "converge; check the fit window and settings.")

    @staticmethod
    def _fit_name(result: model.FitResult) -> str:
        """``"ROI 2"`` for a per-ROI fit, else the histogram label (without details)."""
        if result.roi_index is not None:
            return f"ROI {result.roi_index + 1}"
        return (result.histogram.label or "Lifetime fit").split(" (")[0]

    def _clear_fit_tables(self) -> None:
        for table in (self.component_table, self.fit_table):
            table.setRowCount(0)
        self._fit_height(self.component_table)

    @staticmethod
    def _fit_height(table: QTableWidget, max_rows: int = 12) -> None:
        """Size ``table`` to its rows (at most ``max_rows`` visible, then it scrolls)."""
        rows = min(table.rowCount(), max_rows)
        height = table.horizontalHeader().height() + 2 * table.frameWidth() + 2
        height += sum(table.rowHeight(r) for r in range(rows)) if rows else 0
        if table.rowCount() > max_rows:
            height += table.horizontalScrollBar().sizeHint().height()
        table.setFixedHeight(max(height, table.horizontalHeader().height() + 8))

    def _show_fit_table(self) -> None:
        summaries = [model.fit_summary(r.fit) for r in self.fits]
        self._show_component_table(summaries)
        self._show_quality_table(summaries)

    def _show_component_table(self, summaries: list[dict]) -> None:
        """One row per component (τ, A %, I %, amplitudes), then the mean lifetime.

        With several ROI fits the rows are grouped per ROI, labelled and
        coloured like the ROI.
        """
        table = self.component_table
        columns = model.component_columns(summaries)
        table.clear()
        table.setColumnCount(1 + len(columns))
        table.setHorizontalHeaderLabels(["Component", *columns])
        for col, title in enumerate(columns, 1):
            table.horizontalHeaderItem(col).setToolTip(_COLUMN_TOOLTIPS.get(title, ""))
        several = len(self.fits) > 1
        entries = [(result, summary, row) for result, summary in zip(self.fits, summaries)
                   for row in model.component_rows(summary)]
        table.setRowCount(len(entries))
        for r, (result, summary, row) in enumerate(entries):
            name = row.label
            if several and result.roi_index is not None:
                name = f"ROI {result.roi_index + 1} · {row.label}"
            label = QTableWidgetItem(name)
            if row.mean:
                label.setToolTip(_TAU_INT_TOOLTIP if "int" in row.label else _TAU_AMP_TOOLTIP)
                font = label.font()
                font.setBold(True)
                label.setFont(font)
            if several and result.roi_index is not None:
                label.setForeground(QBrush(QColor(to_hex(roi_colour(result.roi_index)))))
            table.setItem(r, 0, label)
            for col, title in enumerate(columns, 1):
                key = row.keys.get(title)
                item = QTableWidgetItem("" if key is None else model.summary_text(summary, key))
                if key is not None:
                    item.setToolTip(_summary_tooltip(key))
                if row.mean:
                    item.setFont(label.font())
                table.setItem(r, col, item)
        table.resizeColumnsToContents()
        self._fit_height(table)

    def _show_quality_table(self, summaries: list[dict]) -> None:
        """Parameter/value list of everything not per component (one column per fit)."""
        table = self.fit_table
        headers = (["Value"] if len(self.fits) == 1
                   else [f"ROI {r.roi_index + 1}" for r in self.fits])
        table.clear()
        table.setColumnCount(1 + len(headers))
        table.setHorizontalHeaderLabels(["Parameter", *headers])
        keys = model.quality_keys(summaries)
        table.setRowCount(len(keys))
        for row, key in enumerate(keys):
            label = QTableWidgetItem(_summary_label(key))
            tip = _summary_tooltip(key)
            if tip:
                label.setToolTip(tip)
            table.setItem(row, 0, label)
            for col, (summary, result) in enumerate(zip(summaries, self.fits), 1):
                value = summary.get(key)
                colour = None
                comparison = result.extra.get("bic_comparison") if key == "bic" else None
                if key == "bic" and value is not None:
                    text = comparison.short_text() if comparison else f"{value:.1f}"
                    if comparison is not None:
                        colour = QColor(_VERDICT_COLOURS[comparison.colour])
                else:
                    text = model.summary_text(summary, key)
                if key == "reduced_chi_squared":
                    colour = _chi_colour(value)
                elif key == "statistic" and "not converge" in text:
                    colour = QColor("#b36b00")
                item = QTableWidgetItem(text)
                if comparison is not None:
                    item.setToolTip(comparison.text())
                elif tip:
                    item.setToolTip(tip)
                if colour is not None:
                    item.setForeground(QBrush(colour))
                table.setItem(row, col, item)
        table.resizeColumnsToContents()

    def run_lifetime_trace(self) -> None:
        handle = self._handle()
        params = self.analysis_params()
        if handle is None or params is None:
            return
        lt = self.lt_params()
        rois, options = list(self.rois), self.fit_options
        irf_kwargs = self._irf_for_bins(handle)
        self._log_weighting_fallback(per_bin=True)

        def job(progress):
            signal = model.compute_lifetime_trace(handle, params, lt, progress,
                                                  rois=rois, options=options,
                                                  irf_kwargs=irf_kwargs)
            return signal, str(handle.path), params, lt, options, rois

        self.run_job(f"Lifetime trace of {handle.name}", job, self._lifetime_done,
                     disable=[self.lt_button], cancellable=True)

    def _lifetime_done(self, value) -> None:
        self.lifetime = value
        signal, _source, params, lt = value[:4]
        bintime = float(signal.meta.get("bintime", params.bintime))
        if lt.all_rois:
            bintimes = signal.meta.get("roi_bintimes", [])
            if any(b != params.bintime for b in bintimes):
                self.ctx.log.info(
                    "Lifetime trace bin time " + ", ".join(sorted({f"{b:g} s" for b in bintimes}))
                    + ": ROI count ranges scaled by the ratio to the trace's "
                    f"{params.bintime:g} s.")
            for index, message in signal.meta.get("skipped_rois", []):
                self.ctx.log.warning(f"Lifetime trace: ROI {index + 1} skipped: {message}")
        elif lt.roi is not None and bintime != params.bintime:
            self.ctx.log.info(f"Lifetime trace bin time {bintime:g} s: count range of "
                              f"ROI {lt.roi + 1} scaled by {bintime / params.bintime:g}.")
        reused = signal.meta.get("reused_rois") or []
        if reused:
            self.ctx.log.info(f"Lifetime trace: per-bin fits of {model.roi_numbers_text(reused)} "
                              "reused (same settings as before, e.g. the FLID).")
        elif signal.meta.get("whole_window_reused"):
            self.ctx.log.info("Lifetime trace: per-bin fits reused (same settings as before).")
        fallback = model.bin_fallback_text(value[0])
        if fallback:
            self.ctx.log.warning(f"Lifetime trace: {fallback}")
        self._draw_lifetime()
        self.plots.setCurrentWidget(self.lt_plot)

    def _lifetime_payload(self):
        if self.lifetime is None:
            return None
        return model.lifetime_trace_payload(*self.lifetime)

    def run_flids(self) -> None:
        handle = self._handle()
        params = self.analysis_params()
        if handle is None or params is None:
            return
        try:
            flid = self.flid_params()
            flid.lifetime_range()
        except ValueError as exc:
            self.ctx.log.warning(str(exc))
            return
        rois, options = list(self.rois), self.fit_options
        irf_kwargs = self._irf_for_bins(handle) if flid.method != "mean_arrival" else None
        if flid.method != "mean_arrival":
            self._log_weighting_fallback(per_bin=True)
        self.run_job(f"FLIDs of {handle.name}",
                     lambda progress: flid_model.compute_flids(handle, params, flid, rois,
                                                               progress, options,
                                                               irf_kwargs),
                     self._flids_done, disable=[self.flid_button, self.trace_button],
                     cancellable=True)

    def _flids_done(self, result: flid_model.FlidResult) -> None:
        self.flid_result = result
        if result.fallback:
            roi = (result.entries[0].roi if result.entries
                   else flid_model.default_roi(result.trace))
            self.ctx.log.info(f"No ROI drawn: using {roi['x_min']:.1f}–{roi['x_max']:.1f} s "
                              "(between the first and last laser trigger).")
        if result.roi_scale != 1.0:
            self.ctx.log.info(f"FLID bin time {result.trace.params.bintime:g} s: ROI count "
                              f"ranges scaled by {result.roi_scale:g}.")
        for index, _roi, message in result.skipped:
            self.ctx.log.warning(f"ROI {index + 1} skipped: {message}")
        if result.reused:
            names = (model.roi_numbers_text(result.reused)
                     if not result.fallback and result.params.region != "window"
                     else "the window")
            self.ctx.log.info(f"FLID: per-bin fits of {names} reused (same settings as "
                              "before, e.g. the lifetime trace).")
        for entry in result.entries:
            name = result.entry_name(entry)
            bintime = (f" at {entry.bintime:g} s bins (automatic)"
                       if entry.bintime != result.trace.params.bintime else "")
            self.ctx.log.info(f"{name}: {entry.n_fitted} of {entry.n_bins} time bins "
                              f"with a lifetime{bintime}.")
            advice = flid_model.count_check_text(entry.count_check)
            if advice:
                self.ctx.log.warning(f"{name}: {advice}")
            fitted = entry.traces.get("fit")
            fallback = model.bin_fallback_text(fitted) if fitted is not None else None
            if fallback:
                self.ctx.log.warning(f"{name}: {fallback}")
        self._refresh_export_rois()
        self._draw_flids()
        self.plots.setCurrentWidget(self.flid_plot)

    def _refresh_export_rois(self) -> None:
        self.export_roi.clear()
        self.export_content.clear()
        result = self.flid_result
        if result is None:
            self.popout_button.setEnabled(False)
            return
        for k, entry in enumerate(result.entries):
            self.export_roi.addItem(result.entry_name(entry), k)
        methods = result.params.methods()
        for method in methods:
            text = "FLID map" + (f" ({flid_model.METHOD_NAMES[method]})"
                                 if len(methods) > 1 else "")
            self.export_content.addItem(text, f"map:{method}")
        self.export_content.addItem("Per-bin results (time, counts, lifetimes)", "bins")
        self.popout_button.setEnabled(bool(result.entries))

    # --------------------------------------------------------------- export
    def _trace_payload(self):
        if self.trace is None:
            return None
        payload = model.trace_payload(self.trace)
        payload.metadata["rois"] = [dict(r) for r in self.rois]
        return payload

    def _intensity_payload(self):
        if self.intensity is None or self.trace is None:
            return None
        return intensity_model.intensity_payload(self.intensity, self.trace, self.rois)

    def _histogram_payload(self):
        if self.fits:
            return model.fits_payload(self.fits)
        return self.preview_payload

    def _flid_payload(self):
        if self.flid_result is None or not self.flid_result.entries:
            return None
        k = self.export_roi.currentData()
        entry = self.flid_result.entries[k if k is not None else 0]
        content = self.export_content.currentData() or "map:"
        if content == "bins":
            return flid_model.bin_fits_payload(self.flid_result, entry)
        return flid_model.flid_payload(self.flid_result, entry, content[4:] or None)

    def _flid_figure_info(self):
        if self.flid_result is None or not self.flid_result.entries:
            return None
        return flid_model.overview_figure_info(self.flid_result)

    def pop_out_selected(self) -> None:
        """Open every map of the ROI selected under 'ROI' in its own window."""
        if self.flid_result is None or not self.flid_result.entries:
            return
        k = self.export_roi.currentData()
        entry = self.flid_result.entries[k if k is not None else 0]
        for method in entry.methods:
            self.pop_out(entry, method)

    def pop_out(self, entry: flid_model.FlidEntry, method: str) -> FlidWindow:
        result = self.flid_result
        window = FlidWindow(self.ctx, entry.images[method], self._map_title(entry, method),
                            f"Counts / {entry.bintime * 1e3:g} ms",
                            lambda: flid_model.flid_payload(result, entry, method), self)
        self._popouts.append(window)
        window.destroyed.connect(lambda _=None, w=window: self._forget_popout(w))
        window.show()
        return window

    def _forget_popout(self, window) -> None:
        if window in self._popouts:
            self._popouts.remove(window)

    # -------------------------------------------------------------- drawing
    def _trigger_numbers(self) -> list[tuple[int, float]]:
        """``(file-wide trigger number, time)`` of the triggers inside the trace."""
        marks = self.trace.marker_times
        if marks is None or not len(marks):
            return []
        times = self.trace.trigger_times
        if times is None or not len(times):
            return list(enumerate(map(float, marks), 1))
        idx = np.clip(np.searchsorted(times, marks), 1, len(times) - 1) if len(times) > 1 \
            else np.zeros(len(marks), dtype=int)
        if len(times) > 1:
            left_closer = np.abs(marks - times[idx - 1]) <= np.abs(times[idx] - marks)
            idx = np.where(left_closer, idx - 1, idx)
        return [(int(i) + 1, float(t)) for i, t in zip(idx, marks)]

    def _draw_trace(self) -> None:
        if self.trace is None:
            return
        self.roi_editor.detach()
        panel = self.trace_plot
        panel.clear()
        ax = panel.figure.add_subplot()
        s = self.trace.signal
        bintime = self.trace.params.bintime
        ax.plot(s.x, s.y, color="k", linewidth=0.8, label="Time trace")
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        for k, (number, t) in enumerate(self._trigger_numbers()):
            ax.axvline(t, color="tab:red", linestyle="--", linewidth=0.8,
                       label="Laser trigger" if k == 0 else None)
            ax.text(t, 1.0, f" {number}", transform=trans, color="tab:red", va="top",
                    ha="left", fontsize=8, fontweight="bold", clip_on=True)
        states = self.state_params()
        if len(s.y) and not (states.off == 0 and states.on == 1):
            top = float(np.max(s.y))
            ax.axhline(int(states.on * top), color="tab:green", linestyle=":",
                       label=f"on ≥ {states.on:.0%}")
            if states.off > 0:
                ax.axhline(int(states.off * top), color="tab:blue", linestyle=":",
                           label=f"off < {states.off:.0%}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Counts / {bintime * 1e3:g} ms")
        ax.set_title(f"{s.label}\nLeft-drag: draw ROI | drag inside/handles: move/resize | "
                     "Delete: remove selected", fontsize="medium")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
        self._trace_ax = ax
        self._cut_artists = []
        self._draw_cut()
        panel.draw()
        self.roi_editor.attach(ax)

    def _update_intensity(self) -> None:
        """Redraw the intensity histogram now if it is shown, else when it is."""
        if not hasattr(self, "int_compute_button"):
            return
        self._fill_intensity_regions()
        self.int_compute_button.setEnabled(self.trace is not None)
        if not self.auto_intensity:
            # Show no outdated panels: the user computes on demand.
            self._intensity_dirty = False
            self.intensity = None
            self._int_axes = {}
            if self.trace is not None:
                self.int_plot.show_message(_INTENSITY_STALE)
            return
        self._intensity_dirty = True
        if self.plots.currentWidget() is self.int_plot:
            self._draw_intensity()

    def compute_intensity(self) -> None:
        """Compute and show the intensity histograms now (button / pop-out)."""
        if self.trace is None:
            return
        self._draw_intensity()
        self.plots.setCurrentWidget(self.int_plot)

    def _intensity_regions(self) -> list[tuple[int, str]]:
        """``(ROI index or -1 for the whole window, name)`` of the shown histograms."""
        rois = self.rois
        regions = [(-1, "Whole time window")] if (not rois or self.int_form.value("window"))             else []
        return regions + [(i, f"ROI {i + 1}") for i in range(len(rois))]

    def _fill_intensity_regions(self) -> None:
        combo = self.int_region
        chosen = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for data, text in self._intensity_regions():
            combo.addItem(text, data)
        index = combo.findData(chosen)
        combo.setCurrentIndex(max(index, 0))
        combo.blockSignals(False)
        self.int_popout_button.setEnabled(self.trace is not None and combo.count() > 0)

    def pop_out_selected_intensity(self) -> IntensityWindow | None:
        """Open the histogram of the region chosen under 'Region' in its own window."""
        if self.trace is None:
            return None
        if self._intensity_dirty or self.intensity is None:
            self._draw_intensity()
        data = self.int_region.currentData()
        roi = None if data is None or data < 0 else int(data)
        for k, hist in enumerate(self.intensity.histograms):
            if hist.roi == roi:
                return self.pop_out_intensity(k)
        return None

    def pop_out_intensity(self, index: int) -> IntensityWindow:
        result, trace, rois = self.intensity, self.trace, [dict(r) for r in self.rois]
        hist = result.histograms[index]
        title = f"{hist.name}: intensity histogram ({trace.signal.label})"
        window = IntensityWindow(
            self.ctx, result, index, title,
            lambda single: intensity_model.intensity_payload(single, trace, rois), self,
            source=trace.signal.label)
        self._popouts.append(window)
        window.destroyed.connect(lambda _=None, w=window: self._forget_popout(w))
        window.show()
        return window

    def _intensity_clicked(self, event) -> None:
        if event.dblclick and event.inaxes in self._int_axes:
            self.pop_out_intensity(self._int_axes[event.inaxes])

    def _plot_tab_changed(self, _index: int) -> None:
        if self._intensity_dirty and self.plots.currentWidget() is self.int_plot:
            self._draw_intensity()

    def _draw_intensity(self) -> None:
        self._intensity_dirty = False
        if self.trace is None:
            self.intensity = None
            return
        result = self.intensity = intensity_model.compute_intensity(
            self.trace, self.rois, self.intensity_params(), self.state_params())
        note = (f"Bin time {result.bintime * 1e3:g} ms, histogram bin width "
                f"{result.width:g} counts.")
        if result.skipped:
            note += (f" {result.skipped} time bin(s) shorter than the bin time "
                     "(end of the file) left out.")
        self.int_note.setText(note)
        panel = self.int_plot
        panel.clear()
        hists = result.histograms
        n = len(hists)
        # One column up to 4 panels; many ROIs (e.g. from triggers) form a grid.
        ncols = 1 if n <= 4 else math.ceil(math.sqrt(n))
        nrows = math.ceil(n / ncols)
        axes = panel.figure.subplots(nrows, ncols, sharex=True, squeeze=False)
        ylabel = dict(intensity_model.INTENSITY_SCALES)[result.params.scale]
        self._int_axes = {}
        for k, ax in enumerate(axes.ravel()):
            if k >= n:
                ax.set_visible(False)
                continue
            draw_intensity_panel(ax, result, k, legend=k == 0)
            self._int_axes[ax] = k
            col = k % ncols
            if col == 0:
                ax.set_ylabel(ylabel)
            if k + ncols >= n:  # lowest panel of its column
                ax.tick_params(labelbottom=True)
                ax.set_xlabel(f"Counts / {result.bintime * 1e3:g} ms")
        panel.figure.suptitle(
            f"Intensity histogram: {self.trace.signal.label}\nDouble-click a panel to "
            "open it in its own window (zoom, pan, own bin width).", fontsize="medium")
        panel.draw()

    def _draw_histogram(self) -> None:
        panel = self.hist_plot
        if self.preview_hist is None and not self.fits:
            return
        panel.clear()
        if not self.fits:
            ax = self._hist_ax = panel.figure.add_subplot()
            x, y, label = self.preview_hist
            ax.semilogy(x, np.where(y > 0, y, np.nan), ".", color="0.3", markersize=3,
                        label="Histogram")
            ax.set_title(label + self._shift_note())
            ax.set_xlabel("Time after the rising edge (ns)")
        else:
            ax, ax_res = panel.figure.subplots(2, 1, sharex=True, height_ratios=[3, 1])
            self._hist_ax = ax
            multi = len(self.fits) > 1
            for result in self.fits:
                self._plot_fit(ax, ax_res, result, multi)
            # Keep the log axis on the data; a fit tail must not squash it.
            counts = np.concatenate([np.asarray(r.histogram.y, dtype=float)
                                     for r in self.fits])
            positive = counts[counts > 0]
            if positive.size:
                ax.set_ylim(positive.min() * 0.5, positive.max() * 2.0)
            ax_res.axhline(0.0, color="k", linewidth=0.8)
            ax_res.set_ylabel("Residuals (σ)")
            ax_res.set_xlabel("Time after the rising edge (ns)")
            ax_res.grid(True, alpha=0.3)
            if multi:
                ax.set_title("Lifetime fits per ROI")
            else:
                fit = self.fit.fit
                taus = ", ".join(f"τ{i} = {t:.3g} ns"
                                 for i, t in enumerate(np.atleast_1d(fit["tau"]), 1))
                mean = model.mean_text(fit)
                if mean and np.size(fit["tau"]) > 1:
                    taus += f" | {mean}"
                elif mean:  # one exponential: the mean is τ1, shown with its error
                    taus = "τ1 = " + mean.split(" = ", 1)[1]
                comparison = self.fit.extra.get("bic_comparison")
                ax.set_title(f"{self.fit.histogram.label}: {taus}\n"
                             f"{model.quality_text(fit)}{self._shift_note()}",
                             pad=18 if comparison is not None else 6)
                if comparison is not None:
                    # Coloured third title line (a title has a single colour).
                    ax.annotate(comparison.text(), xy=(0.5, 1.0), xycoords="axes fraction",
                                xytext=(0, 4), textcoords="offset points", ha="center",
                                va="bottom", fontsize="small",
                                color=_VERDICT_COLOURS[comparison.colour])
        # The zero of every fit: the half-height point of the rise.
        ax.axvline(0.0, color="0.4", linestyle=":", linewidth=0.8, label="Rising edge (0 ns)")
        ax.set_ylabel("Counts")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize="small")
        panel.draw()
        self._install_span()

    def _shift_note(self) -> str:
        shift = self.trace.lifetime_shift_ns if self.trace is not None else 0.0
        return f" | lifetime axis shifted by {shift:.2f} ns" if shift else ""

    @staticmethod
    def _plot_fit(ax, ax_res, result: model.FitResult, multi: bool) -> None:
        fit = result.fit
        x = np.asarray(fit["shifted_histogram_x"], dtype=float)
        y = np.asarray(result.histogram.y, dtype=float)
        coloured = multi or result.roi_index is not None
        colour = roi_colour(result.roi_index) if coloured else "tab:red"
        name = f"ROI {result.roi_index + 1}" if result.roi_index is not None else ""
        ax.semilogy(x, np.where(y > 0, y, np.nan), ".", markersize=2 if multi else 3,
                    color=colour if multi else "0.3", alpha=0.5 if multi else 1.0,
                    label=None if multi else "Histogram")
        curve = np.asarray(fit["curve"], dtype=float)
        mean = model.mean_text(fit)
        comparison = result.extra.get("bic_comparison")
        bic = (f", BIC {comparison.short_text()}" if comparison is not None else "")
        label = (f"{name}: τ = " + ", ".join(f"{t:.3g}" for t in np.atleast_1d(fit["tau"]))
                 + " ns" + (f", {mean}" if mean and np.size(fit["tau"]) > 1 else "")
                 + f", {model.quality_text(fit)}{bic}") if multi else "Fit"
        # Bins before the rise are fitted points too: break the line at the rising edge.
        t_fit = np.asarray(fit["t_fit"], dtype=float)
        n_pre = int(fit.get("prerise_points", 0) or 0)

        def broken(values) -> np.ndarray:
            values = np.asarray(values, dtype=float)
            return np.insert(values, n_pre, np.nan) if n_pre else values

        ax.semilogy(broken(t_fit), broken(curve), "-", color=colour, linewidth=1.5,
                    label=label)
        if not multi and fit.get("reconvolution") and fit.get("irf_shifted") is not None:
            irf = np.asarray(fit["irf_shifted"], dtype=float)
            if np.max(irf) > 0 and np.max(y) > 0:
                scaled = irf / np.max(irf) * np.max(y)
                ax.semilogy(fit["irf_t_ns"], np.where(scaled > 0, scaled, np.nan), "--",
                            color="0.55", linewidth=1.0, label="IRF (shifted, scaled)")
        if not multi:
            ax.axvspan(t_fit[n_pre], t_fit[-1], color=colour, alpha=0.08,
                       label="Fit window")
            if n_pre:
                ax.axvspan(t_fit[0], t_fit[n_pre - 1], color=colour, alpha=0.08, hatch="//",
                           label="Before the rise (fitted)")
            # Bins not fully inside one laser period, left out of the fit.
            excluded = np.asarray(fit.get("excluded_ns", ()), dtype=float)
            step = float(np.median(np.diff(x))) if x.size > 1 else 0.0
            for k, (lo, hi) in enumerate(model.bin_runs(excluded, step)):
                ax.axvspan(lo, hi + step, facecolor="0.5", alpha=0.3, edgecolor="0.4",
                           linestyle=":", linewidth=1,
                           label=f"Seam bins, not fitted ({excluded.size})" if k == 0 else None)
        residuals = fit.get("quality", {}).get("weighted_residuals")
        if residuals is not None:
            ax_res.plot(broken(t_fit), broken(residuals), "-", color=colour, linewidth=0.7)

    def _install_span(self) -> None:
        """In manual fit mode, dragging on the histogram sets start/end."""
        if not hasattr(self, "hist_plot"):
            return
        self._span = None
        if (self._hist_ax not in self.hist_plot.figure.axes
                or self.fit_form.value("mode") != "manual"):
            return

        def on_select(lo: float, hi: float) -> None:
            if hi - lo <= 0:
                return
            self.fit_form.set_value("start", round(lo, 2))
            self.fit_form.set_value("end", round(hi, 2))

        self._span = SpanSelector(self._hist_ax, on_select, "horizontal", useblit=True,
                                  props={"alpha": 0.15, "facecolor": "tab:orange"},
                                  interactive=False, button=1)

    def _draw_lifetime(self) -> None:
        if self.lifetime is None:
            return
        signal = self.lifetime[0]
        panel = self.lt_plot
        panel.clear()
        ax = panel.figure.add_subplot()
        counts = signal.meta.get("counts")
        lt = self.lifetime[3]
        roi_index = signal.meta.get("roi_index")
        if roi_index is not None and len(roi_index) == len(signal):
            # all ROIs: one segment per ROI, so the time between ROIs stays empty
            segments = [(int(i), np.flatnonzero(roi_index == i))
                        for i in dict.fromkeys(np.asarray(roi_index).tolist())]
        else:
            segments = [(lt.roi, np.arange(len(signal)))]
        if counts is not None and len(counts) == len(signal):
            ax2 = ax.twinx()
            counts = np.asarray(counts, dtype=float)
            for _i, rows in segments:
                ax2.plot(signal.x[rows], counts[rows], color="0.75", linewidth=0.8, zorder=0)
            ax2.set_ylabel("Counts per bin", color="0.5")
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
        for i, rows in segments:
            colour = roi_colour(i) if i is not None else "tab:purple"
            ax.plot(signal.x[rows], signal.y[rows], ".", color=colour, markersize=3)
        ax.set_xlabel("Time (s)")
        kind = signal.meta.get("mean_lifetime", "intensity")
        ax.set_ylabel(f"Mean lifetime {model.MEAN_SYMBOLS.get(kind, '')} (ns)")
        n_ok = int(np.count_nonzero(np.isfinite(signal.y)))
        ax.set_title(f"{signal.label} ({n_ok} of {len(signal)} bins fitted)")
        ax.grid(True, alpha=0.3)
        panel.draw()

    def _map_title(self, entry: flid_model.FlidEntry, method: str) -> str:
        result = self.flid_result
        roi = entry.roi
        title = f"{result.entry_name(entry)}: {roi['x_min']:.0f}–{roi['x_max']:.0f} s"
        if len(entry.methods) > 1:
            title += f" – {flid_model.METHOD_NAMES[method]}"
        title += f"\n{entry.n_fitted} bins"
        if entry.bintime != result.trace.params.bintime:
            title += f" of {entry.bintime:g} s"
        return title

    def _draw_flids(self) -> None:
        result = self.flid_result
        panel = self.flid_plot
        self._flid_axes = {}
        if result is None or not result.entries:
            panel.show_message("None of the ROIs contained photons.")
            return
        panel.clear()
        fig_tt, fig_maps = panel.figure.subfigures(2, 1, height_ratios=[1, 2.2])
        ax_tt = fig_tt.subplots()
        s = result.trace.signal
        ax_tt.plot(s.x, s.y, color="k", linewidth=0.6)
        ax_tt.set_xlabel("Time (s)")
        ax_tt.set_ylabel(f"Counts / {result.trace.params.bintime * 1e3:g} ms")
        ax_tt.set_title(s.label)
        ax_tt.grid(True, alpha=0.3)

        items = [(entry, method) for entry in result.entries for method in entry.methods]
        n = len(items)
        ncols = min(n, 4)   # even, so the two maps of one ROI stay on one row
        nrows = int(np.ceil(n / ncols))
        images = [entry.images[method] for entry, method in items]
        share_x = len({img.meta["lifetime_range"] for img in images}) == 1
        share_y = len({img.meta["intensity_range"] for img in images}) == 1
        axes = np.atleast_1d(fig_maps.subplots(nrows, ncols, sharex=share_x, sharey=share_y,
                                               squeeze=False)).ravel()
        for entry in result.entries:
            name = result.entry_name(entry)
            colour = roi_colour(entry.index) if name.startswith("ROI") else "0.4"
            roi = entry.roi
            ax_tt.add_patch(Rectangle((roi["x_min"], roi["y_min"]),
                                      roi["x_max"] - roi["x_min"], roi["y_max"] - roi["y_min"],
                                      edgecolor=colour, facecolor=colour, alpha=0.25,
                                      linewidth=2))
        for k, (ax, (entry, method)) in enumerate(zip(axes, items)):
            name = result.entry_name(entry)
            colour = roi_colour(entry.index) if name.startswith("ROI") else "0.4"
            img = entry.images[method]
            extent = (*img.meta["lifetime_range"], *img.meta["intensity_range"])
            im = ax.imshow(img.data, extent=extent, origin="lower", aspect="auto",
                           cmap="viridis")
            ax.set_box_aspect(1)
            # An inset colour bar keeps the height of the square map.
            fig_maps.colorbar(im, cax=ax.inset_axes([1.04, 0.0, 0.05, 1.0]),
                              label=img.units["z"])
            ax.set_title(self._map_title(entry, method), color=colour, fontsize="medium")
            ax.set_xlabel(f"Lifetime ({img.units['x']})")
            if not share_y or k % ncols == 0:
                ax.set_ylabel(f"Counts / {entry.bintime * 1e3:g} ms")
            self._flid_axes[ax] = (entry, method)
        for ax in axes[n:]:
            ax.set_visible(False)
        fig_maps.suptitle("Double-click a map to open it in its own window "
                          "(zoom, pan, colour scale).", fontsize="small", color="0.4")
        panel.draw()

    def _flid_clicked(self, event) -> None:
        if event.dblclick and event.inaxes in getattr(self, "_flid_axes", {}):
            self.pop_out(*self._flid_axes[event.inaxes])
