"""Intensity histogram of the PL time trace (no Qt).

The intensity histogram counts how often each count level occurs in the time
trace: the time bins of the displayed trace are sorted by their number of
photons. A blinking emitter shows one peak per intensity state (e.g. an "off"
peak near the dark counts and an "on" peak), an ensemble a single broad peak.

Everything here works on the time trace the *PL lifetime* tab already shows
(:class:`~kpfm_pl.gui.models.ptu.TraceResult`), so it needs no new pass over
the photons and also works for T2 files without laser pulses. The histogram
therefore always uses the bin time of that trace.

An ROI selects time bins with the same rule as the lifetime fit, lifetime
trace and FLIDs (:func:`~kpfm_pl.gui.models.ptu.roi_mask`): inside the box's
time window *and* its count range. Time bins shorter than the bin time (the
last bin of the file) hold fewer photons on average and are left out.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from ..export import ExportPayload, build_metadata
from .ptu import StateParams, TraceResult, roi_mask

__all__ = [
    "INTENSITY_SCALES",
    "AUTO_BINS",
    "IntensityParams",
    "IntensityHistogram",
    "IntensityResult",
    "auto_width",
    "full_bins",
    "state_thresholds",
    "compute_intensity",
    "single_region",
    "stats_text",
    "intensity_payload",
]

INTENSITY_SCALES = (("fraction", "Fraction of time bins"),
                    ("number", "Number of time bins"))

#: The automatic histogram bin width aims at about this many histogram bins.
AUTO_BINS = 100


@dataclass
class IntensityParams:
    """Settings of the intensity histogram.

    ``width`` is the histogram bin width in counts per time bin (``None``:
    automatic, see :func:`auto_width`). ``scale`` is ``"fraction"`` (each
    histogram sums to 1, so ROIs of different length compare) or
    ``"number"`` (number of time bins). ``window`` also shows the histogram
    of the whole time window when ROIs exist.
    """

    width: float | None = None
    scale: str = "fraction"
    log: bool = False
    window: bool = True


@dataclass
class IntensityHistogram:
    """Histogram of one region (the whole window or one ROI).

    ``counts`` are the photon counts of the time bins used, ``occurrences``
    the number of those time bins per histogram bin.
    """

    name: str
    roi: int | None             # 0-based ROI index, None for the whole window
    counts: np.ndarray
    occurrences: np.ndarray

    @property
    def n_bins(self) -> int:
        return int(len(self.counts))

    @property
    def mean(self) -> float:
        return float(np.mean(self.counts)) if len(self.counts) else math.nan

    @property
    def std(self) -> float:
        return float(np.std(self.counts)) if len(self.counts) else math.nan

    def values(self, scale: str) -> np.ndarray:
        """Bar heights: fraction or number of time bins."""
        occ = np.asarray(self.occurrences, dtype=float)
        if scale == "fraction":
            return occ / self.n_bins if self.n_bins else occ
        return occ


@dataclass
class IntensityResult:
    """All histograms on shared ``edges`` (counts per time bin)."""

    edges: np.ndarray
    width: float
    bintime: float
    histograms: list[IntensityHistogram]
    params: IntensityParams
    skipped: int = 0                 # time bins shorter than the bin time
    thresholds: dict[str, float] = field(default_factory=dict)

    @property
    def centres(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])


def full_bins(trace: TraceResult) -> np.ndarray:
    """Mask of the time bins that last the whole bin time."""
    s = trace.signal
    bintime = float(trace.params.bintime)
    durations = np.asarray(s.meta.get("bin_durations", np.full(len(s), bintime)),
                           dtype=float)
    if durations.shape != np.shape(s.y):
        return np.ones(len(s), dtype=bool)
    return durations >= bintime * (1.0 - 1e-9)


def auto_width(counts: np.ndarray, n_bins: int = AUTO_BINS) -> float:
    """Whole-number histogram bin width giving at most about ``n_bins`` bins.

    Counts per time bin are integers, so the width is a whole number (at
    least 1); a fractional width would put a different number of count levels
    into neighbouring histogram bins and make the histogram jagged.
    """
    counts = np.asarray(counts, dtype=float)
    if not len(counts):
        return 1.0
    span = float(np.ceil(np.max(counts)) - np.floor(np.min(counts))) + 1.0
    return float(max(1, math.ceil(span / max(int(n_bins), 1))))


def _edges(counts: np.ndarray, width: float) -> np.ndarray:
    """Edges of width ``width`` that centre the integer count levels when width is 1."""
    if not len(counts):
        return np.array([-0.5, -0.5 + width])
    lo = float(np.floor(np.min(counts))) - 0.5
    hi = float(np.max(counts))
    n = max(1, int(math.floor((hi - lo) / width)) + 1)
    return lo + width * np.arange(n + 1)


def state_thresholds(trace: TraceResult, states: StateParams | None) -> dict[str, float]:
    """The on/off thresholds drawn on the time trace, in counts per time bin.

    Same values as the dotted lines of the *Time trace & ROIs* plot; empty
    when the states use every bin (on = 100 %, off = 0 %).
    """
    y = np.asarray(trace.signal.y, dtype=float)
    if states is None or not len(y) or (states.off == 0 and states.on == 1):
        return {}
    top = float(np.max(y))
    out = {"on": float(int(states.on * top))}
    if states.off > 0:
        out["off"] = float(int(states.off * top))
    return out


def compute_intensity(trace: TraceResult, rois: Sequence[dict[str, float]] = (),
                      params: IntensityParams | None = None,
                      states: StateParams | None = None) -> IntensityResult:
    """Intensity histograms of the whole window and of every ROI.

    Without ROIs only the whole time window is shown; with ROIs one histogram
    per ROI (in ROI order), preceded by the whole window if ``params.window``.
    All histograms share the same edges, so they can be compared bin by bin.
    """
    params = params or IntensityParams()
    s = trace.signal
    y = np.asarray(s.y, dtype=float)
    full = full_bins(trace)
    histograms: list[tuple[str, int | None, np.ndarray]] = []
    if not rois or params.window:
        histograms.append(("Whole time window", None, y[full]))
    for i, roi in enumerate(rois):
        mask = roi_mask(s, [roi]) & full
        histograms.append((f"ROI {i + 1}", i, y[mask]))
    pooled = np.concatenate([c for _, _, c in histograms]) if histograms else y[full]
    width = float(params.width) if params.width else auto_width(pooled)
    edges = _edges(pooled, width)
    result = [IntensityHistogram(name, roi, counts,
                                 np.histogram(counts, bins=edges)[0].astype(np.int64))
              for name, roi, counts in histograms]
    return IntensityResult(edges=edges, width=width, bintime=float(trace.params.bintime),
                           histograms=result, params=params,
                           skipped=int(np.count_nonzero(~full)),
                           thresholds=state_thresholds(trace, states))


def single_region(result: IntensityResult, index: int,
                  params: IntensityParams | None = None) -> IntensityResult:
    """The histogram ``result.histograms[index]`` alone, binned with ``params``.

    Used by the pop-out window: an automatic width (``params.width`` ``None``)
    is chosen for this region's counts only, so a dim ROI gets fine bins even
    when the shared panels need wide ones.
    """
    hist = result.histograms[index]
    params = params or result.params
    counts = np.asarray(hist.counts, dtype=float)
    width = float(params.width) if params.width else auto_width(counts)
    edges = _edges(counts, width)
    single = IntensityHistogram(hist.name, hist.roi, counts,
                                np.histogram(counts, bins=edges)[0].astype(np.int64))
    return IntensityResult(edges=edges, width=width, bintime=result.bintime,
                           histograms=[single], params=params, skipped=result.skipped,
                           thresholds=dict(result.thresholds))


def stats_text(hist: IntensityHistogram) -> str:
    """Name, then ``mean, std (counts), N time bins`` for the title of one panel."""
    if not hist.n_bins:
        return f"{hist.name}\nno time bins"
    return (f"{hist.name}\nmean {hist.mean:.4g}, std {hist.std:.3g} counts, "
            f"N = {hist.n_bins}")


def _column(hist: IntensityHistogram) -> str:
    return "window" if hist.roi is None else f"roi{hist.roi + 1}"


def intensity_payload(result: IntensityResult, trace: TraceResult,
                      rois: Sequence[dict[str, float]] = ()) -> ExportPayload:
    """CSV table: one row per histogram bin, number and fraction per region."""
    edges = result.edges
    rows = []
    for k in range(len(edges) - 1):
        row = {"counts_low": float(edges[k]), "counts_high": float(edges[k + 1]),
               "counts_centre": float(result.centres[k])}
        for hist in result.histograms:
            key = _column(hist)
            row[f"{key}_n_bins"] = int(hist.occurrences[k])
            row[f"{key}_fraction"] = float(hist.values("fraction")[k])
        rows.append(row)
    regions = []
    for hist in result.histograms:
        entry = {"name": hist.name, "column": _column(hist), "n_time_bins": hist.n_bins,
                 "mean_counts": hist.mean, "std_counts": hist.std}
        if hist.roi is not None and hist.roi < len(rois):
            entry["roi"] = dict(rois[hist.roi])
        regions.append(entry)
    parameters = {"time_trace": asdict(trace.params),
                  "intensity_histogram": asdict(result.params),
                  "histogram_bin_width_counts": result.width,
                  "bintime_s": result.bintime}
    meta = build_metadata(
        "PTU intensity histogram", sources=[trace.source], parameters=parameters,
        results={"regions": regions, "incomplete_time_bins_left_out": result.skipped,
                 "state_thresholds_counts": dict(result.thresholds)},
        note=("Counts per time bin of the displayed time trace "
              f"(bin time {result.bintime:g} s). A time bin belongs to an ROI when it "
              "overlaps the ROI's time window and its counts lie in the ROI's count "
              "range. Time bins shorter than the bin time are left out. "
              "'_n_bins': number of time bins, '_fraction': fraction of the region's "
              "time bins."),
    )
    stem = trace.signal.label.replace(" time trace", "").replace(" ", "_")
    return ExportPayload(meta, table=rows, default_name=f"{stem}_intensity_histogram")
