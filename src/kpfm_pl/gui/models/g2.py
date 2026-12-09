"""Antibunching workflow: detector trace, region, second-order correlation (no Qt).

The correlation ``g2(τ)`` of two detectors (``PTU.g2``) works on T2 files
(time tags at the full timing resolution) and on T3 files with two detectors
(laser pulse number times the period plus the delay). The regions are
chosen on the trace of the two detectors (``PTU.detector_trace``), which
neither uses nor changes the detector selection and the cached time trace of
the *PL lifetime* tab, so both tabs can work on the same file.

A region is the whole time window, the on state (bins with at least a given
percentage of the maximum count of the window), an ROI drawn on the trace or
each ROI in turn (one correlogram per ROI, :func:`compute_each_roi`). ROIs of
the *PL lifetime* tab can be copied over with :func:`import_rois`, which
rescales their count ranges to the bin time of the detector trace.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from ...core import Signal
from ..export import ExportPayload, build_metadata
from .files import LoadedFile
from .ptu import format_uncertainty

__all__ = [
    "G2TraceParams",
    "G2Params",
    "G2Result",
    "G2MultiResult",
    "RoiSource",
    "import_rois",
    "unavailable_reason",
    "detector_options",
    "describe_g2_file",
    "compute_detector_trace",
    "region_options",
    "selection",
    "compute_g2",
    "compute_each_roi",
    "result_rows",
    "multi_result_rows",
    "g2_title",
    "multi_title",
    "trace_payload",
    "g2_payload",
    "multi_payload",
]

#: Regions besides the ROIs (``"roi:<n>"``, 1-based).
REGIONS = (("all", "Whole time window"), ("on", "On state"))
#: Offered once ROIs exist: one correlogram per ROI, overlaid.
EACH_ROI = ("each", "Each ROI (overlaid)")


@dataclass
class G2TraceParams:
    """The trace the region is chosen on: bin time and the two detectors."""

    bintime: float = 0.01
    channel_a: int = 1
    channel_b: int = 2

    def channels(self) -> tuple[int, int]:
        return (int(self.channel_a), int(self.channel_b))


@dataclass
class G2Params:
    """Region and correlation settings of ``PTU.g2`` (times in the GUI units).

    ``region`` is ``"all"``, ``"on"``, ``"roi"`` (then ``roi``, 0-based) or
    ``"each"`` (every ROI separately, see :func:`compute_each_roi`).
    ``tstart``/``tend`` (s, ``tend=None``: end of file) limit the time window
    of ``"all"`` and ``"on"``; ``on_percent`` is the on-state threshold in %
    of the largest count in that window. The lag settings are in ns; ``None``
    means automatic (see ``PTU.g2``).
    """

    region: str = "all"
    roi: int = 0
    on_percent: float = 60.0
    tstart: float = 0.0
    tend: float | None = None
    max_lag_ns: float | None = None
    lag_bin_ns: float | None = None
    period_ns: float | None = None
    delay_ns: float | None = None
    window_ns: float | None = None

    def validate(self) -> None:
        if self.region not in ("all", "on", "roi", "each"):
            raise ValueError(f"Unknown region {self.region!r}.")
        if not 0 < self.on_percent <= 100:
            raise ValueError("The on-state threshold must lie between 0 and 100 %.")
        if self.tend is not None and self.tend <= self.tstart:
            raise ValueError("The time window must end after it starts.")
        for name in ("max_lag_ns", "lag_bin_ns", "period_ns", "window_ns"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name.replace('_ns', '').replace('_', ' ')} must be "
                                 "positive.")

    def g2_kwargs(self) -> dict[str, Any]:
        """The lag settings as ``PTU.g2`` arguments (seconds)."""
        names = {"max_lag_ns": "max_lag", "lag_bin_ns": "lag_bin", "period_ns": "period",
                 "delay_ns": "delay", "window_ns": "window"}
        return {arg: getattr(self, key) * 1e-9 for key, arg in names.items()
                if getattr(self, key) is not None}


@dataclass
class G2Result:
    """One computed correlation with everything needed to plot and export it."""

    signal: Signal
    trace_params: G2TraceParams
    params: G2Params
    source: str
    region: dict[str, float | None]
    region_name: str
    rois: list[dict[str, float]] = field(default_factory=list)
    roi_index: int | None = None   # 0-based ROI of an "each ROI" computation


@dataclass
class G2MultiResult:
    """One correlation per ROI (``region="each"``), overlaid in the ROI colours.

    ``skipped`` lists ``(roi index, message)`` of ROIs without bins or photons.
    """

    results: list[G2Result]
    skipped: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class RoiSource:
    """ROIs of another trace (the *PL lifetime* tab) and what their counts mean.

    ``bintime`` and ``channels`` (the detectors summed in that trace) give the
    count range its meaning; ``centred`` marks a legacy trace built with
    ``laser_pulse=False``, whose time axis is not the file time.
    """

    rois: list[dict[str, float]]
    bintime: float
    channels: tuple[int, ...]
    centred: bool = False


def import_rois(source: RoiSource | None,
                target: G2TraceParams) -> tuple[list[dict[str, float]], list[str]]:
    """Copy ROIs of another trace onto the detector trace of ``target``.

    The time windows are kept (both traces use the file time). Counts per bin
    grow with the bin time, so the count ranges are multiplied by
    ``target.bintime / source.bintime``. Returns ``(rois, warnings)``; a
    warning says when the source trace sums other detectors than the two
    correlated ones, because the count ranges then select different bins.

    Raises ``ValueError`` if there is nothing to copy or the time axes differ.
    """
    if source is None or not source.rois:
        raise ValueError("The 'PL lifetime' tab has no ROIs to copy (draw them on its "
                         "time trace first).")
    if source.centred:
        raise ValueError("The 'PL lifetime' trace was built with 'Laser pulse' off: its "
                         "time axis is centred, not the file time, so its ROIs cannot be "
                         "copied.")
    factor = float(target.bintime) / float(source.bintime)
    rois = [{"x_min": float(r["x_min"]), "x_max": float(r["x_max"]),
             "y_min": float(r["y_min"]) * factor, "y_max": float(r["y_max"]) * factor}
            for r in source.rois]
    warnings = []
    pair = sorted(target.channels())
    if sorted(source.channels) != pair:
        names = " + ".join(map(str, sorted(source.channels))) or "–"
        warnings.append(
            f"The 'PL lifetime' trace counts detector(s) {names}, the antibunching trace "
            f"detectors {pair[0]} + {pair[1]}: the copied count ranges were rescaled to the "
            "bin time only and select other time bins. Check them on the trace.")
    return rois, warnings


def unavailable_reason(handle: LoadedFile | None) -> str | None:
    """Why ``g2`` cannot be computed for this file (``None`` if it can)."""
    if handle is None:
        return "Open a .ptu file to start."
    ptu = handle.reader
    if getattr(ptu, "is_cw", False):
        return "This continuous-wave file holds no photon records."
    if len(ptu.channels) < 2:
        return (f"This {ptu.measurement_mode} file holds photons of one detector only (channel "
                f"{', '.join(map(str, ptu.channels)) or '–'}); the correlation needs two.")
    return None


def detector_options(handle: LoadedFile | None) -> list[tuple[int, str]]:
    if handle is None or getattr(handle.reader, "is_cw", False):
        return [(1, "Detector 1"), (2, "Detector 2")]
    return [(int(c), f"Detector {c}") for c in handle.reader.channels]


def describe_g2_file(handle: LoadedFile) -> str:
    """One line on the file: device, detectors and the laser period, if known."""
    ptu = handle.reader
    text = (f"{ptu.device}, {ptu.measurement_mode} mode, detectors "
            f"{', '.join(map(str, ptu.channels)) or '–'}")
    if ptu.measurement_mode == "T2":
        if ptu.has_lifetime and np.isfinite(ptu.rep_time):
            text += f"; laser period {ptu.rep_time * 1e9:.6g} ns from the sync"
        else:
            text += ("; no laser sync: enter the laser period for the pulsed g2(0), "
                     "otherwise g2(0) of continuous excitation is computed")
    elif np.isfinite(ptu.rep_time):
        text += (f"; laser period {ptu.rep_time * 1e9:.6g} ns from the header, arrival "
                 f"times to {ptu.resolution * 1e12:.4g} ps (pulse × period + delay)")
    return text + "."


def compute_detector_trace(handle: LoadedFile, params: G2TraceParams) -> Signal:
    """Photons per time bin of the two detectors (``PTU.detector_trace``)."""
    with handle.lock:
        return handle.reader.detector_trace(params.bintime, params.channels())


def region_options(rois: Sequence[dict[str, float]]) -> list[tuple[str, str]]:
    options = [*REGIONS, *((f"roi:{i + 1}", f"ROI {i + 1}") for i in range(len(rois)))]
    return options + [EACH_ROI] if rois else options


def selection(params: G2Params, trace: Signal,
              rois: Sequence[dict[str, float]]) -> tuple[dict[str, float | None], str]:
    """``({x_min, x_max, y_min, y_max}, name)`` of the region for ``PTU.g2``."""
    if params.region == "each":
        raise ValueError("'Each ROI' has one region per ROI (use compute_each_roi).")
    if params.region == "roi":
        if not 0 <= params.roi < len(rois):
            raise ValueError(f"ROI {params.roi + 1} does not exist ({len(rois)} ROI(s) drawn).")
        roi = rois[params.roi]
        return ({key: float(roi[key]) for key in ("x_min", "x_max", "y_min", "y_max")},
                f"ROI {params.roi + 1}")
    bounds: dict[str, float | None] = {"x_min": float(params.tstart),
                                       "x_max": None if params.tend is None
                                       else float(params.tend),
                                       "y_min": None, "y_max": None}
    if params.region == "all":
        return bounds, "whole time window"
    x = np.asarray(trace.x, dtype=float)
    inside = (x + float(trace.meta["bintime"]) > params.tstart) & (
        x < (np.inf if params.tend is None else params.tend))
    counts = np.asarray(trace.y, dtype=float)[inside]
    if not counts.size or not np.max(counts) > 0:
        raise ValueError("The time window holds no photons.")
    bounds["y_min"] = params.on_percent / 100.0 * float(np.max(counts))
    return bounds, f"on state (≥ {params.on_percent:g} % of the maximum)"


def compute_g2(handle: LoadedFile, trace_params: G2TraceParams, params: G2Params,
               rois: Sequence[dict[str, float]] = (),
               progress: Callable[[int, int], Any] | None = None) -> G2Result:
    """Correlate the two detectors in the chosen region (``PTU.g2``)."""
    params.validate()
    if trace_params.channel_a == trace_params.channel_b:
        raise ValueError("Choose two different detectors.")
    with handle.lock:
        ptu = handle.reader
        trace = ptu.detector_trace(trace_params.bintime, trace_params.channels())
        bounds, name = selection(params, trace, rois)
        signal = ptu.g2(bintime=trace_params.bintime, channels=trace_params.channels(),
                        progress=progress, **bounds, **params.g2_kwargs())
    return G2Result(signal, trace_params, params, str(handle.path), bounds, name,
                    [dict(r) for r in rois])


def compute_each_roi(handle: LoadedFile, trace_params: G2TraceParams, params: G2Params,
                     rois: Sequence[dict[str, float]],
                     progress: Callable[[int, int], Any] | None = None) -> G2MultiResult:
    """One correlation per ROI with the same lag settings (``region="each"``).

    ROIs without time bins or photons are skipped and listed in ``skipped``.
    """
    if not rois:
        raise ValueError("Draw or copy ROIs first: 'Each ROI' has none to correlate.")
    results: list[G2Result] = []
    skipped: list[tuple[int, str]] = []
    steps = 1000
    for index in range(len(rois)):
        one = replace(params, region="roi", roi=index)
        step = None
        if progress is not None:
            def step(done: int, total: int, _k: int = index) -> Any:
                fraction = done / total if total else 1.0
                return progress(_k * steps + int(steps * fraction), len(rois) * steps)
        try:
            result = compute_g2(handle, trace_params, one, rois, step)
        except ValueError as exc:
            skipped.append((index, str(exc)))
            continue
        result.roi_index = index
        results.append(result)
    if not results:
        raise ValueError("None of the ROIs could be correlated: "
                         + "; ".join(f"ROI {i + 1}: {m}" for i, m in skipped))
    return G2MultiResult(results, skipped)


def _ns(value: float | None) -> str:
    return "–" if value is None else f"{value * 1e9:.4g} ns"


def result_rows(result: G2Result) -> list[tuple[str, str, str]]:
    """``(label, value, tooltip)`` rows of the results table."""
    meta = result.signal.meta
    a, b = meta["channels"]
    pulsed = meta["method"] == "pulsed"
    rows = [
        ("g2(0)", format_uncertainty(meta["g2_0"], meta["g2_0_err"]),
         "Pulsed: centre-peak area / mean side-peak area. Continuous: normalised g2 at the "
         "delay. 0: single-photon emitter, 1: uncorrelated light, 1 − 1/N for N equal "
         "emitters; < 0.5 proves a single emitter. ± Poisson error of the areas."),
        ("Method", "pulsed (peak areas)" if pulsed else "continuous (normalised g2)",
         "Pulsed when a laser period is known (from the sync or entered), otherwise "
         "continuous excitation."),
        ("Region", result.region_name, "Photons used: time bins of the detector trace."),
        ("Duration", f"{meta['duration']:.4g} s ({meta['selected_bins']} bins)",
         "Total length of the selected time bins."),
        (f"Photons {a} / {b}", f"{meta['photons'][a]} / {meta['photons'][b]}",
         "Photons of each detector in the region."),
        (f"Rate {a} / {b}", f"{meta['rates'][a]:.4g} / {meta['rates'][b]:.4g} /s",
         "Count rate of each detector in the region."),
    ]
    if pulsed:
        rows += [
            ("Centre peak", f"{meta['centre_area']:.0f}",
             "Coincidences within the window around the delay (same laser pulse)."),
            ("Side peaks", f"{meta['mean_side_area']:.1f} (mean of {meta['n_side_peaks']})",
             "Mean coincidences per side peak (photons of different pulses)."),
            ("Laser period", _ns(meta["period"]), "Spacing of the peaks."),
        ]
    delay = _ns(meta["delay"])
    if meta.get("delay_from"):
        delay += f" ({meta['delay_from']})"
    rows += [
        ("Delay", delay, "Lag of the centre peak (detector and cable delays). Automatic: "
                         "from the rising edges of the two detectors' decays when the file "
                         "has lifetimes (about 0 after the detector alignment), otherwise "
                         "from the peak comb."),
    ]
    if meta.get("detector_delays_ns"):
        shifted = ", ".join(f"{c}: {d:+.3f} ns" for c, d in meta["detector_delays_ns"].items()
                            if d)
        rows.append(("Detectors aligned", shifted,
                     "Delays corrected when the file was loaded (detector alignment of the "
                     "'PL lifetime' tab)."))
    rows += [
        ("Window", f"± {_ns(meta['window'])}", "Half-width of the area around each peak."),
        ("Lag bin", _ns(meta["lag_bin"]), "Width of one lag bin."),
        ("Max lag", _ns(meta["max_lag"]), "Largest lag of the correlogram."),
    ]
    return rows


def g2_title(result: G2Result) -> str:
    meta = result.signal.meta
    return (f"{result.signal.label}, {result.region_name}\n"
            f"g2(0) = {format_uncertainty(meta['g2_0'], meta['g2_0_err'])} ({meta['method']})")


def multi_result_rows(multi: G2MultiResult) -> list[tuple[str, list[str], str]]:
    """``(label, [value per ROI], tooltip)`` rows of the per-ROI results table.

    The region row is left out (the column titles name the ROIs); rows only
    some ROIs have show "–" for the others.
    """
    order: list[str] = []
    values: dict[str, dict[int, str]] = {}
    tips: dict[str, str] = {}
    for k, result in enumerate(multi.results):
        for label, value, tip in result_rows(result):
            if label == "Region":
                continue
            if label not in values:
                order.append(label)
                values[label], tips[label] = {}, tip
            values[label][k] = value
    return [(label, [values[label].get(k, "–") for k in range(len(multi.results))],
             tips[label]) for label in order]


def multi_title(multi: G2MultiResult) -> str:
    first = multi.results[0].signal
    method = first.meta["method"]
    return f"{first.label}, each ROI ({method})"


def trace_payload(handle: LoadedFile, trace: Signal, params: G2TraceParams) -> ExportPayload:
    metadata = build_metadata("PTU detector trace (antibunching tab)", sources=[handle.path],
                              parameters=asdict(params))
    return ExportPayload(metadata, signals=[trace],
                         default_name=f"{handle.stem}_detectors_trace")


def g2_payload(result: G2Result) -> ExportPayload:
    """Coincidences and normalised g2 against the lag in ns."""
    s = result.signal
    lag_ns = np.asarray(s.x, dtype=float) * 1e9
    coincidences = Signal(lag_ns, s.y, label="coincidences",
                          units={"x": "ns", "y": "counts"})
    normalised = Signal(lag_ns, s.meta["g2"], label="g2 normalised",
                        units={"x": "ns", "y": ""})
    meta = s.meta
    results = {key: meta[key] for key in ("g2_0", "g2_0_err", "method", "period", "delay",
                                          "window", "lag_bin", "max_lag", "photons",
                                          "rates", "duration", "selected_bins",
                                          "expected_per_bin")}
    for key in ("centre_area", "side_areas", "mean_side_area", "n_side_peaks"):
        if key in meta:
            results[key] = meta[key]
    metadata = build_metadata(
        "PTU second-order correlation g2 (antibunching)", sources=[result.source],
        parameters={"trace": asdict(result.trace_params), "g2": asdict(result.params),
                    "region": result.region, "region_name": result.region_name,
                    "rois": result.rois},
        results=results)
    a, b = meta["channels"]
    stem = s.label.split(" g2")[0]
    return ExportPayload(metadata, signals=[coincidences, normalised],
                         default_name=f"{stem}_g2_{a}x{b}")


def multi_payload(multi: G2MultiResult) -> ExportPayload:
    """All ROI correlograms in one CSV: coincidences and normalised g2 per ROI.

    The lag axes are identical (same lag settings), so the signals share the
    lag column. The results of every ROI are in the metadata under its name.
    """
    signals: list[Signal] = []
    results: dict[str, Any] = {}
    for result in multi.results:
        s, name = result.signal, result.region_name
        lag_ns = np.asarray(s.x, dtype=float) * 1e9
        signals += [Signal(lag_ns, s.y, label=f"{name} coincidences",
                           units={"x": "ns", "y": "counts"}),
                    Signal(lag_ns, s.meta["g2"], label=f"{name} g2 normalised",
                           units={"x": "ns", "y": ""})]
        meta = s.meta
        entry = {key: meta[key] for key in ("g2_0", "g2_0_err", "method", "period", "delay",
                                            "window", "photons", "rates", "duration",
                                            "selected_bins", "expected_per_bin")}
        for key in ("centre_area", "side_areas", "mean_side_area", "n_side_peaks"):
            if key in meta:
                entry[key] = meta[key]
        results[name] = {"roi": result.region, **entry}
    first = multi.results[0]
    meta = first.signal.meta
    metadata = build_metadata(
        "PTU second-order correlation g2 (antibunching), each ROI",
        sources=[first.source],
        parameters={"trace": asdict(first.trace_params), "g2": asdict(first.params),
                    "lag_bin": meta["lag_bin"], "max_lag": meta["max_lag"],
                    "rois": first.rois,
                    "skipped": {f"ROI {i + 1}": m for i, m in multi.skipped}},
        results=results)
    a, b = meta["channels"]
    stem = first.signal.label.split(" g2")[0]
    return ExportPayload(metadata, signals=signals, default_name=f"{stem}_g2_{a}x{b}_rois")
