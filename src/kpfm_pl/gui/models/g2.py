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

A microtime gate (``G2Params.gate``) correlates only the photons that arrive
in a time window after the rising edge of the decay; a gate scan
(:func:`compute_gate_scan`, ``PTU.g2_gate_scan``) slides a narrow gate along
the decay and gives ``g2(0)`` against the gate position, per region.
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
    "G2ScanParams",
    "G2ScanResult",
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
    "compute_gate_scan",
    "result_rows",
    "multi_result_rows",
    "g2_title",
    "multi_title",
    "trace_payload",
    "g2_payload",
    "multi_payload",
    "gate_text",
    "scan_rows",
    "scan_title",
    "scan_payload",
    "decay_payload",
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
    means automatic (see ``PTU.g2``). With ``gate`` only photons arriving
    ``gate_start_ns`` to ``gate_end_ns`` after the rising edge of the decay
    are correlated (``PTU.g2(gate=...)``).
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
    gate: bool = False
    gate_start_ns: float = -0.5
    gate_end_ns: float = 2.0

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
        if self.gate and not self.gate_end_ns > self.gate_start_ns:
            raise ValueError("The microtime gate must end after it starts.")

    def g2_kwargs(self) -> dict[str, Any]:
        """The lag settings (and the gate) as ``PTU.g2`` arguments (seconds)."""
        names = {"max_lag_ns": "max_lag", "lag_bin_ns": "lag_bin", "period_ns": "period",
                 "delay_ns": "delay", "window_ns": "window"}
        kwargs = {arg: getattr(self, key) * 1e-9 for key, arg in names.items()
                  if getattr(self, key) is not None}
        if self.gate:
            kwargs["gate"] = (self.gate_start_ns * 1e-9, self.gate_end_ns * 1e-9)
        return kwargs

    def scan_kwargs(self) -> dict[str, Any]:
        """The lag settings as ``PTU.g2_gate_scan`` arguments (no period, no gate)."""
        kwargs = self.g2_kwargs()
        kwargs.pop("period", None)
        kwargs.pop("gate", None)
        return kwargs


@dataclass
class G2ScanParams:
    """Gates of a gate scan (``PTU.g2_gate_scan``), in ns after the rising edge.

    ``step_ns=None``: gates side by side (step = width); ``stop_ns=None``:
    one laser period after ``start_ns``.
    """

    width_ns: float = 1.0
    step_ns: float | None = None
    start_ns: float = -1.0
    stop_ns: float | None = None

    def validate(self) -> None:
        if not self.width_ns > 0:
            raise ValueError("The gate width must be positive.")
        if self.step_ns is not None and not self.step_ns > 0:
            raise ValueError("The gate step must be positive.")
        if self.stop_ns is not None and not self.stop_ns >= self.start_ns + self.width_ns:
            raise ValueError("The scan must end at least one gate width after it starts.")

    def kwargs(self) -> dict[str, Any]:
        out: dict[str, Any] = {"width": self.width_ns * 1e-9, "start": self.start_ns * 1e-9}
        if self.step_ns is not None:
            out["step"] = self.step_ns * 1e-9
        if self.stop_ns is not None:
            out["stop"] = self.stop_ns * 1e-9
        return out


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
class G2ScanResult:
    """A gate scan of one region or of each ROI.

    Every entry of ``results`` holds the ``PTU.g2_gate_scan`` signal
    (``g2(0)`` against the gate centre) of one region; ``skipped`` as in
    :class:`G2MultiResult`.
    """

    results: list[G2Result]
    scan: G2ScanParams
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
    results, skipped = _per_roi(
        params, rois, progress,
        lambda one, step: compute_g2(handle, trace_params, one, rois, step))
    return G2MultiResult(results, skipped)


def _per_roi(params: G2Params, rois: Sequence[dict[str, float]],
             progress: Callable[[int, int], Any] | None,
             compute: Callable[[G2Params, Callable | None], G2Result],
             ) -> tuple[list[G2Result], list[tuple[int, str]]]:
    """``compute`` for every ROI in turn, with one progress over all of them."""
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
            result = compute(one, step)
        except ValueError as exc:
            skipped.append((index, str(exc)))
            continue
        result.roi_index = index
        results.append(result)
    if not results:
        raise ValueError("None of the ROIs could be correlated: "
                         + "; ".join(f"ROI {i + 1}: {m}" for i, m in skipped))
    return results, skipped


def compute_gate_scan(handle: LoadedFile, trace_params: G2TraceParams, params: G2Params,
                      scan: G2ScanParams, rois: Sequence[dict[str, float]] = (),
                      progress: Callable[[int, int], Any] | None = None) -> G2ScanResult:
    """``g2(0)`` against the position of a sliding microtime gate (``PTU.g2_gate_scan``).

    Uses the region and the lag settings of ``params`` (not its period, which
    is the file's, nor its gate); ``region="each"`` scans every ROI.
    """
    params.validate()
    scan.validate()
    if trace_params.channel_a == trace_params.channel_b:
        raise ValueError("Choose two different detectors.")

    def one(region: G2Params, step: Callable | None) -> G2Result:
        with handle.lock:
            ptu = handle.reader
            trace = ptu.detector_trace(trace_params.bintime, trace_params.channels())
            bounds, name = selection(region, trace, rois)
            signal = ptu.g2_gate_scan(bintime=trace_params.bintime,
                                      channels=trace_params.channels(), progress=step,
                                      **bounds, **region.scan_kwargs(), **scan.kwargs())
        return G2Result(signal, trace_params, region, str(handle.path), bounds, name,
                        [dict(r) for r in rois])

    if params.region == "each":
        results, skipped = _per_roi(params, rois, progress, one)
        return G2ScanResult(results, scan, skipped)
    return G2ScanResult([one(params, progress)], scan)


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
    if meta.get("gate") is not None:
        rows += [
            ("Gate", gate_text(meta["gate"]),
             "Only photons arriving in this window after the rising edge of the decay "
             "(half-height point of the rise) were correlated, on both detectors."),
            ("Gated photons", " / ".join(
                f"{meta['photons'][c] / max(meta['photons_ungated'][c], 1):.1%}"
                for c in (a, b)),
             "Share of the region's photons of each detector inside the gate."),
            ("Rising edge", f"{meta['gate_edge'] * 1e9:.4g} ns after the pulse",
             "Zero of the gate: half-height point of the rise of the summed decay of the "
             "two detectors (whole file)."),
        ]
    rows += [
        ("Window", f"± {_ns(meta['window'])}", "Half-width of the area around each peak. "
                   "With a gate the automatic window is the gate width plus |delay| and "
                   "two lag bins (every pair of the gate, little background)."),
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
    for key in ("centre_area", "side_areas", "mean_side_area", "n_side_peaks", "gate",
                "gate_edge", "photons_ungated"):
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
        for key in ("centre_area", "side_areas", "mean_side_area", "n_side_peaks", "gate",
                    "gate_edge", "photons_ungated"):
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


def gate_text(gate: Sequence[float] | None) -> str:
    """``"-0.5 to 2 ns after the rise"`` (``"–"`` without a gate)."""
    if gate is None:
        return "–"
    return f"{gate[0] * 1e9:.4g} to {gate[1] * 1e9:.4g} ns after the rise"


def scan_rows(scan: G2ScanResult) -> list[tuple[str, list[str], str]]:
    """``(gate, [g2(0) per region], tooltip)``: one row per gate of a gate scan."""
    first = scan.results[0].signal.meta
    rows = []
    for k, (lo, hi) in enumerate(zip(first["gate_starts"], first["gate_ends"])):
        values = [format_uncertainty(float(r.signal.y[k]), float(r.signal.meta["g2_0_err"][k]))
                  for r in scan.results]
        photons = " / ".join(str(int(first["photons"][c][k])) for c in first["channels"])
        rows.append((f"{lo * 1e9:.4g} … {hi * 1e9:.4g} ns", values,
                     f"g2(0) of the photons {lo * 1e9:.4g} to {hi * 1e9:.4g} ns after the "
                     f"rising edge ({photons} photons of detectors "
                     f"{' / '.join(map(str, first['channels']))} in "
                     f"{scan.results[0].region_name}). – : empty side peaks."))
    return rows


def scan_title(scan: G2ScanResult) -> str:
    meta = scan.results[0].signal.meta
    label = scan.results[0].signal.label
    regions = (scan.results[0].region_name if len(scan.results) == 1
               else f"{len(scan.results)} ROIs")
    return (f"{label}, {regions}\ngates of {meta['width'] * 1e9:.4g} ns, peak window "
            f"± {meta['window'] * 1e9:.3g} ns")


def scan_payload(scan: G2ScanResult) -> ExportPayload:
    """g2(0), its error and the gated photons against the gate centre (ns), per region."""
    signals: list[Signal] = []
    results: dict[str, Any] = {}
    for result in scan.results:
        s, meta, name = result.signal, result.signal.meta, result.region_name
        x = np.asarray(s.x, dtype=float) * 1e9
        signals += [Signal(x, s.y, label=f"{name} g2(0)", units={"x": "ns", "y": ""}),
                    Signal(x, meta["g2_0_err"], label=f"{name} g2(0) error",
                           units={"x": "ns", "y": ""})]
        for c in meta["channels"]:
            signals.append(Signal(x, np.asarray(meta["photons"][c], dtype=float),
                                  label=f"{name} photons {c}", units={"x": "ns", "y": "counts"}))
        results[name] = {"roi": result.region, "delay": meta["delay"],
                         "delay_from": meta["delay_from"], "gate_edge": meta["gate_edge"],
                         "photons_ungated": meta["photons_ungated"],
                         "duration": meta["duration"], "selected_bins": meta["selected_bins"]}
    first = scan.results[0]
    meta = first.signal.meta
    metadata = build_metadata(
        "PTU g2(0) against a sliding microtime gate (antibunching)", sources=[first.source],
        parameters={"trace": asdict(first.trace_params), "g2": asdict(first.params),
                    "scan": asdict(scan.scan), "width": meta["width"], "step": meta["step"],
                    "window": meta["window"], "lag_bin": meta["lag_bin"],
                    "max_lag": meta["max_lag"], "period": meta["period"],
                    "rois": first.rois,
                    "skipped": {f"ROI {i + 1}": m for i, m in scan.skipped}},
        results=results)
    a, b = meta["channels"]
    stem = first.signal.label.split(" g2")[0]
    return ExportPayload(metadata, signals=signals,
                         default_name=f"{stem}_g2_{a}x{b}_gate_scan")


def decay_payload(results: Sequence[G2Result]) -> ExportPayload | None:
    """The decays of the regions (before the gate) against the time after the edge (ns).

    ``None`` when no result carries a decay (no gate).
    """
    signals = []
    for result in results:
        decay = result.signal.meta.get("decay")
        if decay is not None:
            signals.append(Signal(np.asarray(decay["x"]) * 1e9, decay["y"],
                                  label=f"{result.region_name} decay",
                                  units={"x": "ns", "y": "counts"}))
    if not signals:
        return None
    first = results[0]
    meta = first.signal.meta
    metadata = build_metadata(
        "PTU decay of the correlated photons and microtime gate (antibunching)",
        sources=[first.source],
        parameters={"g2": asdict(first.params), "gate": meta.get("gate"),
                    "gate_edge": meta.get("gate_edge"), "rois": first.rois})
    a, b = meta["channels"]
    stem = first.signal.label.split(" g2")[0]
    return ExportPayload(metadata, signals=signals, default_name=f"{stem}_decay_{a}x{b}_gate")
