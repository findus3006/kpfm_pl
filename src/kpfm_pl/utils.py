"""Reusable, dependency-light signal-processing utilities.

These functions are pure (no I/O, no plotting) so they are easy to test and to
reuse across the loaders and the :class:`~kpfm_pl.match.Match` class.
"""

from __future__ import annotations

import warnings
from typing import TypedDict

import numpy as np
from scipy import ndimage

__all__ = [
    "TriggerPoint",
    "feature_scale",
    "smooth",
    "derivative",
    "resample",
    "bin_average",
    "left_bound_fraction",
    "fit_window_mask",
    "prerise_mask",
    "lifetime_from_truncated_mean",
    "linear_line_level",
    "set_zero",
    "downsample_sum",
    "image_shift",
    "nearest_index",
    "trigger_points",
    "photon_correlation",
    "rising_edge_position",
    "decay_zero",
    "peak_delay",
    "pulsed_g2_zero",
]


class TriggerPoint(TypedDict):
    """One trigger location on a signal axis.

    A single trigger is one such point; a collection of triggers is a plain,
    chronological ``list[TriggerPoint]``.
    """

    index: int
    time: float


def feature_scale(y: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Min-max scale ``y`` to the ``[0, 1]`` range.

    When ``mask`` is given, the min/max are computed over ``y[mask]`` (falling
    back to the full array if the mask is empty) but the map still applies to
    all of ``y``. Robust against constant input (returns zeros instead of NaNs).
    """
    y = np.asarray(y, dtype=float)
    sub = y[mask] if mask is not None and np.any(mask) else y
    lo = float(np.min(sub))
    span = float(np.max(sub) - lo)
    if span == 0 or not np.isfinite(span):
        return np.zeros_like(y)
    return (y - lo) / span


def smooth(y: np.ndarray, window: int = 1, method: str = "moving_average") -> np.ndarray:
    """Smooth a 1-D signal.

    Parameters
    ----------
    y :
        Input signal.
    window :
        Window size (moving average) or sigma (gaussian). ``<= 1`` is a no-op
        for the moving average and ``<= 0`` for the gaussian.
    method :
        ``"moving_average"`` (default) or ``"gaussian"``.
    """
    y = np.asarray(y, dtype=float)
    if method == "moving_average":
        if window <= 1:
            return y
        return ndimage.uniform_filter1d(y, size=int(window), mode="nearest")
    if method == "gaussian":
        if window <= 0:
            return y
        return ndimage.gaussian_filter1d(y, sigma=window)
    raise ValueError(f"Unknown smoothing method: {method!r}")


def derivative(x: np.ndarray, y: np.ndarray, smoothing: int = 1) -> np.ndarray:
    """Numerical derivative ``dy/dx`` using central differences.

    An optional moving-average ``smoothing`` is applied to the result.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dydx = np.gradient(y, x)
    return smooth(dydx, smoothing)


def resample(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    left: float = np.nan,
    right: float = np.nan,
) -> np.ndarray:
    """Linearly interpolate ``(x, y)`` onto a new ``x_new`` grid.

    Values outside the original range default to NaN so they are easy to mask.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    return np.interp(np.asarray(x_new, dtype=float), x[order], y[order], left=left, right=right)


def bin_average(
    x: np.ndarray, y: np.ndarray, bin_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``x`` and ``y`` in consecutive bins of ``bin_size`` samples.

    The final, partially filled bin is averaged over the samples it contains
    (NaN-padded) so trailing data does not bias the mean.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if bin_size <= 1:
        return x, y
    n_bins = int(np.ceil(len(y) / bin_size))
    pad = n_bins * bin_size - len(y)
    xb = np.nanmean(np.pad(x, (0, pad), constant_values=np.nan).reshape(n_bins, bin_size), axis=1)
    yb = np.nanmean(np.pad(y, (0, pad), constant_values=np.nan).reshape(n_bins, bin_size), axis=1)
    return xb, yb


def left_bound_fraction(y: np.ndarray, fraction: float = 0.95, smoothing: float = 2) -> int:
    """Index where the (smoothed) decay has fallen to ``fraction`` of its maximum.

    The first sample at or after the maximum of the smoothed curve that is at
    most ``fraction`` times that maximum, i.e. on the falling edge. A tail fit
    started there leaves out the rising edge and the top of the peak, which
    are shaped by the instrument response rather than by the decay. Returns
    the index of the maximum when the curve never falls that far.
    """
    y = np.asarray(y, dtype=float)
    if smoothing > 0:
        y = ndimage.gaussian_filter1d(y, sigma=smoothing)
    peak = int(np.argmax(y))
    below = np.flatnonzero(y[peak:] <= fraction * y[peak])
    return peak + int(below[0]) if below.size else peak


def fit_window_mask(
    t_shifted: np.ndarray,
    y: np.ndarray,
    mode: str = "fraction",
    *,
    fraction: float = 0.95,
    smoothing: float = 2.0,
    start: float = 1.0,
    end: float | None = None,
) -> np.ndarray:
    """Boolean mask selecting the fit window of a decay curve.

    Shared by the lifetime fit and the FLID map so both pick their fit window
    identically. ``t_shifted`` is the time axis with its zero at the rising
    edge of the decay (see :func:`decay_zero`); ``y`` is the curve used to
    locate the left bound.

    ``mode``:

    * ``"fraction"`` -- start where the falling edge has dropped to
      ``fraction`` of the (``smoothing``-blurred) maximum (see
      :func:`left_bound_fraction`). Depends on the shape of the peak, so on
      a flat, noisy top it moves from one histogram to the next.
    * ``"manual"`` -- keep ``start <= t_shifted <= end`` (``end=None`` uses the
      latest time). The default ``start`` of 1 time unit (1 ns on a
      nanosecond axis) starts the window the same time after the rise in
      every histogram.
    """
    t_shifted = np.asarray(t_shifted, dtype=float)
    y = np.asarray(y, dtype=float)
    if mode == "fraction":
        lb = left_bound_fraction(y, fraction, smoothing)
        return t_shifted >= t_shifted[lb]
    if mode == "manual":
        # The latest time, not the last bin: a folded axis need not be sorted.
        end = np.max(t_shifted) if end is None else end
        return (t_shifted >= start) & (t_shifted <= end)
    if mode == "inflection":
        raise ValueError("The 'inflection' fit-start mode was removed in version 1.24.0 "
                         "(it failed on decays with a high floor); use 'fraction' or "
                         "'manual'.")
    raise ValueError(f"Unknown mode: {mode!r}")


def prerise_mask(t_shifted: np.ndarray, gap: float = 2.0) -> np.ndarray:
    """Boolean mask of the bins before the rising edge of a decay curve.

    With periodic excitation these bins hold the tail of the previous laser
    pulse (plus the constant background): a bin at ``t < 0`` continues the
    decay at ``t + period``. Fitting them together with the tail extends the
    observed decay to the whole period.

    Parameters
    ----------
    t_shifted :
        Time axis with its zero at the rising edge (as for
        :func:`fit_window_mask`).
    gap :
        The region ends ``gap`` before the rising edge (same unit as
        ``t_shifted``), which keeps the rise itself out. Must be finite and
        ``>= 0``.

    Returns
    -------
    ndarray of bool
        ``t_shifted < -gap``.
    """
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("gap must be a finite, non-negative number.")
    return np.asarray(t_shifted, dtype=float) < -float(gap)


def lifetime_from_truncated_mean(mean: np.ndarray | float, window: np.ndarray | float,
                                 ) -> np.ndarray | float:
    """Lifetime of a single exponential from its mean delay inside a finite window.

    Photons of a decay ``exp(-t/tau)`` observed only for ``0 <= t < T`` have
    the mean delay ``tau - T / (exp(T/tau) - 1)``: the late photons are cut
    off, so the mean is shorter than ``tau`` (by < 0.1 % for ``tau < T/7``,
    about 3 % at ``tau = T/5`` and 22 % at ``tau = T/2.5``). It grows
    monotonically from 0 to ``T/2``, so it is inverted here by bisection.

    Parameters
    ----------
    mean :
        Mean delay(s) after the window start (same unit as ``window``).
    window :
        Window length(s) ``T``.

    Returns
    -------
    float or ndarray
        ``tau``; ``NaN`` where ``mean`` is not inside ``(0, T/2)`` (e.g. a
        background-dominated bin) or not finite.
    """
    scalar = np.ndim(mean) == 0 and np.ndim(window) == 0
    mean, window = np.broadcast_arrays(np.asarray(mean, dtype=float),
                                       np.asarray(window, dtype=float))
    out = np.full(mean.shape, np.nan)
    ok = (np.isfinite(mean) & np.isfinite(window) & (window > 0)
          & (mean > 0) & (mean < window / 2))
    m, t = mean[ok], window[ok]

    def truncated_mean(tau: np.ndarray) -> np.ndarray:
        x = t / tau
        with np.errstate(over="ignore"):
            return tau * (1.0 - x / np.expm1(x))

    # tau >= mean always; for large tau the mean approaches T/2 - T^2/(12 tau).
    lo = np.log(m)
    hi = np.log(np.maximum(4 * t ** 2 / (12 * (t / 2 - m)), 4 * m))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        below = truncated_mean(np.exp(mid)) < m
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    out[ok] = np.exp(0.5 * (lo + hi))
    return float(out) if scalar else out


def linear_line_level(data: np.ndarray, axis: int = 1) -> np.ndarray:
    """Remove a best-fit line from each row (``axis=1``) or column (``axis=0``).

    A common first step when flattening AFM height images.
    """
    data = np.asarray(data, dtype=float)
    leveled = np.empty_like(data)
    if axis == 1:
        x = np.arange(data.shape[1])
        for i in range(data.shape[0]):
            leveled[i, :] = data[i, :] - np.polyval(np.polyfit(x, data[i, :], 1), x)
    elif axis == 0:
        x = np.arange(data.shape[0])
        for j in range(data.shape[1]):
            leveled[:, j] = data[:, j] - np.polyval(np.polyfit(x, data[:, j], 1), x)
    else:
        raise ValueError("axis must be 0 (columns) or 1 (rows)")
    return leveled


def set_zero(data: np.ndarray) -> np.ndarray:
    """Shift ``data`` so its minimum sits at zero."""
    data = np.asarray(data, dtype=float)
    return np.abs(data - data.min())


def downsample_sum(image: np.ndarray, fx: int, fy: int) -> np.ndarray:
    """Downsample ``image`` by summing ``fx`` x ``fy`` pixel blocks.

    Trailing rows/columns that do not fill a full block are dropped. Useful
    to speed up per-pixel fitting on large images.
    """
    image = np.asarray(image)
    h, w = image.shape
    h2 = (h // fx) * fx
    w2 = (w // fy) * fy
    cropped = image[:h2, :w2]
    return cropped.reshape(h2 // fx, fx, w2 // fy, fy).sum(axis=(1, 3))


def _upsampled_dft(data: np.ndarray, size: int, upsample: int,
                   offsets: tuple[float, float]) -> np.ndarray:
    """Inverse-DFT style evaluation of ``data`` on a fine ``size`` x ``size`` grid.

    Matrix-multiply DFT of Guizar-Sicairos et al., Opt. Lett. 33, 156 (2008):
    evaluates only the neighbourhood of the correlation peak, ``upsample``
    times finer than the pixel grid, without zero-padding the whole array.
    """
    for axis_len, offset in zip(data.shape[::-1], offsets[::-1]):
        kernel = np.exp(-2j * np.pi * (np.arange(size) - offset)[:, None]
                        * np.fft.fftfreq(axis_len, upsample))
        data = np.tensordot(kernel, data, axes=(1, -1))
    return data


def image_shift(reference: np.ndarray, image: np.ndarray, *, window: bool = True,
                upsample: int = 20, return_peak: bool = False) -> tuple[float, ...]:
    """Translation of ``image`` relative to ``reference`` by cross-correlation.

    Both arrays must have the same shape and pixel size (resample one onto
    the other first if needed). Non-finite pixels are replaced by the image
    mean, the mean is subtracted and, with ``window``, a Hann window is applied
    so the image borders do not dominate the correlation. The integer peak of
    the FFT cross-correlation is refined to ``1 / upsample`` pixel with an
    upsampled DFT around the peak (Guizar-Sicairos et al., Opt. Lett. 33,
    156 (2008)).

    Plain (not phase-normalised) cross-correlation is used on purpose: phase
    correlation weights all spatial frequencies equally and is therefore
    easily thrown off by pixel noise, which dominates the high frequencies of
    AFM/KPFM scans.

    Parameters
    ----------
    reference, image :
        2-D arrays of equal shape (at least 3 x 3 pixels).
    window :
        Apply a Hann window before the FFT (recommended for non-periodic
        images such as AFM scans). The window biases large shifts slightly
        towards zero (typically ~0.1 pixel).
    upsample :
        Sub-pixel refinement factor; ``1`` returns whole pixels.
    return_peak :
        Also return the correlation coefficient at the peak (-1 ... 1, computed
        on the prepared images). Values close to 1 mean a clean match; small
        values mean the result is unreliable (noise, little structure, or a
        shift that moves most of the content out of the image).

    Returns
    -------
    (drow, dcol) or (drow, dcol, peak)
        Shift in pixels: a feature at pixel ``(row, col)`` of ``reference`` is
        found at ``(row + drow, col + dcol)`` in ``image``. Shifts are only
        unambiguous up to half the image size in each direction.

    Examples
    --------
    >>> drow, dcol = image_shift(scan1, scan2)      # pixels, rows point down
    """
    ref = np.asarray(reference, dtype=float)
    img = np.asarray(image, dtype=float)
    if ref.ndim != 2 or ref.shape != img.shape:
        raise ValueError("reference and image must be 2-D arrays of the same shape.")
    if min(ref.shape) < 3:
        raise ValueError("images must be at least 3 x 3 pixels.")
    upsample = max(int(upsample), 1)

    def _prepare(data: np.ndarray) -> np.ndarray:
        finite = np.isfinite(data)
        fill = float(np.mean(data[finite])) if finite.any() else 0.0
        data = np.where(finite, data, fill)
        data = data - data.mean()
        if window:
            data = data * np.outer(np.hanning(data.shape[0]), np.hanning(data.shape[1]))
        return data

    ref, img = _prepare(ref), _prepare(img)
    norm = float(np.sqrt(np.sum(ref ** 2) * np.sum(img ** 2)))
    cross = np.fft.fft2(img) * np.conj(np.fft.fft2(ref))
    corr = np.real(np.fft.ifft2(cross))

    shape = np.array(corr.shape)
    shift = np.array(np.unravel_index(int(np.argmax(corr)), corr.shape), dtype=float)
    peak = float(corr.max())
    # Indices past the middle are negative shifts (the correlation is periodic).
    wrapped = shift > shape // 2
    shift[wrapped] -= shape[wrapped]
    if upsample > 1:
        size = int(np.ceil(upsample * 1.5))
        centre = np.fix(size / 2.0)
        offsets = centre - shift * upsample
        # conj(DFT(conj(x))) evaluates the inverse transform of ``cross``.
        fine = np.real(np.conj(_upsampled_dft(np.conj(cross), size, upsample,
                                              (offsets[0], offsets[1]))))
        index = np.array(np.unravel_index(int(np.argmax(fine)), fine.shape), dtype=float)
        shift = shift + (index - centre) / upsample
        peak = float(fine.max()) / cross.size
    if return_peak:
        return float(shift[0]), float(shift[1]), peak / norm if norm > 0 else 0.0
    return float(shift[0]), float(shift[1])


def nearest_index(axis: np.ndarray, value: float) -> int:
    """Index of the sample in ``axis`` closest to ``value``."""
    axis = np.asarray(axis, dtype=float)
    return int(np.argmin(np.abs(axis - value)))


def trigger_points(times: np.ndarray, axis: np.ndarray) -> list[TriggerPoint]:
    """Map trigger ``times`` onto the samples of a time ``axis``.

    Each time is snapped to its nearest sample, so every returned point
    satisfies ``axis[point["index"]] == point["time"]``. This is the trigger
    format returned by the loaders and consumed by :class:`~kpfm_pl.match.Match`.

    Times more than half a sample step outside ``axis`` are dropped with a
    warning rather than clamped to an unrelated endpoint. Consecutive times
    that snap to the same sample collapse into one point.

    Returns
    -------
    list[TriggerPoint]
        ``[{"index": int, "time": float}, ...]`` in the order of ``times``.
    """
    axis = np.asarray(axis, dtype=float)
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if axis.ndim != 1 or axis.size == 0 or not np.all(np.isfinite(axis)):
        raise ValueError("axis must be a non-empty finite 1-D time axis.")
    half_step = 0.5 * float(np.median(np.abs(np.diff(axis)))) if axis.size > 1 else 0.0
    inside = (times >= axis.min() - half_step) & (times <= axis.max() + half_step)
    if not np.all(inside):
        warnings.warn(
            f"{int(np.count_nonzero(~inside))} trigger(s) outside the time axis "
            "were dropped.",
            RuntimeWarning,
            stacklevel=3,
        )
    points: list[TriggerPoint] = []
    for t in times[inside]:
        index = nearest_index(axis, t)
        if points and points[-1]["index"] == index:
            continue
        points.append({"index": index, "time": float(axis[index])})
    return points


# ------------------------------------------------------------ photon correlation
def photon_correlation(a: np.ndarray, b: np.ndarray, max_lag: float, bin_width: int, *,
                       progress=None, max_pairs: int = 2_000_000,
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of the arrival-time differences ``b - a`` of two photon streams.

    Every pair of one photon of ``a`` and one of ``b`` whose time difference
    lies within about ``±max_lag`` adds one count to the lag bin of that
    difference. For two detectors behind a beam splitter this is the
    unnormalised second-order correlation ``g2(τ)``. All pairs are counted
    ("multi-stop"), not only the next photon after each start, so the
    result does not drop off at long lags.

    Parameters
    ----------
    a, b :
        Integer arrival times (time tags) of the two streams, in the same
        unit. They are sorted if necessary.
    max_lag :
        Largest lag (same unit) of the histogram; it is rounded up to whole
        bins.
    bin_width :
        Width of one lag bin (same unit, at least 1). Bin ``k`` is centred at
        ``k * bin_width``, so lag 0 lies in the middle of the centre bin.
    progress :
        Optional callback ``progress(done, total)`` over the photons of
        ``a``; an exception raised by it aborts the calculation.
    max_pairs :
        Pairs handled at once (bounds the memory).

    Returns
    -------
    lags, counts :
        Bin centres (same unit as the input) and coincidences per bin, both
        of length ``2 * ceil(max_lag / bin_width) + 1``.
    """
    width = int(bin_width)
    if width < 1:
        raise ValueError("bin_width must be at least one time unit.")
    if not np.isfinite(max_lag) or max_lag <= 0:
        raise ValueError("max_lag must be a positive number.")
    n_side = int(np.ceil(max_lag / width))
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.size > 1 and np.any(np.diff(a) < 0):
        a = np.sort(a)
    if b.size > 1 and np.any(np.diff(b) < 0):
        b = np.sort(b)
    half = width // 2
    # Bin k holds the lags k*width - half ... k*width - half + width - 1.
    lag_lo = -n_side * width - half
    lag_hi = n_side * width - half + width - 1
    counts = np.zeros(2 * n_side + 1, dtype=np.int64)
    lo = np.searchsorted(b, a + lag_lo, side="left")
    hi = np.searchsorted(b, a + lag_hi, side="right")
    n_pairs = hi - lo
    mean_pairs = float(np.mean(n_pairs)) if n_pairs.size else 0.0
    block = max(1, int(max_pairs / max(mean_pairs, 1.0)))
    for start in range(0, a.size, block):
        if progress is not None:
            progress(start, a.size)
        stop = min(start + block, a.size)
        n = n_pairs[start:stop]
        total = int(n.sum())
        if total == 0:
            continue
        owner = np.repeat(np.arange(stop - start), n)
        first = np.cumsum(n) - n
        partner = lo[start:stop][owner] + (np.arange(total) - first[owner])
        lags = b[partner] - a[start:stop][owner]
        counts += np.bincount((lags + half) // width + n_side, minlength=counts.size)
    if progress is not None:
        progress(a.size, a.size)
    return np.arange(-n_side, n_side + 1, dtype=np.int64) * width, counts


def rising_edge_position(histogram: np.ndarray, coarse: float, fine: float) -> float:
    """Position of the rising edge of a periodic decay histogram, in bins.

    The edge is where the rise reaches half of its height: halfway between
    the level just before the rise and the maximum just after it. Two
    smoothing widths make this robust and precise at the same time:

    1. the rise is located coarsely as the steepest slope of the histogram
       smoothed over ``coarse`` bins (so a noisy bin in the tail cannot win);
    2. the level before the rise is the mean of the raw counts from
       5 to 2 ``coarse`` widths before it, the maximum is taken from the
       histogram smoothed over ``fine`` bins within ``coarse`` before to
       3 ``coarse`` after it, and the half-height crossing is interpolated
       linearly on the ``fine``-smoothed histogram.

    The histogram is treated as circular (one laser period), so a decay
    whose tail wraps around the end of the window is handled.

    Parameters
    ----------
    histogram :
        Counts per bin over one laser period.
    coarse, fine :
        Gaussian smoothing widths (standard deviations) in bins, e.g. 1 ns
        and 200 ps.

    Returns
    -------
    float
        The half-height crossing of the rising edge in (fractional) bins,
        in ``[0, len(histogram))``; ``nan`` if the histogram has no rise.

    Notes
    -----
    The difference of the positions of two detectors that see the same
    decay is their relative delay. On rising edges it is two to five times
    more precise than a cross-correlation of the whole histograms, because
    the timing information sits in the steep rise, not in the slow decay.
    """
    h = np.asarray(histogram, dtype=float)
    n = h.size
    if h.ndim != 1 or n < 8:
        raise ValueError("histogram must be a 1-D array of at least 8 bins.")
    if not (np.isfinite(coarse) and np.isfinite(fine)) or coarse <= 0 or fine <= 0:
        raise ValueError("coarse and fine must be positive numbers of bins.")
    width = max(int(round(coarse)), 1)
    if 8 * width >= n:
        raise ValueError("coarse is too wide for the histogram (8 widths must fit).")
    slope = ndimage.gaussian_filter1d(h, coarse, order=1, mode="wrap")
    k = int(np.argmax(slope))
    if not slope[k] > 0:
        return float("nan")
    smoothed = ndimage.gaussian_filter1d(h, fine, mode="wrap")
    base = float(h[np.arange(k - 5 * width, k - 2 * width) % n].mean())
    window = np.arange(k - width, k + 3 * width + 1) % n
    top = int(window[int(np.argmax(smoothed[window]))])
    peak = float(smoothed[top])
    if not peak > base:
        return float("nan")
    half = base + 0.5 * (peak - base)
    i = top
    for _ in range(5 * width):
        if smoothed[(i - 1) % n] <= half:
            break
        i -= 1
    before, after = smoothed[(i - 1) % n], smoothed[i % n]
    fraction = (half - before) / (after - before) if after != before else 0.5
    return float(((i - 1) + fraction) % n)


def decay_zero(x: np.ndarray, y: np.ndarray, *, coarse: float = 1e-9,
               fine: float = 200e-12,
               min_significance: float | None = 4.0) -> tuple[float, bool]:
    """Zero time of a decay histogram: the half-height point of its rise.

    The rise marks the moment of excitation (the centre of the instrument
    response), so amplitudes fitted on a time axis with this zero say how
    much of each component the excitation produced. The maximum of the
    histogram is no such reference: for a slow decay the top is flat, and
    with few counts its highest bin lies anywhere in the first nanoseconds
    of the decay.

    The edge is found by :func:`rising_edge_position` (histogram treated as
    one laser period) with smoothing widths of ``coarse`` and ``fine`` in the
    units of ``x`` (defaults: 1 ns and 200 ps for an axis in seconds), at
    most 1/40 and 1/200 of the histogram span and at least 2 and 1 bins. A
    rise that wraps around the end of the window is placed just before the
    start, so the zero always lies before the maximum. For photon counts
    (``min_significance``) the rise must exceed the counting noise: the top
    after the edge (``fine``-smoothed) must lie ``min_significance`` Poisson
    standard deviations above the level before it, otherwise a noise
    fluctuation of a histogram without a decay (dark counts only) would pose
    as the rise.

    Parameters
    ----------
    x :
        Equally spaced histogram axis, ``x[i]`` the position of bin ``i``.
    y :
        Counts per bin.
    coarse, fine :
        Smoothing widths in the units of ``x``.
    min_significance :
        Required height of the rise in standard deviations of the counting
        noise of the smoothed top. ``None`` skips the check (for ``y`` that
        are not photon counts).

    Returns
    -------
    (zero, found) : tuple[float, bool]
        ``zero`` on the axis of ``x``; ``found`` is ``False`` when no rise
        was found (too few bins, no rise) and ``zero`` is the position of the
        maximum instead.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return float("nan"), False
    peak = int(np.argmax(y))
    fallback = (float(x[peak]), False)
    if y.size < 17 or x.size != y.size:
        return fallback
    dx = float(np.median(np.diff(x)))
    if not np.isfinite(dx) or dx <= 0:
        return fallback
    span = dx * y.size
    c = max(min(coarse, span / 40) / dx, 2.0)
    f = max(min(fine, span / 200) / dx, 1.0)
    try:
        edge = rising_edge_position(y, c, f)
    except ValueError:
        return fallback
    if not np.isfinite(edge):
        return fallback
    smoothed = ndimage.gaussian_filter1d(y, f, mode="wrap")
    if min_significance is not None:
        width = max(int(round(c)), 1)
        k = int(edge)
        base = float(y[np.arange(k - 5 * width, k - 2 * width) % y.size].mean())
        peak = float(smoothed[np.arange(k, k + 3 * width + 1) % y.size].max())
        # Variance of a Gaussian-smoothed Poisson count: m / (2 sqrt(pi) f).
        noise = np.sqrt(max(peak, 1.0) / (2.0 * np.sqrt(np.pi) * f))
        if peak - base < min_significance * noise:
            return fallback
    top = int(np.argmax(smoothed))
    if edge > top:
        # The rise wraps around the end of the window: it lies before bin 0.
        edge -= y.size
    return float(x[0] + edge * dx), True


def peak_delay(lags: np.ndarray, counts: np.ndarray, period: float) -> float:
    """Position of the peak comb of a pulsed correlogram, in ``(-period/2, period/2]``.

    With pulsed excitation the coincidences form peaks at ``delay + k·period``
    (``delay``: the difference of the detector and cable delays). All peaks
    are folded onto one period and the delay is the centre of the folded
    maximum, so it is found even when the centre peak is missing
    (antibunching).
    """
    lags = np.asarray(lags, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if lags.size < 2 or not np.isfinite(period) or period <= 0:
        raise ValueError("Need at least two lag bins and a positive period.")
    step = float(np.median(np.diff(lags)))
    n_bins = max(int(round(period / step)), 4)
    phase = np.mod(lags, period)
    index = np.minimum((phase / period * n_bins).astype(int), n_bins - 1)
    folded = np.bincount(index, weights=counts, minlength=n_bins)
    # Circular smoothing over three bins keeps a single noisy bin from winning.
    smoothed = folded + np.roll(folded, 1) + np.roll(folded, -1)
    delay = (int(np.argmax(smoothed)) + 0.5) * period / n_bins
    return float(delay - period if delay > period / 2 else delay)


def pulsed_g2_zero(lags: np.ndarray, counts: np.ndarray, period: float, *,
                   delay: float | None = None, window: float | None = None) -> dict:
    """``g2(0)`` for pulsed excitation from the areas of the correlogram peaks.

    The centre peak (lag ``delay``) holds the coincidences of two photons
    from the same laser pulse, the side peaks (``delay ± k·period``) those of
    photons from different pulses. ``g2(0)`` is the centre area divided by
    the mean side-peak area: 0 for an ideal single-photon emitter, 1 for
    uncorrelated (classical) light, ``1 - 1/N`` for ``N`` equal independent
    emitters. Only side peaks whose whole window lies inside the lag range
    are used.

    Parameters
    ----------
    lags, counts :
        The correlogram (:func:`photon_correlation`); ``lags``, ``period``,
        ``delay`` and ``window`` in the same unit.
    period :
        Laser repetition period.
    delay :
        Position of the centre peak; ``None`` finds it (:func:`peak_delay`).
    window :
        Half-width of the area around each peak. ``None`` uses half a period,
        so every coincidence belongs to one peak (robust for long lifetimes;
        includes the background between the peaks).

    Returns
    -------
    dict
        ``g2_0`` and its Poisson error ``g2_0_err`` (an empty centre peak
        counts as one coincidence: ``1 / mean_side_area``), ``centre_area``,
        ``side_areas`` (``{k: area}`` for ``k = ±1, ±2, ...``),
        ``mean_side_area``, ``n_side_peaks``, ``delay`` and ``window``.
    """
    lags = np.asarray(lags, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period must be a positive number.")
    if delay is None:
        delay = peak_delay(lags, counts, period)
    window = period / 2.0 if window is None else float(window)
    if not 0 < window <= period / 2.0 * (1 + 1e-12):
        raise ValueError("window must lie in (0, period/2].")
    step = float(np.median(np.diff(lags)))
    lowest, highest = lags[0] - step / 2, lags[-1] + step / 2
    tolerance = 1e-9 * period

    def area(centre: float) -> float:
        inside = (lags >= centre - window) & (lags < centre + window)
        return float(counts[inside].sum())

    side: dict[int, float] = {}
    k = 1
    while True:
        found = False
        for kk in (k, -k):
            centre = delay + kk * period
            if centre - window >= lowest - tolerance and centre + window <= highest + tolerance:
                side[kk] = area(centre)
                found = True
        if not found:
            break
        k += 1
    if not side:
        raise ValueError("The lag range covers no whole side peak: choose a maximum lag "
                         "of at least 1.5 laser periods.")
    centre_area = area(delay)
    mean_side = float(np.mean(list(side.values())))
    if mean_side <= 0:
        raise ValueError("The side peaks hold no coincidences, so g2(0) is undefined.")
    g2 = centre_area / mean_side
    # Poisson errors of the centre and side areas: (σ/g2)² = 1/c + 1/S. An empty
    # centre peak counts as one coincidence, so g2(0) = 0 gets the error 1/mean
    # side area (the resolution of the measurement) instead of 0.
    error = np.sqrt(max(centre_area, 1.0) + centre_area ** 2 / sum(side.values())) / mean_side
    return {"g2_0": float(g2), "g2_0_err": float(error), "centre_area": centre_area,
            "side_areas": dict(sorted(side.items())), "mean_side_area": mean_side,
            "n_side_peaks": len(side), "delay": float(delay), "window": float(window)}
