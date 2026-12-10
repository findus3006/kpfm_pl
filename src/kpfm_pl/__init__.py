"""kpfm_pl -- a toolbox for KPFM / photoluminescence / AFM data.

Loaders return plotting-friendly :class:`~kpfm_pl.core.Signal` and
:class:`~kpfm_pl.core.Image` containers (dict-like, with ``x``/``y``/``label``/
``units``/``meta``). The :class:`~kpfm_pl.match.Match` class aligns a PL time
trace with a KPFM signal on a shared time grid for joint analysis.

Example
-------
>>> from kpfm_pl import PTU, Zurich, Match
>>> ptu = PTU("scan.ptu", dark_counts=2.55)
>>> tt = ptu.time_trace(0.05)
>>> z = Zurich("scan.txt")
>>> kpfm = z.average(bintime=0.05)
>>> m = Match(kpfm, tt,
...           kpfm_triggers=z.laser_triggers(reference=kpfm, method="slope"),
...           timetrace_triggers=ptu.laser_triggers())
>>> window = m.extract(m.triggers[0], m.triggers[-1])
"""

from __future__ import annotations # This is done so python does not raise a NameError when a class is referenced before it is defined. It allows for forward references in type hints.

from ._version import __version__
from .core import Image, Signal
from .database import (
    Entry,
    add_entry,
    build_database,
    filter_entries,
    load_json,
    remove_entry,
    save_csv,
    save_json,
)
from .fitting import (
    IRFReconvolutionFit,
    MLEFallbackWarning,
    MultiExpFit,
    amplitude_fractions,
    exp_kernel,
    fit_gaussian2d,
    fit_warnings,
    gaussian2d,
    intensity_fractions,
    irf_fwhm,
    mean_lifetime,
    peak_power_density,
    poisson_chi_squared,
    poisson_deviance,
    prepare_irf,
)
from .io import pick_files, pick_folder, sort_measurement_files
from .jpk import JPK
from .match import Match
from .ptu import PTU, cut_ptu, flid_map
from .utils import (
    TriggerPoint,
    bin_average,
    derivative,
    downsample_sum,
    feature_scale,
    fit_window_mask,
    image_shift,
    inflection_left_bound,
    lifetime_from_truncated_mean,
    left_bound_fraction,
    linear_line_level,
    nearest_index,
    peak_delay,
    photon_correlation,
    prerise_mask,
    pulsed_g2_zero,
    resample,
    rising_edge_position,
    set_zero,
    smooth,
    trigger_points,
)
from .zurich import Zurich

#__all__ tells the package user which classes and functions are available for import when they use the * syntax. It is a list of strings that represent the names of the public objects in the module.
__all__ = [
    "Signal",
    "Image",
    "PTU",
    "flid_map",
    "cut_ptu",
    "Zurich",
    "JPK",
    "Match",
    "MultiExpFit",
    "IRFReconvolutionFit",
    "MLEFallbackWarning",
    "prepare_irf",
    "irf_fwhm",
    "exp_kernel",
    "poisson_chi_squared",
    "poisson_deviance",
    "fit_warnings",
    "amplitude_fractions",
    "intensity_fractions",
    "mean_lifetime",
    "gaussian2d",
    "fit_gaussian2d",
    "peak_power_density",
    "TriggerPoint",
    "feature_scale",
    "smooth",
    "derivative",
    "resample",
    "bin_average",
    "left_bound_fraction",
    "inflection_left_bound",
    "fit_window_mask",
    "lifetime_from_truncated_mean",
    "prerise_mask",
    "linear_line_level",
    "set_zero",
    "downsample_sum",
    "image_shift",
    "nearest_index",
    "trigger_points",
    "photon_correlation",
    "rising_edge_position",
    "peak_delay",
    "pulsed_g2_zero",
    "pick_files",
    "pick_folder",
    "sort_measurement_files",
    "Entry",
    "build_database",
    "add_entry",
    "remove_entry",
    "filter_entries",
    "save_json",
    "load_json",
    "save_csv",
    "cmap_spring",
    "cmap_gold",
    "set_scaled_rcparams",
    "enable_zoom_pan",
    "set_cbar_formatter",
    "plot_image",
    "make_circle",
    "crop_roi",
    "InteractiveBoxSelector",
    "SingleBoxSelector",
    "DraggableCircle",
    "__version__",
]


# Optional matplotlib-dependent plotting helpers, exposed lazily so importing
# the package stays headless-friendly and free of the heavy matplotlib import.
_PLOTTING_NAMES = (
    "cmap_spring",
    "cmap_gold",
    "set_scaled_rcparams",
    "enable_zoom_pan",
    "set_cbar_formatter",
    "plot_image",
    "make_circle",
    "crop_roi",
)

_SELECTOR_NAMES = (
    "InteractiveBoxSelector",
    "SingleBoxSelector",
    "DraggableCircle",
)


def __getattr__(name: str):
    # Lazily expose the optional matplotlib-dependent GUI selectors so importing
    # the package stays headless-friendly. When the user does want to use them,
    # they can do e.g. ``from kpfm_pl import InteractiveBoxSelector`` and the
    # module will be imported on demand.
    if name in _SELECTOR_NAMES:
        from .selector import InteractiveBoxSelector, SingleBoxSelector, DraggableCircle

        # Inject both into the package namespace so subsequent attribute lookups
        # (e.g. kpfm_pl.DraggableCircle) resolve without re-importing.
        globals()["InteractiveBoxSelector"] = InteractiveBoxSelector
        globals()["SingleBoxSelector"] = SingleBoxSelector
        globals()["DraggableCircle"] = DraggableCircle

        return globals()[name]

    if name in _PLOTTING_NAMES:
        from . import plotting

        for _n in _PLOTTING_NAMES:
            globals()[_n] = getattr(plotting, _n)
        return globals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return eagerly and lazily exposed package attributes."""
    return sorted(set(globals()) | set(__all__))
