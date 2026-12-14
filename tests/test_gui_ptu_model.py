"""Qt-free tests of the GUI's PTU workflow model."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kpfm_pl.core import Signal
from kpfm_pl.gui.export import write_payload_csv
from kpfm_pl.gui.models import ptu as model
from kpfm_pl.gui.models.files import load_ptu

DATA_DIR = Path(__file__).parents[1] / "examples" / "Test data"
PULSE = DATA_DIR / "ptu_test2_LaserPulse(DR1_800nW_1200_ChargeAccu_000).ptu"
NO_PULSE = DATA_DIR / "ptu_test1_NoLaserPulse_(360s_400nW_532nm_000).ptu"

pytestmark = pytest.mark.skipif(not PULSE.exists(), reason="PTU test file missing")


@pytest.fixture(scope="module")
def handle():
    return load_ptu(PULSE)


def test_trace_reports_hardware_markers(handle):
    result = model.compute_trace(handle, model.TraceParams(bintime=0.5))
    assert len(result.signal) > 0
    assert result.marker_times is not None and len(result.marker_times) > 0
    assert len(result.triggers) == len(result.marker_times)


def test_legacy_trace_uses_edge_triggers():
    legacy = load_ptu(NO_PULSE)
    result = model.compute_trace(legacy, model.TraceParams(bintime=0.5, laser_pulse=False))
    assert result.marker_times is not None and len(result.marker_times) == 2


def test_states_use_current_trace_parameters_after_a_windowed_call(handle):
    params = model.TraceParams(bintime=0.5)
    full = model.compute_states(handle, params, model.StateParams(off=0.0, on=1.0))
    # A windowed trace replaces the PTU's cached trace ...
    handle.reader.time_trace(bintime=0.05, tstart=0, tend=10)
    again = model.compute_states(handle, params, model.StateParams(off=0.0, on=1.0))
    # ... but the model rebuilds it, so the result is unchanged.
    np.testing.assert_array_equal(full["on"].y, again["on"].y)


def test_fit_and_summary(handle):
    result = model.compute_fit(handle, model.TraceParams(bintime=0.5, dark_counts=2.25),
                               model.FitParams(n_exp=2), model.StateParams())
    summary = model.fit_summary(result.fit)
    assert {"A1", "tau1_ns", "A2", "tau2_ns", "r_squared"} <= set(summary)
    assert summary["success"]


def test_fit_rejects_empty_state(handle):
    with pytest.raises(ValueError, match="no photons"):
        model.compute_fit(handle, model.TraceParams(bintime=0.5),
                          model.FitParams(source="off"), model.StateParams(off=0.0, on=0.5))


def test_lifetime_trace_reports_progress_and_exports(handle, tmp_path):
    params = model.TraceParams(bintime=0.5, tstart=0.0, tend=60.0)
    lt = model.LifetimeTraceParams(bintime=5.0, n_exp=1)
    calls = []
    signal = model.compute_lifetime_trace(handle, params, lt,
                                          progress=lambda d, t: calls.append((d, t)))
    assert calls and calls[-1][0] == calls[-1][1]
    payload = model.lifetime_trace_payload(signal, str(PULSE), params, lt)
    header = write_payload_csv(tmp_path / "lt.csv", payload).read_text().splitlines()
    assert header[0] == "# analysis: PTU lifetime trace"
    columns = next(line for line in header if not line.startswith("#"))
    assert columns.startswith("x (s),") and "tau1 y (ns)" in columns


def test_trace_and_fit_payloads(handle, tmp_path):
    params = model.TraceParams(bintime=0.5)
    trace = model.compute_trace(handle, params)
    payload = model.trace_payload(trace)
    assert payload.metadata["parameters"]["time_trace"]["bintime"] == 0.5
    assert payload.metadata["results"]["laser_trigger_times_s"]
    write_payload_csv(tmp_path / "trace.csv", payload)

    fit = model.compute_fit(handle, params, model.FitParams(n_exp=1), model.StateParams())
    payload = model.fit_payload(fit)
    assert "tau1_ns" in payload.metadata["results"]
    assert "reduced_chi_squared" in payload.metadata["results"]
    # histogram, fit curve and weighted residuals
    assert [sig.units["y"] for sig in payload.signals][1:] == ["counts", "sigma"]
    write_payload_csv(tmp_path / "fit.csv", payload)


def test_histogram_can_be_exported_without_a_fit(handle, tmp_path):
    params, states = model.TraceParams(bintime=0.5), model.StateParams()
    hist = model.preview_histogram(handle, params, model.FitParams(), states)
    payload = model.histogram_payload(hist, str(handle.path), params, states)
    assert payload.metadata["analysis"] == "PTU lifetime histogram"
    [data] = payload.signals
    assert data.units["x"] == "ns" and data.x[int(np.argmax(data.y))] == 0.0
    text = write_payload_csv(tmp_path / "hist.csv", payload).read_text(encoding="utf-8")
    assert text.startswith("# analysis: PTU lifetime histogram")


def test_export_names_keep_the_full_file_name(handle):
    source = str(Path("C:/data") / "Data1 500nW.ptu")
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    hist = model.compute_histogram(handle, params, model.FitParams(), states)
    assert model.histogram_payload(hist, source, params, states).default_name ==         "Data1_500nW_lifetime"
    on = model.compute_histogram(handle, params, model.FitParams(source="on"), states)
    assert model.histogram_payload(on, source, params, states).default_name ==         "Data1_500nW_on_lifetime"

    fit = model.compute_fit(handle, params, model.FitParams(n_exp=1), states)
    fit = dataclasses.replace(fit, source=source)
    assert model.fit_payload(fit).default_name == "Data1_500nW_lifetime_fit"
    results, _ = model.compute_roi_fits(handle, params,
                                        model.FitParams(source="each", n_exp=1),
                                        states, [ROI_A, ROI_B])
    results = [dataclasses.replace(r, source=source) for r in results]
    assert model.fit_payload(results[1]).default_name == "Data1_500nW_ROI2_lifetime_fit"
    assert model.fits_payload(results).default_name == "Data1_500nW_ROIs_lifetime_fits"


# ---------------------------------------------------------- trigger windows
def test_trigger_window_resolves_to_marker_times(handle):
    params = model.TraceParams(bintime=0.5)
    with handle.lock:
        times = model.trigger_times(handle, params)
    assert times is not None and len(times) == 2
    assert model.trigger_options(times)[1] == (2, f"#2 – {times[1]:.3f} s")

    windowed = model.TraceParams(bintime=0.5, start_trigger=1, end_trigger=2)
    result = model.compute_trace(handle, windowed)
    assert result.window == (pytest.approx(times[0]), pytest.approx(times[1]))
    x = result.signal.x
    assert x[0] <= times[0] < x[0] + 0.5 and x[-1] < times[1]
    # every trigger of the file stays available for the drop-downs
    np.testing.assert_array_equal(result.trigger_times, times)
    assert result.marker_times is not None and result.marker_times[0] == times[0]

    later = model.compute_trace(handle, model.TraceParams(bintime=0.5, start_trigger=2))
    np.testing.assert_array_equal(later.marker_times, times[1:])


def test_trigger_window_validation():
    times = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="trigger 3"):
        model.resolve_window(model.TraceParams(end_trigger=3), times)
    with pytest.raises(ValueError, match="before it starts"):
        model.resolve_window(model.TraceParams(start_trigger=2, end_trigger=1), times)
    assert model.resolve_window(model.TraceParams(start_trigger=1, tend=5.0), times) == (1.0, 5.0)


def test_legacy_trigger_times_are_trace_edges():
    legacy = load_ptu(NO_PULSE)
    params = model.TraceParams(bintime=0.5, laser_pulse=False)
    with legacy.lock:
        times = model.trigger_times(legacy, params)
    assert times is not None and len(times) == 2


# --------------------------------------------------------------------- ROIs
ROI_A = {"x_min": 300.0, "x_max": 340.0, "y_min": 0.0, "y_max": 1e6}
ROI_B = {"x_min": 400.0, "x_max": 440.0, "y_min": 0.0, "y_max": 1e6}
EMPTY = {"x_min": 0.0, "x_max": 100.0, "y_min": 1e6, "y_max": 2e6}


def test_roi_mask_uses_time_overlap_and_count_range():
    signal = Signal(np.arange(5.0), np.array([1.0, 5.0, 9.0, 5.0, 1.0]),
                    meta={"bintime": 1.0})
    mask = model.roi_mask(signal, [{"x_min": 0.5, "x_max": 3.0, "y_min": 2.0, "y_max": 9.0}])
    assert mask.tolist() == [False, True, False, False, False]
    both = model.roi_mask(signal, [{"x_min": 0.0, "x_max": 5.0, "y_min": 9.0, "y_max": 10.0},
                                   {"x_min": 3.0, "x_max": 4.0, "y_min": 0.0, "y_max": 9.0}])
    assert both.tolist() == [False, False, True, True, False]


def test_roi_histograms_add_up(handle):
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    rois = [ROI_A, ROI_B]
    first = model.compute_histogram(handle, params, model.FitParams(source="roi", roi=0),
                                    states, rois)
    second = model.compute_histogram(handle, params, model.FitParams(source="roi", roi=1),
                                     states, rois)
    both = model.compute_histogram(handle, params, model.FitParams(source="rois"),
                                   states, rois)
    np.testing.assert_array_equal(first.y + second.y, both.y)
    assert second.label.startswith("ROI 2") and both.meta["roi_numbers"] == [1, 2]
    assert second.meta["acquisition_duration"] == pytest.approx(40.0)
    with pytest.raises(ValueError, match="No ROI"):
        model.compute_histogram(handle, params, model.FitParams(source="rois"), states, [])
    # The preview falls back to the whole trace instead of failing.
    preview = model.preview_histogram(handle, params, model.FitParams(source="each"),
                                      states, [])
    whole = model.compute_histogram(handle, params, model.FitParams(), states)
    assert preview.y.sum() == whole.y.sum()


def test_each_roi_is_fitted_and_empty_ones_are_skipped(handle, tmp_path):
    results, skipped = model.compute_roi_fits(
        handle, model.TraceParams(bintime=1.0), model.FitParams(source="each", n_exp=1),
        model.StateParams(), [ROI_A, EMPTY, ROI_B])
    assert [r.roi_index for r in results] == [0, 2]
    assert [i for i, _ in skipped] == [1]
    for r in results:
        summary = model.fit_summary(r.fit)
        assert summary["success"] and np.isfinite(summary["reduced_chi_squared"])
    payload = model.fits_payload(results)
    assert set(payload.metadata["results"]) == {"ROI 1", "ROI 3"}
    text = write_payload_csv(tmp_path / "rois.csv", payload).read_text(encoding="utf-8")
    header = next(line for line in text.splitlines() if not line.startswith("#"))
    assert "ROI 3 weighted residuals y (sigma)" in header


def test_roi_lifetime_trace_bin_time(handle):
    # unticked bin time: the time trace's
    lt = model.LifetimeTraceParams(bintime=None, roi=0)
    params = model.TraceParams(bintime=2.0)
    assert lt.effective_bintime(params) == 2.0
    signal = model.compute_lifetime_trace(handle, params, lt, rois=[ROI_A])
    assert signal.meta["bintime"] == 2.0 and signal.label.endswith("ROI 1")
    finite = signal.x[np.isfinite(signal.y)]
    assert finite.size and finite[0] >= ROI_A["x_min"] - 2.0 and finite[-1] < ROI_A["x_max"]
    # own bin time: the ROI's count range is scaled by the ratio of the bin times
    roi = {**ROI_A, "y_min": 10.0, "y_max": 1e5}
    lt = model.LifetimeTraceParams(bintime=4.0, roi=0)
    signal = model.compute_lifetime_trace(handle, params, lt, rois=[roi])
    assert signal.meta["bintime"] == 4.0
    assert signal.meta["roi"]["y_min"] == pytest.approx(20.0)
    assert signal.meta["roi"]["y_max"] == pytest.approx(2e5)
    payload = model.lifetime_trace_payload(signal, "x.ptu", params, lt, rois=[roi])
    assert payload.metadata["parameters"]["bintime_s"] == 4.0
    assert payload.metadata["parameters"]["roi"]["y_min"] == 10.0
    assert model.scale_roi(roi, 0.5)["y_max"] == 5e4
    with pytest.raises(ValueError, match="ROI 2"):
        model.compute_lifetime_trace(handle, model.TraceParams(bintime=2.0),
                                     model.LifetimeTraceParams(roi=1),
                                     rois=[ROI_A])


def test_summary_is_split_into_components_and_fit_rows():
    summary = {"tau1_ns": 3.0, "tau1_err_ns": 0.1, "A1_pct": 60.0, "A1_pct_err": 1.0,
               "A1": 10.0, "tau2_ns": 20.0, "tau2_err_ns": 0.5, "A2_pct": 40.0, "A2": 7.0,
               "tau_int_ns": 15.0, "tau_int_err_ns": 0.2, "offset": 1.5,
               "reduced_chi_squared": 1.1, "success": True, "fit_points": 120}
    rows = model.component_rows(summary)
    assert [r.label for r in rows] == ["1", "2", "Mean τ_int"]
    assert rows[0].keys == {"τ (ns)": "tau1_ns", "A (%)": "A1_pct", "A (counts)": "A1"}
    assert rows[-1].mean and rows[-1].keys == {"τ (ns)": "tau_int_ns"}
    assert model.component_columns([summary]) == ["τ (ns)", "A (%)", "A (counts)"]
    assert model.quality_keys([summary]) == ["offset", "reduced_chi_squared", "success",
                                             "fit_points"]
    assert model.summary_text(summary, "tau1_ns") == "3.00 ± 0.10"
    assert model.summary_text(summary, "success") == "True"
    assert model.summary_text(summary, "fit_points") == "120"


# -------------------------------------------------------------- fit options
def test_default_fit_options_change_nothing():
    # The GUI defaults are the backend defaults: the Poisson MLE for the lifetime
    # fit, Poisson least squares per bin. Nothing is overridden.
    default = model.FitOptions()
    assert (default.weighting, default.bin_weighting) == ("mle", "poisson")
    assert default.is_default()
    assert default.fit_kwargs(2, 1000.0) == {} and default.fit_kwargs(2, per_bin=True) == {}
    assert model.FitOptions(weighting="none").fit_kwargs(2, 1000.0) == {"weighting": "none"}


def test_lifetime_fit_and_per_bin_fits_have_their_own_weighting():
    options = model.FitOptions(weighting="poisson", bin_weighting="mle")
    assert not options.is_default()
    assert options.fit_kwargs(1, 100.0) == {"weighting": "poisson"}
    assert options.fit_kwargs(1, per_bin=True) == {"weighting": "mle"}
    robust = model.FitOptions(bin_weighting="mle", loss="huber")
    assert robust.fallback_note() is not None                     # the lifetime fit's MLE
    assert "trace / FLID" in robust.fallback_note(per_bin=True)
    # the fallback is Poisson least squares: the per-bin default, so not passed at all
    assert "weighting" not in robust.fit_kwargs(1, per_bin=True)
    assert robust.fit_kwargs(1, 100.0)["weighting"] == "poisson"
    with pytest.raises(ValueError, match="bin_weighting"):
        model.FitOptions(bin_weighting="sqrt").validate()


def test_mle_fallbacks_are_reported_for_fits_and_bins():
    from kpfm_pl import Signal

    assert model.mle_fallback_text({"mle_converged": True}) is None
    assert "did not converge" in model.mle_fallback_text({"mle_converged": False})
    assert model.statistic_text({"weighting": "mle", "mle_converged": True}) == "Poisson MLE"
    assert model.statistic_text({"weighting": "poisson", "mle_converged": False}) == \
        "Poisson least squares (MLE did not converge)"
    assert "MLE did not converge" in model.quality_text({"mle_converged": False})
    trace = Signal(np.arange(4.0), np.array([1.0, np.nan, 2.0, 3.0]),
                   meta={"mle_fallback": np.array([True, False, False, True])})
    assert "2 of 3" in model.bin_fallback_text(trace)
    trace.meta["mle_fallback"][:] = False
    assert model.bin_fallback_text(trace) is None


def test_fit_options_build_scaled_bounds_and_guesses():
    options = model.FitOptions()
    options.tau_min[1] = 2.0
    options.tau_guess[0] = 0.5
    options.amp_max[0] = 0.8
    options.amp_max[3] = 0.1          # beyond n_exp: ignored
    options.weighting, options.loss, options.f_scale = "poisson", "huber", 2.0
    kw = options.fit_kwargs(2, amplitude_scale=1000.0)
    lower, upper = kw["bounds"]
    np.testing.assert_allclose(lower, [0.0, 0.0, 1e-10, 2.0])
    np.testing.assert_allclose(upper, [800.0, np.inf, np.inf, np.inf])
    assert np.isnan(kw["p0"][[0, 1, 3]]).all() and kw["p0"][2] == 0.5
    assert kw["weighting"] == "poisson" and kw["loss"] == "huber" and kw["f_scale"] == 2.0
    options.weighting = "none"
    assert options.fit_kwargs(2, amplitude_scale=1000.0)["f_scale"] == 2000.0


def test_fit_options_validation():
    options = model.FitOptions()
    options.tau_min[0], options.tau_max[0] = 5.0, 5.0
    with pytest.raises(ValueError, match="τ1"):
        options.validate()
    options = model.FitOptions()
    options.amp_guess[1], options.amp_max[1] = 2.0, 1.0
    with pytest.raises(ValueError, match="A2"):
        options.validate()
    # with sum(A) <= 1 the implicit amplitude bound is 1
    options = model.FitOptions()
    options.constrain_sum_A = True
    options.amp_guess[0] = 1.5
    with pytest.raises(ValueError, match="A1"):
        options.validate()


def test_fit_options_constrain_sum_only_for_normalised_data():
    options = model.FitOptions()
    options.constrain_sum_A = True
    assert options.fit_kwargs(2)["constrain_sum_A"] is True
    # Raw counts: the constraint would cap the amplitude at 1 count.
    assert "constrain_sum_A" not in options.fit_kwargs(2, amplitude_scale=1000.0)
    # Unset amplitude bounds follow the constraint instead of being unbounded.
    options.tau_min[0] = 1.0
    lower, upper = options.fit_kwargs(2)["bounds"]
    np.testing.assert_allclose(lower, [0.0, 0.0, 1.0, 1e-10])
    np.testing.assert_allclose(upper, [1.0, 1.0, np.inf, np.inf])
    # An explicit amplitude bound is kept.
    options.amp_max[1] = 0.8
    assert options.fit_kwargs(2)["bounds"][1][1] == 0.8


def test_fit_options_constrain_sum_applies_to_normalised_fit(handle):
    # The lifetime fit has no 'Normalise' any more (v1.6.0): the constraint acts
    # on the normalised per-bin fits and leaves the raw-count fit alone.
    options = model.FitOptions()
    options.constrain_sum_A = True
    signal = model.compute_lifetime_trace(handle, model.TraceParams(bintime=1.0),
                                          model.LifetimeTraceParams(bintime=60.0, n_exp=2),
                                          options=options)
    sums = np.nansum(signal.meta["amplitudes_fit"], axis=1)
    assert np.all(sums[np.isfinite(signal.y)] <= 1.0 + 1e-3)
    result = model.compute_fit(handle, model.TraceParams(bintime=1.0),
                               model.FitParams(n_exp=2), model.StateParams(), options=options)
    assert np.sum(result.fit["A_fit"]) > 10     # counts, not capped at 1


def test_fit_respects_lifetime_bounds(handle):
    options = model.FitOptions()
    options.tau_min[0], options.tau_max[0] = 2.0, 2.5
    result = model.compute_fit(handle, model.TraceParams(bintime=1.0),
                               model.FitParams(n_exp=1), model.StateParams(), options=options)
    assert 2.0 <= result.fit["tau"][0] <= 2.5
    assert result.options is options
    payload = model.fit_payload(result)
    assert payload.metadata["parameters"]["fit_options"]["tau_min"][0] == 2.0


# ------------------------------------------------------- BIC and warnings
def _fake_fit(bic, n_exp=1, y=(5.0, 3.0, 1.0), t_fit=(0.0, 1.0), weighting="poisson",
              roi=None, source="a.ptu"):
    fit = {"weighting": weighting, "t_fit": np.asarray(t_fit),
           "quality": {"bic": bic, "bic_statistic": "chi_squared"}}
    return model.FitResult(Signal(np.arange(len(y)), np.asarray(y)), fit,
                           model.FitParams(n_exp=n_exp), model.StateParams(),
                           model.TraceParams(), source=source, roi_index=roi)


def test_compare_bic_verdicts():
    one = _fake_fit(1000.0)
    assert model.compare_bic(one, []).verdict == "first"
    better = model.compare_bic(_fake_fit(950.0, n_exp=2), [one], threshold=10)
    assert better.verdict == "better" and better.delta == pytest.approx(-50)
    assert better.previous_n_exp == 1 and better.colour == "good"
    assert "ΔBIC = -50.0 vs. 1 exp" in better.text() and "(Δ -50.0)" in better.short_text()
    worse = model.compare_bic(_fake_fit(1015.0, n_exp=2), [one], threshold=10)
    assert worse.verdict == "worse" and worse.colour == "bad"
    same = model.compare_bic(_fake_fit(1004.0, n_exp=2), [one], threshold=10)
    assert same.verdict == "same" and same.colour == "neutral"
    assert model.compare_bic(_fake_fit(1004.0, n_exp=2), [one], threshold=2).verdict == "worse"
    assert model.compare_bic(_fake_fit(float("nan")), [one]) is None


def test_compare_bic_requires_the_same_data():
    one = _fake_fit(1000.0)
    for other in (_fake_fit(900.0, y=(5.0, 3.0, 2.0)), _fake_fit(900.0, t_fit=(0.0, 2.0)),
                  _fake_fit(900.0, weighting="mle"), _fake_fit(900.0, source="b.ptu")):
        comparison = model.compare_bic(other, [one])
        assert comparison.verdict == "not comparable" and comparison.colour == "neutral"
    # per ROI: the previous fit of the same ROI is used
    previous = [_fake_fit(1000.0, roi=0), _fake_fit(500.0, roi=1, y=(9.0, 1.0, 0.0))]
    assert model.compare_bic(_fake_fit(990.0, roi=0), previous).verdict == "same"
    assert model.compare_bic(_fake_fit(400.0, roi=1, y=(9.0, 1.0, 0.0)),
                             previous).verdict == "better"


def test_fit_options_pass_warning_thresholds_and_validate(handle):
    options = model.FitOptions(min_fraction=0.99)
    assert options.diagnostics()["min_fraction"] == 0.99
    assert "min_fraction" not in options.fit_kwargs(2)     # not for trace/FLID fits
    result = model.compute_fit(handle, model.TraceParams(bintime=1.0),
                               model.FitParams(n_exp=2), model.StateParams(), options=options)
    assert any("collapsed" in w for w in result.fit["warnings"])
    summary = model.fit_summary(result.fit)
    assert {"bic", "A1_fit", "A2_fit"} <= set(summary)
    # MLE with a robust loss is allowed: the fits fall back to Poisson least squares.
    robust = model.FitOptions(weighting="mle", loss="huber", f_scale=2.0)
    robust.validate()
    assert robust.effective_weighting() == "poisson" and "least squares" in robust.fallback_note()
    assert robust.fit_kwargs(2, 1000.0) == {"weighting": "poisson", "loss": "huber",
                                            "f_scale": 2.0}
    assert model.FitOptions().fallback_note() is None
    with pytest.raises(ValueError, match="threshold"):
        model.FitOptions(bic_threshold=-1).validate()


def test_mle_fit_through_the_model(handle):
    options = model.FitOptions(weighting="mle")
    result = model.compute_fit(handle, model.TraceParams(bintime=1.0),
                               model.FitParams(n_exp=1), model.StateParams(),
                               options=options)
    assert result.fit["success"] and result.fit["statistic"] == "poisson_mle"
    assert result.fit["quality"]["bic_statistic"] == "deviance"


def test_fit_summary_fractions_mean_and_decay_switch(handle):
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    result = model.compute_fit(handle, params, model.FitParams(n_exp=2), states)
    summary = model.fit_summary(result.fit)
    assert summary["A1_pct"] + summary["A2_pct"] == pytest.approx(100.0)
    assert summary["I1_pct"] + summary["I2_pct"] == pytest.approx(100.0)
    for key in ("A1_pct", "I2_pct", "tau1_ns", "A1", "tau_int_ns"):
        assert model.error_key(key) in summary
    assert "A1_fit" in summary and "tau_amp_ns" not in summary
    assert model.mean_text(result.fit).startswith("τ_int = ")

    options = model.FitOptions(mean_lifetime="amplitude", decay_correction=False)
    assert options.fit_kwargs(2)["mean_lifetime"] == "amplitude"
    assert options.fit_kwargs(2)["decay_correction"] is False
    assert "mean_lifetime" not in model.FitOptions().fit_kwargs(2)
    other = model.compute_fit(handle, params, model.FitParams(n_exp=2), states,
                              options=options)
    summary = model.fit_summary(other.fit)
    assert "tau_amp_ns" in summary and "tau_int_ns" not in summary
    assert "A1_fit" not in summary            # nothing to compare without the correction
    assert model.mean_text(other.fit).startswith("τ_amp = ")
    with pytest.raises(ValueError, match="mean lifetime"):
        model.FitOptions(mean_lifetime="median").validate()


def test_lifetime_trace_uses_the_chosen_mean(handle):
    options = model.FitOptions(mean_lifetime="amplitude")
    signal = model.compute_lifetime_trace(handle, model.TraceParams(bintime=1.0),
                                          model.LifetimeTraceParams(bintime=60.0, n_exp=2),
                                          options=options)
    assert signal.meta["mean_lifetime"] == "amplitude"
    from kpfm_pl import mean_lifetime
    np.testing.assert_allclose(signal.y, mean_lifetime(signal.meta["amplitudes"],
                                                       signal.meta["taus"], "amplitude"))


@pytest.mark.parametrize("value,error,text", [
    (3.4167, 0.0512, "3.42 ± 0.05"),
    (3.4167, 0.0123, "3.417 ± 0.012"),
    (3.4167, 0.096, "3.4 ± 0.1"),
    (123.4, 37.0, "120 ± 40"),
    (2.5, float("nan"), "2.5"),
])
def test_format_uncertainty_rounds_to_the_error(value, error, text):
    assert model.format_uncertainty(value, error) == text


# -------------------------------------------------------------- IRF reconvolution
@pytest.fixture(scope="module")
def irf_handle():
    # The test data hold no IRF recording; the decay itself exercises the code paths.
    return model.load_irf(PULSE)


def test_irf_fit_through_the_model(handle, irf_handle):
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    irf_params = model.IRFParams(use=True, fit_background=True)
    result = model.compute_fit(handle, params, model.FitParams(n_exp=1), states,
                               irf=irf_handle, irf_params=irf_params)
    assert result.fit["reconvolution"] and result.extra["irf"]["source"] == str(PULSE)
    summary = model.fit_summary(result.fit)
    assert {"irf_shift_ns", "irf_shift_err_ns", "irf_fwhm_ns", "offset_err"} <= set(summary)
    payload = model.fit_payload(result)
    assert payload.metadata["parameters"]["irf"]["fit_background"] is True
    assert any("IRF" in s.label for s in payload.signals)
    # unused unless ticked
    plain = model.compute_fit(handle, params, model.FitParams(n_exp=1), states,
                              irf=irf_handle, irf_params=model.IRFParams(use=False))
    assert not plain.fit.get("reconvolution") and "irf" not in plain.extra


def test_irf_trace_kwargs_come_from_the_last_irf_fit(handle, irf_handle):
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    source = str(handle.path)
    assert model.irf_trace_kwargs(None, source, irf_handle) == (None, "no lifetime fit has "
                                                                 "been run yet")
    tail = model.compute_fit(handle, params, model.FitParams(n_exp=1), states)
    assert "did not use the IRF" in model.irf_trace_kwargs(tail, source, irf_handle)[1]
    irf_fit = model.compute_fit(handle, params, model.FitParams(n_exp=1), states,
                                irf=irf_handle, irf_params=model.IRFParams(use=True))
    assert "another file" in model.irf_trace_kwargs(irf_fit, "other.ptu", irf_handle)[1]
    assert "no IRF" in model.irf_trace_kwargs(irf_fit, source, None)[1]
    kwargs, reason = model.irf_trace_kwargs(irf_fit, source, irf_handle)
    assert reason is None and kwargs["irf_shift"] == irf_fit.fit["shift_ns"]
    assert kwargs["background_rate"] >= 0 and kwargs["scatter_fraction"] == 0.0
    signal = model.compute_lifetime_trace(handle, params,
                                          model.LifetimeTraceParams(bintime=60.0, n_exp=1),
                                          irf_kwargs=kwargs)
    assert signal.meta["reconvolution"] and signal.meta["irf_shift_ns"] == kwargs["irf_shift"]


MULTIHARP = DATA_DIR / "T3 Multiharp 150" / "LiveViewer_Multiharp_test_20261202-163733_120s_000.ptu"


def test_irf_detectors_text():
    assert model.irf_detectors_text(None) is None
    assert model.irf_detectors_text({2: 1.0}) == "detector 2"
    assert model.irf_detectors_text({1: 0.426, 2: 0.574}) == "1: 43 %, 2: 57 %"


@pytest.mark.skipif(not MULTIHARP.exists(), reason="MultiHarp test file missing")
def test_irf_of_two_detectors_follows_the_sample_alignment_and_selection():
    # only the alignment of the sample's load options applies to the IRF
    irf = model.load_irf(MULTIHARP, {"align_detectors": False, "dark_counts": 5.0})
    assert irf.reader.detector_alignment is None and irf.reader.dark_counts == 0.0
    sample = load_ptu(MULTIHARP, align_detectors=False)
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    irf_params = model.IRFParams(use=True)
    result = model.compute_fit(sample, params, model.FitParams(n_exp=1), states,
                               irf=irf, irf_params=irf_params)
    assert model.fit_summary(result.fit)["irf_detectors"] == "1: 42 %, 2: 58 %"
    model.apply_channels(sample, [2])
    result = model.compute_fit(sample, params, model.FitParams(n_exp=1), states,
                               irf=irf, irf_params=irf_params)
    assert model.fit_summary(result.fit)["irf_detectors"] == "detector 2"


# ------------------------------- fitted background and bins before the rise
def test_fit_window_kwargs_only_carry_prerise_when_switched_on():
    assert "prerise" not in model.FitParams().window_kwargs()
    kwargs = model.FitParams(prerise=True, prerise_gap=3.0).window_kwargs()
    assert kwargs["prerise"] is True and kwargs["prerise_gap"] == 3.0
    values = model.FitParams(mode="manual", start=1.5, prerise=True).window_values()
    assert values["prerise"] is True and values["prerise_gap"] == 2.0
    assert values["mode"] == "manual" and values["start"] == 1.5


def test_lifetime_trace_has_its_own_fit_window(handle):
    lt = model.LifetimeTraceParams()
    assert lt.window_kwargs() == model.FitParams().window_kwargs()
    assert lt.window_values() == model.FitParams().window_values()
    own = model.LifetimeTraceParams(mode="manual", start=1.0, end=20.0, prerise=True,
                                    prerise_gap=3.0, exclude_seam=False)
    kwargs = own.window_kwargs()
    assert kwargs["mode"] == "manual" and kwargs["start"] == 1.0 and kwargs["end"] == 20.0
    assert kwargs["prerise_gap"] == 3.0 and kwargs["exclude_seam"] is False
    # the lifetime trace's window reaches the per-bin fits, not the lifetime fit's
    params = model.TraceParams(bintime=1.0)
    default = model.compute_lifetime_trace(
        handle, params, model.LifetimeTraceParams(bintime=60.0))
    assert default.meta["exclude_seam"] and not default.meta["prerise"]
    signal = model.compute_lifetime_trace(
        handle, params, model.LifetimeTraceParams(bintime=60.0, mode="manual", start=1.0,
                                                  end=20.0, prerise=True,
                                                  exclude_seam=False))
    assert not signal.meta["exclude_seam"] and signal.meta["prerise"]
    assert not np.allclose(signal.y, default.y, equal_nan=True)


def test_tail_fit_with_fitted_background_and_prerise(handle):
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    options = model.FitOptions(weighting="mle")
    plain = model.compute_fit(handle, params, model.FitParams(n_exp=2), states,
                              options=options, irf_params=model.IRFParams())
    assert not plain.fit["fit_background"] and "fit_background" not in plain.extra
    assert "prerise_bins" not in model.fit_summary(plain.fit)

    fit = model.FitParams(n_exp=2, prerise=True)
    result = model.compute_fit(handle, params, fit, states, options=options,
                               irf_params=model.IRFParams(fit_background=True))
    assert result.fit["fit_background"] and not result.fit.get("reconvolution")
    assert result.extra == {"fit_background": True}
    assert result.fit["prerise"] and result.fit["prerise_points"] > 0
    assert result.fit["background"] > plain.fit["background"]
    assert result.fit["quality"]["n_params"] == 5
    summary = model.fit_summary(result.fit)
    assert summary["offset"] == pytest.approx(result.fit["background"])
    assert summary["offset_err"] > 0
    assert summary["prerise_bins"] == result.fit["prerise_points"]
    assert summary["fit_points"] == len(result.fit["t_fit"])
    payload = model.fit_payload(result)
    assert payload.metadata["parameters"]["fit_background"] is True
    assert payload.metadata["parameters"]["fit"]["prerise"] is True
    # other fitted bins: the BIC of the two fits is not comparable
    assert not model.same_fit_data(result, plain)
    assert model.compare_bic(result, [plain]).verdict == "not comparable"
    # the same bins with and without the fitted background are comparable
    fixed = model.compute_fit(handle, params, fit, states, options=options)
    assert model.compare_bic(result, [fixed]).verdict in ("better", "worse", "same")


def test_background_trace_kwargs_come_from_the_last_tail_fit(handle, irf_handle):
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    source = str(handle.path)
    assert model.background_trace_kwargs(None, source) == (None, "no lifetime fit has been "
                                                           "run yet")
    fixed = model.compute_fit(handle, params, model.FitParams(n_exp=1), states)
    assert "did not fit the background" in model.background_trace_kwargs(fixed, source)[1]
    irf_fit = model.compute_fit(handle, params, model.FitParams(n_exp=1), states,
                                irf=irf_handle,
                                irf_params=model.IRFParams(use=True, fit_background=True))
    assert "used the IRF" in model.background_trace_kwargs(irf_fit, source)[1]
    free = model.compute_fit(handle, params, model.FitParams(n_exp=2), states,
                             irf_params=model.IRFParams(fit_background=True))
    assert "another file" in model.background_trace_kwargs(free, "other.ptu")[1]
    kwargs, reason = model.background_trace_kwargs(free, source)
    duration = free.histogram.meta["acquisition_duration"]
    assert reason is None and set(kwargs) == {"background_rate"}
    assert kwargs["background_rate"] == pytest.approx(free.fit["background"] / duration)

    lt = model.LifetimeTraceParams(bintime=60.0, n_exp=1, prerise=True)
    signal = model.compute_lifetime_trace(handle, params, lt, irf_kwargs=kwargs)
    assert signal.meta["prerise"] and not signal.meta["reconvolution"]
    assert signal.meta["background_rate"] == kwargs["background_rate"]
    payload = model.lifetime_trace_payload(signal, source, params, lt)
    parameters = payload.metadata["parameters"]
    assert parameters["background_rate_per_s_and_bin"] == kwargs["background_rate"]
    assert parameters["lifetime_trace"]["prerise"] is True


def test_period_fraction_is_a_warning_threshold():
    options = model.FitOptions(period_fraction=0.8)
    assert options.diagnostics()["period_fraction"] == 0.8
    assert model.DIAGNOSTIC_DEFAULTS["period_fraction"] == 0.5
    with pytest.raises(ValueError, match="period_fraction"):
        model.FitOptions(period_fraction=-0.1).validate()


# ------------------------------------------------------------------ seam bins
def test_seam_bins_are_left_out_by_default_and_reported(handle):
    assert "exclude_seam" not in model.FitParams().window_kwargs()     # backend default
    assert model.FitParams(exclude_seam=False).window_kwargs()["exclude_seam"] is False
    assert model.FitParams(exclude_seam=False).window_values()["exclude_seam"] is False
    params, states = model.TraceParams(bintime=1.0), model.StateParams()
    result = model.compute_fit(handle, params, model.FitParams(n_exp=2), states)
    assert result.fit["seam_points"] == 1                  # the partly covered last bin
    assert model.fit_summary(result.fit)["seam_bins"] == 1
    kept = model.compute_fit(handle, params, model.FitParams(n_exp=2, exclude_seam=False),
                             states)
    assert kept.fit["seam_points"] == 0 and "seam_bins" not in model.fit_summary(kept.fit)
    assert len(kept.fit["t_fit"]) == len(result.fit["t_fit"]) + 1
    payload = model.fit_payload(kept)
    assert payload.metadata["parameters"]["fit"]["exclude_seam"] is False


def test_bin_runs_group_neighbouring_bins():
    assert model.bin_runs([], 0.1) == []
    assert model.bin_runs([1.0, 1.1, 1.2, 5.0, 9.0, 9.1], 0.1) == [(1.0, 1.2), (5.0, 5.0),
                                                                   (9.0, 9.1)]



# ------------------------------------------------ trigger ROIs and fit reuse
TRIGGERS = [(1, 0.0), (2, 10.0), (3, 20.0), (4, 30.0), (5, 40.0), (6, 50.0), (7, 60.0)]


def test_trigger_rois_repeat_every_step():
    rois, skipped = model.trigger_rois(TRIGGERS, 2, 3, step=2, y_max=50.0)
    assert skipped == 0
    assert [(r["x_min"], r["x_max"]) for r in rois] == [(10.0, 20.0), (30.0, 40.0),
                                                        (50.0, 60.0)]
    assert all(r["y_min"] == 0.0 and r["y_max"] == 50.0 for r in rois)
    # a longer window with step 3: 2-4, 5-7
    rois, _ = model.trigger_rois(TRIGGERS, 2, 4, step=3, y_max=1.0)
    assert [(r["x_min"], r["x_max"]) for r in rois] == [(10.0, 30.0), (40.0, 60.0)]
    # step 0: only once; offsets move both ends inwards
    rois, _ = model.trigger_rois(TRIGGERS, 2, 3, step=0, start_offset=1.0, end_offset=0.5,
                                 y_max=1.0)
    assert [(r["x_min"], r["x_max"]) for r in rois] == [(11.0, 19.5)]
    rois, skipped = model.trigger_rois(TRIGGERS, 2, 3, step=2, start_offset=6.0,
                                       end_offset=5.0, y_max=1.0)
    assert rois == [] and skipped == 3


def test_trigger_rois_reject_bad_input():
    with pytest.raises(ValueError, match="Trigger 9"):
        model.trigger_rois(TRIGGERS, 2, 9, y_max=1.0)
    with pytest.raises(ValueError, match="after"):
        model.trigger_rois(TRIGGERS, 3, 2, y_max=1.0)
    with pytest.raises(ValueError, match="offsets"):
        model.trigger_rois(TRIGGERS, 2, 3, start_offset=-1.0, y_max=1.0)


def test_all_counts_top_and_roi_numbers_text():
    signal = Signal(np.arange(3.0), np.array([1.0, 9.0, 4.0]))
    assert model.all_counts_top(signal) == 11.0
    assert model.roi_numbers_text([0]) == "ROI 1"
    assert model.roi_numbers_text([0, 1, 2, 4, 6, 7]) == "ROIs 1–3, 5, 7–8"


def test_join_roi_traces_sorts_by_time_and_labels_the_rois():
    a = Signal(np.array([30.0, 31.0]), np.array([2.0, 3.0]),
               meta={"counts": np.array([5, 6]), "bintime": 1.0, "roi": {"x_min": 30.0},
                     "count_check": None, "weighting": "poisson"})
    b = Signal(np.array([10.0, 11.0]), np.array([4.0, np.nan]),
               meta={"counts": np.array([7, 8]), "bintime": 2.0, "roi": {"x_min": 10.0},
                     "count_check": {"passed": True}})
    joined = model.join_roi_traces([(0, a), (2, b)], "all")
    np.testing.assert_array_equal(joined.x, [10.0, 11.0, 30.0, 31.0])
    np.testing.assert_array_equal(joined.meta["roi_index"], [2, 2, 0, 0])
    np.testing.assert_array_equal(joined.meta["counts"], [7, 8, 5, 6])
    assert joined.meta["roi_numbers"] == [1, 3]
    assert joined.meta["roi_bintimes"] == [1.0, 2.0]
    assert joined.meta["weighting"] == "poisson" and "roi" not in joined.meta
    with pytest.raises(ValueError, match="No ROI"):
        model.join_roi_traces([])


def test_cache_key_ignores_settings_the_fit_start_does_not_use():
    handle = load_ptu(PULSE)
    base = {"roi": ROI_A, "bintime": 5.0, "mode": "manual", "start": 1.0, "end": None}
    key = model.BinFitCache.key(handle, {**base, "fraction": 0.9, "smoothing": 1.0})
    assert key == model.BinFitCache.key(handle, {**base, "fraction": 0.5,
                                                 "progress": print})
    assert key == model.BinFitCache.key(handle, {**base, "exclude_seam": True,
                                                 "prerise": False, "prerise_gap": 9.0,
                                                 "min_counts": None})
    assert key != model.BinFitCache.key(handle, {**base, "start": 2.0})
    handle.reader.dark_counts = 5.0         # state of the file is part of the key
    assert key != model.BinFitCache.key(handle, base)


def test_all_rois_lifetime_trace_and_flid_share_their_fits(tmp_path):
    from kpfm_pl.gui.models import flid as flid_model
    handle = load_ptu(PULSE)          # own reader: an empty fit cache
    params = model.TraceParams(bintime=2.0)
    empty = {"x_min": 0.0, "x_max": 100.0, "y_min": 1e6, "y_max": 2e6}
    rois = [ROI_B, empty, ROI_A]
    lt = model.LifetimeTraceParams(bintime=None, all_rois=True)
    calls = []
    signal = model.compute_lifetime_trace(handle, params, lt,
                                          lambda d, t: calls.append((d, t)), rois=rois)
    assert calls and calls[-1][0] == calls[-1][1]
    assert signal.meta["reused_rois"] == [] and signal.label.endswith("all ROIs")
    assert [i for i, _ in signal.meta["skipped_rois"]] == [1]
    assert signal.meta["roi_numbers"] == [1, 3]
    assert np.all(np.diff(signal.x) > 0)
    assert set(signal.meta["roi_index"].tolist()) == {0, 2}
    inside = signal.x[signal.meta["roi_index"] == 2]
    assert inside.min() >= ROI_A["x_min"] and inside.max() < ROI_A["x_max"]
    payload = model.lifetime_trace_payload(signal, str(PULSE), params, lt, rois=rois)
    assert payload.metadata["parameters"]["skipped_rois"] == [2]
    text = write_payload_csv(tmp_path / "lt.csv", payload).read_text(encoding="utf-8")
    assert "roi" in next(line for line in text.splitlines() if not line.startswith("#"))

    # The FLID with the same settings reuses every ROI's fits ...
    flid = flid_model.FlidParams(lifetime_bins=10, intensity_bins=10)
    assert model.bin_fit_differences(lt, flid, params) == []
    result = flid_model.compute_flids(handle, params, flid, [ROI_B, ROI_A])
    assert result.reused == [0, 1]
    fitted = result.entries[1].traces["fit"]
    rows = signal.meta["roi_index"] == 2
    np.testing.assert_array_equal(fitted.y, signal.y[rows])
    # ... a single-ROI lifetime trace too, but not with other settings.
    one = model.compute_lifetime_trace(
        handle, params, dataclasses.replace(lt, all_rois=False, roi=0), rois=[ROI_A])
    assert one.meta["reused_rois"] == [0] and one.label.endswith("ROI 1")
    other = dataclasses.replace(flid, n_exp=2)
    assert model.bin_fit_differences(lt, other, params) == ["exponentials"]
    assert flid_model.compute_flids(handle, params, other, [ROI_A]).reused == []


def test_bin_fit_differences_compare_the_effective_settings():
    from kpfm_pl.gui.models import flid as flid_model
    lt = model.LifetimeTraceParams()                  # own bin time 0.5 s
    flid = flid_model.FlidParams()                    # the time trace's bin time
    assert model.bin_fit_differences(lt, flid, model.TraceParams(bintime=0.5)) == []
    assert model.bin_fit_differences(lt, flid, model.TraceParams(bintime=1.0)) == ["bin time"]
    # the edge fraction is not used by a manual fit start
    manual = dataclasses.replace(lt, mode="manual", fraction=0.5)
    flid_manual = dataclasses.replace(flid, mode="manual", bintime=0.5)
    assert model.bin_fit_differences(manual, flid_manual, model.TraceParams()) == []
    assert "mean arrival" in model.bin_fit_differences(
        lt, dataclasses.replace(flid, method="mean_arrival"), model.TraceParams())[0]
    # copying the shared settings makes them equal
    copied = model.LifetimeTraceParams(**dataclasses.replace(flid, n_exp=2).bin_fit_values())
    assert model.bin_fit_differences(copied, dataclasses.replace(flid, n_exp=2),
                                     model.TraceParams(bintime=0.1)) == []
