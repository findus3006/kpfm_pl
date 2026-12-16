# AGENTS.md

Guidance for AI coding agents working in the `kpfm_pl` repository.

## What this project is

`kpfm_pl` is a small, well-structured Python toolbox for loading and
correlating data from combined **KPFM**, **photoluminescence** (PicoQuant PTU /
TCSPC, T3 and T2 mode) and **AFM** (JPK) experiments. It targets a research lab workflow, not a
general audience, so clarity and correctness matter more than feature breadth.

Design goals to preserve:

- **One package, three file types** – PTU (`.ptu`), Zurich lock-in (`.txt`),
  JPK AFM (`.jpk`).
- **Consistent return format** – every loader/analysis call returns a
  plotting-friendly `Signal` or `Image` (dict-like, with
  `x`/`y`/`label`/`units`/`meta`).
- **No plotting in the core** – data is returned ready for matplotlib.
  Plotting/matplotlib lives only in `plotting.py` and `selector.py` and is
  imported lazily so the base package stays headless-friendly.
- **Flexible getters** over hard-coded, side-effect-heavy methods.

## Repository layout

```
src/kpfm_pl/
    __init__.py     public API (+ lazy matplotlib/GUI attributes)
    core.py         Signal / Image containers (the common return format)
    ptu.py          PTU  – PicoQuant TTTR T3/T2 loader (time trace, lifetime, FLID)
    zurich.py       Zurich – lock-in .txt loader (KPFM, triggers)
    jpk.py          JPK    – AFM image loader (calibrated channels)
    match.py        Match  – align a PL time trace with a KPFM signal
    fitting.py      MultiExpFit, IRFReconvolutionFit + 2-D Gaussian helpers
    database.py     build/query a searchable databank of measurement pairs
    utils.py        pure signal-processing helpers (smooth, resample, ...)
    io.py           file dialogs + measurement-pair sorting (lazy tkinter)
    selector.py     optional interactive matplotlib ROI selectors
    plotting.py     optional plotting helpers (cmaps, colorbars, wheel zoom/pan, ROIs)
    gui/            optional PySide6 desktop GUI (`kpfm-pl-gui`), see below
        app.py          MainWindow (tabs, log dock, status bar) + run()
        context.py      AppState (loaded files) + AppContext (dialogs, loading)
        workers.py      JobRunner: background jobs, progress, cancel
        canvas.py       PlotPanel: embedded matplotlib + figure/CSV export
        forms.py        ParamForm: labelled parameter fields
        fit_options.py  Advanced fit settings dialog (guesses, bounds, weighting)
        export.py       CSV / figure export with metadata (Qt-free)
        logcapture.py   print()/warnings -> log panel
        wheel.py        WheelGuard: the wheel only changes a focused field
        models/         Qt-free workflow logic, one module per tab
        tabs/           one widget per workflow (ptu = PL lifetime incl. ROIs/FLID/
                        intensity histogram,
                        g2 = antibunching of two T2 detectors,
                        correlate, jpk, jpk_shift = drift between up to 4 scans,
                        database); rois.py = RoiEditor
src/examples/       runnable scripts + a `Test data/` folder of sample files
tests/              pytest suite
docs/               per-module manuals (ptu, zurich, jpk, match, database, plotting, gui)
```

## Environment & commands

- OS: Windows; shell: PowerShell. Do **not** use `cd` in commands – set the
  working directory instead.
- Python `>=3.10`.
- Install: `pip install -e .[dev]` (adds `pytest`, `pytest-qt`, `matplotlib`
  and `PySide6`).
- Runtime deps: `numpy`, `scipy`, `tifffile`. Matplotlib is optional (`plot` /
  `gui` / `dev` extras); PySide6 only for the GUI (`gui` / `dev` extras).
- Start the GUI: `kpfm-pl-gui` or `python -m kpfm_pl.gui`.
- Run tests: `pytest` (config in `pyproject.toml`, `testpaths = ["tests"]`).

## Conventions to follow

- **Return `Signal`/`Image`, not raw arrays**, from public loader/analysis
  methods. Populate `label`, `units` (`{"x","y"}` or `{"x","y","z"}`) and use
  `meta` for extra context (triggers, fit params, matrices, ...).
- **Triggers** are a single point `{"index", "time"}` (`utils.TriggerPoint`)
  or a chronological `list` of such points. Build them with
  `utils.trigger_points(times, axis)`, which snaps each time onto the axis so
  `axis[index] == time` always holds. Loaders return lists; `Match` consumes
  them. There is no left/right pair format any more.
- **`Match` only aligns and resamples** (shift + shared grid over all data).
  No amplitude scaling or statistics in the core – users do that in post on
  the output of `Match.extract`.
- **Keep the core headless.** Never add a top-level `import matplotlib`; put
  plotting behind lazy imports (see `__init__.__getattr__` and the local
  `import matplotlib.pyplot as plt` inside functions).
- **Pure helpers go in `utils.py`** (no I/O, no plotting) so they stay easy to
  test.
- **Public API** is declared in each module's `__all__` and re-exported from
  `src/kpfm_pl/__init__.py`; update both when adding public symbols.
- **Comments/docstrings**: this codebase deliberately keeps explanatory
  docstrings and a few inline comments. Do not strip them. Match the existing
  NumPy-style docstring format when adding new public functions.

## GUI rules (`kpfm_pl.gui`)

- **The backend never depends on the GUI.** Nothing outside `gui/` imports
  it, and `kpfm_pl/__init__.py` does not re-export it. The GUI uses only the
  public backend API. Backend changes made for the GUI must be generic and
  backward compatible (e.g. the optional `progress` callback of
  `PTU.flid`/`PTU.lifetime_trace`).
- **Qt-free models, thin widgets.** Workflow logic (parameter dataclasses,
  ordered backend calls, export payloads) goes in `gui/models/*.py` without Qt
  imports; `gui/tabs/*.py` only build widgets and plot. `gui/export.py` is
  Qt-free too.
- **PTU caches its last time trace.** `threshold`, `lifetime_histogram()` and
  `laser_triggers` read it, and ROI/FLID/lifetime-trace calls replace it. GUI
  models therefore rebuild the trace with the current parameters before any
  cache-dependent call, holding `LoadedFile.lock` for the whole sequence.
- **Never block the GUI thread.** Slow calls go through `BaseTab.run_job` /
  `JobRunner.submit`; pass the job's `progress` to backend `progress=`
  arguments so the Cancel button works.
- **No pyplot figures and no blocking helpers in the GUI.** Use `PlotPanel`
  (a plain `matplotlib.figure.Figure`), not `plt.figure`, `plt.show`,
  `make_circle`, `crop_roi`, `set_scaled_rcparams` or the tkinter dialogs in
  `io.py`.
- Name clash: import Qt's signal as `from PySide6.QtCore import Signal as QtSignal`.
- Exports carry metadata built with `export.build_metadata` (sources,
  parameters, results, version).

## Testing discipline

- Add or update tests under `tests/` for any behavioural change. The suite
  covers `utils`, `fitting`, `core`, `plotting`, `selector`, the loaders
  (`ptu`, `zurich`, `jpk`), `match` and `database`. Synthetic PTU files of
  any record format are written with `tests/ptu_writer.py`. Interactive helpers are
  tested on the Agg backend by dispatching synthetic `MouseEvent`s.
- GUI tests (`tests/test_gui_*.py`) run headless: `tests/conftest.py` sets
  `QT_QPA_PLATFORM=offscreen`. Test models with plain pytest and widgets with
  `pytest-qt` (`qtbot`); wait for background jobs with
  `qtbot.waitUntil(lambda: not runner.busy)`. Monkeypatch file dialogs.
- Prefer synthetic/in-memory fixtures over large binary files where possible.
- Do not weaken or delete existing tests without an explicit reason.

## Documentation

- User-facing docs live in `docs/` (one manual per module) and `README.md`.
- When you change a public API, update the relevant `docs/*.md`, the
  `README.md` quick-start/examples, and the example scripts in `src/examples/`
  if they use the changed call.
- The example scripts double as living documentation; keep them runnable
  against the files in `examples/Test data/`. A legacy script `example_correlate_legacy.py` 
  is provided to verify the functionality of the legacy files.
- The docs are supposed to be manuals for a user that knows about the scientific context
  but not the code. Dont treat them like a developer notes.

## Gotchas specific to this codebase

- **PTU `laser_pulse` flag** refers to the pulse generator in the laser driver
  (e.g. a 10 MHz laser emits a pulse every 100 ns, used as the PicoHarp sync).
  `True` is the default (and how data is recorded now): the pulse generator
  runs throughout the whole file regardless of whether the laser light is on,
  so laser triggers are read from the marker channel (`laser_triggers` /
  `get_markers`). `laser_pulse=False` is a legacy work-around for files with no
  marker: it centres/zero-pads the non-zero part of the trace and stores its
  two edges as a trigger list in `meta["triggers"]`. Bad practice, kept only
  for compatibility; `Match(...).extract(m.triggers[0], m.triggers[-1])`
  reproduces the legacy left/right window.
- **PTU record formats**: the decoder is chosen from the header tag
  `TTResultFormat_TTTRRecType` (`ptu.RECORD_TYPES`, following PicoQuant's
  `Read_PTU.py`); files without the tag are PicoHarp 300 T3. Records are
  decoded with NumPy in blocks (`_decode_records`), carrying the overflow
  count between blocks. Detector channels are 1-based everywhere (raw
  channel + 1, except PicoHarp 300 T3 whose routing channels already are).
- **PTU T2 files** are converted to the T3-like `events` table on load. With
  laser pulses on the sync channel the delay to the last pulse (modulo the
  measured period, so sync dividers and lost syncs fold back) becomes the
  lifetime bin; without them `has_lifetime` is `False`, `events[:, 0]` is the
  time tag (`_sync_unit`) and lifetime methods raise via `_require_lifetime`.
  Marker counts are sync numbers for T3 and time tags for T2
  (`_marker_unit`). T2 is tested on synthetic files only (writers in
  `tests/ptu_writer.py`) until real files are available.
- **PTU detector selection** (`set_channels`) swaps `events`/`_raw_dtime` for
  a subset of `_all_events`/`_all_raw_dtime` and re-applies the lifetime
  shift; `photon_times`/`photon_channel` always cover all photons. `PTU.g2`
  and `PTU.detector_trace` work from them and must stay independent of
  `set_channels` and of the cached time trace (the *Antibunching* tab
  shares the reader with the *PL lifetime* tab).
- **PTU seam bins** (`seam_bins`): bins not fully inside one laser period are
  left out of every lifetime fit by default (`exclude_seam`). Use that one
  mask; do not add per-fit special cases again.
- **Zurich time axis** is exported negative and reversed – the parser flips it
  to forward time. Don't "fix" this again.
- **Zurich triggers vs. averaged signal**: pass `reference=<averaged Signal>`
  to `laser_triggers` so trigger indices line up with the binned axis used by
  `Match`.
- **Zurich flanks**: `laser_triggers` reports rising flanks only by default,
  matching the PicoHarp marker channel. Current trigger streams are short
  pulses (one rising flank per event). Legacy trigger streams are a level that
  *drops* at laser-on, so legacy files need `flank="both"`.
- **JPK images** are flipped vertically on load; only the thumbnail page
  carries the scan factors `dx`/`dy`. Channel calibration is keyed by a private
  TIFF tag (see `_CHANNEL_CALIBRATION`).
- **IRF reconvolution** needs the lifetime window to cover a whole laser
  period and an IRF with the same resolution and period (`PTU.irf_histogram`
  checks both). The per-bin fits take δ/B/s from a fit of the summed
  histogram; the GUI refuses to guess them.
- **PTU files can be untrusted input**: string/blob lengths are validated
  against the remaining file size (`_read_length_prefixed`). Preserve these
  bounds checks.

## Workflow
- You may invoke subagents to handoff tasks to speed up work or to minimize context window size.
- Always ask the user to clarify ambiguity in features and prompts (the user might be dumb). Rather ask more than less.
- Always ask the user for approval if a backend change is necessary. 
- You have free reign over the frontend, as long as the requested features and changes are implemented.
- Read Changes.md to see what needs doing and update it afterwards.
- Update the version when changes are made. Increment version number in a reasonable manner.
- You can commit and push to main straigh away. 
- Dont access any files outside the project folder withpout asking for approval first.

## Scope & safety
- Do not create scratch files, notebooks or scripts in the repo root. Keep the
  workspace clean.