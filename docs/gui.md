# Graphical interface (`kpfm_pl.gui`)

A desktop application for analysing KPFM, photoluminescence (PTU) and AFM (JPK)
measurements without writing code. It uses the same functions as the Python
package, so its results match the scripts in `examples/`.

## Installing and starting

```bash
pip install -e .[gui]       # once: adds PySide6 and matplotlib
kpfm-pl-gui                 # start the program
python -m kpfm_pl.gui       # same, if the command above is not found
```

On Windows you can also double-click `KPFM-PL-GUI.bat` in the repository
folder; it runs the code in `src/` directly (dependencies still need
`pip install -e .[gui]`).

`kpfm-pl-gui` is created by `pip install`. If the command is not found
although the package imports, the installation predates the GUI: run
`pip install -e .[gui]` again (or use `python -m kpfm_pl.gui`).

## The window

- **Tabs** (top): one per workflow, described below.
- **Controls** (left of each tab): a short how-to, then the settings grouped
  by step. **Hover over any field** for an explanation of what it does. The
  mouse wheel scrolls the column; it only changes a number or a drop-down
  **after you click into it** (click on empty space in the column to stop
  that again), so scrolling past a field cannot change it by accident.
- **Plots** (right): every plot has
  - the matplotlib toolbar (Home resets the view, the arrows step back and
    forward through views),
  - **mouse wheel** to zoom around the cursor (hold **Shift** for x only,
    **Ctrl** for y only) and **middle-button drag** to pan,
  - **Save figure…** (PNG, SVG or PDF) and **Export data (CSV)…**.
- **Settings** menu: **Advanced fit settings…** of the *PL lifetime* tab
  (see below), and two tick boxes for the *PL lifetime* tab:
  **Auto-compute intensity histograms** and **Auto-compute lifetime
  histogram** (both on by default; the choice is remembered at the next
  start). Turn them off for large files or many ROIs, where recomputing after
  every change is slow; the histograms are then made with the buttons
  *Compute intensity histogram* (group *Intensity histogram*) and *Compute
  lifetime histogram* (group *Lifetime fit*), which only appear while the
  setting is off.
- **Log** (bottom): what the program did, plus warnings (orange) and errors
  (red). If something looks wrong, check here first.
- **Status bar**: the loaded files, the running computation with a progress
  bar, and a **Cancel** button for long fits.

Files are opened from the **File** menu (Ctrl+O PTU, Ctrl+K Zurich, Ctrl+J
JPK) or the *Open…* buttons in the tabs. One file of each kind is open at a
time, and all tabs share it: a PTU file opened in the *PL lifetime* tab is
also used by *Correlate*. The *AFM shift* tab is the exception: it keeps its
own list of up to four `.jpk` files.

## Exported files and their metadata

Both export types record how the data was produced: analysis name, date,
`kpfm_pl` version, the source file(s), every parameter set in the tab and the
main results (fitted lifetimes, time shift, ROI bounds, statistics, …).

- **CSV**: starts with `# key: value` comment lines holding the metadata,
  then one header row with names and units, then the data. Empty cells are
  missing values (e.g. failed fits). Images (FLID maps, AFM channels) are
  written as a matrix: the first row holds x, the first column holds y.
  A plot with several images (e.g. three AFM channels) writes **one CSV per
  image**: choosing `scan.csv` in the dialog writes `scan_<channel>.csv` for
  every channel.
  Reading it back: `pandas.read_csv(path, comment="#")`; Origin and Excel
  can skip the `#` lines on import.
- **Figures**: the metadata is stored as JSON inside the file (PNG text
  field "Description", SVG description, PDF subject).

## PL lifetime (PTU)

Everything about one `.ptu` file in one tab: time trace, regions of interest
(ROIs), intensity histograms, lifetime fits, lifetime trace and FLID maps (like
`examples/example_ptu.py` and `examples/example_flid.py`). Click a group
title on the left to fold it away. The method behind the fits is explained
in [lifetime_fitting.md](lifetime_fitting.md).

### Opening a file

Under the file name a line states how the file was recorded (device, T3 or
T2 mode, detectors) and, for several detectors, how they were aligned.

- **Detector**: files with several detectors offer *All detectors* (summed,
  the default) or one of them. The choice is applied with *Update time
  trace*, used by everything computed from the trace (also in *Correlate*),
  listed in the fit table and recorded in the exports. Opening a file resets
  it.
- **Align detectors** (files with several detectors, default *Auto*): the
  detectors are lined up in time when the file is read, by the delay between
  the rising edges of their decays (cable lengths, trigger edges). The
  summed decay then has one sharp rise and g2 is centred at zero; the
  information line gives each delay with its uncertainty, e.g. *2: +2.892 ±
  0.013 ns*. *Off* keeps the recorded times; *Given delays* corrects the
  delays you type in (positive: the detector is late; prefilled with the
  measured ones). Press **Reload with this alignment** to read the file
  again (fits, ROIs and the lifetime shift are reset); the choice is kept
  for the files opened afterwards. The fit table lists the corrected delays.
  See [ptu.md](ptu.md#aligning-the-detectors).
- **T2 files** with laser pulses on channel 0 behave like T3 files. T2 files
  without laser pulses (PicoHarp 300 with two detectors) have no lifetime
  information: the time trace, triggers, *Correlate* and *Antibunching* work,
  while the fits, the lifetime trace, the FLIDs and the lifetime shift are
  greyed out and the plots say why. See
  [ptu.md](ptu.md#record-formats-t3-and-t2).
- **Lifetime shift** (default *Off*): a salvage for recordings with a wrong
  sync offset, where the decay starts late in the lifetime window and its
  tail continues at the window start. *Auto* rotates the lifetime axis so the
  histogram peak sits at 5 ns, *Manual* shifts by the given ns. It is applied
  with *Update time trace*, shown under the control, in the fit table and the
  plot titles, and recorded in the exports. Opening a file resets it to
  *Off*. See [ptu.md](ptu.md#lifetime-shift-salvaging-a-wrong-sync-offset).

Continuous-wave files have no lifetime information; the tab says so and
disables the analysis.

**Cut the file** saves a shorter copy of the file, e.g. without the dark
counts recorded after the experiment ended (laser switched off, recording
still running). Only the end is cut; the original file is not changed.

- **Keep until** (s): everything recorded up to this time is copied
  unchanged (photons, markers, lifetimes, times); later records are left
  out. It starts at the full length of the file. Whenever it is shorter, the
  time trace shows it as a dashed purple line marked *cut*, with the part
  that would be cut away shaded grey.
- **Suggest end** finds where the emission ends for good. The photons of all
  detectors are binned (about 1000 bins over the file, 0.1–10 s each); the
  dark level is the median of the last 5 % of the bins, and the emission
  ends with the last bin that lies more than five Poisson standard
  deviations above it. *Keep until* is set to that time plus **Dark kept
  after** (default 60 s: that much of the dark counts stays in the cut file
  as a dark-count reference),
  and a line under the buttons reports the end of the emission and the dark
  count rate. If the dark part does not cover more than the last 5 % of the
  file, nothing is found and nothing is suggested; enter *Keep until* by hand
  then.
- **Save cut file…** asks where to save (suggested: `<name>_cut.ptu` next to
  the original), writes the copy with a corrected header (number of records,
  acquisition time) and opens it in the tab. It runs in the background and
  can be cancelled. The open file itself cannot be overwritten.

The sidecar files of the acquisition software (e.g. `_meta.json`) are not
copied. See [ptu.md](ptu.md#cutting-off-the-end-of-a-recording).

### The time trace

Photons per time bin. Set the *Bin time* and the window: *Start at* / *End
at* is a *Time* or a *Trigger*, chosen from a drop-down of all laser triggers
of the file (`#2 – 482.048 s`, numbered as in the plot). The chosen trigger
numbers are kept when you open the next file. Then *Update time trace*. Red
dashed, numbered lines are the laser triggers. For old recordings without
laser markers, untick *Laser markers* (the trace is then centred and its two
edges serve as triggers). *Dark counts* (per second) are the fixed background
of the fits and are subtracted before mean arrival times are taken.

### Choosing photons: ROIs and on/off states

- **Regions of interest**: on the trace, **left-drag** draws a box, dragging
  inside moves it, dragging an edge, a corner or a handle resizes it (the
  cursor shows which; the handles keep their size on screen when you zoom),
  **Delete** removes the selected box. The list shows every ROI in its
  colour; *Add ROI from numbers* adds an exact box. An ROI is a time window
  *and* a range of counts per bin, so it belongs to the bin time it was drawn
  at: when you change the bin time, the count ranges are rescaled. The
  lifetime fit and the antibunching tab use the ROIs at the trace's bin
  time. The lifetime trace and the FLIDs can have their own bin time (see
  below); their ROI count ranges are then scaled by the ratio of the bin
  times.
- **ROIs between laser triggers**: below the ROI list, pick *From trigger*
  and *To trigger* (numbers as in the plot) and *Repeat every* n triggers.
  *Add ROIs from triggers* then adds one ROI from trigger 2 to 3, the next
  from 4 to 5, 6 to 7, … (with *Repeat every 2*) up to the last trigger in
  the trace; *Repeat every 0* adds only the first one. *Skip after opening*
  and *Stop before closing* shorten every ROI at its start and end, e.g. to
  leave out the switching transient of the laser. These ROIs take all count
  levels (from 0 to 10 % above the trace maximum). The note below the
  fields lists the ROIs that would be added. Existing ROIs are kept (*Clear
  all* removes them), and the new ones can be edited like drawn ones.
- **On/off states**: bins above *On state* (% of the maximum) form the on
  state, bins below *Off state* the off state. The thresholds are drawn on
  the trace.

### Intensity histogram

The plot tab *Intensity histogram* shows how often each count level occurs
in the time trace: the time bins of the displayed trace are sorted by their
number of photons. A blinking emitter shows one peak per intensity state
(e.g. an off peak near the dark counts and an on peak), an ensemble one
broad peak. It is computed from the displayed trace, so it always uses the
trace's bin time (change *Bin time* and press *Update time trace* for
another one), and it also works for T2 files without laser pulses.

- One panel for the whole time window and **one panel per ROI** in the ROI's
  colour (5 ROIs give 5 ROI panels). A time bin belongs to an ROI with the
  same rule as for the fits: it lies in the ROI's time window *and* its
  counts lie in the ROI's count range. With more than four panels they are
  arranged in a grid. All panels share the same histogram bins and counts
  axis.
- The title of every panel gives the mean and the standard deviation of the
  counts per time bin and the number of time bins N.
- The on/off thresholds of *On/off states* are drawn as vertical lines
  (dashed: on, dotted: off) when they are set.
- Settings (group *Intensity histogram* on the left): *Histogram bin width*
  in counts (unchecked: a whole number giving about 100 histogram bins, 1
  for low count rates); *Y axis* *Fraction of time bins* (each histogram
  sums to 1, so ROIs of different length compare; default) or *Number of
  time bins*; *Log scale*; *Whole time window* also with ROIs.
- The last time bin of a file is usually shorter than the bin time and holds
  fewer photons; such bins are left out (the note below the settings says
  how many).

The plot follows the ROIs, the on/off states and the settings at once
(unless *Settings → Auto-compute intensity histograms* is off: then the plot
asks you to press *Compute intensity histogram* after every change instead of
showing outdated panels).

**Pop-out windows.** Double-click a panel, or choose it under *Region* and
press *Pop out histogram*, to open that histogram in its own window: full
toolbar (zoom, pan, Home), its own *Histogram bin width* (automatic for that
region's counts alone, so a dim ROI gets fine bins), *Y axis* and *Log
scale*, and its own figure and CSV export. The window keeps the histogram it
was opened with; later ROI changes do not alter it.

### Fitting a lifetime

*Histogram of* chooses the photons: the whole trace, the on or off state,
one ROI, *All ROIs combined*, or *Each ROI separately* (one fit per ROI,
overlaid in the ROI colours). Choose the number of exponentials and where the
fit window starts:

- *Falling edge (fraction)* (default): after the maximum, where the decay has
  fallen to *Edge fraction* of it. This follows the shape of the peak, so
  on a flat, noisy top (slow decays, few photons) it starts at a different
  time in every histogram.
- *Manual (start/end after the rise)*: *Start* and *End* in ns after the
  rising edge (default start 1 ns, −2 ns with *use IRF* so that the
  reconvolution sees the rise; end = end of the histogram), or drag
  across the histogram plot. One start for every histogram keeps a series
  of fits comparable, e.g. *Each ROI separately* over a power series.

Then *Fit lifetime*. The fit works on the raw counts.

The time axis of the histogram plot starts at the **rising edge** (0 ns,
dotted line): the half height of the rise, the moment of excitation. The
fitted amplitudes refer to it, so they say how much of each component the
laser pulse produced, and the decays of several ROIs line up at the rise.
The table row *Time zero* gives the position of the rise on the lifetime
axis; if a histogram has no rise (dark counts only), its maximum is used
and the row says so. Until version 1.24 the zero was the highest bin. At low
counts that bin lies anywhere on a flat top, so curves looked shifted by
several ns and fast amplitudes came out too small. See
[lifetime_fitting.md](lifetime_fitting.md#2-the-tail-fit). The log warns
when a component has decayed before the fit window starts: its amplitude is
then not determined by the data. With *Settings → Auto-compute lifetime histogram*
off, *Update time trace* no longer computes the histogram shown before a fit;
*Compute lifetime histogram* shows the histogram chosen under *Histogram of*
(replacing a fit in the plot).

**The results.**

- The *Components* table has one row per exponential: τ ± error, **A (%)** =
  Aᵢ / Σ Aⱼ (amplitude fraction), **I (%)** = Aᵢτᵢ / Σ Aⱼτⱼ (intensity
  fraction, share of the photons), both with errors, **A (counts)**, the
  amplitude in counts per bin, and *A fitted (counts)* (see *Incomplete
  decay* below). Its last row is the mean lifetime in the τ column:
  **τ_int** = Σ Aᵢτᵢ² / Σ Aᵢτᵢ (the mean photon arrival time) or **τ_amp** =
  Σ Aᵢτᵢ / Σ Aᵢ (e.g. for quenching/FRET), as chosen in *Advanced fit
  settings*, also shown in the plot title. With *Each ROI separately* the
  rows are grouped per ROI and labelled in the ROI colour.
- The *Fit* table lists everything else: fit statistic, offset, χ²ᵣ, BIC,
  R², convergence, fit window and, where used, bins before the rise, seam
  bins, lifetime shift, detectors and the IRF parameters (one column per
  ROI). Hover over a row or column title for its meaning.
- **χ²ᵣ** (reduced chi-squared with Poisson weights), also in the plot title:
  ≈ 1 (green) means the fit describes the histogram within photon noise;
  clearly larger values (orange) mean systematic deviations, e.g. one
  exponential too few. R² is close to 1 for almost any decay. The panel below
  the histogram shows the **weighted residuals** (counts − fit) / √counts,
  which should scatter around 0 without structure.
- **BIC**: every fit is compared with the previous *Fit* click. If that fit
  used the same histogram, window and statistic, the table, a coloured line
  above the plot title and the log show ΔBIC: **green** when the new fit is
  better by more than the threshold, **red** when it is worse (typically an
  added component that only fits noise), **gray** when both are about equally
  good. Otherwise only the BIC is shown, in gray, as "not comparable". Fit 1,
  then 2, then 3 exponentials and keep the last green one.
- **Warnings** in the log: an amplitude compatible with zero or carrying
  almost no intensity, two lifetimes that have merged, a parameter that ended
  at one of its bounds, or (with a fitted background) a lifetime above half
  the laser period.

**Background, bins before the rise, seam bins.**

- *fit background B* (off by default) fits the constant background instead
  of fixing it at the dark counts, with or without the IRF. Use it when the
  histogram sits on a pedestal the dark counts do not cover (afterpulsing,
  stray light, emission much slower than the laser period); a fixed
  background that is too low ends up in the longest lifetime. The *Offset*
  row then shows the fitted value ± error. A fitted background and a lifetime
  above half the laser period are barely separable; the log warns then.
- *Before the rise: also fit these bins* (off by default, tail fit only):
  the bins before the rising edge hold the tail of the previous laser pulse
  and are fitted at their time since that pulse, which extends the observed
  decay to the whole laser period. Meant for decays that have not reached the
  background within one period. *Gap before rise* (default 2 ns) keeps
  the rising edge out. The plot hatches the region, the curve is drawn on
  both sides of the rise and the table adds *Bins before the rise*. Fits with
  and without these bins use different data, so their BIC is "not
  comparable".
- *Seam bins: leave out (auto-detected)* (on by default): lifetime bins that
  are not fully inside one laser period (past the period, its partly covered
  last bin, bins that never fill) are left out of every fit. They sit at the
  end of the histogram, or inside the decay after a *Lifetime shift*. The
  plot marks them in grey and the table lists their number. See
  [ptu.md](ptu.md#seam-bins).

See [lifetime_fitting.md](lifetime_fitting.md#4-the-background) for when to
use which.

**IRF reconvolution** (optional): *Choose IRF file…* loads a `.ptu`
recording of the instrument response (e.g. scattered laser light, same
detector, TCSPC resolution and laser period). The file is remembered for the
next start; *Clear IRF* forgets it. With *use IRF (reconvolution)* the decay
is convolved with the IRF and fitted over the whole laser period, including
the rising edge (*Manual* fit start: only start…end); the IRF shift δ is
fitted. *fit background B* also applies here, *fit scatter s* adds scattered
laser light shaped like the IRF. The table adds *IRF shift δ*, *IRF FWHM*
(and *Scatter s*); the plot shows the shifted IRF (grey, dashed). See
[ptu.md](ptu.md#fitting-with-a-measured-irf-reconvolution) and
[irf_reconvolution.md](irf_reconvolution.md).

With several detectors the IRF follows the *Detector* selection of the
sample: one detector uses that detector's IRF, all detectors use their IRFs
weighted by each detector's share of the sample's photons (table row *IRF
detectors (weights)*). The IRF file is opened with the same *Align
detectors* setting as the sample and opened again by *Reload with this
alignment*; the line under *Choose IRF file…* says how its detectors were
aligned. If the detectors are lined up differently in the two files, the
log shows a warning (see
[ptu.md](ptu.md#several-detectors-and-the-irf)); with delays corrected in
hardware, set *Align detectors* to *Off*.

**Settings → Advanced fit settings…** in the menu bar (shared by the
lifetime fit, the lifetime trace and the FLIDs; the line *Advanced: …* in the
*Lifetime fit* group summarises what is set):

- **Initial guesses and bounds** of every lifetime τ (ns) and amplitude A
  (fraction of the histogram peak). Ticked fields are used, unticked ones are
  automatic.
- **Fit statistic**, separately for the *Lifetime fit* (default *Poisson
  MLE*, maximum likelihood, correct even where the histogram holds few
  photons per bin) and for the per-bin fits of *Lifetime trace / FLID*
  (default *Poisson least squares*, several times faster and close to the
  maximum likelihood from about 100 photons per time bin; *Poisson MLE* can
  be chosen). See
  [lifetime_fitting.md](lifetime_fitting.md#5-counting-statistics-how-the-bins-are-weighted).
  If the maximum likelihood does not converge (typically a fixed background
  far below the real one), the lifetime fit shows the Poisson least-squares
  result, the *Fit statistic* row and the plot title say "MLE did not
  converge" and the log warns; for the lifetime trace and the FLIDs the log
  gives the number of time bins concerned.
- **Loss**: robust losses against outliers (e.g. afterpulsing
  spikes). They exist only for least squares: with *Poisson MLE* selected,
  those fits use Poisson least squares and the log says so. (The *sum(A) ≤ 1*
  constraint was removed in version 1.24: with the zero at the rise, the
  amplitudes of a fast component may legitimately add up to more than the
  measured peak.)
- **Amplitudes and mean lifetime**: τ_int or τ_amp for the table, the title,
  the lifetime trace and the FLID maps. **Incomplete decay** (on by default)
  reports per-pulse amplitudes, corrected for the photons of earlier laser
  pulses when the decay has not reached the noise floor within one period
  (A = A_fit·(1 − exp(−T/τ))). The percentages and the mean lifetime use
  them; *A fitted (counts)* are the amplitudes of the plotted curve. The
  lifetimes need no correction. Switched off, the *A fitted* column
  disappears.
- **Model selection** (lifetime fit only): the |ΔBIC| threshold (default 10,
  "very strong" evidence after Kass & Raftery) and the thresholds of the
  warnings.

### Lifetime trace

*Compute lifetime trace* fits every time bin separately and plots the mean
lifetime against time (grey: counts). *Region* restricts it to one ROI, or
*All ROIs (each fitted on its own)*: every ROI is fitted separately, with
its own fit window found on its own summed decay (exactly as the FLID's
*Each ROI*), and the results are shown together on the real time axis in
the ROI colours; time outside the ROIs is left empty. ROIs without photons
are skipped (see the log). The CSV export then has a column *roi* with the
ROI number of every time bin.
**Bin time** is the width of the fitted time bins (default 0.5 s); unticked,
it is the bin time of the displayed time trace. It also applies to an ROI:
with another bin time than the trace's, the ROI's count range is multiplied
by the ratio of the bin times (e.g. drawn at 10 ms, fitted at 100 ms: ×10),
and the log says so. This is approximate for a blinking emitter, because a
longer bin mixes on and off periods. It has its own **fit window** (*Fit
start*, *Edge fraction*, *Edge smoothing*, *Start*/*End*, *Before the rise*,
*Seam bins*; they mean the same as in the lifetime fit), so the lifetime
fit, the lifetime trace and the FLIDs can each fit a different part of the
decay. *Copy fit window from "Lifetime fit"* takes over the lifetime fit's
window. The ROIs and the advanced fit settings are shared. A
time bin holds too few photons for its own background or IRF shift: with
*fit background B* or the IRF ticked, the per-bin fits reuse the background
(and δ, scatter) of the **last lifetime fit**; without such a fit they use
the dark counts or the tail fit and say so in the log. This can take a
while; watch the progress bar, *Cancel* stops it. *Photons per time bin*
works as for the FLIDs (see below).

### Reusing fits between the lifetime trace and the FLIDs

The lifetime trace and the FLID fit the same time bins in the same way when
their **bin time, exponentials, lifetime binning, fit window and photon
check** are equal (the advanced fit settings, the IRF/background and the
ROIs are shared anyway). A **green note** in both groups says so; otherwise
a grey note lists what differs. *Copy settings from "FLID"* (in the
lifetime trace group) and *Copy settings from "Lifetime trace"* (in the FLID
group) make them equal. With equal settings, the per-bin fits of an ROI are
computed only once: computing the FLIDs after a lifetime trace of the same
ROIs (*All ROIs* or *ROI n*), or the other way round, takes the fits over
and the log says "per-bin fits … reused". Only the maps are built again;
with *Lifetime from: Both* the mean arrival times are still computed. The
fits are recomputed as soon as anything that changes them changes (also the
detector selection, the lifetime shift or the dark counts), and they are
forgotten when another file is opened. The whole time window of the
lifetime trace and of the FLID are selected slightly differently, so only
ROIs share their fits.

### FLID maps

*Compute FLIDs* builds fluorescence-lifetime–intensity maps.

- **Bin time**: unticked (default), the bin time of the displayed time
  trace; ticked, the FLID's own. The FLID then computes the time trace at
  that bin time (the small trace above the maps shows it, with the ROIs
  scaled onto it). The ROIs' count ranges are multiplied by the ratio of
  the bin times (the log says so; approximate for blinking, as for the
  lifetime trace), and the counts axis and *Counts to* refer to the FLID's
  bin time. The displayed time trace in the main plot keeps its bin time.

- **Region** (independent of the lifetime trace's): *Each ROI* gives one map
  per ROI, coloured like the ROI (without ROIs: the window between the first
  and last laser trigger); *Whole time window* one map of the displayed
  trace; *ROI n* only that ROI.
- **Lifetime from**: *Fit* fits every time bin (*Exponentials*, *Lifetime
  binning* and the advanced fit settings apply); *Mean arrival time* takes
  the mean delay of the photons instead, without fitting, as a fast check
  (*Window correction* undoes the loss of late photons in the finite window,
  see [ptu.md](ptu.md#mean-arrival-time-no-fit)); *Both* shows the two maps
  of every ROI side by side on identical bins. On a multi-exponential decay a
  one-exponential fit gives shorter lifetimes than the mean arrival time,
  which follows the intensity-weighted mean.
- **Fit window**: the FLID has its own (*Fit start*, *Edge fraction*, *Edge
  smoothing*, *Start*/*End*): **which part of each decay** is fitted or
  averaged. *Before the rise* works as in the lifetime fit (fitted maps
  only), *Seam bins* too (both methods). *Copy fit window from "Lifetime
  fit"* takes over the settings of the lifetime fit. With *fit background B*
  ticked the per-bin fits use the background of the last lifetime fit.
- **Photons per time bin**: at least *At least* photons *in* that share of
  the bins (90 %; 50 % is the median). Otherwise the log suggests a longer
  bin time for that ROI. The lifetime trace has the same fields. With *Bin time: automatic (per ROI)* such an ROI is
  computed with the suggested (longer) bin time instead; its count range
  and counts axis are scaled along, and its title shows the bin time.
- **Map**: lifetime and count range, bins and *Map smoothing* redraw the
  maps **instantly** from the stored per-bin lifetimes, without fitting
  again. All maps share the same lifetime range (default 0–20 ns). The
  **counts axis** starts at 0 and ends at:
  - *Trace maximum (shared)* (default): the maximum of the time trace, the
    same for all maps, so their values are directly comparable;
  - *Maximum of each ROI*: the highest count of the time bins in that map,
    so a dim ROI fills its own map instead of sitting at the bottom. The
    maps then have different counts axes and cannot be compared on that
    axis. With *Both*, the fitted and the mean-arrival map of one ROI
    share their axis;
  - *Manual*: the value of *Counts to*. *Map smoothing* widens the
  maps; set it to 0 before judging their width (the photon-noise spread of
  the lifetimes, see [ptu.md](ptu.md#lifetimeintensity-maps-flid)).
- Maps are square. **Double-click** a map (or select its ROI and press *Pop
  out map(s)*) to open it in its own window, with pan/zoom tools, wheel zoom
  and colour-scale fields: minimum, maximum, colormap and linear/logarithmic
  scale.

ROIs without photons are skipped (see the log). For the **CSV export** pick
the ROI and whether to export its map (fitted or mean arrival) or the per-bin
results. *Save figure…* under the maps saves all of them as
`<file>_FLID_overview`; a map saved from its own window is named after its
ROI (`<file>_FLID_ROI1`).

### Exports

The time trace (with ROIs and trigger times), the intensity histogram (one
row per histogram bin with the number and the fraction of time bins of the
window and of every ROI; mean, standard deviation and N per region in the
metadata), the lifetime histogram (before
a fit the histogram, after a fit the fitted histogram(s) with fit curve and
weighted residuals), the lifetime trace and the FLID maps, each with all
parameters including the advanced fit settings. The suggested file names
start with the full name of the source file.

## Antibunching (g2)

The second-order correlation g2(τ) of two detectors behind a beam splitter,
to show that the light comes from a single emitter (see
[ptu.md](ptu.md#second-order-correlation-g2-antibunching) for the method and
[g2_antibunching.md](g2_antibunching.md) for the physics). It
works on the PTU file loaded in *PL lifetime*, a **T2 or T3 file** with
photons on at least two detectors; otherwise the tab says why and stays
disabled. For a T3 file the photon arrival times are the laser pulse number
times the period plus the delay, which is as good as T2 for pulsed
excitation (see [ptu.md](ptu.md#second-order-correlation-g2-antibunching)).

1. **Detectors and trace**: choose *Detector A* (start) and *Detector B*
   (stop); positive lags mean the photon of B came later. The trace shows the
   photons of both detectors per *Bin time*. It is independent of the
   detector selection and the time trace of *PL lifetime*. Changing the bin
   time rescales the count range of existing ROIs.
2. **Regions of interest**: draw boxes on the trace (left-drag) or type them
   in, as in *PL lifetime*. A box selects the time bins inside its time
   window and count range. **Copy ROIs from 'PL lifetime'** replaces them by
   the ROIs of the *PL lifetime* time trace, with the same numbers and
   colours. The time windows are kept. The count ranges are rescaled to this
   trace's bin time (counts per bin grow with the bin time). The
   antibunching trace always counts detectors A + B. If *PL lifetime* counts
   other detectors (e.g. only detector 1), the same count range selects other
   time bins here: the log warns, so check the boxes on the trace. ROIs of a
   trace built with *Laser pulse* off (centred legacy trace) cannot be
   copied.
3. **Correlation**: *Photons of* chooses the whole time window (*From*/*To*),
   the **on state** (bins with at least *On state ≥* % of the largest count
   in that window, e.g. the bright periods of a blinking emitter, shown as a
   dotted line on the trace), one ROI, or **Each ROI** (one correlogram per
   ROI with the same lag settings). The lag settings are automatic by
   default:
   - *Max lag* 5.5 laser periods (centre peak plus five side peaks on each
     side), or 500 ns without a period;
   - *Lag bin* 1/200 of the period, or 1 ns;
   - *Laser period* from the file (T3: header, T2: laser sync). For a
     **PicoHarp 300 T2 file** (no sync) enter it here, otherwise g2(0) of continuous
     excitation is computed and the log says so;
   - *Delay* (detector and cable delays) from the rising edges of the two
     detectors' decays when the file has lifetimes (about 0 after the
     detector alignment), otherwise from the peak comb; the table says
     which, and lists the delays corrected on loading;
   - *Peak window ±* half a period (with a gate: the gate width plus
     |delay| and two lag bins).

   **Microtime gate**: tick *Gate* to correlate only photons that arrive
   *From*–*To* ns after the rising edge of the decay, on both detectors
   (default −0.5 to 2 ns: the fast biexciton photons of a quantum dot; a
   late gate such as 10–60 ns leaves the exciton alone). The edge is the
   half-height point of the rise of the summed decay of both detectors over
   the whole file, so the first half of the rise lies before 0. See
   [ptu.md](ptu.md#microtime-gate-early-and-late-photons) for why g2(0)
   of a quantum dot stays low even above saturation and what the gate shows.
4. **Compute g2** runs in the background (*Cancel* stops it). The plot shows
   the coincidences against the lag, with the centre peak (red) and the side
   peaks used (blue); *Plot* switches to the normalised g2 (1 = uncorrelated
   light). The table gives **g2(0)** ± error, the method, the region, the
   duration, photons and count rates per detector, the peak areas, period,
   delay, window and lag settings. g2(0) < 0.5 shows a single emitter.
   With **Each ROI** the correlograms are overlaid in the ROI colours (the
   legend gives each g2(0)), and the table has one column per ROI. *Plot:
   Normalised g2* makes ROIs of different brightness comparable. The shaded
   peak areas are those of the first ROI. ROIs without time bins or photons
   are skipped (see the log).
   With a gate the table also gives the gate, the share of each detector's
   photons inside it and the rising edge, and the plot tab **Decay & gate**
   shows the decay of the correlated photons (log scale, before gating;
   one curve per ROI with *Each ROI*) with the gate shaded.
5. **Gate scan**: g2(0) of a narrow gate sliding along the decay, for the
   photons (*Photons of*, including *Each ROI*) and lag settings of
   *Correlation*; its own gate settings are not used. *Gate width* (default
   1 ns), *Step* (default: the width, gates side by side), *From* (default
   −1 ns, the whole rise) and *To* (default one laser period later) set the
   gates. **Scan gate** runs in the background; the table gets one row per
   gate and one g2(0) column per region, and **Decay & gate** shows the
   decay (top, scanned range shaded) and g2(0) ± error against the gate
   centre (bottom). Both photons of a pair must fall into the gate, so
   narrow gates need many photons: watch the error bars.

Exports: the trace, and the correlogram as coincidences and normalised g2
against the lag in ns, with all settings and results. With *Each ROI* one
CSV holds both columns for every ROI and the results of each ROI. The
**Decay & gate** plot exports the decays against the time after the edge
(gated g2) or, after a scan, g2(0), its error and the photons per detector
against the gate centre for every region.

## Correlate (KPFM ↔ PL)

Align a Zurich lock-in export (`.txt`, KPFM signal and laser trigger) with a
PL time trace (`.ptu`) on their laser triggers, like
`examples/example_correlate.py`.

1. Open both files (or open a pair from the *Database* tab). For old files
   choose *Recording type: Legacy*, which reads triggers without PTU markers
   and from both flanks of the Zurich trigger signal.
2. **Find triggers** runs automatically: the *Triggers* plot shows the KPFM
   signal and the PL trace with their numbered triggers. The status line
   reports both counts and warns if they differ or none were found. Adjust
   streams, trigger method or flank if needed.
3. **Align and extract** shifts the PL trace so the chosen trigger
   coincides in both files and resamples both signals onto one time grid.
   *Align on trigger* is a drop-down of every trigger found in both files with
   its time in each (`#2 – Zurich 12.300 s / PTU 45.600 s`); it is filled by
   *Find triggers*. The *Aligned* plot shows the window between the first and
   last trigger by default; change *Window start/end* or drag across the plot
   to choose another window. A window bound set to *Trigger* offers a
   drop-down of the triggers on the aligned time axis (`#2 – 34.500 s`), so
   only existing triggers can be chosen. The table lists the time shift, grid
   step and window.

**CSV export** of the aligned plot contains the KPFM signal and the
(unscaled) PL trace on one shared time column. The 0–1 scaling is for
display only.

## AFM (JPK)

View calibrated AFM channels, like `examples/example_jpk.py`.

1. Open a `.jpk` file. Height, KPFM (Precision 5) and photon counter are
   shown by default; tick others in the channel list. *Processing: line
   levelling* removes a linear background from every scan line.
2. Click a channel name to change its colormap and colorbar unit.
3. **Circle**: on the channel chosen in *Draw on*, left-drag draws a circle,
   dragging inside moves it, a right-click deletes it. You can also type
   centre and radius. The circle is copied (dashed) onto every channel, and
   the table lists pixel count, mean, standard deviation, minimum and maximum
   inside it for each channel. *Copy statistics* puts the table on the
   clipboard for Excel or Origin.

**CSV export** writes every plotted channel to its own file
(`<name>_<channel>.csv`) in SI units (metres, volts, …), including the circle
and its statistics in the metadata. **Save figure** suggests
`<file>_channels.png` and lists all plotted channels in the metadata.

## AFM shift

Compare up to four scans of the same area to see how far the sample drifted
between them.

1. **Files**: *Add files…* (several at once) or *Add from AFM tab*. Pick the
   **Reference**. Each file is one row of the plot, each ticked channel one
   column; only channels present in every file are offered. *Colour range:
   same for all files* uses one colour scale per channel.
2. **Circle**: on the reference row, left-drag on the *Draw on* channel. The
   circle is copied to the same scan position (metres from the scan origin)
   on every other file. *Show the circle also on* selects the channels with
   dashed copies; the blue dotted circle marks the reference position on the
   other files.
3. **Manual shift**: drag each file's circle onto the feature. The *Shift*
   table lists dx, dy and |d| relative to the reference (x to the right,
   y up, in the axes unit). Moving the reference circle later moves only the
   circles you have not moved yet; all circles share the reference radius.
   Right-click on a file's circle puts it back on the reference position;
   right-click on the reference deletes all circles.
4. **Automatic shift**: *Detect shift* cross-correlates every plotted channel
   of each file with the reference (with sub-pixel precision). *Detect on:
   Whole image* gives the overall drift; *Around the circle* uses a square of
   *Window* circle diameters around the reference circle (local drift of that
   feature; shifts larger than about half the window are missed). The
   *correlation* column tells how reliable a result is: close to 1 is a clean
   match, below ~0.3 a warning is logged. *Move circles to detected shift*
   places the circles using the channel chosen in *Use shift of*.
5. **Circle statistics**: mean, std, min, max inside each file's own circle.

Files with a different scan size or resolution are interpolated onto the
reference grid before correlating. **CSV export** writes `<name>_shifts.csv`
(shifts in metres) and `<name>_circle_stats.csv`; **Save figure** stores all
source files, circles and shifts in the metadata.

## Database

Index a measurement archive and open measurement pairs from it.

- **Build from folder…** scans `<sample>/[<precipitation>/]<date>/` folders for
  `.txt`/`.ptu` pairs (see [database.md](database.md)). **Save** and **Open**
  store the index as JSON; **Export table (CSV)** writes the rows currently
  shown.
- **Filter** with the search box (every word must match somewhere) and the
  drop-downs (sample, wavelength, KPFM mode, …). Click a column header to
  sort.
- **Open selected pair** (or double-click a row) loads both files and switches
  to *Correlate*.
- **Add pair…** and **Remove selected** edit the index (never the files).
  Unsaved changes are marked, and you are asked before they are discarded.
