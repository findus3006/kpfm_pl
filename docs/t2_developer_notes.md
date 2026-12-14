# T2 (TTTR2) data – developer note

How `kpfm_pl` reads PicoQuant T2 files and what the code does with them, and
why. This note is for people who maintain or extend the code. How to *use* T2
files (opening them, choosing detectors, g2) is in [ptu.md](ptu.md); the
general rules are in `AGENTS.md`.

Everything described here lives in `src/kpfm_pl/ptu.py` (loader, `PTU.g2`)
and `src/kpfm_pl/utils.py` (`photon_correlation`, `peak_delay`,
`pulsed_g2_zero`). Function names are given rather than line numbers, because
line numbers change.

---

## 1. T2 versus T3, and the one design decision

| | T3 | T2 |
|---|---|---|
| A photon record holds | the number of its laser pulse (sync counter) and its delay after it (`dtime`) | one absolute time tag |
| Laser pulses | not stored; they *are* the clock | stored as ordinary events (sync channel), or not at all |
| Timing resolution | coarse: one laser period; fine: TCSPC bin | one time-tag unit everywhere (4 ps PicoHarp 300, a few ps for the MultiHarp family) |
| Lifetimes | directly in the record | only if the laser pulses were recorded: delay = time since the last pulse |
| File size | one record per photon | one record per photon **and** per recorded laser pulse |

**The design decision:** a T2 file is converted *on load* into the same
internal event table that a T3 file produces (`events`, shape `(N, 3)`,
columns `[truesync, dtime, time_s]`). Everything downstream – time traces,
the time × lifetime matrix, lifetime histograms, fits, lifetime trace, FLID,
lifetime shift, seam bins, markers, `Match` – runs unchanged on that table.
Only three things are T2-specific after loading:

1. the unit of the first column and of the markers (`_sync_unit`,
   `_marker_unit`, section 6),
2. the flag `has_lifetime` for files without laser pulses (section 5),
3. the exact time tags in the third column, which `photon_times`,
   `detector_trace` and `g2` use (section 7).

The alternative – a separate code path for T2 in every method – was rejected:
it would have doubled the lifetime code and its tests.

```mermaid
flowchart TD
    H["_read_header<br/>record type → mode, layout, device<br/>T2: tick = MeasDesc_GlobalResolution"]
    R["_read_records<br/>blocks of 4 Mi records"]
    D["_decode_records (per block)<br/>photons, markers, sync events,<br/>overflow correction"]
    S["per block: delay of each photon<br/>after the last sync (searchsorted)<br/>sample of sync intervals"]
    F{"_finish_t2<br/>sync periodic?"}
    Y["with laser sync<br/>period, divider, lifetime binning,<br/>fold delays → dtime<br/>truesync on an ideal grid"]
    N["without laser sync<br/>has_lifetime = False<br/>truesync = time tag, dtime = 0"]
    E["events = [truesync, dtime, time_s]<br/>+ photon_channel, marker dict"]
    H --> R --> D --> S --> R
    R --> F
    F -- yes --> Y --> E
    F -- no --> N --> E
```

---

## 2. Header: which decoder

`_read_header` reads all tags into `self._tags`, then looks up
`TTResultFormat_TTTRRecType` in `RECORD_TYPES`:

```
record type -> (mode, layout, layout version, device)
0x00010203  -> ("T2", "picoharp", 1, "PicoHarp 300")
0x00010204  -> ("T2", "generic",  1, "HydraHarp (V1)")
0x01010204  -> ("T2", "generic",  2, "HydraHarp (V2)")
0x00010205/6-> ("T2", "generic",  2, "TimeHarp 260 N / P")
0x00010207  -> ("T2", "generic",  2, "MultiHarp / PicoHarp 330")
```

*Why a table:* the codes follow PicoQuant's reference reader `Read_PTU.py`.
An unknown code raises a `ValueError` listing the supported ones instead of
silently decoding garbage. Files without the tag are old PicoHarp 300 T3
files (`_DEFAULT_RECORD_TYPE`), which is how the loader always behaved.

For T2 the header handling differs from T3:

- `MeasDesc_GlobalResolution` is the **time-tag unit** (the "tick"), not the
  laser period as in T3. It is stored as `timetag_resolution` and checked to
  be finite and positive, because every time in the file is a multiple of it.
- `rep_time` and `coarse_rep_time` are set to `inf` for now. The laser period
  is not in a T2 header in a usable form; it is **measured** from the sync
  events later (section 4).
- `resolution` starts as the tick and becomes `tick × lifetime_binning` once
  the period is known.
- `is_cw` is always `False` for T2. (`is_cw` means "T3 file with infinite
  sync period" and makes the object refuse all binning. A T2 file without
  laser pulses still has perfectly good time tags, so it gets the milder
  `has_lifetime = False` instead.)

---

## 3. Record decoding: `_decode_records`

Records are 32-bit little-endian integers. The function decodes one block of
them with NumPy bit operations (no Python loop over records).

### Bit layouts

| Layout | Bits | Photon | Special records |
|---|---|---|---|
| `picoharp` T2 | `ch = raw >> 28` (4 bit), `counter = raw & 0x0FFFFFFF` (28 bit) | `ch` = 0 or 1 | `ch == 0xF`; marker bits = lowest 4 bits of the counter; marker bits 0 = overflow |
| `generic` T2 | `special = raw >> 31`, `ch = (raw >> 25) & 0x3F` (6 bit), `counter = raw & 0x1FFFFFF` (25 bit) | `special == 0`, `ch` = input 0, 1, … | `ch == 0x3F` overflow; `ch == 0` sync; `ch` 1…15 marker (bit pattern) |

Returned per block: `channel` and `counter` of the photons, `marker_bits` and
`marker_counter` of the markers, `sync` (the time tags of the sync events)
and the running `overflow` count.

### Overflow (wraparound) correction

The counter field is short, so the hardware writes an overflow record each
time it wraps. The true time tag is

```
time_tag = counter + (overflows so far) × wrap
```

computed as `counter + (overflow + cumsum(steps)) × wrap`, where `steps` is 1
at an overflow record (generic V2: the number of overflows stored in the
counter field, 0 meaning one) and 0 elsewhere. `overflow` is the count carried
in from the previous blocks, which is why blocks can be decoded independently
of each other except for that one integer.

| Constant | Value (ticks) | At the tick of the device |
|---|---|---|
| `_T2_WRAPAROUND_PICOHARP` | 210 698 240 | 0.84 ms at 4 ps |
| `_T2_WRAPAROUND_V1` | 33 552 000 | (HydraHarp V1; value from `Read_PTU.py`) |
| `_T2_WRAPAROUND_V2` | 33 554 432 = 2²⁵ | 0.17 ms at 5 ps |

### Channel numbering

Detectors are 1-based everywhere in `kpfm_pl`. T2 files store inputs
0-based, so the decoder adds 1:

- **PicoHarp 300 T2**: the two inputs (the one labelled *sync* and the
  detector input) are both detectors. Input 0 → detector 1, input 1 →
  detector 2. On the two real files in `examples/Test data/T2 Picoharp 300/`
  the photons of detector 1 match the header's `TTResult_SyncRate` and those
  of detector 2 match `TTResult_InputRate(0)` (e.g. 2 753 661 photons in
  120 s = 22 947 /s vs. 22 955 /s), which confirms the mapping. Note that in
  this file type `TTResult_SyncRate` is a detector count rate, not a laser
  rate; the code only reads it when there are sync events, and the
  PicoHarp layout never produces any.
- **Generic T2**: input channel `c` → detector `c + 1`. The sync input is not
  a photon channel at all (it is a special record with `ch == 0`).

### Markers

Markers are stored as `self.marker = {bit pattern: [counter, ...]}`, as for
T3, so marker 4 (laser on/off) is found the same way. In T2 the counter of a
marker is a time tag (unit: tick).

*PicoHarp 300 detail:* a marker record keeps its marker bits in the lowest 4
bits of the time tag, so its time is wrong by up to 15 ticks (60 ps). That is
irrelevant for laser on/off triggers and is deliberately ignored.

### Blocks

`_read_records` reads `_CHUNK_RECORDS` = 4 Mi records (16 MB) at a time.
*Why:* the temporary arrays of one decoding step are several times the raw
size; decoding a multi-GB file in one go would need tens of GB of memory.
The block size has no effect on the result (tests check bit-identical output).

---

## 4. Laser pulses (sync) in T2: from time tags back to lifetimes

Only the generic layout can record laser pulses (sync input = channel 0 of
the HydraHarp / MultiHarp family). This is how a MultiHarp T2 file gets its
lifetimes back.

### 4.1 The sync events are not stored

A 10 MHz laser writes 10⁷ sync records per second (40 MB/s). Keeping their
time tags would cost 80 MB per second of measurement as `int64`. So
`_read_records` processes them block by block and keeps only:

- `last_sync`: the time tag of the last sync event of the previous block,
- `first_sync`: the very first one,
- `n_sync`: how many there were (`sync_events`),
- `sync_diffs`: the first `_SYNC_SAMPLES` = 10⁶ intervals between sync events.

### 4.2 Delay of each photon after its pulse

Per block, the sync tags (sorted, with `last_sync` prepended) are searched
with

```python
index = np.searchsorted(sync, photon_tag, side="right") - 1
delay = photon_tag - sync[index]          # ticks since the last sync
```

`side="right"` means a photon with exactly the same tag as a sync event
counts as delay 0 of that pulse. Photons before the first sync of the file
get `delay = -1` as a placeholder (fixed in 4.4). Prepending `last_sync` is
what makes the photons at the start of a block find the pulse at the end of
the previous one.

### 4.3 Measuring the period: `_finish_t2`

The header has no reliable laser period, so it is measured from
`sync_diffs`:

1. **Is the sync periodic at all?** `median` of the intervals; the sync is
   accepted as a laser if at least 90 % of the intervals are within 1 % of the
   median. Otherwise (e.g. a detector or a random signal on the sync input)
   a warning is issued and the file is treated as having **no** laser pulses
   (section 5).
2. **Robust mean:** the mean of the intervals within ±50 % of the median.
   This drops intervals spanning lost sync events (they are whole multiples
   of the period) and glitches.
3. **More precise mean:** `(last_sync − first_sync) / (n_sync − 1)` uses all
   sync events of the file, not only the first 10⁶ intervals. It is taken
   instead if it agrees with step 2 to within 10⁻⁶ relative. If sync events
   were lost the two differ and the step-2 value is kept.

The result `spacing` (float, in ticks) is the interval between *recorded*
sync events. It is not a whole number of ticks in general, and the code
keeps it as a float on purpose.

### 4.4 Sync divider

At high laser rates the hardware may record only every *D*-th pulse (sync
divider). Then `spacing = D × period`. `sync_divider` decides *D*:

- **`sync_divider=None` (default):** `TTResult_SyncRate` (the laser rate
  measured at the sync input) × `spacing` × tick gives the recorded interval
  in laser periods. Rounded, that is *D*. If it is more than 0.05 away from a
  whole number, the header rate is not trusted: warning, *D* = 1. Without the
  tag, *D* = 1.
- **`sync_divider=D`:** taken as given.

`period = spacing / D`, `rep_time = period × tick`.

*Open question:* it could not be confirmed from the documentation whether a
MultiHarp applies the divider in T2 mode at all, and whether its header sync
rate is measured before or after the divider. If the header rate is the
divided rate, the code finds *D* = 1 and the lifetime histogram of such a
file spans *D* laser periods (you see *D* decays). Pass `sync_divider=D`
then. Check the first real MultiHarp file.

### 4.5 Lifetime bins

`lifetime_binning` combines that many ticks into one lifetime bin. Default:
`_auto_binning(period)`, the smallest power of two that leaves at most
`MAX_LIFETIME_BINS` = 4096 bins per period. *Why:* at 5 ps a 100 ns period is
20 000 ticks; a 20 000-bin histogram makes every per-bin lifetime fit
(lifetime trace, FLID) slow and leaves few counts per bin. 4096 matches the
PicoHarp 300 T3 range, which the fitting code was tuned on. Powers of two keep
the bin width a clean multiple of the tick.

Example (the synthetic test file): 100 ns, 5 ps → 20 000 ticks → binning 8 →
`n_lt_bins = int(20000 / 8) + 1 = 2501` bins of 40 ps.

The `+ 1` bin holds the partly covered end of the period (the period is
rarely a whole number of bins). That bin collects fewer photons; `seam_bins`
marks it and the fits leave it out by default, exactly as for T3.

### 4.6 Folding

```python
delay[early] = timetag[early] - first_sync        # negative for photons before the first sync
micro = np.mod(delay, period)                     # float, in ticks, 0 <= micro < period
dtime = np.minimum(np.floor(micro / binning), n_lt_bins - 1)
```

The modulo is what makes all the awkward cases come out right, because the
laser is periodic:

- **sync divider:** a photon up to *D* periods after the recorded sync folds
  into the right pulse;
- **lost sync events:** a photon after a gap folds the same way – no photon is
  dropped (tested);
- **photons before the first sync:** their negative delay folds as well.

*Precision:* with no divider and no gaps the delay is shorter than one period
and the modulo does nothing, so the period's accuracy does not enter at all.
Otherwise the folding error is *k* × (period error) after *k* periods; with
the 10⁻⁶ check above that is far below one tick for any realistic *k*.

The zero of the lifetime axis is the arrival of the sync edge (including
its cable delay), so the decay sits wherever the optical and electrical
delays put it. `set_lifetime_shift` works on T2 data like on T3 data if the
peak lands late in the window.

### 4.7 The event table

```python
truesync = np.floor(timetag / period)     # pulse number on an ideal grid
events = column_stack((truesync, dtime, timetag * tick))
```

- `truesync` is **not** a count of the recorded sync events. Those are not
  stored, and with dividers or gaps a count would be wrong. Instead the
  number of whole periods since time 0 is used. Its only job is time binning
  (`_build_matrix` multiplies it by `rep_time`), and `truesync × period` is
  the arrival time to within one period whatever the period's accuracy,
  because the same period is used both ways. It is not consistent with
  `dtime` (the grid is not aligned to the first pulse), which nothing relies
  on.
- `dtime` is the folded, binned delay (section 4.6).
- `time_s` is the exact time tag in seconds. For T3 this column is
  `truesync × rep_time`; for T2 it is better than that, and `photon_times`
  uses it.

`_all_raw_dtime` is a copy of `dtime` before any lifetime shift (needed so
`set_lifetime_shift` and `set_channels` can always return to the raw data).

---

## 5. T2 without laser pulses

This is the PicoHarp 300 T2 case (no sync events can exist), and the
fallback for a generic file whose sync input is empty or not periodic.

```python
has_lifetime = False
_sync_unit = tick
rep_time = coarse_rep_time = inf
resolution = tick; n_lt_bins = 1
events = column_stack((timetag, zeros, timetag * tick))
```

- The first column holds the **time tag itself** and `_sync_unit = tick`
  tells `_build_matrix` that its unit is a tick, not a laser period. So the
  time × lifetime matrix has one lifetime column and `time_trace` works
  unchanged.
- `_require_lifetime()` (called by `lifetime_histogram`, `fit_lifetime`,
  `irf_histogram`, `set_lifetime_shift`, `threshold` and, through
  `_select_time_bins`, by `lifetime_trace`, `arrival_time_trace` and `flid`)
  raises a `ValueError` saying why. Time traces, markers, laser triggers, `Match`, `detector_trace`
  and `g2` (with `period=` or continuous) still work.
- `seam_bins` returns all `False` (period unknown).

---

## 6. After loading: what the rest of the code sees

| Attribute | T2 with laser sync | T2 without laser sync |
|---|---|---|
| `measurement_mode` | `"T2"` | `"T2"` |
| `has_lifetime` | `True` | `False` |
| `timetag_resolution` | tick (s) | tick (s) |
| `rep_time` | measured period (s) | `inf` |
| `resolution` | tick × `lifetime_binning` | tick |
| `n_lt_bins` | `int(period / binning) + 1` | 1 |
| `sync_divider` | from header or argument | 1 |
| `sync_events` | number of sync records | 0 |
| `events[:, 0]` unit | laser periods (`_sync_unit = None` → `rep_time`) | ticks (`_sync_unit = tick`) |
| marker unit (`_marker_unit`) | tick | tick |
| `channels` | detectors with photons, 1-based | same |

How the generic methods use this:

- **`_build_matrix`**: `sync_per_bin = bintime / (_sync_unit or rep_time)`.
  That one expression is the whole T2 support of the time trace.
- **`get_markers` / `laser_triggers`**: marker counter × `(_marker_unit or
  rep_time)` → seconds. For T3 the marker counter is a sync number, for T2 a
  time tag.
- **`set_channels`**: swaps `events` / `_raw_dtime` for the rows of the chosen
  detectors (from `_all_events` / `_all_raw_dtime` / `_all_channel`) and
  re-applies the lifetime shift if `has_lifetime`. Identical for T2 and T3.
- **`set_lifetime_shift`, `seam_bins`**: work on `rep_time / resolution`,
  i.e. on the measured period. Because a measured period is practically never
  a whole number of bins, a T2 file nearly always has a partly covered last
  bin (one seam bin).

---

## 7. Photon times, detector traces and g2

### 7.1 `photon_times(channel)` and `photon_channel`

For T2: `events[:, 2]` of **all** photons (not only the `set_channels`
selection), i.e. the exact time tags in seconds. For T3 it is reconstructed
as `truesync × rep_time + raw_dtime × resolution` (to the lifetime-bin
resolution). `photon_channel` is the detector of every photon, in record
order.

*Why independent of `set_channels` and the cached time trace:* the
*Antibunching* tab and the *PL lifetime* tab share one `PTU` object. If g2
read `events`, choosing a detector in one tab would change the result in the
other.

### 7.2 `detector_trace(bintime, channels)`

Photons per time bin from `photon_times`, for any set of detectors, via
`np.bincount`. Same reasons as above: it does not touch `_tt_cache` (the
cached `time_trace` that `threshold`, `lifetime_histogram()` and
`laser_triggers` read). Bins start at 0 and cover
`max(acquisition_time, last photon)`; the last one may be shorter
(`meta["bin_durations"]`).

### 7.3 `g2(...)` step by step

1. **Checks.** Two different detectors. T2 and T3 files (T3 since v1.12.0;
   v1.11 refused it). The time unit `tick` is `timetag_resolution` for T2
   and the lifetime bin `resolution` for T3, whose photon times are
   `truesync × rep_time + raw_dtime × resolution` (section 7.1). For pulsed
   HBT this loses nothing: both photons of a centre-peak pair are timed
   against the same laser pulse, and side-peak lags only add whole periods
   (header period error × k, far below a ps). A T2 file at a 10 MHz sync is
   40 MB/s, too much for long runs over USB 2, so the MultiHarp records g2
   in T3.
2. **Period.** `period=` if given; else `rep_time` if the file has a laser
   sync (always for T3); else `None` (continuous excitation).
3. **Defaults from the period.** `max_lag` = 5.5 periods (centre peak and
   five side peaks per side; the .5 lets the outermost half-period windows
   end exactly at the edge), else 500 ns. `lag_bin` = period / 200, else 1 ns,
   rounded to whole ticks (`width`).
4. **Photon selection.** `detector_trace` of the two detectors with
   `bintime`; a time bin is selected if it overlaps `[x_min, x_max)` and its
   count is in `[y_min, y_max)` (the same rule as for the FLID; `roi=`
   overrides). `duration` = summed length of the selected bins. Each detector's
   photons are kept if their time bin is selected, and converted back to
   integer ticks (`np.rint(t / tick)`).
5. **Pair counting.** `utils.photon_correlation(a, b, max_lag, width)`
   (section 7.4) → coincidences per lag bin.
6. **Normalisation.** `expected = N_a N_b Δτ / T` is the number of
   coincidences per lag bin for uncorrelated light (Poisson). `meta["g2"]` =
   coincidences / expected, so 1 means "no correlation".
7. **g2(0).** Pulsed → `pulsed_g2_zero`; continuous → mean of the normalised
   g2 within `window` of `delay` (section 7.5).

*Known approximation:* photons in a selected bin whose partner falls in an
unselected bin are lost, about `max_lag / bintime` of the coincidences at
each edge of a selected stretch. With `bintime` = 10–50 ms and lags of
hundreds of ns that is ~10⁻⁵ and ignored (stated in the docstring).

### 7.4 `photon_correlation`: counting all pairs

```
for every photon of a:
    lo, hi = searchsorted(b, a + lag_lo), searchsorted(b, a + lag_hi)
    every b[lo:hi] - a  -> one count in its lag bin
```

- **All pairs ("multi-stop")**, not only the first `b` photon after each `a`
  photon (the classic start–stop TAC histogram). Start–stop falls off
  exponentially at long lags because a later stop is missed whenever an
  earlier one occurred; with all pairs the side peaks stay equal and
  `g2 → 1` far from zero.
- **Vectorised and memory-bounded.** The number of partners of every `a`
  photon is known from the two `searchsorted` calls. The pairs are expanded
  with `np.repeat` in blocks of about `max_pairs` = 2·10⁶ pairs, the lags
  are computed and `np.bincount`ed. Cost: O(N log N) for the searches plus
  O(pairs). The `progress` callback is called per block, so the GUI can show
  progress and cancel.
- **Bins.** Integer lags; bin *k* holds the lags `k·w − w//2 … k·w − w//2 + w − 1`,
  so lag 0 sits in the middle of the centre bin and the result is symmetric.
  Output length `2·ceil(max_lag / w) + 1`.
- Inputs are integers (ticks), so there is no floating-point binning error.

### 7.5 g2(0)

**Pulsed** (`pulsed_g2_zero`): the correlogram is a comb of peaks at
`delay + k·period`. Centre peak = two photons from the same pulse,
side peaks = photons from different pulses (uncorrelated).

- `delay` (`None`): since v1.13.0, with lifetimes (`has_lifetime`) it is
  `_decay_delay`: the difference of `utils.rising_edge_position` of the two
  detectors' lifetime histograms (`meta["delay_from"] = "decay
  histograms"`). The side peaks are the cross-correlation of the two
  decays, so both give the same delay, but the decays use every photon
  instead of the pairs; on the LiveViewer MultiHarp file the comb was off by
  up to 7 ns (long decays, overlapping peaks, 7362 side-peak coincidences
  vs. 1.77 M photons). After the detector alignment on load (`PTU`
  `align_detectors`, `_detector_shifts`, `_fold_shift`) it is about 0.
  Without lifetimes (PicoHarp 300 T2) it falls back to `peak_delay`, which
  folds all lags onto one period, smooths over three bins circularly and
  takes the maximum. *Why fold:* for a good single emitter the centre peak
  is (nearly) missing, so "largest peak near zero" would fail; the side
  peaks still mark where the comb is.
- `window` (`None` → period / 2): half-width of the area summed around each
  peak. Half a period means every coincidence belongs to some peak; this is
  robust when the lifetime is comparable to the period (peaks overlap) but
  includes the flat background between peaks, which raises g2(0). There is
  no background correction; a smaller `window` reduces its weight.
- Only side peaks whose whole window lies inside the lag range are used.
- `g2(0) = centre area / mean side area`, error from Poisson statistics of
  the centre and of all side areas.

**Continuous** (no period): no peaks, so `g2(0)` is the mean normalised g2
within `window` of `delay`. Defaults: `delay = 0`, `window` = half a lag bin
(i.e. the single bin at `delay`). The code does **not** search for the dip;
if detector delays move it off zero, pass `delay=`. Error: `value / √counts`.

### 7.6 Real PicoHarp 300 T2 files

The two files in `examples/Test data/T2 Picoharp 300/` (Dec 2026) load as
expected: PicoHarp 300 T2, no laser sync, detectors 1 and 2, 4 ps ticks, no
markers. At ~20 kcps per detector a 1 ns lag bin holds only ~10–100 expected
coincidences, so `g2(0)` from the single bin at lag 0 is noisy (±0.07–0.25);
a larger `lag_bin` or `window` helps. Whether the dip is at lag 0 on these
files (detector cable delays; the header also has `HWSync_Offset`, which the
code does not use) has not been checked carefully yet.

---

## 8. Parameter reference

### Constructor `PTU(filepath, ...)` – T2-relevant arguments

| Parameter | Default | What it does in T2 | Why |
|---|---|---|---|
| `channels` | `None` | calls `set_channels` after loading: which detectors' photons go into time traces, histograms and fits | separate or summed detectors; g2 ignores it |
| `lifetime_binning` | `None` | ticks per lifetime bin; `None` → power of two with ≤ 4096 bins per period | fit speed and counts per bin (4.5) |
| `sync_divider` | `None` | laser pulses per recorded sync event; `None` → from `TTResult_SyncRate` | correct period with a divider (4.4) |
| `dark_counts` | 0 | as for T3 (constant offset in the fits) | – |
| `lifetime_shift` | `None` | as for T3, on the folded delays | sync offset puts the peak late |
| `smooth_rep_rate` | `False` | **ignored** for T2 (the period is measured) | only meaningful for a T3 header period |

### Module constants

| Constant | Value | Role |
|---|---|---|
| `RECORD_TYPES` | dict | record-type code → mode, layout, version, device |
| `_T2_WRAPAROUND_*` | see 3 | overflow period of the time tag |
| `_CHUNK_RECORDS` | 4 Mi | records decoded per block (memory bound) |
| `_SYNC_SAMPLES` | 10⁶ | sync intervals kept to measure the period |
| `MAX_LIFETIME_BINS` | 4096 | upper limit of the automatic lifetime binning |

Thresholds inside `_finish_t2` (not parameters): sync is periodic if ≥ 90 %
of intervals are within 1 % of the median; robust mean over ±50 % of the
median; whole-file mean accepted within 10⁻⁶; header-rate divider accepted
within 0.05 of a whole number.

### `g2(...)`

| Parameter | Default | What it does |
|---|---|---|
| `roi`, `x_min`, `x_max`, `y_min`, `y_max` | whole file | which time bins of `detector_trace` are used (time window, count range = on state) |
| `bintime` | 50 ms | width of those time bins |
| `channels` | `(1, 2)` | detectors `(a, b)`; positive lag = photon of `b` later |
| `max_lag` | 5.5 periods / 500 ns | lag range ± |
| `lag_bin` | period / 200 / 1 ns | lag-bin width, rounded to ticks |
| `period` | from sync / `None` | laser period; `None` → continuous g2(0) |
| `delay` | auto (pulsed) / 0 | lag of the centre peak / dip |
| `window` | period / 2 / half a lag bin | half-width of the summed areas |
| `progress` | `None` | `progress(done, total)`; raise to cancel |

---

## 9. GUI touchpoints

- `gui/models/ptu.py`: the file description line (device, mode, detectors,
  period) and `has_lifetime` in the trace result; `tabs/ptu_tab.py` greys out
  the lifetime controls and the shift form when `has_lifetime` is `False`.
- `gui/models/g2.py`: `unavailable_reason` (T3 file, fewer than two
  detectors), `describe_g2_file`, the region rules (whole window / on state
  as % of the maximum / ROI), and `compute_g2`, which calls
  `detector_trace` and `g2` under `LoadedFile.lock`.

---

## 10. Tests and synthetic files

There were no real T2 files while the code was written, so everything is
tested on synthetic files:

- `tests/ptu_writer.py`: `write_ptu` (minimal header), `encode_t2` (events
  `(tick, kind, value)` → records of either layout, overflow records
  inserted), `decay_events` (laser pulses + exponential decay, optional
  divider and late first sync), `antibunching_events` (single emitter or
  Poisson light on a 50/50 beam splitter, background, dark pulses for
  blinking).
- `tests/test_ptu_t2.py`: PicoHarp 300 T2 time tags and channels, time trace
  and triggers, rejection of lifetime analysis without sync, overflows and
  markers of V1/V2, truncated files, recovery of the T3 information with a
  sync (event table compared value by value), divider, photons before the
  first sync and across lost syncs, non-periodic sync.
- `tests/test_g2.py`, `tests/test_gui_g2.py`, `tests/test_gui_ptu_t2.py`:
  pair counting, g2(0) for single emitter / Poisson light / blinking, GUI.

When a decoding change is made, also load the real files in
`examples/Test data/T2 Picoharp 300/` and check the photon counts per
detector against the header rates (section 3).

---

## 11. Limits and open points

- **MultiHarp T2 with laser sync is unverified on real data** (the
  `T2 Multiharp 150` folder is empty). Check `rep_time`, `sync_divider` and
  the lifetime histogram of the first file (4.4).
- **A detector on the sync input of a generic-layout device** is treated as
  sync: its events never become photons. If they are not periodic the file
  loses its lifetimes (warning), but those photons are still missing from
  `photon_times` and g2. Supporting this would need a record-type-independent
  option to read channel 0 as a detector.
- **Float64 time tags.** `events` is a float64 table; time tags stay exact
  up to 2⁵³ ticks (≈ 10 h at 4 ps, ≈ 2.5 h at 1 ps). Beyond that `g2`
  would lose single-tick exactness.
- **Memory.** About 33 bytes per photon after loading (3 × float64 events,
  float64 raw dtime, uint8 channel), more during loading; `set_channels`
  makes a copy of the selected rows. The sync events cost nothing after
  loading.
- **Record order.** The code assumes the records are in time order (the
  hardware writes them so). Sync tags are sorted per block as a safeguard;
  photons are not.
