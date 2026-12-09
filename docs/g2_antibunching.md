# Photon correlation and antibunching (g2) – the method

This note explains what the second-order correlation function `g2(τ)` is,
what it tells about an emitter, and what to watch when judging a measured
`g2(0)`. It is written for experimentalists. How to compute it is in
[ptu.md](ptu.md#second-order-correlation-g2-antibunching) (Python) and
[gui.md](gui.md#antibunching-g2) (GUI). Bracketed numbers refer to the
references at the end.

The example numbers come from a power sweep of a single quantum dot recorded
in T3 mode with a MultiHarp 150 (two APDs behind a 50/50 beam splitter,
10 MHz pulsed excitation, 300 s per power step).

## 1. What g2 measures

The second-order correlation function compares the intensity at two times:

```
g2(τ) = ⟨I(t) I(t + τ)⟩ / ⟨I⟩²
```

In photon language: `g2(τ)` is the probability of detecting a photon at
`t + τ` given that one was detected at `t`, relative to the probability for
independent photons. `g2 = 1` means the photons arrive independently of each
other, `g2 > 1` that they come in bunches, `g2 < 1` that they avoid each
other.

At zero delay the value classifies the light [1–3]:

| `g2(0)` | Light |
|---|---|
| 2 | thermal (chaotic) light, e.g. a lamp seen with sub-coherence-time resolution |
| 1 | coherent light (an ideal laser): Poisson photon statistics |
| `1 − 1/n` | a state of exactly `n` photons; `N` equal independent single emitters |
| 0 | a perfect single-photon source |

For any classical field `g2(0) ≥ 1` (a consequence of the Cauchy–Schwarz
inequality for intensities). A value below 1 – **antibunching** – has no
classical explanation [2, 4]. A single quantum emitter (molecule, colour
centre, quantum dot) shows it for a simple reason: after emitting a photon
it is in the ground state and must be excited again and decay before it can
emit the next one. Two photons at the same time are impossible.

The quantity measured with pulsed excitation is the same in photon-number
terms: `g2(0) = ⟨n(n − 1)⟩ / ⟨n⟩²`, with `n` the number of photons emitted
after one laser pulse. A source that never gives more than one photon per
pulse has `⟨n(n − 1)⟩ = 0`.

**What it is used for.**

- **Proving a single emitter.** `g2(0) < 0.5` excludes two or more equal
  emitters (they give at least 0.5), so it is the standard proof that a
  bright spot in a confocal image is one molecule or one nanocrystal and not
  a cluster [5–7].
- **Counting emitters.** `g2(0) ≈ 1 − 1/N` estimates the number of equal
  emitters in the focus.
- **Characterising single-photon sources**, where `g2(0)` is the figure of
  merit for multi-photon emission.
- **Multi-exciton physics of quantum dots.** The probability of two photons
  from one pulse measures how bright the biexciton is compared with the
  exciton (section 6) [8–10].
- **Dynamics on longer time scales.** At lags of µs to s the same function
  shows blinking (bunching), from which on/off times can be read [11].

## 2. Measuring it: the Hanbury Brown–Twiss setup

A single detector cannot register two photons that arrive closer than its
dead time (tens of ns for an APD, more than the lifetime of most emitters).
Hanbury Brown and Twiss therefore split the light on a 50/50 beam splitter
onto two detectors [1]. Every pair of one photon on detector A and one on
detector B adds a count at their time difference `τ = t_B − t_A`; positive
lags mean the photon of B came later. The histogram of these differences is
the correlogram, proportional to `g2(τ)`.

- **All pairs (multi-stop).** `kpfm_pl` counts every pair within the lag
  range, not only the next photon of B after each photon of A (start–stop).
  The start–stop histogram falls off with the lag, because a later stop is
  less likely to be the first one; it equals `g2` only at low count rates and
  short lags. With time-tagged data the multi-stop histogram is exact.
- **Losses do not matter.** If every photon is detected with a probability
  `η`, both `⟨n(n − 1)⟩` and `⟨n⟩²` scale with `η²`, so `g2(0)` does not
  change. This is why antibunching can be measured with a collection
  efficiency of a few per cent, and why the result does not depend on the
  beam splitter ratio or on unequal detector efficiencies.
- **Delay between the detectors.** Cable lengths and detector electronics
  shift the whole correlogram by a fixed delay. `kpfm_pl` aligns the
  detectors on the rising edges of their decays when a file is opened and
  takes the centre-peak position from the same edges
  ([ptu.md](ptu.md#aligning-the-detectors)).

## 3. Continuous excitation

Under continuous excitation a two-level emitter, excited with a rate
`k_exc` and decaying with `k_r`, gives

```
g2(τ) = 1 − exp(−(k_exc + k_r) |τ|)
```

a dip to 0 at `τ = 0` with a width of the excited-state lifetime at low power
that narrows as the power grows [4, 5]. The correlogram is normalised by
the coincidences of uncorrelated light, `N_A N_B Δτ / T` (photons per
detector, lag bin, duration), and `g2(0)` is read at the bottom of the dip.
The timing jitter of the detectors (a few hundred ps) fills the dip when the
lifetime is not much longer, so a measured `g2(0)` under continuous
excitation is always somewhat above the true value. A dark state (triplet
for molecules, charged state for quantum dots) adds bunching, `g2 > 1`, at
lags of the order of its lifetime.

## 4. Pulsed excitation

With a pulsed laser the photons can only be emitted shortly after a pulse,
so the correlogram consists of peaks at multiples of the laser period `T`:

- the **side peaks** at `τ = ±T, ±2T, …` hold pairs of photons from
  different pulses;
- the **centre peak** at `τ = 0` holds pairs from the same pulse.

For uncorrelated light all peaks have the same area. `g2(0)` is therefore the
**centre-peak area divided by the mean side-peak area** [12, 13]. This ratio
needs no absolute normalisation, no model of the peak shape and no fit, and
the timing jitter only broadens the peaks without changing their areas.
Pulsed excitation is the preferred method whenever the lifetime is shorter
than the laser period.

Each peak has the shape of the cross-correlation of the two detectors'
decays, about `exp(−|τ − kT| / τ_decay)` for an exponential decay. The area
is integrated in a window around every peak:

- **Half a period** (the `kpfm_pl` default) counts every coincidence, whatever
  the lifetime. When the decay lasts a sizeable part of the period, the
  tails of the side peaks reach into the centre window and raise `g2(0)`.
  In the power sweep (decays of about 20 ns at `T` = 100 ns) the same data
  give 0.16 with ±50 ns windows and 0.09 with ±10 ns.
- **A few lifetimes** leaves this overlap and most of the uncorrelated
  background between the peaks out, at the price of losing the far tail of
  every peak (the same fraction in all peaks, so the ratio stays correct as
  long as the peaks have the same shape).

**Side peaks are not always equal.** Blinking at time scales much longer
than the lags raises all side peaks alike: during an off period no photons
arrive, so the photons that do arrive are concentrated in the on periods.
Relative to the expectation for steady emission the side peaks are higher by
about `1 / f_on` (`f_on`: fraction of time in the on state). In the power
sweep at 5–6 kcps per detector the side peaks held 1700 coincidences instead
of the 960 expected for steady emission, with `f_on` ≈ 0.5. Since the centre
peak is raised by the same factor, `g2(0)` is unaffected. Only processes on
the time scale of the period itself (an emitter still excited at the next
pulse, very fast blinking) make the peaks at `±T` differ from the outer ones;
`kpfm_pl` averages ±1 to ±5 periods, and the individual side-peak areas are
reported for checking.

**Re-excitation.** If the laser pulse is not much shorter than the lifetime,
an emitter can emit, be excited again and emit a second photon within the
same pulse; this gives a small centre peak even for a perfect emitter. With
pulses of tens of ps and lifetimes of ns it is negligible.

## 5. What raises g2(0) above the emitter's value

**Background.** Uncorrelated background photons (dark counts, stray light,
emission of the substrate) form pairs with everything and fill the centre
peak. With a signal fraction `ρ = S / (S + B)` of the detected photons [6]

```
g2_measured(0) = 1 + ρ² (g2_emitter(0) − 1)
```

A perfect emitter (`g2 = 0`) with 10 % background (`ρ = 0.9`) therefore shows
0.19, with 30 % background 0.51. The formula can be inverted when the
background is measured independently (e.g. next to the emitter); quote the
raw and the corrected value. Selecting the on state of a blinking emitter
removes the background of the off periods (the photons there are mostly
background) and lowers the measured value.

**A second, weaker emitter** in the focus. For independent single emitters
with mean photon numbers `⟨n_i⟩` per pulse

```
g2(0) = 1 − Σ ⟨n_i⟩² / (Σ ⟨n_i⟩)²
```

two equal emitters give 0.5, but a second emitter at 10 % of the brightness
gives only 0.17. A low `g2(0)` therefore proves that one emitter dominates,
not that it is alone. The microtime gate (section 6) separates this case
from multi-exciton emission when the two emitters have similar decays.

**Detector crosstalk.** An APD that fires emits a weak flash of light
(breakdown flash) that the other detector can register. It shows as narrow
peaks at a fixed lag next to zero (the optical path between the detectors)
and is suppressed with filters or by tilting the detectors.

**Multi-photon emission of the emitter itself**, which is physics, not an
artefact: the topic of the next section.

## 6. Quantum dots: multi-excitons, Auger recombination and the gate

A semiconductor nanocrystal can hold more than one exciton. Absorption
follows Poisson statistics: with `⟨N⟩` absorbed photons per pulse on average
(`⟨N⟩ = σ j`, absorption cross-section `σ` times photon fluence per pulse `j`)
a pulse creates `N` excitons with probability `⟨N⟩ⁿ exp(−⟨N⟩) / N!`. Two
excitons (a biexciton) recombine in a cascade, `XX → X → 0`, which can give two
photons per pulse. But in small nanocrystals **Auger recombination** – one
exciton gives its energy to the other carriers instead of emitting – is much
faster than radiative decay for every state with more than one exciton
[14]. The biexciton therefore emits with a small quantum yield `η_XX` and
decays fast (tens of ps to a few ns), the exciton emits later with `η_X`.

Only pulses that give two photons contribute to the centre peak. With only
the exciton and biexciton emissive [8, 9]:

- **Low power** (`⟨N⟩ ≪ 1`): `g2(0) = η_XX / η_X`. Measuring `g2(0)` at low
  power is the standard way to determine the biexciton quantum yield of a
  single nanocrystal [8, 9].
- **Saturation** (`⟨N⟩ ≫ 1`, every pulse creates at least a biexciton):
  `n = n_XX + n_X` with independent emission probabilities, so
  `g2(0) = 2 η_X η_XX / (η_X + η_XX)² ≈ 2 η_XX / η_X` for a weak biexciton.

So `g2(0)` of a single dot rises only by about a factor of two from low power
to saturation and stays **well below 0.5 even far above saturation** when
Auger recombination is strong. It approaches 1 only for several independent
emitters, or for nanocrystals with weak Auger recombination (large or
"giant-shell" dots with `η_XX ≈ η_X` [9]). Saturation itself shows in the
count rate: the on-state rate stops growing with the power once nearly every
pulse excites the dot. In the power sweep the on-state rate levelled off at
about 30 kcps while `g2(0)` stayed at 0.15–0.19.

**Microtime gating.** Because the biexciton photon comes early and the
exciton photon later, the two can be told apart by their delay after the
laser pulse [10]. Correlating only photons inside a time window (gate) after
the rising edge of the decay:

| Gate (power sweep, saturated steps 5–9 together) | `g2(0)` |
|---|---|
| no gate (±50 ns windows) | 0.163 ± 0.005 |
| −0.5 to 2 ns (early) | 0.50 ± 0.06 |
| 10 to 60 ns (late) | 0.021 ± 0.003 |

The pairs sit almost entirely in the first nanoseconds: the signature of the
fast biexciton cascade. A late gate removes the biexciton photons and leaves
a nearly ideal single-photon emitter, which is also a way to recover a clean
single-emitter proof at high power. A **gate scan** (a narrow gate sliding
along the decay) shows `g2(0)` falling from the early to the late photons.
The two alternative explanations of section 5 behave differently: background
and a second emitter with a similar decay give a `g2(0)` that does not depend
on the gate.

A fast component in the decay alone does not prove biexcitons: charged dots
(trions) also decay fast through Auger recombination, but they emit only one
photon per pulse. The gated `g2(0)` distinguishes the two, because only the
biexciton cascade gives pairs.

Centre and side peaks are built from the same gated photons, so the ratio
stays a proper `g2(0)`. The gate is applied to each photon's own delay, so a
remaining delay of a few ps between the detectors does not matter. Two
photons of one gate differ by less than its width, so the peak windows can be
as narrow as the gate (plus the delay and the lag binning), which also
removes most of the background between the peaks.

## 7. Statistics and uncertainties

The coincidences are Poisson distributed. For count rates `R_A`, `R_B`, a
laser repetition rate `f` and a measuring time `T_m`, a side peak of steady
emission holds about

```
R_A R_B T_m / f
```

coincidences: 5 kcps on each detector, 10 MHz and 300 s give 750. The centre
peak holds `g2(0)` times that, and the relative error of `g2(0)` is about
`1/√(centre area)` (the side peaks, averaged over ten of them, add little):

```
σ(g2) = √(c + c²/S) / m        (c: centre area, S: sum and m: mean of the side areas)
```

In the power sweep step at 11 kcps: 247 centre and 1703 mean side
coincidences, `g2(0)` = 0.145 ± 0.009. An empty centre peak is counted as one
coincidence for the error, so `g2(0) = 0` comes with `1/m`, the resolution of
the measurement.

Because the count is quadratic in the rates, statistics improve quickly
with brightness and slowly with time. A gate keeping a fraction `q` of the
photons on both detectors keeps only `q²` of the coincidences: narrow gates
need long measurements.

## 8. What `kpfm_pl` computes

- **Arrival times.** T2 files give the time tag of every photon. T3 files give
  pulse number × laser period + delay after the pulse, to the lifetime
  resolution; for pulsed excitation this is as good as T2, because both
  photons of a centre-peak pair are timed against the same pulse
  ([ptu.md](ptu.md#second-order-correlation-g2-antibunching)).
- **Correlogram.** All pairs within ±5.5 periods (default), lag bins of 1/200
  of the period; normalised by `N_A N_B Δτ / T`.
- **Pulsed g2(0).** Centre area / mean of the side peaks ±1 to ±5, windows of
  half a period (with a gate: gate width + |delay| + two lag bins), centre at
  the delay between the detectors' rising edges.
- **Continuous g2(0).** Without a laser period: the normalised `g2` at the
  delay.
- **Photon selection.** Time bins of the trace of both detectors: a time
  window, an on state (count threshold) or ROIs drawn on the trace, so a
  power sweep can be cut into its steps.
- **Gate.** `gate=(start, end)` after the rising edge of the summed decay of
  both detectors; `g2_gate_scan` slides it along the decay.

## 9. A practical sequence

1. Check the detector alignment printed on opening and the decay of each
   detector.
2. Look at the trace of both detectors; choose the region (on state, the
   steps of a power sweep).
3. Compute the pulsed `g2(0)`; check that the side peaks are about equal
   (`side_areas`) and that the centre lies at the delay.
4. Estimate the background (dark counts, a measurement next to the
   emitter) and, if needed, correct `g2(0)` with section 5.
5. `g2(0) < 0.5`: a single emitter dominates. For quantum dots, compare low
   and high power and gate early and late photons to see the biexciton.
6. Report the photons, the region, the window and the gate with the value.

## References

1. R. Hanbury Brown, R. Q. Twiss, "Correlation between photons in two coherent beams of light", *Nature* **177**, 27–29 (1956). doi:10.1038/177027a0
2. R. Loudon, *The Quantum Theory of Light*, 3rd ed., Oxford University Press, 2000.
3. M. Fox, *Quantum Optics: An Introduction*, Oxford University Press, 2006, ch. 6.
4. H. J. Kimble, M. Dagenais, L. Mandel, "Photon antibunching in resonance fluorescence", *Phys. Rev. Lett.* **39**, 691–695 (1977). doi:10.1103/PhysRevLett.39.691
5. T. Basché, W. E. Moerner, M. Orrit, H. Talon, "Photon antibunching in the fluorescence of a single dye molecule trapped in a solid", *Phys. Rev. Lett.* **69**, 1516–1519 (1992). doi:10.1103/PhysRevLett.69.1516
6. R. Brouri, A. Beveratos, J.-P. Poizat, P. Grangier, "Photon antibunching in the fluorescence of individual color centers in diamond", *Opt. Lett.* **25**, 1294–1296 (2000). doi:10.1364/OL.25.001294
7. P. Michler, A. Imamoğlu, M. D. Mason, P. J. Carson, G. F. Strouse, S. K. Buratto, "Quantum correlation among photons from a single quantum dot at room temperature", *Nature* **406**, 968–970 (2000). doi:10.1038/35023100
8. G. Nair, J. Zhao, M. G. Bawendi, "Biexciton quantum yield of single semiconductor nanocrystals from photon statistics", *Nano Lett.* **11**, 1136–1140 (2011). doi:10.1021/nl104054t
9. Y.-S. Park, A. V. Malko, J. Vela, Y. Chen, Y. Ghosh, F. García-Santamaría, J. A. Hollingsworth, V. I. Klimov, H. Htoon, "Near-unity quantum yields of biexciton emission from CdSe/CdS nanocrystals measured using single-particle spectroscopy", *Phys. Rev. Lett.* **106**, 187401 (2011). doi:10.1103/PhysRevLett.106.187401
10. B. D. Mangum, Y. Ghosh, J. A. Hollingsworth, H. Htoon, "Disentangling the effects of clustering and multi-exciton emission in second-order photon correlation experiments", *Opt. Express* **21**, 7419–7426 (2013). doi:10.1364/OE.21.007419
11. A. L. Efros, D. J. Nesbitt, "Origin and control of blinking in quantum dots", *Nat. Nanotechnol.* **11**, 661–671 (2016). doi:10.1038/nnano.2016.140
12. B. Lounis, W. E. Moerner, "Single photons on demand from a single molecule at room temperature", *Nature* **407**, 491–493 (2000). doi:10.1038/35035032
13. P. Michler, A. Kiraz, C. Becher, W. V. Schoenfeld, P. M. Petroff, L. Zhang, E. Hu, A. Imamoğlu, "A quantum dot single-photon turnstile device", *Science* **290**, 2282–2285 (2000). doi:10.1126/science.290.5500.2282
14. V. I. Klimov, A. A. Mikhailovsky, D. W. McBranch, C. A. Leatherdale, M. G. Bawendi, "Quantization of multiparticle Auger rates in semiconductor quantum dots", *Science* **287**, 1011–1013 (2000). doi:10.1126/science.287.5455.1011
