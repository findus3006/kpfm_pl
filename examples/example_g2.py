'''This file shows the antibunching (g2) analysis of two detectors behind a beam splitter, with the
MultiHarp 150 T3 file recorded by the LiveViewer in the Test data folder.
Its two APDs were recorded with their own cable delays (detector 2 is about 2.9 ns late). On opening,
the detectors are aligned on the rising edges of their decays; the first figure compares the decays
of both detectors with and without that alignment, the second shows the correlogram with g2(0).'''

import kpfm_pl as k
import matplotlib.pyplot as plt
from kpfm_pl.plotting import set_scaled_rcparams
from pathlib import Path # This allows us to not specify the full path to the test data folder
import numpy as np

# Defining the file path
script_dir = Path(__file__).parent
file = script_dir / 'Test data' / 'T3 Multiharp 150' / 'LiveViewer_Multiharp_test_20261202-163733_120s_000.ptu'

# Load the file twice: aligned (the default) and with the recorded times
ptu = k.PTU(file)                                   # prints the delay it corrected
raw = k.PTU(file, align_detectors=False)
print(f"Detector 2 was {ptu.detector_delays[2] * 1e9:.3f} ± "
      f"{ptu.detector_delay_errors[2] * 1e9:.3f} ns late")

# Plot params setup
set_scaled_rcparams((16,9))

# The decay of each detector, recorded and aligned
fig, axes = plt.subplots(1, 2, figsize=(16,9), sharey=True)
for ax, reader, title in ((axes[0], raw, "Recorded"), (axes[1], ptu, "Aligned on the rising edges")):
    for channel in reader.channels:
        reader.set_channels(channel)
        hist = reader.lifetime_histogram()         # Signal, x in ns
        ax.plot(hist["x"], hist["y"], label=f"Detector {channel}")
    reader.set_channels(None)
    ax.set_xlim(50, 70)
    ax.set_xlabel("Delay after the laser pulse (ns)")
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
axes[0].set_ylabel("Counts")
plt.show()

# Second-order correlation of detectors 1 and 2 over the whole file
g2 = ptu.g2(channels=(1, 2))                        # Signal: coincidences against the lag
meta = g2["meta"]
print(f"g2(0) = {meta['g2_0']:.3f} ± {meta['g2_0_err']:.3f}, "
      f"delay {meta['delay'] * 1e9:.3f} ns ({meta['delay_from']})")

fig, ax = plt.subplots(figsize=(16,9))
ax.plot(np.asarray(g2["x"]) * 1e9, meta["g2"], lw=0.8)
period = meta["period"] * 1e9
for k_peak in range(-5, 6):                          # the peak windows used for g2(0)
    centre = meta["delay"] * 1e9 + k_peak * period
    ax.axvspan(centre - meta["window"] * 1e9, centre + meta["window"] * 1e9,
               color="r" if k_peak == 0 else "b", alpha=0.08)
ax.axhline(1, color="k", linestyle="--", label="Uncorrelated light")
ax.set_xlabel("Lag τ (ns)")
ax.set_ylabel("Normalised g2(τ)")
ax.set_title(f"g2(0) = {meta['g2_0']:.2f} ± {meta['g2_0_err']:.2f}")
ax.grid(True)
ax.legend()
plt.show()
