import numpy as np
import matplotlib.pyplot as plt

raw = np.loadtxt("data/measured_frequencies_raw.csv", delimiter=",")
pos = (np.round((raw[:, 0] - 220) / 20) * 20 + 220).astype(int)
freq = raw[:, 1]

assert np.array_equal(pos, np.arange(220, 581, 20)), "Missing or repeated point"

# points the paper used to identify stiffness and damping
used_by_paper = np.isin(pos, [220, 400, 580])

np.savetxt("data/measured_frequencies.csv",
           np.column_stack([pos, freq, used_by_paper]),
           delimiter=",", fmt=["%d", "%.3f", "%d"],
           header="position_mm,frequency_hz,used_for_identification",
           comments="")

plt.plot(pos[~used_by_paper], freq[~used_by_paper], "o", label="Test points")
plt.plot(pos[used_by_paper], freq[used_by_paper], "kx", ms=10,
         label="Used for identification")
plt.xlabel("Blade position [mm]")
plt.ylabel("Resonance frequency [Hz]")
plt.title("Digitised from Chou et al. (2024), Fig. 4")
plt.legend()
plt.grid(True)
plt.savefig("measured_frequencies.png", dpi=150)
plt.show()