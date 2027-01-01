import numpy as np

K = 153.0  # Nm/rad, Chou et al. 2024, Table 1

d = np.genfromtxt("data/measured_frequencies.csv",
                  delimiter=",", names=True)
pos, f = d["position_mm"], d["frequency_hz"]
x = pos / 1000                          # metres

M_req = K / (2 * np.pi * f) ** 2        # from w^2 = K / M
assert abs(M_req[0] - 0.05469) < 1e-4   # hand check at 220 mm

train = np.zeros(len(x), dtype=bool)
train[::3] = True                       # every third point: 7 points
coef = np.polyfit(x[train], M_req[train], 4)

f_pred = np.sqrt(K / np.polyval(coef, x)) / (2 * np.pi)
err = f_pred - f
print("coefficients:", coef)
print(f"fit points RMS:    {np.sqrt(np.mean(err[train]**2)):.3f} Hz")
print(f"unused points RMS: {np.sqrt(np.mean(err[~train]**2)):.3f} Hz")
print(f"unused points max: {np.abs(err[~train]).max():.3f} Hz")