import numpy as np

K = 153.0      # Nm/rad, Table 1
I1 = 17.97e-3  # kg.m^2, link 1 about the coupling centre

d = np.genfromtxt("data/measured_frequencies.csv",
                  delimiter=",", names=True)
pos, f = d["position_mm"], d["frequency_hz"]

M_req = K / (2 * np.pi * f) ** 2   # from w^2 = K / M

# Hand check at 220 mm: w = 52.89, w^2 = 2797.6, M = 0.05469
assert abs(M_req[0] - 0.05469) < 1e-4

for p, m in zip(pos, M_req):
    print(f"{p:4.0f} mm  M_r = {m:.4f}  moving part = {m - I1:.4f}")