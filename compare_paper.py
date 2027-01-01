import numpy as np
from vibration import run_move
from motion import scurve

# Uncompensated RMS error [um], Chou et al. 2024, Table 2: (start, end, measured)
MOVES = [(220, 400, 690.4), (220, 580, 410.8), (400, 580, 434.2), (300, 500, 626.3),
         (400, 220, 465.7), (580, 220, 479.6), (580, 400, 627.4), (500, 300, 665.0)]

for window in (0.3, 0.5, 1.0):   # seconds after command ends (paper: not found)
    sim = []
    for a, b, _ in MOVES:
        T = scurve(a / 1000, b / 1000, np.zeros(1))[3]
        t, xd, x, T = run_move(a / 1000, b / 1000, t_end=T + window)
        res = (x[t >= T] - b / 1000) * 1e6
        sim.append(np.sqrt(np.mean(res**2)))
    meas = np.array([m[2] for m in MOVES])
    print(f"\nwindow {window} s")
    for (a, b, m), s in zip(MOVES, sim):
        print(f"  {a} -> {b} mm: paper {m:5.0f}   model {s:5.0f}")
    print(f"  correlation: {np.corrcoef(meas, sim)[0, 1]:.2f}")
    print(f"  mean: paper {meas.mean():.0f}   model {np.mean(sim):.0f}")