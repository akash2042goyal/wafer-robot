import numpy as np
from vibration import inertia, simulate
from shaper import zv_params

def test_zv_cancels_vibration_for_fixed_inertia():
    x = 0.40
    M = inertia(x)
    for kind in ("ZV", "ZVD"):
        amps, delays = zv_params(x, kind)
        h = 1e-4
        t = np.arange(20001) * h / 2
        def ramp(t):                       # smooth 0 -> 1 command
            s = np.clip(t / 0.1, 0, 1)
            return s - np.sin(2 * np.pi * s) / (2 * np.pi)
        xd = sum(A * ramp(t - d) for A, d in zip(amps, delays))
        ts, y, _ = simulate(t, xd, np.gradient(xd, t), M * np.ones_like(t))
        assert np.abs(y[ts > 0.1 + max(delays) + 0.01] - 1).max() < 1e-4