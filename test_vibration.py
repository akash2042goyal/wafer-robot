import numpy as np
from vibration import simulate, K, B

def test_step_response_matches_analytical():
    M = 0.07
    wn = np.sqrt(K / M)
    z = B / (2 * np.sqrt(K * M))
    wd = wn * np.sqrt(1 - z**2)
    t_half = np.linspace(0, 1.0, 10001)
    ones, zeros = np.ones_like(t_half), np.zeros_like(t_half)
    # a unit step through (Bs+K) gives x = 0, x' = B/M just after t = 0
    t, x, _ = simulate(t_half, ones, zeros, M * ones, start=(0.0, B / M))
    exact = 1 - np.exp(-z * wn * t) * (np.cos(wd * t)
                                       - z / np.sqrt(1 - z**2) * np.sin(wd * t))
    assert np.max(np.abs(x - exact)) < 1e-3