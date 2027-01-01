import numpy as np
from fault import estimate_frequency, ringdown, X1
from vibration import K, B, inertia

def test_estimator_recovers_known_damped_sine():
    t = np.arange(0, 0.5, 0.001)
    f, z = 6.4, 0.15
    w = 2 * np.pi * f
    y = np.exp(-z * w / np.sqrt(1 - z**2) * t) * np.sin(w * t + 0.7)
    assert abs(estimate_frequency(t, y[:, None])[0] - f) <= 0.005

def test_simulated_ringdown_matches_theory():
    t, err = ringdown(np.array([K]), np.array([B]), np.ones(1))
    M = inertia(X1)
    z = B / (2 * np.sqrt(K * M))
    theory = np.sqrt(K / M) * np.sqrt(1 - z**2) / (2 * np.pi)
    assert abs(estimate_frequency(t, err)[0] - theory) < 0.02