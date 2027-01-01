import numpy as np
from montecarlo import command, simulate_many
from vibration import K, B, inertia, simulate

def test_vectorised_solver_matches_single_solver():
    t, xd, _ = command(0.22, 0.40, "none", "ZV")
    one = np.ones(2)
    _, X, _ = simulate_many(t, xd, K * one, B * one, one)
    _, x, _ = simulate(t, xd, np.gradient(xd, t), inertia(xd))
    assert np.abs(X[:, 0] - x).max() < 1e-10