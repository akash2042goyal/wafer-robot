import numpy as np
from slip import wafer_slip, G

def test_slip_matches_analytical_pulse():
    a, tau, mu = 3.0, 0.1, 0.2          # blade accelerates, then holds speed
    t = np.linspace(0, 0.5, 50001)
    vb = a * np.minimum(t, tau)
    exact = (a - mu * G) * tau**2 / 2 * a / (mu * G)
    assert abs(-wafer_slip(t, vb, mu)[-1] - exact) < 1e-6

def test_no_slip_when_friction_is_enough():
    t = np.linspace(0, 0.5, 5001)
    vb = 1.0 * np.minimum(t, 0.1)
    assert np.abs(wafer_slip(t, vb, 0.2)).max() < 1e-12
    