import numpy as np
from motion import scurve, V_MAX, A_MAX, J_MAX

def test_full_move_both_directions():
    t = np.arange(0, 2.2, 1e-4)
    for x0, x1 in [(0.22, 0.58), (0.58, 0.22)]:
        x, v, a, T = scurve(x0, x1, t)
        assert abs(T - (1.8 + 0.2 / 3 + 0.03)) < 1e-9   # hand calculation
        assert abs(x[-1] - x1) < 1e-9
        assert abs(v[-1]) < 1e-9 and abs(a[-1]) < 1e-9
        assert np.abs(v).max() <= V_MAX + 1e-9
        assert np.abs(a).max() <= A_MAX + 1e-9
        assert np.abs(np.diff(a) / 1e-4).max() <= J_MAX + 1e-6