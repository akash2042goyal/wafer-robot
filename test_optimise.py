import motion
from optimise import evaluate, limits

CFG = {"design_friction": 0.2, "stiffness_scale": [1.0],
       "damping_scale": [1.0]}

def test_move_time_matches_formula():
    # T = D / v + v / a + a / j for a jerk-limited move
    time, _, _ = evaluate(0.22, 0.58, "none", 1.0, 20, CFG)
    assert abs(time - (0.36 / 0.2 + 0.2 / 1.0 + 1.0 / 20)) < 1e-9

def test_limits_are_restored():
    with limits(1.0, 20):
        assert motion.A_MAX == 1.0
    assert (motion.A_MAX, motion.J_MAX) == (3.0, 100.0)

def test_gentle_move_does_not_slip():
    _, slip, _ = evaluate(0.22, 0.58, "ZVD", 0.5, 10, CFG)
    assert slip < 1e-9