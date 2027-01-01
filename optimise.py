import json
from contextlib import contextmanager
from itertools import product
import numpy as np
import motion
from vibration import K, B
from montecarlo import command, simulate_many, worst_slip
from shaper import MOVES

SHAPERS = ["none", "ZV", "ZVD"]

@contextmanager
def limits(a_max, j_max):
    """Temporarily change the S-curve limits."""
    old = motion.A_MAX, motion.J_MAX
    motion.A_MAX, motion.J_MAX = a_max, j_max
    try:
        yield
    finally:
        motion.A_MAX, motion.J_MAX = old

def evaluate(x0, x1, shaper, a_max, j_max, cfg, h=1e-3):
    """Move time [s], worst slip [mm] and worst residual [um] over all cases."""
    ks, bs = zip(*product(cfg["stiffness_scale"], cfg["damping_scale"]))
    k, b = K * np.array(ks), B * np.array(bs)
    mode, kind = ("none", "ZV") if shaper == "none" else (None, shaper)
    with limits(a_max, j_max):
        t, xd, end = command(x0, x1, mode, kind, h=h)
    ts, X, V = simulate_many(t, xd, k, b, np.ones(len(k)))
    mu = np.full(len(k), cfg["design_friction"])
    slip = worst_slip(ts, V, mu).max()
    after = (ts >= end) & (ts <= end + 0.5)
    residual = np.abs(X[after] - x1).max() * 1e6
    return end, slip, residual

def fastest(x0, x1, cfg):
    """Quickest (time, shaper, a, j) that meets both limits, or None."""
    best = None
    for shaper, a, j in product(SHAPERS, cfg["accelerations"], cfg["jerks"]):
        if a * a / j > motion.V_MAX:        # profile not defined
            continue
        time, slip, residual = evaluate(x0, x1, shaper, a, j, cfg)
        if slip <= cfg["max_slip_mm"] and residual <= cfg["max_residual_um"]:
            if best is None or time < best[0]:
                best = (time, shaper, a, j, slip, residual)
    return best

if __name__ == "__main__":
    cfg = json.load(open("optimise_config.json"))
    print(f"limits: slip <= {cfg['max_slip_mm']} mm at mu = "
          f"{cfg['design_friction']}, residual <= {cfg['max_residual_um']} um")
    print(f"{'move [mm]':12}{'shaper':>7}{'a':>6}{'j':>5}{'time s':>8}"
          f"{'slip mm':>9}{'res um':>8}")
    for x0, x1 in MOVES:
        best = fastest(x0 / 1000, x1 / 1000, cfg)
        name = f"{x0}->{x1}"
        if best is None:
            print(f"{name:12} no candidate meets the limits")
            continue
        time, shaper, a, j, slip, res = best
        print(f"{name:12}{shaper:>7}{a:6.2f}{j:5.0f}{time:8.3f}"
              f"{slip:9.3f}{res:8.1f}")