import numpy as np

V_MAX, A_MAX, J_MAX = 0.2, 3.0, 100.0   # m/s, m/s^2, m/s^3 (Chou et al. 2024)

def scurve(x0, x1, t):
    """Jerk-limited move from x0 to x1 (metres) at times t (seconds).
    Returns position, velocity, acceleration, total move time."""
    D = abs(x1 - x0)
    tj = A_MAX / J_MAX                   # time to ramp acceleration up
    Ta = V_MAX / A_MAX + tj              # time to reach V_MAX
    assert V_MAX >= A_MAX * tj and D >= V_MAX * Ta, "move too short"
    T = D / V_MAX + Ta                   # total move time

    # times where jerk changes, and the size of each change (units of J_MAX)
    times = [0, tj, Ta - tj, Ta, T - Ta, T - Ta + tj, T - tj, T]
    steps = [1, -1, -1, 1, -1, 1, 1, -1]

    x, v, a = (np.zeros_like(t) for _ in range(3))
    for ti, s in zip(times, steps):
        d = np.clip(t - ti, 0, None)
        j = s * J_MAX
        a += j * d
        v += j * d**2 / 2
        x += j * d**3 / 6
    sign = np.sign(x1 - x0)
    return x0 + sign * x, sign * v, sign * a, T

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    t = np.arange(0, 2.2, 1e-4)
    x, v, a, T = scurve(0.22, 0.58, t)
    print(f"move time: {T:.4f} s")
    print(f"end position: {x[-1]*1000:.3f} mm")
    print(f"peak velocity: {v.max():.4f} m/s")
    print(f"peak acceleration: {a.max():.4f} m/s^2")
    fig, ax = plt.subplots(3, 1, sharex=True)
    for axis, y, label in zip(ax, (x * 1000, v, a),
                              ("position [mm]", "velocity [m/s]", "accel [m/s^2]")):
        axis.plot(t, y)
        axis.set_ylabel(label)
        axis.grid(True)
    ax[-1].set_xlabel("time [s]")
    plt.savefig("scurve.png", dpi=150)
    plt.show()