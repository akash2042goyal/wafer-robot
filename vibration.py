import numpy as np
from motion import scurve

K, B = 153.0, 1.12   # Nm/rad, Nm.s/rad (Chou et al. 2024, Table 1)

d = np.genfromtxt("data/measured_frequencies.csv", delimiter=",", names=True)
_x = d["position_mm"] / 1000
_M = K / (2 * np.pi * d["frequency_hz"]) ** 2
COEF = np.polyfit(_x[::3], _M[::3], 4)     # same fit as fit_inertia.py

def inertia(x):
    return np.polyval(COEF, x)

def simulate(t_half, xd, vd, M, start=None):
    """RK4 solver. xd, vd, M are sampled every half step (t_half)."""
    h = t_half[2] - t_half[0]

    def rhs(s, i):
        x, v = s
        return np.array([v, (K * (xd[i] - x) + B * (vd[i] - v)) / M[i]])

    n = (len(t_half) - 1) // 2
    out = np.zeros((n + 1, 2))
    out[0] = (xd[0], vd[0]) if start is None else start
    for k in range(n):
        s, i = out[k], 2 * k
        k1 = rhs(s, i)
        k2 = rhs(s + h / 2 * k1, i + 1)
        k3 = rhs(s + h / 2 * k2, i + 1)
        k4 = rhs(s + h * k3, i + 2)
        out[k + 1] = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t_half[::2], out[:, 0], out[:, 1]

def run_move(x0, x1, t_end=2.4, h=2e-4):
    t_half = np.linspace(0, t_end, 2 * round(t_end / h) + 1)
    xd, vd, _, T = scurve(x0, x1, t_half)
    t, x, v = simulate(t_half, xd, vd, inertia(xd))
    return t, xd[::2], x, T

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    for x0, x1 in [(0.22, 0.58), (0.58, 0.22)]:
        t, xd, x, T = run_move(x0, x1)
        after = t >= T
        res = (x[after] - x1) * 1e6
        over = np.max(np.sign(x1 - x0) * res)
        print(f"{x0*1000:.0f} -> {x1*1000:.0f} mm: overshoot {over:.0f} um, "
              f"residual RMS {np.sqrt(np.mean(res**2)):.0f} um")
    t, xd, x, T = run_move(0.22, 0.58)
    plt.plot(t, (x - xd) * 1000)
    plt.axvline(T, color="k", ls="--", label="command ends")
    plt.xlabel("time [s]")
    plt.ylabel("error [mm]")
    plt.title("Simulated tracking error, 220 to 580 mm, uncompensated")
    plt.grid(True)
    plt.legend()
    plt.savefig("vibration.png", dpi=150)
    plt.show()