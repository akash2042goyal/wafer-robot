import json
import numpy as np
from motion import scurve
from vibration import K, B, inertia
from shaper import MOVES, shaped, zv_params

G = 9.81
MODES = [("no shaping", "none", "ZV"), ("ZV fixed 400", 0.40, "ZV"),
         ("ZV pose-dep.", None, "ZV"), ("ZVD pose-dep.", None, "ZVD")]

def command(x0, x1, mode, kind, h=2e-4, window=0.5):
    """Command sampled every half step, and the time it ends."""
    T = scurve(x0, x1, np.zeros(1))[3]
    n = round((T + 0.2 + window) / h)
    t = np.linspace(0, n * h, 2 * n + 1)
    if mode == "none":
        return t, scurve(x0, x1, t)[0], T
    end = T + max(zv_params(x1 if mode is None else mode, kind)[1])
    return t, shaped(x0, x1, t, mode, kind), end

def simulate_many(t, xd, k, b, m_scale):
    """RK4 for many robots at once. k, b, m_scale: one value per robot."""
    h = t[2] - t[0]
    vd = np.gradient(xd, t)
    M = inertia(xd)
    x = np.full(len(k), xd[0])
    v = np.full(len(k), vd[0])
    X, V = [x], [v]

    def acc(x, v, i):
        return (k * (xd[i] - x) + b * (vd[i] - v)) / (M[i] * m_scale)

    for i in range(0, len(t) - 2, 2):
        a1 = acc(x, v, i)
        a2 = acc(x + h / 2 * v, v + h / 2 * a1, i + 1)
        a3 = acc(x + h / 2 * (v + h / 2 * a1), v + h / 2 * a2, i + 1)
        a4 = acc(x + h * (v + h / 2 * a2), v + h * a3, i + 2)
        x = x + h * v + h**2 / 6 * (a1 + a2 + a3)
        v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        X.append(x)
        V.append(v)
    return t[::2], np.array(X), np.array(V)

def worst_slip(t, V, mu):
    """Largest wafer slip [mm] for each robot."""
    limit = mu * G * (t[1] - t[0])
    vw, s, worst = V[0], 0 * mu, 0 * mu
    for i in range(1, len(V)):
        new = vw + np.clip(V[i] - vw, -limit, limit)
        s = s + (new - V[i] + vw - V[i - 1]) / 2 * (t[1] - t[0])
        vw = new
        worst = np.maximum(worst, np.abs(s))
    return worst * 1000

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    cfg = json.load(open("montecarlo_config.json"))
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["samples"]
    draw = lambda name: rng.uniform(*cfg[name], n)
    k, b = K * draw("stiffness_scale"), B * draw("damping_scale")
    m_scale, mu = draw("inertia_scale"), draw("friction")

    print(f"{n} random robots, 8 moves each")
    print(f"{'':15}{'RMS med':>9}{'RMS 95%':>9}{'slip 95%':>10}{'P(>0.1mm)':>11}")
    results = {}
    for name, mode, kind in MODES:
        rms, slip = [], []
        for x0, x1 in MOVES:
            t, xd, end = command(x0 / 1000, x1 / 1000, mode, kind)
            ts, X, V = simulate_many(t, xd, k, b, m_scale)
            w = (ts >= end) & (ts <= end + 0.5)
            rms.append(np.sqrt(np.mean((X[w] - x1 / 1000)**2, axis=0)) * 1e6)
            slip.append(worst_slip(ts, V, mu))
        rms, slip = np.mean(rms, axis=0), np.max(slip, axis=0)
        results[name] = rms
        print(f"{name:15}{np.median(rms):9.1f}{np.percentile(rms, 95):9.1f}"
              f"{np.percentile(slip, 95):10.3f}{np.mean(slip > 0.1):11.2f}")

    plt.boxplot(list(results.values()), tick_labels=list(results.keys()))
    plt.yscale("log")
    plt.ylabel("mean residual RMS [um]")
    plt.title("Monte Carlo over uncertain parameters (assumed ranges)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("montecarlo.png", dpi=150)
    plt.show()