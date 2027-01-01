import numpy as np
from motion import scurve
from vibration import inertia, simulate
from shaper import MOVES, shaped

G = 9.81

def wafer_slip(t, vb, mu):
    """Wafer position relative to the blade [m]. Coulomb friction only."""
    dt = t[1] - t[0]
    vw = np.empty_like(vb)
    vw[0] = vb[0]
    for k in range(len(vb) - 1):
        # friction can change wafer velocity by at most mu*g*dt per step
        vw[k + 1] = vw[k] + np.clip(vb[k + 1] - vw[k],
                                    -mu * G * dt, mu * G * dt)
    rel = vw - vb
    return np.concatenate([[0], np.cumsum((rel[1:] + rel[:-1]) / 2) * dt])

def blade_velocity(x0, x1, mode, h=2e-4):
    """mode: 'none', 'ZV' or 'ZVD' (pose-dependent shaping)."""
    T = scurve(x0, x1, np.zeros(1))[3]
    n = round((T + 0.9) / h)
    t = np.linspace(0, n * h, 2 * n + 1)
    xd = scurve(x0, x1, t)[0] if mode == "none" else shaped(x0, x1, t, None, mode)
    ts, x, v = simulate(t, xd, np.gradient(xd, t), inertia(xd))
    return ts, v

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    mus = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5]          # assumed range
    modes = ["none", "ZV", "ZVD"]
    worst = {}
    for mode in modes:
        runs = [blade_velocity(a / 1000, b / 1000, mode) for a, b in MOVES]
        acc = max(np.abs(np.diff(v) / (t[1] - t[0])).max() for t, v in runs)
        worst[mode] = [max(np.abs(wafer_slip(t, v, mu)).max() for t, v in runs)
                       * 1000 for mu in mus]
        print(f"{mode:5} peak blade accel {acc:.2f} m/s^2, "
              f"mu needed to never slip {acc / G:.3f}")
    print("\nworst wafer slip over 8 moves [mm]")
    print("mu    " + "".join(f"{m:>8}" for m in modes))
    for i, mu in enumerate(mus):
        print(f"{mu:<6}" + "".join(f"{worst[m][i]:8.3f}" for m in modes))
    for mode in modes:
        plt.plot(mus, worst[mode], "o-", label=mode)
    plt.xlabel("friction coefficient (assumed)")
    plt.ylabel("worst slip [mm]")
    plt.grid(True)
    plt.legend()
    plt.savefig("slip.png", dpi=150)
    plt.show()
    