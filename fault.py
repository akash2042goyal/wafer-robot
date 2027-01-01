import numpy as np
from vibration import K, B
from montecarlo import command, simulate_many

FS = 1000                      # sensor samples per second (assumed)
X0, X1 = 0.22, 0.40            # monitoring move [m]
WINDOW = 0.5                   # ring-down time used [s]

FREQS = np.arange(5.0, 8.5, 0.005)      # candidate damped frequencies [Hz]
ZETAS = np.arange(0.11, 0.25, 0.01)     # candidate damping ratios

def _bases(t):
    """Orthonormal basis of a damped sine pair for every (f, zeta)."""
    f, z = (g.ravel() for g in np.meshgrid(FREQS, ZETAS))
    w = 2 * np.pi * f
    decay = np.exp(-np.outer(t, z * w / np.sqrt(1 - z**2)))
    A = np.stack([decay * np.cos(np.outer(t, w)),
                  decay * np.sin(np.outer(t, w))])
    A = np.moveaxis(A, (0, 1, 2), (2, 1, 0))   # (candidate, time, 2)
    return f, np.linalg.qr(A)[0]

def estimate_frequency(t, signals):
    """Damped frequency of each column of signals (least-squares fit)."""
    f, Q = _bases(t)
    score = np.stack([((q.T @ signals)**2).sum(axis=0) for q in Q])
    return f[np.argmax(score, axis=0)]

def ringdown(k, b, m_scale):
    """Position error after the move for many robots, sampled at FS."""
    t, xd, T = command(X0, X1, "none", "ZV")
    ts, X, _ = simulate_many(t, xd, k, b, m_scale)
    tm = np.arange(0, WINDOW, 1 / FS)
    err = np.array([np.interp(T + tm, ts, X[:, i] - X1)
                    for i in range(len(k))])
    return tm, err.T

def measure(drop, noise_um, n, rng):
    """Estimated frequencies for n robots with a fractional stiffness drop."""
    k = K * (1 - drop) * rng.normal(1, 0.01, n)    # normal variation (assumed)
    b = B * rng.uniform(0.9, 1.1, n)
    tm, err = ringdown(k, b, np.ones(n))
    err = err + rng.normal(0, noise_um * 1e-6, err.shape)
    return estimate_frequency(tm, err)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(1)
    drops = [0.0, 0.01, 0.02, 0.03, 0.05, 0.10]
    n = 500
    for noise in (10, 100, 300):
        limit = np.percentile(measure(0.0, noise, n, rng), 1)  # 1% false alarms
        rate = [np.mean(measure(d, noise, n, rng) < limit) for d in drops]
        print(f"noise {noise:3d} um: alarm below {limit:.3f} Hz | " +
              "  ".join(f"{d:.0%}:{r:.2f}" for d, r in zip(drops, rate)))
        plt.plot(np.array(drops) * 100, rate, "o-", label=f"noise {noise} um")
    plt.xlabel("stiffness drop [%]")
    plt.ylabel("probability of alarm")
    plt.title("Detecting a softening coupling from one move")
    plt.grid(True)
    plt.legend()
    plt.savefig("fault.png", dpi=150)
    plt.show()