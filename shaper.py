import numpy as np
from motion import scurve
import vibration as V
from vibration import K, B, inertia, simulate

MOVES = [(220, 400), (220, 580), (400, 580), (300, 500),   # from Table 2
         (400, 220), (580, 220), (580, 400), (500, 300)]

def zv_params(x, kind="ZV"):
    """Impulse amplitudes and delays for the pose(s) x (metres)."""
    M = inertia(x)
    wn = np.sqrt(K / M)
    z = B / (2 * np.sqrt(K * M))
    half = np.pi / (wn * np.sqrt(1 - z**2))        # half a damped period
    k = np.exp(-z * np.pi / np.sqrt(1 - z**2))
    if kind == "ZV":
        amps = [1 / (1 + k), k / (1 + k)]
    else:                                          # ZVD
        amps = [1 / (1 + k)**2, 2 * k / (1 + k)**2, k**2 / (1 + k)**2]
    return amps, [n * half for n in range(len(amps))]

def shaped(x0, x1, t, pose=None, kind="ZV"):
    """pose=None: retune as the blade moves. pose=0.4: fixed tuning at 400 mm."""
    ref = scurve(x0, x1, t)[0]
    amps, delays = zv_params(ref if pose is None else pose, kind)
    return sum(A * scurve(x0, x1, t - d)[0] for A, d in zip(amps, delays))

def residual_rms(x0, x1, mode, kind="ZV", k_true=1.0, window=0.5, h=2e-4):
    """RMS error [um] after the command ends. k_true scales plant stiffness."""
    T = scurve(x0, x1, np.zeros(1))[3]
    n = round((T + 0.2 + window) / h)
    t = np.linspace(0, n * h, 2 * n + 1)
    if mode == "none":
        xd, end = scurve(x0, x1, t)[0], T
    else:
        xd = shaped(x0, x1, t, None if mode == "pose" else mode, kind)
        end = T + max(zv_params(x1 if mode == "pose" else mode, kind)[1])
    vd = np.gradient(xd, t)
    # plant stiffness k_true*K is the same as dividing M and B by k_true
    V.B = B / k_true
    ts, x, _ = simulate(t, xd, vd, inertia(xd) / k_true)
    V.B = B                                            # restore
    m = (ts >= end) & (ts <= end + window)
    return np.sqrt(np.mean((x[m] - x1)**2)) * 1e6

if __name__ == "__main__":
    cases = [("no shaping", "none", "ZV"), ("ZV fixed 220", 0.22, "ZV"),
             ("ZV fixed 400", 0.40, "ZV"), ("ZV fixed 580", 0.58, "ZV"),
             ("ZV pose-dep.", "pose", "ZV"), ("ZVD pose-dep.", "pose", "ZVD")]
    print("mean residual RMS over 8 moves [um]")
    print(f"{'':15}{'nominal':>9}{'K -10%':>9}{'K +10%':>9}")
    for name, mode, kind in cases:
        row = [np.mean([residual_rms(a / 1000, b / 1000, mode, kind, k)
                        for a, b in MOVES]) for k in (1.0, 0.9, 1.1)]
        print(f"{name:15}" + "".join(f"{r:9.1f}" for r in row))
        