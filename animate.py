import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
from motion import scurve
from vibration import inertia, simulate
from shaper import shaped
from slip import wafer_slip

X0, X1, MU = 0.22, 0.58, 0.2
MAG = 20                  # vibration and slip are drawn 20 times larger
L, OFFSET = 0.32, 0.08    # ILLUSTRATIVE link length and offset, not the robot's
CASES = [("No shaping", "none"), ("ZVD input shaping", "ZVD")]

def run(mode, h=2e-4, t_end=2.4):
    t = np.linspace(0, t_end, 2 * round(t_end / h) + 1)
    xd = scurve(X0, X1, t)[0] if mode == "none" else shaped(X0, X1, t, None, mode)
    ts, x, v = simulate(t, xd, np.gradient(xd, t), inertia(xd))
    command = xd[::2]
    return ts, command, x - command, wafer_slip(ts, v, MU)

def linkage(x):
    """Joint positions of a symmetric frog-leg with the blade at x."""
    wrist = x - OFFSET
    angle = np.arccos(wrist / (2 * L))
    ex, ey = L * np.cos(angle), L * np.sin(angle)
    return [0, ex, wrist, ex, 0], [0, ey, 0, -ey, 0]

def build():
    runs = [run(mode) for _, mode in CASES]
    ts = runs[0][0]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8),
                             gridspec_kw={"height_ratios": [2, 2, 1.4]})
    parts = []
    for ax, (name, _) in zip(axes[:2], CASES):
        ax.set_xlim(-0.08, 0.9)
        ax.set_ylim(-0.36, 0.36)
        ax.set_aspect("equal")
        ax.set_title(name)
        links, = ax.plot([], [], "o-", lw=5, color="tab:blue")
        blade, = ax.plot([], [], lw=8, color="gray")
        wafer = Circle((0, 0), 0.15, color="black", alpha=0.6)
        ax.add_patch(wafer)
        label = ax.text(0.01, 0.9, "", transform=ax.transAxes)
        parts.append((links, blade, wafer, label))
    for (name, _), (_, _, err, _) in zip(CASES, runs):
        axes[2].plot(ts, err * 1000, label=name)
    cursor = axes[2].axvline(0, color="black")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("error [mm]")
    axes[2].legend(loc="upper center", ncol=2)
    fig.suptitle(f"Simulation, shown at 1/3 speed; vibration and slip x{MAG}\n"
                 "Link shape is illustrative; friction 0.2 is assumed")
    fig.tight_layout()

    def update(i):
        for (links, blade, wafer, label), (_, cmd, err, slip) in zip(parts, runs):
            x = cmd[i] + MAG * err[i]
            links.set_data(*linkage(x))
            blade.set_data([x - OFFSET, x + 0.05], [0, 0])
            wafer.center = (x + MAG * slip[i], 0)
            label.set_text(f"error {err[i]*1000:+.2f} mm   "
                           f"slip {abs(slip[i])*1000:.2f} mm")
        cursor.set_xdata([ts[i], ts[i]])

    frames = range(0, len(ts), 50)          # one frame every 10 ms
    return fig, update, frames, runs

if __name__ == "__main__":
    fig, update, frames, runs = build()
    for (name, _), (_, _, err, slip) in zip(CASES, runs):
        print(f"{name:18} peak error {np.abs(err).max()*1000:.3f} mm, "
              f"worst slip {np.abs(slip).max()*1000:.3f} mm")
    anim = FuncAnimation(fig, update, frames=frames, interval=30)
    anim.save("robot.gif", writer=PillowWriter(fps=33), dpi=70)
    print("saved robot.gif")
    plt.show()