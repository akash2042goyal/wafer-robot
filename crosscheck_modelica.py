import os
import subprocess
from pathlib import Path
import numpy as np
from vibration import K, B, COEF, run_move

MODEL = """model Case
  parameter Real x0 = {x0}, x1 = {x1};
  parameter Real vmax = 0.2, amax = 3, jmax = 100;
  parameter Real tj = amax/jmax, Ta = vmax/amax + tj;
  parameter Real T = abs(x1 - x0)/vmax + Ta;
  parameter Real ts[8] = {{0, tj, Ta-tj, Ta, T-Ta, T-Ta+tj, T-tj, T}};
  parameter Real s[8] = {{1, -1, -1, 1, -1, 1, 1, -1}};
  Real xd, vd, M;
  Real x(start = {x0}, fixed = true);
  Real v(start = 0, fixed = true);
equation
  xd = x0 + sign(x1 - x0)*sum(s[i]*jmax*max(time - ts[i], 0)^3/6 for i in 1:8);
  vd = sign(x1 - x0)*sum(s[i]*jmax*max(time - ts[i], 0)^2/2 for i in 1:8);
  M = (((({c4})*xd + ({c3}))*xd + ({c2}))*xd + ({c1}))*xd + ({c0});
  der(x) = v;
  M*der(v) = {K}*(xd - x) + {B}*(vd - v);
end Case;
"""

SCRIPT = """loadFile("Case.mo"); getErrorString();
simulate(Case, stopTime=2.4, numberOfIntervals=12000, tolerance=1e-9,
         outputFormat="csv", variableFilter="x|xd"); getErrorString();
"""

def solve_in_modelica(x0, x1):
    build = Path("om_build")
    build.mkdir(exist_ok=True)
    result = build / "Case_res.csv"
    result.unlink(missing_ok=True)           # never read an old result

    c = {f"c{4 - i}": f"{v:.17g}" for i, v in enumerate(COEF)}
    (build / "Case.mo").write_text(MODEL.format(x0=x0, x1=x1, K=K, B=B, **c))
    (build / "run.mos").write_text(SCRIPT)

    omc = Path(os.environ["OPENMODELICAHOME"]) / "bin" / "omc.exe"
    run = subprocess.run([str(omc), "run.mos"], cwd=build,
                         capture_output=True, text=True)
    if not result.exists():
        raise SystemExit("OpenModelica failed:\n" + run.stdout + run.stderr)
    return np.genfromtxt(result, delimiter=",", names=True)

if __name__ == "__main__":
    for x0, x1 in [(0.22, 0.58), (0.58, 0.22), (0.22, 0.40)]:
        om = solve_in_modelica(x0, x1)
        t, xd, x, T = run_move(x0, x1, t_end=2.4)
        d_cmd = np.abs(np.interp(t, om["time"], om["xd"]) - xd).max() * 1e6
        d_x = np.abs(np.interp(t, om["time"], om["x"]) - x).max() * 1e6
        peak = np.abs(x - xd).max() * 1e6
        print(f"{x0*1000:.0f} -> {x1*1000:.0f} mm: command differs by "
              f"{d_cmd:.4f} um, response by {d_x:.4f} um "
              f"(vibration peak {peak:.0f} um)")