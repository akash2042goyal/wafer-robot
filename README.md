# Wafer handling robot: vibration and slip simulation

**[▶ Try the live simulator](https://akash2042goyal.github.io/wafer-robot/)**

Physics-based simulation of a frog-leg wafer robot whose resonance frequency
changes with blade position. Learning project; no hardware.

![Robot simulation, with and without input shaping](robot.gif)

*220 to 580 mm move. Vibration and slip are drawn 20 times larger, and the
link shape is illustrative.*

## Results (simulation)

### Input shaping (mean of 8 moves, residual RMS error in um)

| Case | No shaping | ZV fixed 400 mm | ZV pose-dep. | ZVD pose-dep. |
|---|---|---|---|---|
| Nominal | 408 | 51 | 5.6 | 4.6 |
| 500 random robots, median | 406 | 58 | 21 | 4.2 |
| 500 random robots, 95th percentile | 546 | 87 | 48 | 9.7 |

Pose-dependent ZV loses much of its nominal advantage under uncertainty.
ZVD is the most robust, at the cost of extra delay.

![Monte Carlo](montecarlo.png)

### Wafer slip

Worst slip at an assumed friction coefficient of 0.2: 6.79 mm unshaped,
1.73 mm with ZV, 0.40 mm with ZVD.

![Wafer slip](slip.png)

### Fault detection

A softening coupling is detected from the frequency after one move
(about 1% false alarms). A 5% stiffness drop is detected with probability
0.78-1.00, and a 2% drop with only 0.14-0.31, depending on sensor noise.
Frequency alone cannot separate lower stiffness from higher inertia.

![Fault detection](fault.png)

## Comparison with published measurements

- Frequency: 0.073 Hz RMS on 12 points not used in the fit.
- Unshaped vibration across 8 moves: correlation 0.94-0.95 with Table 2 of
  the paper. Absolute error depends on the evaluation window, which I did
  not find in the paper (model mean 288-522 um, paper 550 um).

## Solver cross-check

OpenModelica 1.28.0 (DASSL) and the Python RK4 solver were run on the same
model for 3 moves. Responses differ by less than 0.004 um, against vibration
peaks above 1600 um. This verifies the implementation, not the model.

Run `python crosscheck_modelica.py` (needs OpenModelica).

## Limits

- Inertia is an empirical quartic curve; the paper gives no link lengths.
  The fit was chosen using the unused points, so its error may be optimistic.
- Shapers are tuned on the same model used to test them.
- Uncertainty ranges, sensor noise and friction values are assumptions.
- One vibration mode, rigid links, simple Coulomb friction.

## Run

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python shaper.py
    python slip.py
    python montecarlo.py
    python fault.py
    python -m pytest -q

## References

- Chou, Qian, Lin, Awtar, Okwudire (2024), CIRP Annals 73(1):321-324,
  doi:10.1016/j.cirp.2024.04.081 (data digitised from Fig. 4)
- Prior work on input shaping for a wafer robot, from the same group:
  https://par.nsf.gov/biblio/10537874