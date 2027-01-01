# Wafer handling robot: vibration and slip simulation

Physics-based simulation of a frog-leg wafer robot whose resonance frequency
changes with blade position. Learning project; no hardware.

## Results (simulation)

| Mean of 8 moves | No shaping | ZV fixed (400 mm) | ZV pose-dep. | ZVD pose-dep. |
|---|---|---|---|---|
| Residual RMS error, um | 408 | 51 | 5.6 | 4.6 |
| Same, coupling 10% softer | 460 | 57 | 33 | 4.7 |

Worst wafer slip at an assumed friction coefficient of 0.2:
6.79 mm unshaped, 1.73 mm with ZV, 0.40 mm with ZVD.

![Wafer slip](slip.png)
![Tracking error](vibration.png)

## Comparison with published measurements

- Frequency: 0.073 Hz RMS on 12 points not used in the fit.
- Unshaped vibration across 8 moves: correlation 0.94-0.95 with Table 2 of
  the paper. Absolute error depends on the evaluation window, which I did
  not find in the paper (model mean 288-522 um, paper 550 um).

## Limits

- Inertia is an empirical quartic curve; the paper gives no link lengths.
  The fit was chosen using the unused points, so its error may be optimistic.
- The shapers are tuned and tested on the same model, so real results
  would be worse.
- One vibration mode, rigid links, simple Coulomb friction.

## Run

    python -m venv .venv
    .venv\Scripts\activate
    pip install numpy scipy matplotlib pytest
    python shaper.py
    python slip.py
    python -m pytest -q

## References

- Chou, Qian, Lin, Awtar, Okwudire (2024), CIRP Annals 73(1):321-324,
  doi:10.1016/j.cirp.2024.04.081 (data digitised from Fig. 4)
- Prior work on input shaping for a wafer robot, from the same group:
  https://par.nsf.gov/biblio/10537874