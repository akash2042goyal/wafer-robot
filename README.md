# Wafer handling robot: vibration and slip simulation

Learning project, work in progress.

Data: 19 resonance frequencies digitised from Fig. 4 of
Chou, Qian, Lin, Awtar, Okwudire (2024), CIRP Annals 73(1):321-324,
doi:10.1016/j.cirp.2024.04.081

Current model: empirical quartic inertia curve fitted on 7 points.
Error on 12 unused points: 0.073 Hz RMS, 0.160 Hz max.
Link geometry is not given in the paper, so this is not a geometric model.
The fit was chosen using the unused points, so the error may be optimistic.