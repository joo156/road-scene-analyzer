"""Experiment runners called by `main.py exp`, `main.py tune` and `main.py exp-preproc`.

- common.py                  run folder names, train-if-missing, CNN seams, SIFT references (shared with main.py)
- lane_experiments.py        validation tuning, preprocessing comparison, E1, E1b, E1c, E12
- classifier_experiments.py  E2, E3, E5, E6
- sign_experiments.py        E4
- thermal_experiment.py      E13

E7 to E11 live in their feature modules (rsa.lane_departure.run_e7, rsa.distance.run_e8, rsa.gradcam.run_e9,
rsa.optical_flow.run_e10, rsa.own_footage.run_e11). One config per experiment: `python main.py exp configs/E<n>.yaml`.
"""
