# Sheet 3 — Hands-On Code Walkthrough reproduction

This folder contains the runnable code examples supplied in Sheet 3 and their captured outputs from actual local execution.

## Supplied source examples reproduced
1. `lesson.py` — NumPy array mean/variance, dot product, correlation, and repeated scalar update loop.
2. `statistics_workshop.py` — five study-hour values, paired scores, population/sample variance, covariance/correlation, and outlier comparison.
3. `learn_one_weight.py` — the supplied one-weight gradient-descent example, including per-step loss and learned coefficient.
4. `walkthrough.py` — the eight-pair sample-data calculation from the assignment clarification. This is an additional reference-input calculation.

## Setup
Python 3.11 is a reasonable starting point, subject to package compatibility. Install NumPy:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install numpy
```

## Run from this folder
```bash
python lesson.py
python statistics_workshop.py
python learn_one_weight.py
python walkthrough.py
```

Captured outputs from the three supplied Sheet 3 scripts are in `outputs/`. The additional eight-pair walkthrough writes its JSON and console evidence there as well.

## Notes
- NumPy `.var()` uses population variance by default (`ddof=0`).
- The supplied `lesson.py` loop updates `w` repeatedly; it does not reset `w` inside the loop.
- The supplied scalar update at rate 0.1 decreases squared loss in this example.
- The workshop replaces the final hour value 5 with 25; its mean rises while its median remains 3.
- These are small teaching examples; paired association is not evidence of causation.
