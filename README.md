# Week 02 — Mathematics & Statistics for Machine Learning

## Purpose and limitations
This project explores descriptive statistics and relationships in eight paired, fictional daily study-hour and quiz-mark observations. It is a small teaching experiment, not a representative academic study. Correlation describes linear association only and does not establish that study time causes higher quiz marks. Results from eight invented observations cannot be generalized to learners generally.

## Folder structure
```text
week-02/
├── IMPLEMENTATION_PLAN.md
├── TEST_REPORT.md
├── README.md
├── walkthrough/
│   ├── walkthrough.py
│   ├── README.md
│   └── outputs/
│       ├── walkthrough_output.json
│       └── walkthrough_console.txt
└── independent_task/
    ├── main.py
    ├── requirements.txt
    └── outputs/
        ├── 01_first_successful_run.txt
        ├── actual_output.txt
        ├── console_run.txt
        ├── independent_dataset.csv
        ├── loss_history.csv
        └── loss_vs_iteration.png
```

## Input data and provenance
The walkthrough folder uses the exact eight paired example values shown in the assignment clarification. The independent task uses a different, self-created synthetic dataset embedded in `independent_task/main.py`; no external data, personal records, or model downloads are used. The two lists are paired by day.

**Walkthrough provenance:** the Sheet 3 source material was subsequently supplied. The `walkthrough/` folder now includes the exact runnable examples `lesson.py`, `statistics_workshop.py`, and `learn_one_weight.py`, with captured outputs from local execution. It also retains `walkthrough.py` as an additional eight-pair reference-input calculation. Run the supplied scripts using the instructions in `walkthrough/README.md`.

## Implementation plan
See `IMPLEMENTATION_PLAN.md` for the input definitions, expected outputs, operation order, and dependencies. The first successful independent run is preserved in `independent_task/outputs/01_first_successful_run.txt`.

## Environment setup
Python 3.9 or later is recommended. Required third-party packages are NumPy and Matplotlib.

From the repository root, run:

```bash
python -m pip install -r independent_task/requirements.txt
python -m pip install numpy
```

## Correct execution order
1. Run the reference-input walkthrough:
   ```bash
   cd walkthrough
   python walkthrough.py
   ```
2. From the repository root, run the independent task:
   ```bash
   cd independent_task
   python -m pip install -r requirements.txt
   python main.py
   ```

The walkthrough writes JSON and console output to `walkthrough/outputs/`. The independent script writes the dataset CSV, complete text output, loss history CSV, and loss plot to `independent_task/outputs/`.

## Methods and conventions
- Mean and median are computed for both study hours and quiz marks.
- Population variance/standard deviation use `ddof=0` (divide by n).
- Sample variance/standard deviation use `ddof=1` (divide by n−1).
- Sample covariance uses `ddof=1`; Pearson correlation is undefined if either paired list has zero standard deviation.
- Dot product is the sum of corresponding element products.
- Gradient descent fits a simple linear regression `y = w*x + b` after standardizing x and y. Each learning rate begins with identical parameters `w=0`, `b=0`; the loss is mean squared error divided by 2. The script records the loss at every iteration for rates 0.001, 0.01 and 0.1.

## Calculation cross-checks
For the independent study-hour list, the sum is 23.75, so the mean is 23.75/8 = 2.96875. Population variance is calculated as the sum of squared deviations from 2.96875 divided by 8. The exact numeric variance is recorded in `independent_task/outputs/actual_output.txt` and independently checked in `TEST_REPORT.md`. The first gradient update is checked from the initial standardized values using `dw = mean((prediction − y) * x)` and `db = mean(prediction − y)`, with initial prediction zero.

## Observations from the actual run
1. The outlier case replaces the final independent study-hour value with 25.0. The actual output compares mean, median and population variance before and after replacement; the mean and variance rise substantially, while the median is less sensitive.
2. The constant vector has standard deviation zero. Correlation with a non-constant list is undefined, so the program returns `None` for correlation and avoids division by zero.
3. Compare the three learning-rate curves in `independent_task/outputs/loss_vs_iteration.png`; `loss_history.csv` contains every recorded iteration. The actual output reports initial, first-update and final loss for each rate. The chosen rates are tested from the same starting parameters.
4. The paired synthetic data are intentionally strongly increasing; this can produce a high positive correlation, but eight invented pairs are insufficient to support causal or population-level conclusions.

## Tests
See `TEST_REPORT.md` for case IDs, inputs, expected behavior, actual behavior and results. The report is generated after execution and compares exact calculations with numerical tolerances or checks explicit behavioral properties.

## Successful-run expectation
A successful run completes without an exception and creates the output files listed above. The console prints descriptive statistics, dot product, covariance/correlation, outlier comparison, constant-vector handling, and gradient-descent results for all three rates.
