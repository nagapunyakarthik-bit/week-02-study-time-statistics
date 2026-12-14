# Implementation plan

## Inputs
- Walkthrough case: the eight study-hour values and eight paired quiz marks printed in the assignment clarification.
- Independent case: a second, deliberately changed eight-value paired dataset (defined in `independent_task/main.py`).
- Boundary case: a constant eight-element vector of 5s.
- Outlier case: replace the independent dataset's final study-hour value with 25.0 for a controlled comparison.
- Gradient descent: same standardized input, initial parameters `w=0`, `b=0`, and 500 batch-gradient iterations at learning rates 0.001, 0.01 and 0.1.

## Expected outputs
- Mean, median, population/sample variance and population/sample standard deviation.
- Dot product of two short vectors.
- Sample covariance and Pearson correlation for paired observations.
- Outlier comparison showing sensitivity of mean/variance and relative stability of median.
- Constant-vector standard deviation of zero and undefined correlation/z-scores handled without division by zero.
- Per-iteration loss history, a CSV of losses and a loss-versus-iteration plot for all three learning rates.

## Operation order
1. Run the reference-input walkthrough and preserve its first successful output.
2. Run the independent task on changed inputs.
3. Calculate descriptive statistics and vector operations.
4. Run normal, outlier and constant-vector tests.
5. Run gradient descent from identical initial values for each learning rate.
6. Save raw outputs, test report, loss history and plot.

## Dependencies
- Python 3.9+
- NumPy for numerical calculations
- Matplotlib for the loss plot
- Python standard library for CSV, JSON and file operations

## Reproducibility
All datasets are fictional and embedded in the source files. No external dataset or model download is required.
