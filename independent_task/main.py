"""
Independent Week 02 practical: study-time statistics.
Run: python main.py
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Changed from the clarification's example values to make this an independent task.
study_hours = np.array([0.5, 1.25, 2.25, 2.75, 3.25, 3.75, 4.5, 5.5], dtype=float)
quiz_marks = np.array([38, 46, 53, 60, 67, 73, 84, 91], dtype=float)
RATES = (0.001, 0.01, 0.1)
ITERATIONS = 500
TOL = 1e-8


def stats(x):
    x = np.asarray(x, dtype=float)
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "population_variance_ddof_0": float(np.var(x, ddof=0)),
        "sample_variance_ddof_1": float(np.var(x, ddof=1)) if x.size > 1 else None,
        "population_standard_deviation_ddof_0": float(np.std(x, ddof=0)),
        "sample_standard_deviation_ddof_1": float(np.std(x, ddof=1)) if x.size > 1 else None,
    }


def paired_metrics(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Paired lists must have the same length and at least two values.")
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
    corr = float(np.corrcoef(x, y)[0, 1]) if sx > 0 and sy > 0 else None
    return cov, corr


def fit_gradient_descent(x, y, rate, iterations=ITERATIONS):
    # Standardize both variables. Each rate starts from exactly w=0 and b=0.
    xm, xs = np.mean(x), np.std(x)
    ym, ys = np.mean(y), np.std(y)
    if xs == 0 or ys == 0:
        raise ValueError("Gradient descent cannot standardize a constant variable.")
    xn, yn = (x - xm) / xs, (y - ym) / ys
    w, b = 0.0, 0.0
    losses = []
    first_step = None
    n = len(xn)
    for i in range(iterations):
        err = w * xn + b - yn
        loss = float(np.mean(err ** 2) / 2)
        losses.append(loss)
        dw = float(np.mean(err * xn))
        db = float(np.mean(err))
        if i == 0:
            first_step = {
                "initial_w": w, "initial_b": b, "initial_loss": loss,
                "dw_at_initial_point": dw, "db_at_initial_point": db,
                "w_after_first_update": w - rate * dw,
                "b_after_first_update": b - rate * db,
            }
        w -= rate * dw
        b -= rate * db
    final_err = w * xn + b - yn
    losses.append(float(np.mean(final_err ** 2) / 2))
    return losses, first_step


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    report = []
    report.append("INDEPENDENT STUDY-TIME STATISTICS EXPERIMENT")
    report.append("Fictional changed dataset; paired by day.")
    report.append(f"study_hours = {study_hours.tolist()}")
    report.append(f"quiz_marks = {quiz_marks.tolist()}")

    s = stats(study_hours)
    q = stats(quiz_marks)
    report.append("\n1. Study-hour statistics")
    report.append(json.dumps(s, indent=2))
    report.append("\n2. Quiz-mark statistics")
    report.append(json.dumps(q, indent=2))

    # Hand-check anchors: sum(hours)=23.75; mean=23.75/8=2.96875.
    # First gradient step for each rate is checked from the same standardized starting point.
    report.append("\n3. Dot product")
    a, b = np.array([2, -1, 3]), np.array([4, 5, 2])
    report.append(f"A={a.tolist()}, B={b.tolist()}, A dot B={float(np.dot(a,b)):.6f}")

    cov, corr = paired_metrics(study_hours, quiz_marks)
    report.append("\n4. Paired-data relationship")
    report.append(f"Sample covariance (ddof=1)={cov:.8f}")
    report.append(f"Pearson correlation={corr:.8f}")
    report.append("Interpretation: positive association in this small synthetic sample; correlation does not establish causation.")

    report.append("\n5. Outlier experiment")
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    normal_s, outlier_s = stats(study_hours), stats(outlier_hours)
    for label, d in [("Original", normal_s), ("Last study-hour value replaced with 25.0", outlier_s)]:
        report.append(f"{label}: mean={d['mean']:.6f}, median={d['median']:.6f}, population_variance={d['population_variance_ddof_0']:.6f}")
    report.append("Observation: the extreme value raises the mean and population variance; the median changes less.")

    report.append("\n6. Constant-vector boundary test")
    constant = np.full(8, 5.0)
    constant_std = float(np.std(constant, ddof=0))
    _, constant_corr = paired_metrics(constant, quiz_marks)
    report.append(f"constant={constant.tolist()}, population_std={constant_std:.6f}, correlation={constant_corr}")
    report.append("Correlation is undefined because the constant variable has zero standard deviation; z-scores are also undefined. The code checks before division.")

    loss_rows, rate_results = [], {}
    for rate in RATES:
        losses, first = fit_gradient_descent(study_hours, quiz_marks, rate)
        rate_results[rate] = losses
        report.append(f"\n7. Gradient descent rate={rate}")
        report.append(f"Initial loss={losses[0]:.10f}; loss after 1 update={losses[1]:.10f}; final loss={losses[-1]:.10f}")
        report.append(f"First-step calculation details={json.dumps(first)}")
        report.append(f"Loss decreased overall={losses[-1] < losses[0]}")
        for iteration, loss in enumerate(losses):
            loss_rows.append([rate, iteration, f"{loss:.12f}"])

    write_csv(OUT / "loss_history.csv", ["learning_rate", "iteration", "loss"], loss_rows)
    plt.figure(figsize=(8, 5))
    for rate, losses in rate_results.items():
        plt.plot(range(len(losses)), losses, label=f"learning rate {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("MSE / 2")
    plt.title("Gradient descent loss against iteration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
    plt.close()

    write_csv(OUT / "independent_dataset.csv", ["day", "study_hours", "quiz_marks"],
              [[i+1, x, y] for i, (x, y) in enumerate(zip(study_hours, quiz_marks))])

    output_text = "\n".join(report) + "\n"
    (OUT / "actual_output.txt").write_text(output_text, encoding="utf-8")
    print(output_text)


if __name__ == "__main__":
    main()
