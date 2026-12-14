"""Reference-input walkthrough reproduction using the sample values visible in the assignment brief."""
from pathlib import Path
import json
import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

result = {
    "study_hours": study_hours.tolist(),
    "quiz_marks": quiz_marks.tolist(),
    "study_hours_mean": float(np.mean(study_hours)),
    "study_hours_median": float(np.median(study_hours)),
    "study_hours_population_variance_ddof0": float(np.var(study_hours, ddof=0)),
    "study_hours_sample_variance_ddof1": float(np.var(study_hours, ddof=1)),
    "dot_product_example": float(np.dot([1, 2, 3], [4, 5, 6])),
    "sample_covariance": float(np.cov(study_hours, quiz_marks, ddof=1)[0, 1]),
    "pearson_correlation": float(np.corrcoef(study_hours, quiz_marks)[0, 1]),
}
(OUT / "walkthrough_output.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
