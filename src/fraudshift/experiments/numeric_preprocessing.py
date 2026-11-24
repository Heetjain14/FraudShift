"""Existing fair-runner numeric transform, independent of neural model imports."""
import numpy as np


def fit_preprocessor(training, columns):
    """No evaluation frame or labels are accepted by this fit function."""
    values = training[list(columns)].to_numpy(dtype=np.float32, copy=True)
    medians = np.array([
        np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
        for col in values.T
    ], dtype=np.float32)
    values = np.where(np.isfinite(values), values, medians)
    means = values.mean(axis=0, dtype=np.float64)
    scales = values.std(axis=0, dtype=np.float64)
    scales[scales == 0] = 1
    return {"columns": list(columns), "medians": medians.tolist(),
            "means": means.tolist(), "scales": scales.tolist(),
            "fit": "selected training IDs only", "output_dtype": "float32"}


def transform(frame, prep):
    values = frame[prep["columns"]].to_numpy(dtype=np.float32, copy=True)
    values = np.where(np.isfinite(values), values, np.asarray(prep["medians"]))
    return np.asarray((values - prep["means"]) / prep["scales"], dtype=np.float32)
