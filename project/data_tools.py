"""[Member A - مريم مصطفى فرغلى عمران]
Member A: loading, cleaning, and error reporting (Lecture 1)."""
import numpy as np


def load_data(path):
    """Read csv with columns minute,temp_C,power_W. Blank cells become NaN."""
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError("expected 3 columns: minute,temp_C,power_W")
    t, T, P = data[:, 0], data[:, 1], data[:, 2]
    if len(np.unique(t)) != len(t):
        raise ValueError("duplicate time stamps")
    if np.any(np.diff(t) <= 0):
        raise ValueError("time must be strictly increasing")
    return t, T, P


def find_missing(y):
    """Indices of missing (NaN) readings."""
    return np.where(np.isnan(y))[0]


def drop_missing(x, y):
    """Remove rows whose y is NaN (x and y stay aligned)."""
    mask = ~np.isnan(y)
    return x[mask], y[mask]


def report_error(measured, true, tolerance_pct):
    """Absolute, relative, percent error and accept/reject decision."""
    if not all(np.isfinite([measured, true, tolerance_pct])):
        raise ValueError("inputs must be finite numbers (NaN or inf rejected)")
    if true == 0:
        raise ValueError("true value is 0: relative error undefined")
    if tolerance_pct < 0:
        raise ValueError("tolerance must be >= 0")
    absolute = abs(measured - true)
    relative = absolute / abs(true)
    percent = relative * 100
    return {"absolute": absolute, "relative": relative,
            "percent": percent, "accepted": bool(percent <= tolerance_pct)}
