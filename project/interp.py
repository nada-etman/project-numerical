"""[Member B - مريم مصطفى فرغلى عمران]
Member B: linear interpolation (Lecture 3)."""
import numpy as np


def interpolate(x, y, xq):
    """Linear estimate at xq. Returns (value, 'interpolation'|'extrapolation').
    Extrapolation extends the nearest end segment and is less reliable."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("x and y must be 1-D, same length, at least 2 points")
    if len(np.unique(x)) != len(x):
        raise ValueError("repeated x values")
    order = np.argsort(x)
    x, y = x[order], y[order]
    kind = "interpolation" if x[0] <= xq <= x[-1] else "extrapolation"
    i = int(np.clip(np.searchsorted(x, xq) - 1, 0, len(x) - 2))
    value = y[i] + (y[i + 1] - y[i]) * (xq - x[i]) / (x[i + 1] - x[i])
    return float(value), kind
