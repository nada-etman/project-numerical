"""[Member F - ندى عتمان فتحى احمد]
Member F: numerical integration (Lecture 7)."""
import numpy as np


def _prep(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("need 1-D x, y of equal length >= 2")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")
    return x, y


def trapz(x, y):
    """Composite trapezoid rule (works on non-uniform spacing)."""
    x, y = _prep(x, y)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def simpson(x, y):
    """Composite Simpson 1/3. Needs uniform spacing and an even number of intervals."""
    x, y = _prep(x, y)
    n = len(x) - 1
    if n % 2 != 0:
        raise ValueError("Simpson needs an even number of intervals")
    d = np.diff(x)
    if not np.allclose(d, d[0]):
        raise ValueError("Simpson needs equally spaced x")
    h = d[0]
    return float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))
