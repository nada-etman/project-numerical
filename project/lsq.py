"""[Member C - سهيلة عبدالعال وصفى حسن]
Member C: least squares line y = a + b x (Lecture 4)."""
import numpy as np


def line_fit(x, y):
    """Normal-equation fit. Returns dict a, b, y_hat, residuals, sse."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("need 1-D x, y of equal length >= 2")
    if np.ptp(x) == 0:
        raise ValueError("all x values are equal: slope undefined")
    n = len(x)
    sx, sy, sxy, sxx = x.sum(), y.sum(), (x * y).sum(), (x * x).sum()
    b = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
    a = (sy - b * sx) / n
    y_hat = a + b * x
    r = y - y_hat
    return {"a": a, "b": b, "y_hat": y_hat, "residuals": r, "sse": float((r ** 2).sum())}
