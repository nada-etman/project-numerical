"""[Member G - مريم هانى احمد محمد]
Member G: ODE solvers y' = f(t, y) (Lecture 8)."""
import numpy as np


def _grid(t0, t_end, h):
    if h <= 0:
        raise ValueError("h must be positive")
    if t_end <= t0:
        raise ValueError("t_end must exceed t0")
    n = int(round((t_end - t0) / h))
    if abs(n * h - (t_end - t0)) > 1e-9:
        raise ValueError("h must divide the interval exactly")
    return n


def euler_solve(f, t0, y0, t_end, h):
    """Explicit Euler (order 1). Returns (t, y) full path."""
    n = _grid(t0, t_end, h)
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return t, y


def rk4_solve(f, t0, y0, t_end, h):
    """Classical Runge-Kutta (order 4). Returns (t, y) full path."""
    n = _grid(t0, t_end, h)
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y
