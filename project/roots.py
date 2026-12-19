"""[Member D - سهيلة عبدالعال وصفى حسن]
Member D: root finding (Lecture 5)."""


def bisection(f, a, b, tol=1e-8, max_iter=200):
    """Returns (root, iterations). Requires a sign change on [a, b]."""
    if a >= b:
        raise ValueError("need a < b")
    fa, fb = f(a), f(b)
    if fa == 0:
        return a, 0
    if fb == 0:
        return b, 0
    if fa * fb > 0:
        raise ValueError("no sign change on [a, b]")
    for k in range(1, max_iter + 1):
        m = (a + b) / 2
        fm = f(m)
        if fm == 0 or (b - a) / 2 < tol:
            return m, k
        if fa * fm < 0:
            b = m
        else:
            a, fa = m, fm
    raise RuntimeError("bisection did not converge")


def newton(f, df, x0, tol=1e-10, max_iter=50):
    """Returns (root, iterations). Fails if f'(x) = 0 or no convergence."""
    x = x0
    for k in range(1, max_iter + 1):
        d = df(x)
        if d == 0:
            raise ZeroDivisionError("derivative is zero")
        x_new = x - f(x) / d
        if abs(x_new - x) < tol:
            return x_new, k
        x = x_new
    raise RuntimeError("newton did not converge")
