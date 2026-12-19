"""[Member E - ندى عتمان فتحى احمد]
Member E: finite differences (Lecture 6)."""


def _check(h):
    if h <= 0:
        raise ValueError("h must be positive")


def forward_diff(f, x, h):
    _check(h)
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    _check(h)
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    _check(h)
    return (f(x + h) - f(x - h)) / (2 * h)


def second_diff(f, x, h):
    _check(h)
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


def h_table(f, exact, x, hs):
    """Rows (h, err_forward, err_backward, err_central) against exact f'(x)."""
    return [(h, abs(forward_diff(f, x, h) - exact),
             abs(backward_diff(f, x, h) - exact),
             abs(central_diff(f, x, h) - exact)) for h in hs]
