# Tests for member D - سهيلة عبدالعال وصفى حسن
import numpy as np
import pytest
from data_tools import report_error, drop_missing, load_data
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import forward_diff, backward_diff, central_diff, second_diff
from integ import trapz, simpson
from ode import euler_solve, rk4_solve



def test_D_bisection_sqrt2():
    r, it = bisection(lambda x: x * x - 2, 0, 2, tol=1e-10)
    assert r == pytest.approx(2 ** 0.5, abs=1e-9) and it > 20
def test_D_newton_faster():
    _, ib = bisection(lambda x: x * x - 2, 0, 2, tol=1e-10)
    r, inn = newton(lambda x: x * x - 2, lambda x: 2 * x, 1.0)
    assert r == pytest.approx(2 ** 0.5) and inn < ib
def test_D_no_sign_change_rejected():
    with pytest.raises(ValueError):
        bisection(lambda x: x * x + 1, -1, 1)
def test_D_newton_zero_derivative():
    with pytest.raises(ZeroDivisionError):
        newton(lambda x: x * x - 2, lambda x: 0.0, 1.0)


def test_D_root_at_endpoint_boundary():
    assert bisection(lambda x: x, 0, 1) == (0, 0)
