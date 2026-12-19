# Tests for member E - ندى عتمان فتحى احمد
import numpy as np
import pytest
from data_tools import report_error, drop_missing, load_data
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import forward_diff, backward_diff, central_diff, second_diff
from integ import trapz, simpson
from ode import euler_solve, rk4_solve



def test_E_central_exact_for_quadratic():
    assert central_diff(lambda x: x * x, 3, 0.5) == pytest.approx(6)
def test_E_forward_backward_hand():     # f=x^2 at 1, h=0.1: 2.1 and 1.9
    assert forward_diff(lambda x: x * x, 1, 0.1) == pytest.approx(2.1)
    assert backward_diff(lambda x: x * x, 1, 0.1) == pytest.approx(1.9)
def test_E_second_derivative():
    assert second_diff(lambda x: x ** 3, 2, 0.1) == pytest.approx(12)
@pytest.mark.parametrize("h", [0, -0.1])
def test_E_nonpositive_h_rejected(h):
    with pytest.raises(ValueError):
        central_diff(np.sin, 1, h)
def test_E_rounding_beats_truncation_at_tiny_h():
    e = lambda h: abs(forward_diff(np.exp, 1, h) - np.e)
    assert e(1e-12) > e(1e-6)
