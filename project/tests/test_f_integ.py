# Tests for member F - ندى عتمان فتحى احمد
import numpy as np
import pytest
from data_tools import report_error, drop_missing, load_data
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import forward_diff, backward_diff, central_diff, second_diff
from integ import trapz, simpson
from ode import euler_solve, rk4_solve



def test_F_trapz_linear_exact():
    x = np.linspace(0, 4, 5)
    assert trapz(x, 2 * x) == pytest.approx(16)
def test_F_simpson_cubic_exact():
    x = np.linspace(0, 2, 5)
    assert simpson(x, x ** 3) == pytest.approx(4)
def test_F_simpson_odd_intervals_rejected():
    x = np.linspace(0, 3, 4)
    with pytest.raises(ValueError):
        simpson(x, x)
def test_F_simpson_nonuniform_rejected():
    with pytest.raises(ValueError):
        simpson([0, 1, 3], [0, 1, 2])


def test_F_minimum_sizes_boundary():
    assert trapz([0, 1], [0, 2]) == pytest.approx(1)              # one interval
    assert simpson([0, 1, 2], [0, 1, 4]) == pytest.approx(8 / 3)   # two intervals, y = x^2


def test_F_energy_until_limit_partial_interval():
    # constant 200 W for 1.5 min = 300 W*min = 5 Wh; last interval shorter than the grid step
    assert trapz([0, 1, 1.5], [200, 200, 200]) / 60 == pytest.approx(5)
