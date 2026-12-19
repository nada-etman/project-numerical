# Tests for member G - مريم هانى احمد محمد
import numpy as np
import pytest
from data_tools import report_error, drop_missing, load_data
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import forward_diff, backward_diff, central_diff, second_diff
from integ import trapz, simpson
from ode import euler_solve, rk4_solve



f = lambda t, y: -0.05 * (y - 25)
exact = lambda t: 25 + 60 * np.exp(-0.05 * t)
def test_G_full_path_returned():
    t, y = euler_solve(f, 0, 85, 10, 0.5)
    assert len(t) == len(y) == 21
def test_G_rk4_beats_euler():
    _, ye = euler_solve(f, 0, 85, 48, 0.5)
    t, yr = rk4_solve(f, 0, 85, 48, 0.5)
    assert np.max(abs(yr - exact(t))) < np.max(abs(ye - exact(t))) / 1000
def test_G_smaller_h_smaller_error():
    t1, y1 = euler_solve(f, 0, 85, 48, 0.5)
    t2, y2 = euler_solve(f, 0, 85, 48, 0.1)
    assert np.max(abs(y2 - exact(t2))) < np.max(abs(y1 - exact(t1)))
def test_G_bad_h_rejected():
    with pytest.raises(ValueError):
        rk4_solve(f, 0, 85, 10, -1)


def test_G_hand_calculation_first_step():   # y' = -y, y0 = 1, h = 0.5
    g = lambda t, y: -y
    _, ye = euler_solve(g, 0, 1, 0.5, 0.5)
    _, yr = rk4_solve(g, 0, 1, 0.5, 0.5)
    assert ye[1] == pytest.approx(0.5) and yr[1] == pytest.approx(0.6067708, abs=1e-6)


def test_G_single_step_boundary():
    t, y = euler_solve(lambda t, y: 1.0, 0, 0, 1, 1)
    assert len(t) == 2 and y[1] == pytest.approx(1)
