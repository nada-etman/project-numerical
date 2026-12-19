# Tests for member C - سهيلة عبدالعال وصفى حسن
import numpy as np
import pytest
from data_tools import report_error, drop_missing, load_data
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import forward_diff, backward_diff, central_diff, second_diff
from integ import trapz, simpson
from ode import euler_solve, rk4_solve



def test_C_exact_line():
    r = line_fit([0, 1, 2, 3], [1, 3, 5, 7])
    assert r["a"] == pytest.approx(1) and r["b"] == pytest.approx(2) and r["sse"] == pytest.approx(0)
def test_C_hand_calc():          # points (0,1),(1,2),(2,2): b=0.5, a=7/6
    r = line_fit([0, 1, 2], [1, 2, 2])
    assert r["b"] == pytest.approx(0.5) and r["a"] == pytest.approx(7 / 6)
def test_C_constant_x_rejected():
    with pytest.raises(ValueError):
        line_fit([2, 2, 2], [1, 2, 3])


def test_C_two_points_boundary():    # minimum input: the line passes through both points
    r = line_fit([0, 2], [1, 5])
    assert r["a"] == pytest.approx(1) and r["b"] == pytest.approx(2) and r["sse"] == pytest.approx(0)
