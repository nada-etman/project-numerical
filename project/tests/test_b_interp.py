# Tests for member B - مريم مصطفى فرغلى عمران
import numpy as np
import pytest
from data_tools import report_error, drop_missing, load_data
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import forward_diff, backward_diff, central_diff, second_diff
from integ import trapz, simpson
from ode import euler_solve, rk4_solve



def test_B_inside():
    v, k = interpolate([0, 10], [0, 100], 5)
    assert v == 50 and k == "interpolation"
def test_B_edge():
    assert interpolate([0, 10], [0, 100], 10) == (100, "interpolation")
def test_B_outside():
    v, k = interpolate([0, 10], [0, 100], 12)
    assert v == 120 and k == "extrapolation"
def test_B_repeated_x_rejected():
    with pytest.raises(ValueError):
        interpolate([1, 1, 2], [1, 2, 3], 1.5)


def test_B_hand_calculation_gap():   # (43.5513 + 41.2969) / 2 = 42.4241
    v, k = interpolate([24, 26], [43.5513, 41.2969], 25)
    assert v == pytest.approx(42.4241) and k == "interpolation"
