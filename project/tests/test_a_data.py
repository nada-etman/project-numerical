# Tests for member A - مريم مصطفى فرغلى عمران
import numpy as np
import pytest
from data_tools import report_error, drop_missing, load_data
from interp import interpolate
from lsq import line_fit
from roots import bisection, newton
from diff import forward_diff, backward_diff, central_diff, second_diff
from integ import trapz, simpson
from ode import euler_solve, rk4_solve



def test_A_accept_4pct_with_5pct_tol():
    assert report_error(104, 100, 5)["accepted"]
def test_A_boundary_exact_tolerance():
    assert report_error(105, 100, 5)["accepted"]
def test_A_reject_6pct():
    assert not report_error(106, 100, 5)["accepted"]
def test_A_zero_true_value_error():
    with pytest.raises(ValueError):
        report_error(1, 0, 5)
def test_A_drop_missing():
    x, y = drop_missing(np.array([0., 1, 2]), np.array([1., np.nan, 3]))
    assert list(x) == [0, 2] and list(y) == [1, 3]


def test_A_hand_calculation():     # |104-100| = 4 ; 4/100 = 0.04 ; 4 %
    r = report_error(104, 100, 5)
    assert r["absolute"] == pytest.approx(4) and r["relative"] == pytest.approx(0.04) and r["percent"] == pytest.approx(4)


def test_A_nan_reading_rejected():
    with pytest.raises(ValueError):
        report_error(float("nan"), 100, 5)
