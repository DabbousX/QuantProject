
import pytest

from pricing.greeks import call_delta, put_delta, gamma


def test_call_delta_reference():
    assert call_delta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(0.6368, abs=1e-4)

def test_put_delta_reference():
    assert put_delta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(-0.3632, abs=1e-4)

def test_gamma_reference():
    assert gamma(100, 100, 1.0, 0.05, 0.20) == pytest.approx(0.01876, abs=1e-4)

def test_call_put_delta_relationship():
    # call delta - put delta = 1 for any inputs
    assert call_delta(100, 95, 0.5, 0.03, 0.25) - put_delta(100, 95, 0.5, 0.03, 0.25) == pytest.approx(1.0, abs=1e-9)