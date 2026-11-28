import numpy as np
import pytest

from pricing.black_scholes import call_price, put_price


def test_call_price_reference():
    # Standard textbook case: S=100, K=100, T=1, r=5%, sigma=20%
    assert call_price(100, 100, 1.0, 0.05, 0.20) == pytest.approx(10.4506, abs=1e-3)


def test_put_price_reference():
    assert put_price(100, 100, 1.0, 0.05, 0.20) == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity():
    # For European options: call - put = S - K * e^(-rT)
    S, K, T, r, sigma = 100, 95, 0.5, 0.03, 0.25
    lhs = call_price(S, K, T, r, sigma) - put_price(S, K, T, r, sigma)
    rhs = S - K * np.exp(-r * T)
    assert lhs == pytest.approx(rhs, abs=1e-9)