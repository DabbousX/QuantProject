import numpy as np
import pytest

from pricing.greeks import call_delta, put_delta, gamma , call_rho, put_rho , call_theta, put_theta, vega
from pricing.black_scholes import call_price

def test_call_delta_reference():
    assert call_delta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(0.6368, abs=1e-4)

def test_put_delta_reference():
    assert put_delta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(-0.3632, abs=1e-4)

def test_gamma_reference():
    assert gamma(100, 100, 1.0, 0.05, 0.20) == pytest.approx(0.01876, abs=1e-4)

def test_call_put_delta_relationship():
    # call delta - put delta = 1 for any inputs
    assert call_delta(100, 95, 0.5, 0.03, 0.25) - put_delta(100, 95, 0.5, 0.03, 0.25) == pytest.approx(1.0, abs=1e-9)


def test_call_rho_reference():
    assert call_rho(100, 100, 1.0, 0.05, 0.20) == pytest.approx(53.23/100, abs=1e-4)

def test_put_rho_reference():
    assert put_rho(100, 100, 1.0, 0.05, 0.20) == pytest.approx(-41.89/100, abs=1e-4)

def test_rho_parity():
    S, K, T, r, sigma = 100, 95, 0.5, 0.03, 0.25
    diff = call_rho(S, K, T, r, sigma) - put_rho(S, K, T, r, sigma)
    assert diff == pytest.approx(K * T * np.exp(-r * T)/100, abs=1e-9)

def test_call_theta_reference():
    # per calendar day
    assert call_theta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(-0.01757, abs=1e-5)

def test_put_theta_reference():
    assert put_theta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(-0.00454, abs=1e-5)

def test_theta_parity():
    S, K, T, r, sigma = 100, 95, 0.5, 0.03, 0.25
    diff = call_theta(S, K, T, r, sigma) - put_theta(S, K, T, r, sigma)
    assert diff == pytest.approx(-r * K * np.exp(-r * T) / 365, abs=1e-9)

def test_vega_reference():
    assert vega(100, 100, 1.0, 0.05, 0.20) == pytest.approx(0.3752, abs=1e-4)

def test_vega_matches_price_change():
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    h = 1e-4
    numeric = (call_price(S, K, T, r, sigma + h) - call_price(S, K, T, r, sigma - h)) / (2 * h) / 100
    assert vega(S, K, T, r, sigma) == pytest.approx(numeric, abs=1e-6)