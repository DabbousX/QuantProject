import numpy as np
import pytest

from pricing.black_scholes import call_price, put_price
from pricing.binomial import binomial_price, binomial_callOption, binomial_putOption

CASES = [
    (100, 100, 1.0, 0.05, 0.20),   # at the money
    (120, 100, 0.5, 0.03, 0.25),   # in the money (call)
    (80, 100, 2.0, 0.01, 0.30),    # out of the money (call)
]


# The tree is an approximation, so compare with Black-Scholes using a tolerance.
@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_binomial_call_close_to_black_scholes(S, K, T, r, sigma):
    assert binomial_callOption(S, K, T, r, sigma, steps=500) == pytest.approx(
        call_price(S, K, T, r, sigma), abs=0.03
    )


@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_binomial_put_close_to_black_scholes(S, K, T, r, sigma):
    assert binomial_putOption(S, K, T, r, sigma, steps=500) == pytest.approx(
        put_price(S, K, T, r, sigma), abs=0.03
    )


# More steps should give a more accurate price.
def test_binomial_converges_with_more_steps():
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    exact = call_price(S, K, T, r, sigma)
    error_few = abs(binomial_callOption(S, K, T, r, sigma, steps=50) - exact)
    error_many = abs(binomial_callOption(S, K, T, r, sigma, steps=1000) - exact)
    assert error_many < error_few


# Put-call parity holds exactly in the tree (up to rounding), not just approximately.
def test_binomial_put_call_parity():
    S, K, T, r, sigma = 100, 95, 0.5, 0.03, 0.25
    diff = binomial_callOption(S, K, T, r, sigma, steps=200) - binomial_putOption(S, K, T, r, sigma, steps=200)
    assert diff == pytest.approx(S - K * np.exp(-r * T), abs=1e-8)


# Input validation checks
def test_binomial_rejects_bad_option_type():
    with pytest.raises(ValueError):
        binomial_price(100, 100, 1.0, 0.05, 0.20, 100, optionType="straddle")


def test_binomial_rejects_non_positive_T():
    with pytest.raises(ValueError):
        binomial_callOption(100, 100, 0.0, 0.05, 0.20)


def test_binomial_rejects_non_positive_sigma():
    with pytest.raises(ValueError):
        binomial_callOption(100, 100, 1.0, 0.05, 0.0)


def test_binomial_rejects_zero_steps():
    with pytest.raises(ValueError):
        binomial_callOption(100, 100, 1.0, 0.05, 0.20, steps=0)


# With very few steps and tiny volatility, p falls outside (0, 1), which would allow arbitrage.
def test_binomial_rejects_invalid_probability():
    with pytest.raises(ValueError):
        binomial_callOption(100, 100, 1.0, 0.5, 0.01, steps=1)

# An American option can never be worth less than its European twin.
@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_american_put_at_least_european(S, K, T, r, sigma):
    euro = binomial_putOption(S, K, T, r, sigma, steps=300)
    amer = binomial_putOption(S, K, T, r, sigma, steps=300, american=True)
    assert amer >= euro - 1e-9


# With a meaningful rate, early exercise of an at-the-money put has real value.
def test_american_put_strictly_more_valuable():
    euro = binomial_putOption(100, 100, 1.0, 0.05, 0.20, steps=300)
    amer = binomial_putOption(100, 100, 1.0, 0.05, 0.20, steps=300, american=True)
    assert amer > euro + 0.1


# With no dividends, early exercise of a call is never optimal, so American = European.
@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_american_call_equals_european_without_dividends(S, K, T, r, sigma):
    euro = binomial_callOption(S, K, T, r, sigma, steps=300)
    amer = binomial_callOption(S, K, T, r, sigma, steps=300, american=True)
    assert amer == pytest.approx(euro, abs=1e-8)


# An American option is never worth less than exercising it right now.
def test_american_put_at_least_intrinsic_value():
    # Deep in the money: S=60, K=100, so exercising now pays 40
    amer = binomial_putOption(60, 100, 1.0, 0.05, 0.20, steps=300, american=True)
    assert amer >= 40 - 1e-9