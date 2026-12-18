import pytest

from pricing.black_scholes import call_price, put_price
from pricing.implied_volatility import implied_volatility, implied_volatility_newton

CASES = [
    (100, 100, 1.0, 0.05, 0.25),   # at the money
    (120, 100, 0.5, 0.03, 0.30),   # in the money (call)
    (80, 100, 1.0, 0.02, 0.20),    # out of the money (call)
    (100, 100, 0.1, 0.01, 0.40),   # short expiry, high volatility
]


# Round trip: price an option at a known volatility, then recover that volatility.
@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_call_round_trip(S, K, T, r, sigma):
    price = call_price(S, K, T, r, sigma)
    assert implied_volatility(price, S, K, T, r, "call") == pytest.approx(sigma, abs=1e-6)


@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_put_round_trip(S, K, T, r, sigma):
    price = put_price(S, K, T, r, sigma)
    assert implied_volatility(price, S, K, T, r, "put") == pytest.approx(sigma, abs=1e-6)


# Newton's method must agree with bisection.
@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_newton_matches_bisection(S, K, T, r, sigma):
    price = call_price(S, K, T, r, sigma)
    assert implied_volatility_newton(price, S, K, T, r, "call") == pytest.approx(
        implied_volatility(price, S, K, T, r, "call"), abs=1e-6
    )


# Invalid inputs should be refused with a clear error.
def test_price_below_lower_bound_rejected():
    # Deep in the money call, so intrinsic value is about 4.9 or more
    with pytest.raises(ValueError):
        implied_volatility(1.0, 100, 95, 1.0, 0.05, "call")


def test_price_above_upper_bound_rejected():
    # A call can never be worth more than the stock
    with pytest.raises(ValueError):
        implied_volatility(150, 100, 100, 1.0, 0.05, "call")


def test_bad_option_type_rejected():
    with pytest.raises(ValueError):
        implied_volatility(10, 100, 100, 1.0, 0.05, "straddle")


def test_non_positive_T_rejected():
    with pytest.raises(ValueError):
        implied_volatility(10, 100, 100, 0.0, 0.05, "call")