import pytest
from pricing.black_scholes import call_price, put_price
from pricing.greeks import call_delta, put_delta
from pricing.finite_diff import fd_delta

CASES = [
    (100, 100, 1.0, 0.05, 0.20),   # at the money
    (120, 100, 0.5, 0.03, 0.25),   # in the money
    (80, 100, 2.0, 0.01, 0.30),    # out of the money
]

@pytest.mark.parametrize("S,K,T,r,sigma", CASES)
def test_call_delta_matches_fd(S, K, T, r, sigma):
    assert call_delta(S, K, T, r, sigma) == pytest.approx(fd_delta(call_price, S, K, T, r, sigma), abs=1e-6)