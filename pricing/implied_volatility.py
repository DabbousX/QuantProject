import numpy as np

from pricing.black_scholes import call_price,put_price
from pricing.greeks import vega

def _price_function(option_type):
    if option_type == "call":
        return call_price
    if option_type =="put":
        return put_price
    raise ValueError("Only Put and Call accepted")

def _check_price_bounds(price, S, K, T, r, option_type):
    discounted_strike = K * np.exp(-r * T)
    if option_type == "call":
        lower = max(S - discounted_strike, 0.0)
        upper = S
    else:
        lower = max(discounted_strike - S, 0.0)
        upper = discounted_strike

    if not lower < price < upper:
        raise ValueError(
            f"Price {price} is outside the no-arbitrage range ({lower:.6f}, {upper:.6f})"
        )


def implied_volatility(price, S, K, T, r, option_type="call", tol=1e-10, max_iter=200,low=1e-6,high=5.0):
    if T <=0:
        raise ValueError("T must be positive")

    price_fn= _price_function(option_type)
    _check_price_bounds(price, S, K, T, r, option_type)

    if price_fn(S, K, T, r, high) < price:
        raise ValueError(f"Implied Volatility is above {high}")

    mid = 0.5 * (low + high)

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        diff = price_fn(S, K, T, r, mid) - price

        if abs(diff) < tol or (high - low) < 1e-14:
            return mid

        if diff < 0:
            low = mid # price too low, vol must be higher
        else:
            high = mid # price too high, vol must be lower
    
    return mid

def implied_volatility_newton(price, S, K, T, r, option_type="call",
                              tol=1e-10, max_iter=50, start=0.2):
    if T <= 0:
        raise ValueError("T must be positive")

    price_fn = _price_function(option_type)
    _check_price_bounds(price, S, K, T, r, option_type)

    sigma = start
    for _ in range(max_iter):
        diff = price_fn(S, K, T, r, sigma) - price
        if abs(diff) < tol:
            return sigma

        slope = vega(S, K, T, r, sigma) * 100
        if slope < 1e-8:
            break  # slope too flat to trust, use bisection instead

        sigma = sigma - diff / slope
        if sigma <= 0 or sigma > 5.0:
            break  # stepped out of the sensible range, use bisection instead

    return implied_volatility(price, S, K, T, r, option_type, tol=tol)