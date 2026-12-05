
from pricing.black_scholes import call_price


def fd_delta(price_fn, S,K,T,r,sigma,h=0.01):
    price_up = price_fn(S + h, K, T, r, sigma)
    price_down = price_fn(S - h, K, T, r, sigma)
    return (price_up - price_down) / (2 * h)

def fd_gamma(price_fn,S,K,T,r,sigma, h=0.01):
    price_up = price_fn(S + h, K, T, r, sigma)
    price_mid = price_fn(S, K, T, r, sigma)
    price_down = price_fn(S - h, K, T, r, sigma)
    return (price_up - 2 * price_mid + price_down) / (h**2)

def fd_vega(price_fn,S,K,T,r,sigma, h=1e-4):
    price_up = price_fn(S, K, T, r, sigma + h)
    price_down = price_fn(S, K, T, r, sigma - h)
    #note its per volatility point
    return (price_up - price_down) / (2 * h) / 100

def fd_rho(price_fn, S, K, T, r, sigma, h=1e-4):
    # per 1 percentage point (matches greeks.call_rho / put_rho)
    price_up = price_fn(S, K, T, r + h, sigma)
    price_down = price_fn(S, K, T, r - h, sigma)
    return (price_up - price_down) / (2 * h) / 100


def fd_theta(price_fn, S, K, T, r, sigma, h=1e-4):
    # per day matches greeks theta
    if T <= h:
        raise ValueError(f"T must be greater than h ({h}) for finite-difference theta, got T={T}")
    price_up = price_fn(S, K, T + h, r, sigma)
    price_down = price_fn(S, K, T - h, r, sigma)
    return -(price_up - price_down) / (2 * h) / 365