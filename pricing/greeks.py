import numpy as np
from scipy.stats import norm
from pricing.black_scholes import _d1_d2


#Notes:
# delta and gamma: per $1 move in the stock
# vega: per 1 volatility point (0.01 change in sigma)
# rho: per 1 percentage point (0.01 change in r)
# theta: per day (annual theta / 365)

def call_delta(S,K,T,r,sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)

def put_delta(S,K,T,r,sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)-1

def gamma(S,K,T,r,sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1)/(S*sigma*np.sqrt(T))

def vega(S,K,T,r,sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T) /100


# IMPORTANT : call and put rho are per 1 percentage point
def call_rho(S,K,T,r,sigma):
    _,d2 = _d1_d2(S, K, T, r, sigma)
    return (K * T * np.exp(-r*T) * norm.cdf(d2))/100

def put_rho(S,K,T,r,sigma):
    _,d2 = _d1_d2(S, K, T, r, sigma)
    return (-K * T * np.exp(-r*T) * norm.cdf(-d2))/100

def call_theta(S,K,T,r,sigma):
    d1,d2 = _d1_d2(S, K, T, r, sigma)
    theta_call_year = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r*T) * norm.cdf(d2)
    return theta_call_year / 365 # return theta for 1 day

def put_theta(S,K,T,r,sigma):
    d1,d2 = _d1_d2(S, K, T, r, sigma)
    theta_put_year = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r*T) * norm.cdf(-d2)
    return theta_put_year / 365 # return theta for 1 day

