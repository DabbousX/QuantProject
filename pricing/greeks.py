import numpy as np
from scipy.stats import norm
from pricing.black_scholes import _d1_d2

def call_delta(S,K,T,r,sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)

def put_delta(S,K,T,r,sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)-1

def gamma(S,K,T,r,sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1)/(S*sigma*np.sqrt(T))