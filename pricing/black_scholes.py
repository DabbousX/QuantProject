import numpy as np
from scipy.stats import norm

#variables
# S =  # Current stock price
# K =  # Strike price
# T =   # Time to expiration in years
# r =  # Yearly rate
# sigma =  # Yearly volatility

#d1 formula: d1 = ( ln(S/K) + (r + sigma²/2) * T ) / ( sigma * sqrt(T) )
#d2 formula: d2 = d1-sigma*sqrt(T)
def _d1_d2(S, K, T, r, sigma):
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    
    d1 = (np.log(S/K)+(r+sigma**2/2)* T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

#call option formula call = S * N(d1) - K * e^(-rT) * N(d2)
def call_price(S,K,T,r,sigma):
    d1,d2 = _d1_d2(S, K, T, r, sigma)
    return S* norm.cdf(d1) - K * np.exp(-r*T)* norm.cdf(d2)

#put option = K * e^(-rT) * N(-d2) - S * N(-d1)
def put_price(S,K,T,r,sigma):
    d1,d2 = _d1_d2(S,K,T,r,sigma)
    return K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)