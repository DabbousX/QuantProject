import numpy as np 

#cox-ross-rubinstien setup

def _crr_param(T,r,sigma,steps):
    dt = T/steps
    u = np.exp(sigma*np.sqrt(dt))
    d = 1/u
    p = (np.exp(r*dt) -d)/(u-d)
    disc = np.exp(-r*dt)

    if not 0 < p < 1:
        raise ValueError("Invalid risk-neutral probability, need more steps")
    return u,d,p,disc

#Prices option with binomial tree, european is default

def binomial_price(S,K,T,r,sigma,steps,optionType="call",american = False):
    if optionType not in ("call", "put"):
        raise ValueError("option Type must be 'call' or 'put'")
    if T <= 0 or sigma <= 0 or steps < 1:
        raise ValueError("T and sigma must be positive and steps must be 1 or more")

    u,d,p, disc = _crr_param(T,r,sigma,steps)


    # x is number of up-moves until steps

    x = np.arange(steps+1)
    stock_prices = S * u**x * d**(steps -x)

    #payoff at the time of expiry
    if optionType =="call":
        values = np.maximum(stock_prices - K,0)
    else:
        values = np.maximum(K - stock_prices,0)

    #Backward induction
    #values[1:] = up children and values[:-1] are down children
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])

        if american:
            # stock prices at step i: there are i + 1 nodes
            x = np.arange(i + 1)
            prices_at_step = S * u**x * d**(i - x)

            # value of exercising right now at each node
            if optionType == "call":
                exercise = np.maximum(prices_at_step - K, 0)
            else:
                exercise = np.maximum(K - prices_at_step, 0)

            # American rule: keep the larger of holding and exercising
            values = np.maximum(values, exercise)
    return values[0]

    
#wrapper for convienience
def binomial_callOption(S,K,T,r,sigma, steps=500,american=False):
    return binomial_price(S,K,T,r,sigma,steps,"call",american)

def binomial_putOption(S,K,T,r,sigma, steps=500,american=False):
    return binomial_price(S,K,T,r,sigma,steps,"put",american)
