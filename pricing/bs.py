"""Black-Scholes(-Merton) prices for European options on a stock with a continuous dividend yield q.

    call = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)
    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T)

All functions accept scalars or numpy arrays (broadcast) and return floats for scalar input.
This is the benchmark the Monte Carlo and tree prices are checked against.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _out(x):
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x


def d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, sigma = (np.asarray(a, dtype=float) for a in (S, K, T, sigma))
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def call_price(S, K, T, r, sigma, q=0.0):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    return _out(S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def put_price(S, K, T, r, sigma, q=0.0):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    return _out(K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1))


def price(S, K, T, r, sigma, q=0.0, kind: str = "call"):
    if kind == "call":
        return call_price(S, K, T, r, sigma, q)
    if kind == "put":
        return put_price(S, K, T, r, sigma, q)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def parity_gap(call, put, S, K, T, r, q=0.0):
    """C - P - (S e^{-qT} - K e^{-rT}). Zero (to rounding) for any arbitrage-free pair."""
    return _out(np.asarray(call) - np.asarray(put)
                - (S * np.exp(-q * T) - K * np.exp(-r * T)))
