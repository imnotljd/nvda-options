"""Monte Carlo pricing under geometric Brownian motion (risk-neutral drift r - q).

European options need only the terminal price, which GBM gives exactly:
    S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)
Price = e^{-rT} x mean payoff; standard error = sample std / sqrt(n).

Variance reduction:
  * antithetic  - pair each Z with -Z and average the two payoffs;
  * control     - use the discounted terminal price as a control variate, since its
                  expectation S e^{-qT} is known exactly.

The arithmetic-average Asian call at the bottom is the reason Monte Carlo is worth its
cost: the payoff depends on the whole path, so there is no Black-Scholes formula for it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

Z_95 = 1.959964


@dataclass
class MCResult:
    price: float
    std_error: float
    n: int                      # payoff evaluations (an antithetic pair counts as two)

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - Z_95 * self.std_error, self.price + Z_95 * self.std_error


def _rng(seed=None, rng=None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(seed)


def terminal_prices(S, T, r, sigma, q, z):
    return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def payoff(ST, K, kind: str):
    if kind == "call":
        return np.maximum(ST - K, 0.0)
    if kind == "put":
        return np.maximum(K - ST, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def price_european(S, K, T, r, sigma, q=0.0, kind="call", n=100_000, method="plain",
                   seed=None, rng=None) -> MCResult:
    """Price a European call or put by simulation.

    method: 'plain', 'antithetic' or 'control'. `n` is the number of payoff evaluations,
    so all three methods do the same amount of work for the same n.
    """
    g = _rng(seed, rng)
    disc = np.exp(-r * T)

    if method == "plain":
        y = disc * payoff(terminal_prices(S, T, r, sigma, q, g.standard_normal(n)), K, kind)
        return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(n)), n)

    if method == "antithetic":
        m = n // 2
        z = g.standard_normal(m)
        y = 0.5 * disc * (payoff(terminal_prices(S, T, r, sigma, q, z), K, kind)
                          + payoff(terminal_prices(S, T, r, sigma, q, -z), K, kind))
        return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(m)), 2 * m)

    if method == "control":
        ST = terminal_prices(S, T, r, sigma, q, g.standard_normal(n))
        y = disc * payoff(ST, K, kind)
        x = disc * ST                                   # control, E[x] = S e^{-qT}
        c = np.cov(y, x)
        beta = c[0, 1] / c[1, 1]                        # variance-minimising coefficient
        y_cv = y - beta * (x - S * np.exp(-q * T))
        return MCResult(float(y_cv.mean()), float(y_cv.std(ddof=1) / np.sqrt(n)), n)

    raise ValueError(f"method must be 'plain', 'antithetic' or 'control', got {method!r}")


# ---------------------------------------------------------------------------------------
# Path-dependent example: arithmetic-average Asian call
# ---------------------------------------------------------------------------------------

def simulate_paths(S, T, r, sigma, q, n_paths, n_steps, seed=None, rng=None):
    """GBM paths on an even grid, shape (n_paths, n_steps + 1); column 0 is today."""
    g = _rng(seed, rng)
    dt = T / n_steps
    inc = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * g.standard_normal((n_paths, n_steps))
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)], axis=1)
    return S * np.exp(log_paths)


def geometric_asian_call(S, K, T, r, sigma, q, n_steps):
    """Closed form for a discretely monitored geometric-average call (averaging dates
    t_i = i T / n, i = 1..n). ln G is normal, so this is Black-Scholes with adjusted
    mean and variance."""
    dt = T / n_steps
    n = n_steps
    mu = np.log(S) + (r - q - 0.5 * sigma**2) * dt * (n + 1) / 2
    var = sigma**2 * dt * (n + 1) * (2 * n + 1) / (6 * n)
    sd = np.sqrt(var)
    d1 = (mu - np.log(K) + var) / sd
    d2 = d1 - sd
    return float(np.exp(-r * T) * (np.exp(mu + 0.5 * var) * norm.cdf(d1) - K * norm.cdf(d2)))


def asian_call(S, K, T, r, sigma, q=0.0, n_paths=100_000, n_steps=72, seed=None,
               control=True) -> MCResult:
    """Arithmetic-average Asian call. With control=True the geometric-average call, whose
    price is known exactly, is used as a control variate (the two averages move almost
    one-for-one, so the variance reduction is large)."""
    paths = simulate_paths(S, T, r, sigma, q, n_paths, n_steps, seed=seed)[:, 1:]
    disc = np.exp(-r * T)
    y = disc * np.maximum(paths.mean(axis=1) - K, 0.0)
    if not control:
        return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(n_paths)), n_paths)
    x = disc * np.maximum(np.exp(np.log(paths).mean(axis=1)) - K, 0.0)
    c = np.cov(y, x)
    beta = c[0, 1] / c[1, 1]
    y_cv = y - beta * (x - geometric_asian_call(S, K, T, r, sigma, q, n_steps))
    return MCResult(float(y_cv.mean()), float(y_cv.std(ddof=1) / np.sqrt(n_paths)), n_paths)
