"""Cox-Ross-Rubinstein binomial tree, European and American exercise.

Over each step dt = T/N the stock moves up by u = e^{sigma sqrt(dt)} or down by d = 1/u.
The risk-neutral up-probability is p = (e^{(r - q) dt} - d) / (u - d).
Option values are rolled back from expiry: V = e^{-r dt} [p V_up + (1 - p) V_down].
For an American option each node also takes max(continuation, exercise now).

As N grows the tree price converges to Black-Scholes (error roughly proportional to 1/N,
oscillating between odd and even N). Early exercise is the tree's advantage: Black-Scholes
has no formula for an American put.
"""
from __future__ import annotations

import numpy as np


def _params(T, r, sigma, q, steps):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"risk-neutral probability {p:.4f} outside (0, 1); use more steps")
    return dt, u, d, p, np.exp(-r * dt)


def _intrinsic(S_nodes, K, kind):
    if kind == "call":
        return np.maximum(S_nodes - K, 0.0)
    if kind == "put":
        return np.maximum(K - S_nodes, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def _nodes(S, u, i):
    """Stock prices at step i, from the highest (i ups) to the lowest (i downs)."""
    return S * u ** (i - 2.0 * np.arange(i + 1))


def crr_price(S, K, T, r, sigma, q=0.0, steps=500, kind="call", american=False) -> float:
    _, u, _, p, disc = _params(T, r, sigma, q, steps)
    V = _intrinsic(_nodes(S, u, steps), K, kind)
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            V = np.maximum(V, _intrinsic(_nodes(S, u, i), K, kind))
    return float(V[0])


def american_put_boundary(S, K, T, r, sigma, q=0.0, steps=1000):
    """Early-exercise boundary of the American put: at each time step, the highest stock
    price at which exercising now beats holding. Returns (time from today, boundary);
    NaN where no node is in the exercise region."""
    dt, u, _, p, disc = _params(T, r, sigma, q, steps)
    V = _intrinsic(_nodes(S, u, steps), K, "put")
    times, boundary = [steps * dt], [K]                 # at expiry: exercise iff S < K
    for i in range(steps - 1, -1, -1):
        cont = disc * (p * V[:-1] + (1 - p) * V[1:])
        nodes = _nodes(S, u, i)
        ex = _intrinsic(nodes, K, "put")
        exercise = (ex > cont) & (ex > 0)
        V = np.where(exercise, ex, cont)
        times.append(i * dt)
        boundary.append(nodes[exercise].max() if exercise.any() else np.nan)
    return np.array(times[::-1]), np.array(boundary[::-1])
