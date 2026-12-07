"""Greeks two ways: closed-form Black-Scholes and central finite differences of the BS price.

Units (raw, per 1.00 change in the input):
    delta  dV/dS          gamma  d2V/dS2         vega  dV/dsigma
    theta  dV/dt = -dV/dT (value lost as calendar time passes, per year)
    rho    dV/dr
`trader_units` converts to desk conventions: vega per vol point, theta per calendar day,
rho per 1% move in rates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import bs

GREEKS = ("delta", "gamma", "vega", "theta", "rho")

# Default bump sizes for the finite differences. Truncation error grows with h and
# round-off error (machine epsilon ~ 2e-16 divided by h or h^2) grows as h shrinks, so the
# best relative bump is about eps^(1/3) ~ 6e-6 for a central first derivative and
# eps^(1/4) ~ 1e-4 for a central second derivative. 1e-4 of spot serves delta and gamma
# well (see outputs/fd_bump_error.svg).
BUMPS = {"S_rel": 1e-4, "sigma": 1e-4, "T": 1e-5, "r": 1e-5}


def analytic(S, K, T, r, sigma, q=0.0, kind="call") -> dict:
    d1, d2 = bs.d1_d2(S, K, T, r, sigma, q)
    S = np.asarray(S, dtype=float)
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    pdf = norm.pdf(d1)
    gamma = disc_q * pdf / (S * sigma * np.sqrt(T))
    vega = S * disc_q * pdf * np.sqrt(T)
    decay = -S * disc_q * pdf * sigma / (2 * np.sqrt(T))
    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = decay - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
        rho = K * T * disc_r * norm.cdf(d2)
    elif kind == "put":
        delta = disc_q * (norm.cdf(d1) - 1)
        theta = decay + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
        rho = -K * T * disc_r * norm.cdf(-d2)
    else:
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return {k: bs._out(v) for k, v in
            dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho).items()}


def finite_difference(S, K, T, r, sigma, q=0.0, kind="call", bumps=None) -> dict:
    """Central differences of the Black-Scholes price (second-order accurate)."""
    b = {**BUMPS, **(bumps or {})}
    V = lambda **kw: bs.price(**{**dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q), **kw}, kind=kind)
    hS, hv, hT, hr = b["S_rel"] * S, b["sigma"], b["T"], b["r"]
    v0 = V()
    return {
        "delta": (V(S=S + hS) - V(S=S - hS)) / (2 * hS),
        "gamma": (V(S=S + hS) - 2 * v0 + V(S=S - hS)) / hS**2,
        "vega": (V(sigma=sigma + hv) - V(sigma=sigma - hv)) / (2 * hv),
        "theta": -(V(T=T + hT) - V(T=T - hT)) / (2 * hT),
        "rho": (V(r=r + hr) - V(r=r - hr)) / (2 * hr),
    }


def trader_units(g: dict) -> dict:
    """Vega per 1 vol point, theta per calendar day, rho per 1% rate move."""
    out = dict(g)
    out["vega"] = g["vega"] / 100
    out["theta"] = g["theta"] / 365
    out["rho"] = g["rho"] / 100
    return out


def compare(S, K, T, r, sigma, q=0.0) -> pd.DataFrame:
    """Analytic vs finite-difference Greeks for the call and the put, in trader units."""
    rows = []
    for kind in ("call", "put"):
        a = trader_units(analytic(S, K, T, r, sigma, q, kind))
        f = trader_units(finite_difference(S, K, T, r, sigma, q, kind))
        for g in GREEKS:
            rows.append({"option": kind, "greek": g, "analytic": a[g], "finite_diff": f[g],
                         "abs_diff": abs(a[g] - f[g]),
                         "rel_diff": abs(a[g] - f[g]) / abs(a[g])})
    return pd.DataFrame(rows)


def bump_error_curve(S, K, T, r, sigma, q=0.0, kind="call", rel_bumps=None) -> pd.DataFrame:
    """|FD - analytic| for delta (central and forward) and gamma across spot bump sizes.
    Large bumps: truncation error dominates. Tiny bumps: floating-point round-off does."""
    rel_bumps = np.logspace(-9, -0.5, 60) if rel_bumps is None else rel_bumps
    a = analytic(S, K, T, r, sigma, q, kind)
    v0 = bs.price(S, K, T, r, sigma, q, kind)
    rows = []
    for h_rel in rel_bumps:
        h = h_rel * S
        up, dn = bs.price(S + h, K, T, r, sigma, q, kind), bs.price(S - h, K, T, r, sigma, q, kind)
        rows.append({
            "rel_bump": h_rel,
            "delta_forward": abs((up - v0) / h - a["delta"]),
            "delta_central": abs((up - dn) / (2 * h) - a["delta"]),
            "gamma_central": abs((up - 2 * v0 + dn) / h**2 - a["gamma"]),
        })
    return pd.DataFrame(rows)
