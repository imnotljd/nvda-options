"""Implied volatility from market quotes, and the volatility smile.

Implied vol is the sigma that makes the Black-Scholes price equal the market price.
BS price is strictly increasing in sigma (vega > 0), so inside the no-arbitrage bounds
there is exactly one root; Brent's method finds it without needing a good starting guess.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import bs

VOL_LO, VOL_HI = 1e-4, 5.0


def price_bounds(S, K, T, r, q=0.0, kind="call"):
    fwd_s, pv_k = S * np.exp(-q * T), K * np.exp(-r * T)
    if kind == "call":
        return max(fwd_s - pv_k, 0.0), fwd_s
    return max(pv_k - fwd_s, 0.0), pv_k


def implied_vol(price, S, K, T, r, q=0.0, kind="call") -> float:
    """Root of BS(sigma) = price. NaN if the price is outside the no-arbitrage bounds."""
    lo, hi = price_bounds(S, K, T, r, q, kind)
    if not lo < price < hi:
        return float("nan")
    f = lambda s: bs.price(S, K, T, r, s, q, kind) - price
    if f(VOL_LO) > 0 or f(VOL_HI) < 0:
        return float("nan")
    return brentq(f, VOL_LO, VOL_HI, xtol=1e-12, rtol=1e-12, maxiter=200)


def load_chain(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["call_mid"] = (df["call_bid"] + df["call_ask"]) / 2
    df["put_mid"] = (df["put_bid"] + df["put_ask"]) / 2
    return df


def parity_check(chain: pd.DataFrame, S, T, r, q=0.0) -> pd.DataFrame:
    """Put-call parity on market quotes: is S e^{-qT} - K e^{-rT} inside the range of
    C - P you could actually trade, [C_bid - P_ask, C_ask - P_bid]?

    Listed US equity options are American, so puts carry an early-exercise premium and
    deep in-the-money strikes can sit outside the European parity band."""
    theo = S * np.exp(-q * T) - chain["strike"] * np.exp(-r * T)
    lo = chain["call_bid"] - chain["put_ask"]
    hi = chain["call_ask"] - chain["put_bid"]
    return pd.DataFrame({
        "strike": chain["strike"], "theory": theo,
        "market_mid": chain["call_mid"] - chain["put_mid"],
        "tradable_low": lo, "tradable_high": hi,
        "inside": (theo >= lo) & (theo <= hi),
    })


def smile(chain: pd.DataFrame, S, T, r, q=0.0) -> pd.DataFrame:
    """IV for every strike from mid, bid and ask, for calls and puts.

    The smile curve uses the out-of-the-money side (puts below the forward, calls above):
    OTM options are the liquid ones, and their prices are almost pure time value.
    """
    fwd = S * np.exp((r - q) * T)
    out = chain[["strike"]].copy()
    for kind in ("call", "put"):
        for leg in ("mid", "bid", "ask"):
            out[f"{kind}_iv_{leg}"] = [
                implied_vol(p, S, k, T, r, q, kind)
                for p, k in zip(chain[f"{kind}_{leg}"], chain["strike"])
            ]
    out["moneyness"] = out["strike"] / fwd
    otm_put = out["strike"] < fwd
    for leg in ("mid", "bid", "ask"):
        out[f"otm_iv_{leg}"] = np.where(otm_put, out[f"put_iv_{leg}"], out[f"call_iv_{leg}"])
    out["otm_side"] = np.where(otm_put, "put", "call")
    if "call_iv_vendor" in chain:
        out["vendor_iv"] = np.where(otm_put, chain["put_iv_vendor"], chain["call_iv_vendor"])
    return out


def year_fraction(start: date, end: date, day_count: float = 365.0) -> float:
    return (end - start).days / day_count
