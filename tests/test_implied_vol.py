"""Implied volatility: round trip, bounds, and the real NVDA quotes."""
import numpy as np
import pytest

from pricing import bs, greeks
from pricing import implied_vol as iv
from pricing import inputs as A

BASE = dict(S=138.81, T=105 / 365, r=0.0435, q=0.0072)


# Round-trip cases, leaving out deep in/out-of-the-money low-vol options whose price barely
# depends on vol (vega < 0.001): there the inverse problem is ill-conditioned.
CASES = [(kind, K, sigma)
         for kind in ("call", "put")
         for K in (70.0, 110.0, 140.0, 180.0, 240.0)
         for sigma in (0.15, 0.51, 1.2)
         if greeks.analytic(K=K, sigma=sigma, kind=kind, **BASE)["vega"] >= 1e-3]


@pytest.mark.parametrize("kind,K,sigma", CASES)
def test_round_trip(kind, K, sigma):
    p = bs.price(K=K, sigma=sigma, kind=kind, **BASE)
    assert iv.implied_vol(p, K=K, kind=kind, **BASE) == pytest.approx(sigma, abs=1e-8)


def test_price_outside_bounds_gives_nan():
    lo, hi = iv.price_bounds(K=100.0, kind="call", **BASE)
    assert np.isnan(iv.implied_vol(lo - 0.01, K=100.0, kind="call", **BASE))
    assert np.isnan(iv.implied_vol(lo, K=100.0, kind="call", **BASE))    # no time value
    assert np.isnan(iv.implied_vol(hi + 0.01, K=100.0, kind="call", **BASE))


@pytest.mark.parametrize("expiry", list(A.CHAIN_FILES))
def test_smile_matches_vendor_iv_and_is_smile_shaped(expiry):
    days = (expiry - A.VALUATION_DATE).days
    T, r = days / A.DAY_COUNT, A.bill_rate_to_continuous(days)
    sm = iv.smile(iv.load_chain(A.CHAIN_FILES[expiry]), A.SPOT, T, r, A.DIVIDEND_YIELD)
    # Our out-of-the-money implied vols agree with the data vendor's to within half a vol point
    # (differences come from day count, rate and dividend assumptions).
    assert np.nanmax(np.abs(sm["otm_iv_mid"] - sm["vendor_iv"])) < 0.005
    # Mid IV sits between the bid IV and the ask IV.
    assert np.all(sm["otm_iv_bid"] <= sm["otm_iv_mid"] + 1e-12)
    assert np.all(sm["otm_iv_mid"] <= sm["otm_iv_ask"] + 1e-12)
    # Put skew: the lowest strike has a higher IV than the at-the-money strike, and the
    # curve turns up again at the highest strikes.
    ivs = sm.set_index("strike")["otm_iv_mid"]
    atm = ivs.loc[140.0]
    assert ivs.iloc[0] > atm + 0.10
    assert ivs.iloc[-1] > ivs.min() + 0.01


def test_quotes_satisfy_parity_near_the_money():
    days = (A.EXPIRY - A.VALUATION_DATE).days
    T, r = days / A.DAY_COUNT, A.bill_rate_to_continuous(days)
    pc = iv.parity_check(iv.load_chain(A.CHAIN_FILES[A.EXPIRY]), A.SPOT, T, r, A.DIVIDEND_YIELD)
    near = pc[(pc.strike >= 100) & (pc.strike <= 180)]
    assert near["inside"].all()
