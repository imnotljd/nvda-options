"""Black-Scholes: textbook values, put-call parity, limits."""
import numpy as np
import pytest

from pricing import bs


def test_hull_example_no_dividend():
    # Hull, Options, Futures and Other Derivatives, Example 15.6:
    # S=42, K=40, r=10%, sigma=20%, T=0.5 -> c = 4.76, p = 0.81
    assert bs.call_price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=5e-3)
    assert bs.put_price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(0.81, abs=5e-3)


def test_hull_example_with_dividend_yield():
    # Hull Example 17.1 (index option): S=930, K=900, r=8%, q=3%, sigma=20%, T=2/12 -> 51.83
    assert bs.call_price(930, 900, 2 / 12, 0.08, 0.20, q=0.03) == pytest.approx(51.83, abs=5e-3)


@pytest.mark.parametrize("seed", range(5))
def test_put_call_parity_random_inputs(seed):
    g = np.random.default_rng(seed)
    S, K = g.uniform(20, 300, 50), g.uniform(20, 300, 50)
    T, r = g.uniform(0.02, 3, 50), g.uniform(0, 0.1, 50)
    sigma, q = g.uniform(0.05, 1.2, 50), g.uniform(0, 0.05, 50)
    c, p = bs.call_price(S, K, T, r, sigma, q), bs.put_price(S, K, T, r, sigma, q)
    assert np.max(np.abs(bs.parity_gap(c, p, S, K, T, r, q))) < 1e-10


def test_price_bounds_and_monotonicity():
    S, T, r, sigma, q = 138.81, 0.29, 0.0435, 0.51, 0.0072
    strikes = np.linspace(50, 300, 51)
    calls = bs.call_price(S, strikes, T, r, sigma, q)
    assert np.all(calls >= np.maximum(S * np.exp(-q * T) - strikes * np.exp(-r * T), 0) - 1e-12)
    assert np.all(calls <= S * np.exp(-q * T))
    assert np.all(np.diff(calls) < 0)                      # call falls as strike rises
    vols = np.linspace(0.05, 2, 40)
    assert np.all(np.diff(bs.call_price(S, 140, T, r, vols, q)) > 0)   # vega > 0


def test_zero_vol_limit_is_discounted_forward_payoff():
    S, K, T, r = 100, 90, 1.0, 0.05
    assert bs.call_price(S, K, T, r, 1e-8) == pytest.approx(S - K * np.exp(-r * T), abs=1e-6)
    assert bs.put_price(S, K, T, r, 1e-8) == pytest.approx(0.0, abs=1e-6)


def test_bad_kind_raises():
    with pytest.raises(ValueError):
        bs.price(100, 100, 1, 0.05, 0.2, kind="straddle")
