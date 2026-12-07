"""Monte Carlo: agrees with Black-Scholes, error shrinks like 1/sqrt(n), variance reduction works."""
import numpy as np
import pytest

from pricing import bs, mc

BASE = dict(S=138.81, K=140.0, T=105 / 365, r=0.0435, sigma=0.51, q=0.0072)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
def test_mc_within_4_standard_errors_of_bs(kind, method):
    res = mc.price_european(**BASE, kind=kind, n=400_000, method=method, seed=7)
    exact = bs.price(**BASE, kind=kind)
    assert abs(res.price - exact) < 4 * res.std_error


def test_confidence_interval_coverage():
    # Over 300 independent runs, close to 95% of the 95% intervals should contain the BS price.
    exact = bs.call_price(**BASE)
    g = np.random.default_rng(11)
    hits = 0
    for _ in range(300):
        lo, hi = mc.price_european(**BASE, n=5_000, rng=g).ci95
        hits += lo <= exact <= hi
    assert 0.91 <= hits / 300 <= 0.99


def test_standard_error_scales_as_one_over_sqrt_n():
    se_small = mc.price_european(**BASE, n=50_000, seed=1).std_error
    se_large = mc.price_european(**BASE, n=800_000, seed=2).std_error
    assert se_small / se_large == pytest.approx(4.0, rel=0.05)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_variance_reduction_lowers_standard_error(kind):
    se = {m: mc.price_european(**BASE, kind=kind, n=200_000, method=m, seed=3).std_error
          for m in ("plain", "antithetic", "control")}
    assert se["antithetic"] < se["plain"]
    assert se["control"] < se["plain"]


def test_mc_put_call_parity_with_common_draws():
    # Same random numbers for call and put: C - P equals the discounted forward minus the
    # discounted strike up to the sampling error of the mean of S_T.
    z = np.random.default_rng(5).standard_normal(1_000_000)
    ST = mc.terminal_prices(BASE["S"], BASE["T"], BASE["r"], BASE["sigma"], BASE["q"], z)
    disc = np.exp(-BASE["r"] * BASE["T"])
    c = disc * mc.payoff(ST, BASE["K"], "call").mean()
    p = disc * mc.payoff(ST, BASE["K"], "put").mean()
    forward_leg = disc * ST.mean() - BASE["K"] * disc
    assert c - p == pytest.approx(forward_leg, abs=1e-10)
    assert disc * ST.mean() == pytest.approx(BASE["S"] * np.exp(-BASE["q"] * BASE["T"]), rel=2e-3)


def test_geometric_asian_mc_matches_closed_form():
    n_steps = 72
    paths = mc.simulate_paths(**{k: BASE[k] for k in ("S", "T", "r", "sigma", "q")},
                              n_paths=200_000, n_steps=n_steps, seed=9)[:, 1:]
    disc = np.exp(-BASE["r"] * BASE["T"])
    y = disc * np.maximum(np.exp(np.log(paths).mean(axis=1)) - BASE["K"], 0)
    exact = mc.geometric_asian_call(**BASE, n_steps=n_steps)
    assert abs(y.mean() - exact) < 4 * y.std(ddof=1) / np.sqrt(len(y))


def test_asian_cheaper_than_european_and_control_variate_tightens():
    plain = mc.asian_call(**BASE, n_paths=50_000, seed=4, control=False)
    cv = mc.asian_call(**BASE, n_paths=50_000, seed=4, control=True)
    assert cv.price < bs.call_price(**BASE)            # averaging lowers the volatility
    assert abs(plain.price - cv.price) < 4 * plain.std_error
    assert cv.std_error < plain.std_error / 10
