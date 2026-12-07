"""Binomial tree: converges to Black-Scholes, prices American options correctly."""
import numpy as np
import pytest

from pricing import bs, tree

BASE = dict(S=138.81, K=140.0, T=105 / 365, r=0.0435, sigma=0.51, q=0.0072)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_tree_converges_to_bs(kind):
    exact = bs.price(**BASE, kind=kind)
    err = [abs(tree.crr_price(**BASE, steps=n, kind=kind) - exact) for n in (50, 500, 5000)]
    assert err[2] < 2e-3
    assert err[2] < err[0]


def test_hull_american_put_five_steps():
    # Hull, Example 21.1 / Figure 21.3: S=50, K=50, r=10%, sigma=40%, T=5 months, 5 steps -> 4.49
    v = tree.crr_price(50, 50, 5 / 12, 0.10, 0.40, steps=5, kind="put", american=True)
    assert v == pytest.approx(4.49, abs=5e-3)


def test_hull_american_put_converged():
    # Same option with many steps: Hull reports convergence towards about 4.28.
    v = tree.crr_price(50, 50, 5 / 12, 0.10, 0.40, steps=2000, kind="put", american=True)
    assert 4.27 < v < 4.29


def test_american_call_without_dividends_equals_european():
    kw = {**BASE, "q": 0.0}
    am = tree.crr_price(**kw, steps=800, kind="call", american=True)
    eu = tree.crr_price(**kw, steps=800, kind="call", american=False)
    assert am == pytest.approx(eu, abs=1e-10)


def test_american_put_worth_more_than_european_and_at_least_intrinsic():
    for S in (60.0, 100.0, 138.81, 200.0):
        am = tree.crr_price(**{**BASE, "S": S}, steps=400, kind="put", american=True)
        eu = tree.crr_price(**{**BASE, "S": S}, steps=400, kind="put", american=False)
        assert am >= eu - 1e-12
        assert am >= max(BASE["K"] - S, 0) - 1e-12


def test_deep_in_the_money_american_put_is_exercised():
    # Far below the boundary the put is worth exactly its exercise value.
    v = tree.crr_price(**{**BASE, "S": 40.0}, steps=500, kind="put", american=True)
    assert v == pytest.approx(BASE["K"] - 40.0, abs=1e-9)


def test_exercise_boundary_rises_towards_strike():
    t, b = tree.american_put_boundary(**BASE, steps=500)
    ok = ~np.isnan(b)
    assert np.all(b[ok] <= BASE["K"] + 1e-9)
    assert b[ok][-1] == pytest.approx(BASE["K"])
    # Non-decreasing in time. Nodes at odd and even steps sit on two interleaved price
    # grids, so compare each step with the one two steps later.
    inner = b[ok][:-1]
    assert np.all(inner[2:] - inner[:-2] >= -1e-9)


def test_risk_neutral_probability_out_of_range_raises():
    with pytest.raises(ValueError):
        tree.crr_price(100, 100, 1.0, 0.9, 0.05, steps=1)
