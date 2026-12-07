"""Greeks: closed form matches finite differences and textbook values."""
import numpy as np
import pytest

from pricing import bs, greeks

BASE = dict(S=138.81, K=140.0, T=105 / 365, r=0.0435, sigma=0.51, q=0.0072)


def test_hull_example_greeks():
    # Hull Examples 19.1-19.6: S=49, K=50, r=5%, sigma=20%, T=20 weeks (0.3846)
    g = greeks.analytic(49, 50, 0.3846, 0.05, 0.20, kind="call")
    assert g["delta"] == pytest.approx(0.522, abs=1e-3)
    assert g["gamma"] == pytest.approx(0.066, abs=1e-3)
    assert g["vega"] == pytest.approx(12.1, abs=0.05)
    assert g["theta"] == pytest.approx(-4.31, abs=0.01)
    assert g["rho"] == pytest.approx(8.91, abs=0.01)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("S", [80.0, 120.0, 138.81, 160.0, 220.0])
def test_analytic_matches_finite_difference(kind, S):
    a = greeks.analytic(**{**BASE, "S": S}, kind=kind)
    f = greeks.finite_difference(**{**BASE, "S": S}, kind=kind)
    for g in greeks.GREEKS:
        assert f[g] == pytest.approx(a[g], rel=1e-5, abs=1e-8), g


def test_call_put_relationships():
    c = greeks.analytic(**BASE, kind="call")
    p = greeks.analytic(**BASE, kind="put")
    assert c["delta"] - p["delta"] == pytest.approx(np.exp(-BASE["q"] * BASE["T"]))
    assert c["gamma"] == pytest.approx(p["gamma"])
    assert c["vega"] == pytest.approx(p["vega"])
    assert c["rho"] - p["rho"] == pytest.approx(BASE["K"] * BASE["T"] * np.exp(-BASE["r"] * BASE["T"]))


def test_signs_and_ranges():
    spots = np.linspace(40, 300, 100)
    c = greeks.analytic(**{**BASE, "S": spots}, kind="call")
    assert np.all((c["delta"] > 0) & (c["delta"] < 1))
    assert np.all(c["gamma"] > 0) and np.all(c["vega"] > 0)
    assert np.all(c["theta"] < 0) and np.all(c["rho"] > 0)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_satisfy_black_scholes_pde(kind):
    # theta + 1/2 sigma^2 S^2 gamma + (r - q) S delta - r V = 0 at every spot
    spots = np.linspace(60, 240, 37)
    g = greeks.analytic(**{**BASE, "S": spots}, kind=kind)
    V = bs.price(**{**BASE, "S": spots}, kind=kind)
    s, r, q = BASE["sigma"], BASE["r"], BASE["q"]
    resid = g["theta"] + 0.5 * s**2 * spots**2 * g["gamma"] + (r - q) * spots * g["delta"] - r * V
    assert np.max(np.abs(resid)) < 1e-9


def test_central_difference_beats_forward_difference():
    curve = greeks.bump_error_curve(**BASE, rel_bumps=np.array([1e-3, 1e-2]))
    assert np.all(curve["delta_central"] < curve["delta_forward"])
