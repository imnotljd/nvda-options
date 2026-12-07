"""Price an NVDA option with Black-Scholes, Monte Carlo and a binomial tree, compute the
Greeks, back out the implied-volatility smile, and write tables and charts to outputs/.

    python run_options.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from pricing import bs, greeks, mc, plots, tree
from pricing import implied_vol as iv
from pricing import inputs as A

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 2026
MC_PATHS = 1_000_000
TREE_STEPS = 2000


def timed(fn, repeats=5):
    """Run fn several times; return the last result and the fastest wall time."""
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        best = min(best, time.perf_counter() - t0)
    return res, best


def money(x):
    return f"${x:,.2f}"


def main():
    prices = A.load_prices()
    sigma = A.historical_vol(prices)
    hv_short = {w: A.historical_vol(prices, w) for w in (20, 60)}
    S, K, T, r, q = A.SPOT, A.STRIKE, A.T, A.RISK_FREE_RATE, A.DIVIDEND_YIELD
    base = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q)

    # ------------------------------------------------------------------ 1. Black-Scholes
    bs_call, bs_put = bs.call_price(**base), bs.put_price(**base)
    gap = bs.parity_gap(bs_call, bs_put, S, K, T, r, q)

    # ------------------------------------------------------------------ 2. Monte Carlo
    rows = []
    for kind in ("call", "put"):
        for method in ("plain", "antithetic", "control"):
            res, secs = timed(lambda: mc.price_european(**base, kind=kind, n=MC_PATHS,
                                                        method=method, seed=SEED))
            lo, hi = res.ci95
            rows.append({"option": kind, "method": method, "price": res.price,
                         "std_error": res.std_error, "ci95_low": lo, "ci95_high": hi,
                         "bs_price": bs_call if kind == "call" else bs_put,
                         "seconds": secs})
    mc_table = pd.DataFrame(rows)
    plain = mc_table[mc_table.method == "plain"].set_index("option")
    mc_table["variance_reduction"] = [
        (plain.loc[o, "std_error"] / se) ** 2 for o, se in zip(mc_table.option, mc_table.std_error)]
    mc_table["efficiency_gain"] = [
        vr * plain.loc[o, "seconds"] / s
        for o, vr, s in zip(mc_table.option, mc_table.variance_reduction, mc_table.seconds)]

    # running estimate from one stream of draws (left panel of the chart)
    z = np.random.default_rng(SEED).standard_normal(MC_PATHS)
    y = np.exp(-r * T) * np.maximum(mc.terminal_prices(S, T, r, sigma, q, z) - K, 0)
    checkpoints = np.unique(np.logspace(2, 6, 200).astype(int))
    cs, cs2 = np.cumsum(y), np.cumsum(y**2)
    n_ = checkpoints
    mean = cs[n_ - 1] / n_
    var = (cs2[n_ - 1] - n_ * mean**2) / (n_ - 1)
    running = pd.DataFrame({"n": n_, "estimate": mean, "se": np.sqrt(var / n_)})

    # RMS error over independent runs (right panel)
    rng = np.random.default_rng(SEED + 1)
    n_grid = np.unique(np.logspace(2, 5, 13).astype(int))
    reps = 200
    rmse = {"n": n_grid}
    for method in ("plain", "antithetic", "control"):
        rmse[method] = [
            np.sqrt(np.mean([(mc.price_european(**base, n=n, method=method, rng=rng).price
                              - bs_call) ** 2 for _ in range(reps)]))
            for n in n_grid]
    rmse = pd.DataFrame(rmse)

    # path-dependent example: arithmetic Asian call, daily averaging
    asian_steps = round(T * A.TRADING_DAYS)
    asian_plain = mc.asian_call(**base, n_paths=200_000, n_steps=asian_steps, seed=SEED,
                                control=False)
    asian_cv = mc.asian_call(**base, n_paths=200_000, n_steps=asian_steps, seed=SEED,
                             control=True)

    # ------------------------------------------------------------------ 3. Binomial tree
    steps = np.arange(1, 401)
    tree_prices = [tree.crr_price(**base, steps=n) for n in steps]
    err_steps = np.unique(np.logspace(1, np.log10(5000), 30).astype(int))
    tree_err = [abs(tree.crr_price(**base, steps=n) - bs_call) for n in err_steps]
    tree_res = {(kind, am): tree.crr_price(**base, steps=TREE_STEPS, kind=kind, american=am)
                for kind in ("call", "put") for am in (False, True)}

    # early-exercise premium vs spot: American minus European on the same 500-step tree,
    # so most of the discretisation error cancels
    spots = np.arange(60.0, 222.0, 2.0)
    amer_put = np.array([tree.crr_price(s, K, T, r, sigma, q, 500, "put", True) for s in spots])
    euro_put = np.array([tree.crr_price(s, K, T, r, sigma, q, 500, "put", False) for s in spots])
    times, boundary = tree.american_put_boundary(**base, steps=1000)

    # ------------------------------------------------------------------ 4. Greeks
    g_table = greeks.compare(**base)
    g_spots = np.linspace(60, 240, 361)
    curves = {"price": {"call": bs.call_price(g_spots, K, T, r, sigma, q),
                        "put": bs.put_price(g_spots, K, T, r, sigma, q)}}
    for kind in ("call", "put"):
        a = greeks.trader_units(greeks.analytic(g_spots, K, T, r, sigma, q, kind))
        for g in greeks.GREEKS:
            curves.setdefault(g, {})[kind] = a[g]
    bump_curve = greeks.bump_error_curve(**base)

    # ------------------------------------------------------------------ 5. Implied vol smile
    smiles, parity, atm = {}, {}, {}
    for expiry, path in A.CHAIN_FILES.items():
        days = (expiry - A.VALUATION_DATE).days
        Tm, rm = days / A.DAY_COUNT, A.bill_rate_to_continuous(days)
        chain = iv.load_chain(path)
        smiles[expiry] = iv.smile(chain, S, Tm, rm, q)
        parity[expiry] = iv.parity_check(chain, S, Tm, rm, q)
        row = smiles[expiry].set_index("strike").loc[K]
        atm[expiry] = {"T": Tm, "r": rm, "call_mid": chain.set_index("strike").loc[K, "call_mid"],
                       "put_mid": chain.set_index("strike").loc[K, "put_mid"],
                       "call_iv": row["call_iv_mid"], "put_iv": row["put_iv_mid"]}

    mar = A.EXPIRY
    mkt_call = atm[mar]["call_mid"]
    bs_at_iv = bs.call_price(S, K, T, r, atm[mar]["call_iv"], q)

    # deep in-the-money puts: market parity gap vs the tree's early-exercise premium
    deep = []
    for k in (200.0, 220.0, 240.0):
        vol = smiles[mar].set_index("strike").loc[k, "call_iv_mid"]   # OTM call side
        prem = (tree.crr_price(S, k, T, r, vol, q, 1000, "put", True)
                - bs.put_price(S, k, T, r, vol, q))
        p = parity[mar].set_index("strike").loc[k]
        deep.append({"strike": k, "vol_used": vol, "tree_premium": prem,
                     "parity_gap": p["theory"] - p["market_mid"]})
    deep = pd.DataFrame(deep)

    # ------------------------------------------------------------------ files
    summary = pd.DataFrame([
        {"method": "Black-Scholes", "call": bs_call, "put": bs_put},
        *[{"method": f"Monte Carlo ({m}, n={MC_PATHS:,})",
           "call": mc_table.query("option=='call' and method==@m").price.item(),
           "put": mc_table.query("option=='put' and method==@m").price.item()}
          for m in ("plain", "antithetic", "control")],
        {"method": f"Binomial tree, European (N={TREE_STEPS})",
         "call": tree_res[("call", False)], "put": tree_res[("put", False)]},
        {"method": f"Binomial tree, American (N={TREE_STEPS})",
         "call": tree_res[("call", True)], "put": tree_res[("put", True)]},
        {"method": "Market mid (4 Dec close)", "call": atm[mar]["call_mid"],
         "put": atm[mar]["put_mid"]},
    ])
    summary.round(4).to_csv(OUT / "prices.csv", index=False)
    mc_table.round(6).to_csv(OUT / "monte_carlo.csv", index=False)
    rmse.round(6).to_csv(OUT / "monte_carlo_rmse.csv", index=False)
    pd.DataFrame({"steps": steps, "call": tree_prices}).round(6).to_csv(
        OUT / "tree_convergence.csv", index=False)
    g_table.to_csv(OUT / "greeks_comparison.csv", index=False, float_format="%.6g")
    for expiry in smiles:
        smiles[expiry].round(5).to_csv(OUT / f"implied_vol_{expiry}.csv", index=False)
        parity[expiry].round(4).to_csv(OUT / f"parity_check_{expiry}.csv", index=False)

    plots.mc_convergence(running, rmse, bs_call, OUT / "mc_convergence.png")
    plots.tree_convergence(steps, tree_prices, err_steps, tree_err, bs_call,
                           OUT / "tree_convergence.png")
    plots.american_put(spots, amer_put, euro_put, K, times, boundary, S,
                       tree_res[("put", True)] - tree_res[("put", False)],
                       OUT / "american_put.png")
    plots.greeks_vs_spot(g_spots, curves, K, S, OUT / "greeks.png")
    plots.fd_bump_error(bump_curve, OUT / "fd_bump_error.png")
    jan = min(smiles)
    plots.vol_smile([(f"Mar 19, 2027 ({(mar - A.VALUATION_DATE).days} days)", smiles[mar],
                      plots.BLUE),
                     (f"Jan 15, 2027 ({(jan - A.VALUATION_DATE).days} days)", smiles[jan],
                      plots.ORANGE)],
                    S, sigma, OUT / "vol_smile.png")

    # ------------------------------------------------------------------ console summary
    print(f"{A.TICKER} {money(S)} on {A.VALUATION_DATE}; ${K:.0f} strike, expiry {A.EXPIRY} "
          f"(T = {T:.4f}y)")
    print(f"r {r:.3%} (T-bill, continuous)   q {q:.2%}   sigma {sigma:.2%} "
          f"(1y historical; 60d {hv_short[60]:.1%}, 20d {hv_short[20]:.1%})\n")

    print(f"Black-Scholes  call {money(bs_call)}  put {money(bs_put)}  "
          f"parity gap {gap:.1e}\n")

    print(f"Monte Carlo, n = {MC_PATHS:,}")
    show = mc_table[["option", "method", "price", "std_error", "ci95_low", "ci95_high",
                     "variance_reduction", "efficiency_gain", "seconds"]]
    print(show.round(4).to_string(index=False) + "\n")
    print(f"Asian (arithmetic, {asian_steps} daily fixings) call: plain "
          f"{money(asian_plain.price)} +/- {asian_plain.std_error:.4f}, control variate "
          f"{money(asian_cv.price)} +/- {asian_cv.std_error:.4f} "
          f"(variance cut {(asian_plain.std_error / asian_cv.std_error) ** 2:,.0f}x)\n")

    print(f"Binomial tree, N = {TREE_STEPS}")
    for (kind, am), v in tree_res.items():
        ref = bs_call if kind == "call" else bs_put
        print(f"  {'American' if am else 'European'} {kind:<4} {money(v)}  "
              f"(vs BS {v - ref:+.4f})")
    print(f"  Early-exercise premium: put {tree_res[('put', True)] - tree_res[('put', False)]:.4f}, "
          f"call {tree_res[('call', True)] - tree_res[('call', False)]:.2e}\n")

    print("Greeks (vega per vol pt, theta per day, rho per 1%)")
    print(g_table.to_string(index=False, float_format=lambda x: f"{x:.6g}") + "\n")

    for expiry, a in atm.items():
        inside = parity[expiry]["inside"]
        print(f"{expiry}: ATM ${K:.0f} call mid {money(a['call_mid'])} -> IV {a['call_iv']:.1%}; "
              f"put mid {money(a['put_mid'])} -> IV {a['put_iv']:.1%}; "
              f"parity inside bid-ask at {inside.sum()}/{len(inside)} strikes")
    print(f"\nMarch $140 call: market {money(mkt_call)} vs BS at historical vol "
          f"{money(bs_call)} ({bs_call - mkt_call:+.2f}); BS at implied vol {money(bs_at_iv)}")
    print("\nDeep in-the-money March puts: parity gap vs tree early-exercise premium")
    print(deep.round(3).to_string(index=False))
    for expiry, sm in smiles.items():
        print(f"\nSmile {expiry} (OTM mid IV)")
        print(sm[["strike", "otm_side", "otm_iv_mid", "vendor_iv"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
