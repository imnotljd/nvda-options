"""Charts for the README. Same style as nvda-dcf: SVG (text kept as text) plus PNG."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
BAND = "#f4f4f4"

_SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

plt.rcParams.update({
    "svg.fonttype": "none",
    "svg.hashsalt": "nvda-options",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})


def _save(fig, path):
    """Write both PNG (for slides) and SVG (used in the README)."""
    stem = str(path).rsplit(".", 1)[0]
    fig.savefig(stem + ".png", facecolor="white")
    fig.savefig(stem + ".svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    _minify_svg(stem + ".svg")


def _minify_svg(path):
    """Shrink matplotlib's SVG: round coordinates to 0.01pt, drop metadata, unwrap id-only
    groups and move repeated inline styles into CSS classes. Text content is left alone."""
    with open(path, encoding="utf-8") as fh:
        svg = fh.read()
    svg = re.sub(r"<metadata>.*?</metadata>\s*", "", svg, flags=re.S)
    svg = re.sub(r' transform="rotate\(-0 [^"]*\)"', "", svg)

    root = ET.fromstring(svg)
    for el in root.iter():
        for key, value in el.attrib.items():
            if key in ("d", "x", "y", "width", "height", "transform", "points"):
                value = re.sub(r"(\d+\.\d{2})\d+", r"\1", value)
                el.set(key, " ".join(value.split()))

    def unwrap(parent):
        i = 0
        while i < len(parent):
            child = parent[i]
            unwrap(child)
            if child.tag == f"{{{_SVG}}}g" and set(child.attrib) <= {"id"}:
                kids = list(child)
                parent.remove(child)
                for j, k in enumerate(kids):
                    parent.insert(i + j, k)
                i += len(kids)
            else:
                i += 1

    unwrap(root)
    classes = {}
    for el in root.iter():
        style = el.attrib.pop("style", None)
        if style is not None:
            style = re.sub(r"\s*;\s*", ";", re.sub(r":\s+", ":", style.strip()))
            el.set("class", classes.setdefault(style, f"s{len(classes)}"))
    css = root.find(f"{{{_SVG}}}defs/{{{_SVG}}}style")
    css.text += "".join(f".{c}{{{s}}}" for s, c in classes.items())
    out = re.sub(r">\s+<", ">\n<", ET.tostring(root, encoding="unicode"))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(out + "\n")


def _style(ax, ygrid=True, xgrid=False):
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def _header(fig, title, subtitle):
    """Title and subtitle as plain figure text, then lay the axes out underneath."""
    h = fig.get_figheight()
    fig.text(0.06, 1 - 0.14 / h, title, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.06, 1 - 0.44 / h, subtitle, ha="left", va="top", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.72 / h))


def _label_end(ax, x, y, text, color=INK, dx=0, dy=0, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                color=color, ha=ha, va="center")


# ---------------------------------------------------------------------------------------

def mc_convergence(running, rmse, bs_price, path):
    """running: DataFrame n, estimate, se.  rmse: DataFrame n, plain, antithetic, control."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), dpi=200)

    n = running["n"].to_numpy()
    est, se = running["estimate"].to_numpy(), running["se"].to_numpy()
    a.fill_between(n, est - 1.96 * se, est + 1.96 * se, color=BLUE, alpha=0.15, lw=0,
                   label="95% confidence interval")
    a.plot(n, est, color=BLUE, lw=2, label="Monte Carlo estimate")
    a.axhline(bs_price, color=INK, lw=1, ls="--")
    _label_end(a, n[-1], bs_price, f"Black-Scholes ${bs_price:.2f}", INK_2, dy=-9, ha="right")
    a.set_xscale("log")
    a.set_xlabel("Number of simulated prices", fontsize=9)
    a.set_ylabel("Call value, USD", fontsize=9)
    a.set_title("One run settles inside a shrinking band")
    a.legend(loc="upper right", frameon=False, fontsize=8.5)
    _style(a)

    colors = {"plain": BLUE, "antithetic": ORANGE, "control": AQUA}
    names = {"plain": "Plain", "antithetic": "Antithetic", "control": "Control variate"}
    m = rmse["n"].to_numpy()
    for k in ("plain", "antithetic", "control"):
        b.plot(m, rmse[k], color=colors[k], lw=2, marker="o", ms=4, label=names[k])
    ref = rmse["plain"].iloc[0] * np.sqrt(m[0] / m)
    b.plot(m, ref, color=INK_2, lw=1, ls=":", label="slope -1/2")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("Number of simulated prices", fontsize=9)
    b.set_ylabel("RMS error vs Black-Scholes, USD", fontsize=9)
    b.set_title("Error falls like 1/sqrt(n)")
    b.legend(loc="lower left", frameon=False, fontsize=8.5)
    _style(b, xgrid=True)

    _header(fig, "Monte Carlo: NVDA $140 call, March 2027",
            "Left: running estimate from one stream of 1,000,000 draws. "
            "Right: root-mean-square error over 200 independent runs at each n.")
    _save(fig, path)


def tree_convergence(steps, prices, err_steps, errors, bs_price, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), dpi=200)

    steps, prices = np.asarray(steps), np.asarray(prices)
    for parity, color, name in ((1, BLUE, "odd N"), (0, ORANGE, "even N")):
        sel = (steps % 2 == parity) & (steps >= 10)
        a.plot(steps[sel], prices[sel], color=color, lw=2)
        _label_end(a, steps[sel][0], prices[sel][0], name, color=INK, dx=-4, ha="right")
    a.axhline(bs_price, color=INK, lw=1, ls="--")
    _label_end(a, steps[-1], bs_price, f"Black-Scholes ${bs_price:.3f}", INK_2, dy=-9,
               ha="right")
    a.set_xlabel("Tree steps N", fontsize=9)
    a.set_ylabel("Call value, USD", fontsize=9)
    a.set_title("Odd and even N follow separate paths")
    a.set_xlim(-25, steps[-1])
    _style(a)

    b.plot(err_steps, errors, color=BLUE, lw=0, marker="o", ms=4, label="|tree - Black-Scholes|")
    c = np.median(np.asarray(errors) * np.asarray(err_steps))
    b.plot(err_steps, c / np.asarray(err_steps), color=INK_2, lw=1, ls=":", label="slope -1")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("Tree steps N", fontsize=9)
    b.set_ylabel("Absolute error, USD", fontsize=9)
    b.set_title("Error shrinks roughly like 1/N")
    b.legend(loc="lower left", frameon=False, fontsize=8.5)
    _style(b, xgrid=True)

    _header(fig, "Binomial tree (CRR) converging to Black-Scholes",
            "European $140 call on NVDA, March 2027, historical volatility. "
            "The error is not monotone: it depends on where the strike falls between nodes.")
    _save(fig, path)


def american_put(spots, amer, euro, K, times, boundary, spot_now, premium_now, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), dpi=200)

    prem = np.asarray(amer) - np.asarray(euro)
    a.fill_between(spots, 0, prem, color=BLUE, alpha=0.12, lw=0)
    a.plot(spots, prem, color=BLUE, lw=2)
    a.axvline(K, color=AXIS, lw=1, ls="--")
    _label_end(a, K, prem.max() * 0.9, f"strike ${K:.0f}", INK_2, dx=4)
    a.plot([spot_now], [premium_now], "o", color=BLUE, ms=6, mec="white", mew=1.5)
    _label_end(a, spot_now, premium_now, f"${premium_now:.2f} at today's price", INK, dx=6,
               dy=10)
    a.set_xlabel("NVDA price, USD", fontsize=9)
    a.set_ylabel("American minus European put, USD", fontsize=9)
    a.text(0.98, 0.95, "both on the same tree", transform=a.transAxes, ha="right",
           fontsize=8.5, color=INK_2)
    a.set_title("Early exercise is worth most deep in the money")
    a.set_ylim(0, prem.max() * 1.1)
    _style(a)

    # odd and even steps sit on interleaved price grids; plot even steps for a clean line
    days, boundary = times[::2] * 365, boundary[::2]
    b.fill_between(days, 0, boundary, color=BLUE, alpha=0.12, lw=0)
    b.plot(days, boundary, color=BLUE, lw=2)
    b.axhline(spot_now, color=AXIS, lw=1)
    _label_end(b, 2, spot_now, f"spot ${spot_now:.2f}", INK_2, dy=8)
    b.text(days[len(days) // 3], np.nanmin(boundary) * 0.5, "Exercise now", color=INK,
           fontsize=9, ha="center")
    b.text(days[len(days) // 3], np.nanmin(boundary) * 1.22, "Hold", color=INK_2, fontsize=9,
           ha="center")
    b.set_xlabel("Days from 4 Dec 2026", fontsize=9)
    b.set_ylabel("Critical stock price, USD", fontsize=9)
    b.set_title("Early-exercise boundary rises to the strike")
    b.set_ylim(0, spot_now * 1.15)
    b.set_xlim(0, days[-1])
    _style(b)

    _header(fig, "American put: what Black-Scholes cannot price",
            f"NVDA ${K:.0f} put, March 2027, CRR tree; same volatility, rate and dividend "
            "yield as the European price.")
    _save(fig, path)


def greeks_vs_spot(spots, curves, K, spot_now, path):
    """curves: {name: {'call': array, 'put': array}} in trader units, plus 'price'."""
    panels = [("price", "Option value", "USD"),
              ("delta", "Delta", "per $1 move in NVDA"),
              ("gamma", "Gamma", "change in delta per $1"),
              ("vega", "Vega", "USD per vol point"),
              ("theta", "Theta", "USD per calendar day"),
              ("rho", "Rho", "USD per 1% in rates")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), dpi=200)
    for ax, (key, title, unit) in zip(axes.flat, panels):
        same = np.allclose(curves[key]["call"], curves[key]["put"])
        ax.plot(spots, curves[key]["call"], color=BLUE, lw=2)
        if not same:
            ax.plot(spots, curves[key]["put"], color=ORANGE, lw=2)
        ax.axvline(K, color=AXIS, lw=1, ls="--")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_title(title)
        ax.set_ylabel(unit, fontsize=8.5)
        if same:
            ax.text(0.97, 0.92, "call = put", transform=ax.transAxes, ha="right",
                    fontsize=8.5, color=INK_2)
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("NVDA price, USD", fontsize=8.5)

    ax = axes[0, 0]
    i = int(np.argmin(abs(spots - 205)))
    _label_end(ax, spots[i], curves["price"]["call"][i], "Call", BLUE, dy=8, ha="right")
    _label_end(ax, spots[i], curves["price"]["put"][i], "Put", ORANGE, dy=8)
    _label_end(axes[0, 1], K, 0.85, f"strike ${K:.0f}", INK_2, dx=-4, ha="right")

    _header(fig, "Black-Scholes Greeks against the share price",
            f"NVDA ${K:.0f} call (blue) and put (orange), March 2027, historical volatility. "
            "Dashed line: strike.")
    _save(fig, path)


def fd_bump_error(curve, path):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    h = curve["rel_bump"]
    series = [("delta_forward", "Delta, forward difference", ORANGE),
              ("delta_central", "Delta, central difference", BLUE),
              ("gamma_central", "Gamma, central difference", AQUA)]
    for col, name, color in series:
        ax.plot(h, curve[col].replace(0, np.nan), color=color, lw=2, label=name)
    ax.axvspan(5e-5, 2e-4, color=BAND, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 30)
    ax.text(1e-4, 3e-13, "bump used\n(0.01% of spot)", ha="center", fontsize=8.5, color=INK_2)
    ax.set_xlabel("Spot bump h as a fraction of the share price", fontsize=9)
    ax.set_ylabel("|finite difference - formula|", fontsize=9)
    ax.text(0.02, 0.05, "round-off error grows\nas h shrinks", transform=ax.transAxes,
            fontsize=8.5, color=INK_2)
    ax.text(0.98, 0.05, "truncation error grows\nas h grows", transform=ax.transAxes,
            fontsize=8.5, color=INK_2, ha="right")
    ax.legend(loc="upper center", frameon=False, fontsize=8.5, ncol=3,
              bbox_to_anchor=(0.5, 1.0))
    _style(ax, xgrid=True)
    _header(fig, "Choosing the bump size for numerical Greeks",
            "Error of finite-difference delta and gamma against the closed form, NVDA $140 call. "
            "The best h balances truncation and round-off.")
    _save(fig, path)


def vol_smile(smiles, spot, hv, path):
    """smiles: list of (label, DataFrame from implied_vol.smile, colour)."""
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
    for label, df, color in smiles:
        x = df["strike"].to_numpy()
        mid = df["otm_iv_mid"].to_numpy() * 100
        lo = mid - df["otm_iv_bid"].to_numpy() * 100
        hi = df["otm_iv_ask"].to_numpy() * 100 - mid
        ax.errorbar(x, mid, yerr=[lo, hi], color=color, lw=2, marker="o", ms=4.5,
                    elinewidth=1, capsize=0, label=label)
        _label_end(ax, x[-1], mid[-1], label.split(" (")[0], color=INK, dx=8)
    ax.axhline(hv * 100, color=INK_2, lw=1, ls="--")
    ax.set_ylim(hv * 100 - 4, ax.get_ylim()[1])
    _label_end(ax, 68, hv * 100, f"1-year historical volatility {hv:.1%}", INK_2, dy=-9)
    ax.axvline(spot, color=AXIS, lw=1)
    _label_end(ax, spot, ax.get_ylim()[1] - 1.5, f"spot ${spot:.2f}", INK_2, dx=4)
    ax.set_xlabel("Strike, USD", fontsize=9)
    ax.set_ylabel("Implied volatility, %", fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_xlim(right=ax.get_xlim()[1] + 18)
    _style(ax)
    _header(fig, "NVDA implied volatility smile, 4 Dec 2026 close",
            "Implied vol from out-of-the-money mid quotes (puts below the forward, calls above); "
            "bars span bid to ask.")
    _save(fig, path)
