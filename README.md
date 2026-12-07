# NVIDIA option pricing in Python

Prices a March 2027 call and put on NVIDIA (NASDAQ: NVDA) three ways (Black-Scholes, Monte Carlo and a binomial tree), computes the Greeks by formula and by finite differences, prices the American put, and backs out the implied-volatility smile from market quotes.

**Result (valuation date 4 Dec 2026):** with NVDA at **$138.81** and one-year historical volatility of **51.1%**, the $140 March call is worth **$15.21** and the put **$14.95** under Black-Scholes. Monte Carlo (1m draws) and a 2,000-step tree agree with it to within **$0.003**. The market mid for the call was **$16.50**, which implies **55.5%** volatility, and that volatility gap accounts for the whole $1.29 difference. Early exercise adds **$0.12** to the put.

![Implied volatility smile](outputs/vol_smile.svg)

## Run it

```bash
pip install -r requirements.txt
python run_options.py   # prints the results, writes CSVs and charts (SVG + PNG) to outputs/
pytest -q               # 78 checks: parity, convergence, textbook values, the real quotes
```

Every market input lives in [`pricing/inputs.py`](pricing/inputs.py); simulation settings (number of paths, tree steps, random seed) are at the top of [`run_options.py`](run_options.py). Change a number and re-run.

## Inputs

| Input | Value | Basis |
|---|---|---|
| Spot | $138.81 | Nasdaq close, Friday 4 Dec 2026 (down 7.8% that day) |
| Strike | $140 | Nearest listed strike to spot |
| Expiry | 19 Mar 2027 | March monthly; 105 days, T = 0.2877 (ACT/365) |
| Risk-free rate | 4.35% | 13-week (4.325%) and 17-week (4.438%) T-bill investment rates from the 30 Nov and 2 Dec auctions, interpolated to 105 days, converted to continuous compounding |
| Dividend yield | 0.72% | $0.25 a quarter = $1.00 a year ÷ spot, as a continuous yield |
| Volatility | 51.1% | Sample std of 250 daily log returns (5 Dec 2025 to 4 Dec 2026, dividend-adjusted closes) × √252 |

The window matters: the last 60 days give 78.5% and the last 20 days 126.5%, after a month in which the stock fell 14% on 20 Nov and rose 31% the next trading day.

## 1. Black-Scholes

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

Call **$15.2141**, put **$14.9489**. Put-call parity, C − P = S e^{−qT} − K e^{−rT}, holds to 7 × 10⁻¹⁵. This is the benchmark for everything below.

## 2. Monte Carlo

Under the risk-neutral measure the terminal price is lognormal, so each draw is exact: S_T = S exp((r − q − σ²/2)T + σ√T Z). Price = discounted mean payoff; standard error = sample std / √n.

![Monte Carlo convergence](outputs/mc_convergence.svg)

| n = 1,000,000 | Call | ± SE | Put | ± SE | Variance cut (call / put) |
|---|---|---|---|---|---|
| Black-Scholes | 15.2141 | | 14.9489 | | |
| Plain | 15.2144 | 0.0263 | 14.9516 | 0.0188 | 1× / 1× |
| Antithetic (Z and −Z) | 15.2141 | 0.0213 | 14.9482 | 0.0115 | 1.5× / 2.7× |
| Control variate (S_T) | 15.2159 | 0.0113 | 14.9506 | 0.0113 | 5.4× / 2.8× |

- **Error falls like 1/√n.** Ten times the accuracy costs a hundred times the paths. The right-hand chart shows all three methods on that slope; variance reduction shifts the line down, it does not change the slope.
- **Efficiency.** Allowing for run time, in the committed run antithetic was 2.4× (call) and 4.5× (put) as efficient as plain, because it draws half as many normals; the control variate 3.5× and 1.6×, as the regression costs time. Timings vary by machine and run (`outputs/monte_carlo.csv`).
- **Why antithetic helps the put more.** It works when f(Z) and f(−Z) are strongly negatively correlated. The put payoff is bounded and close to linear in Z; the call payoff is convex with a long right tail, so the pair is less negatively correlated.
- **Why the control variate gives call and put the same error.** The put payoff equals the call payoff minus (S_T − K), a linear function of the control. The regression removes that part exactly, so the residuals are identical.
- **Where Monte Carlo earns its cost.** An arithmetic-average Asian call (72 daily fixings, 200,000 paths) has no closed form. Plain MC gives $8.57 ± 0.032; using the geometric-average Asian, which does have a closed form, as a control variate gives **$8.58 ± 0.0012**, a 728× variance cut.

## 3. Binomial tree

Cox-Ross-Rubinstein: u = e^{σ√Δt}, d = 1/u, p = (e^{(r−q)Δt} − d)/(u − d), values rolled back from expiry.

![Tree convergence](outputs/tree_convergence.svg)

| N = 2,000 | Call | Put |
|---|---|---|
| Black-Scholes | 15.2141 | 14.9489 |
| Tree, European | 15.2154 | 14.9501 |
| Tree, American | 15.2154 | **15.0735** |

- The error shrinks roughly like 1/N, oscillating between odd and even N and not monotonically, because it depends on where the strike falls between nodes.
- **American put: $0.12 more than European.** Holding a deep in-the-money put means waiting to receive K later; exercising now earns interest on K. The tree checks max(hold, exercise) at every node, which Black-Scholes cannot do.
- **American call = European call** here. With a 0.72% yield against a 4.35% rate, giving up the option's time value to collect dividends is not worth it at these prices.

![American put](outputs/american_put.svg)

The boundary on the right is the share price below which the put should be exercised immediately: about $85 now, rising to the strike at expiry.

**Check against the market.** Listed US equity options are American. For deep in-the-money March puts, the quotes break European put-call parity by roughly the early-exercise premium the tree predicts:

| Strike | Parity gap in quotes | Tree early-exercise premium |
|---|---|---|
| $200 | $0.61 | $0.93 |
| $220 | $1.56 | $1.38 |
| $240 | $1.78 | $1.89 |

## 4. Greeks

Closed form against central finite differences of the Black-Scholes price (trader units: vega per vol point, theta per calendar day, rho per 1% in rates):

| | Call | Put | Per call contract (100 shares) | Largest relative FD difference |
|---|---|---|---|---|
| Delta | 0.5561 | −0.4418 | like owning 56 shares | 8 × 10⁻⁹ |
| Gamma | 0.01036 | 0.01036 | delta moves 1.0 share per $1 | 2 × 10⁻⁸ |
| Vega | $0.293 | $0.293 | $29.33 per vol point | 1 × 10⁻¹⁰ |
| Theta | −$0.0772 | −$0.0635 | −$7.72 a day | 2 × 10⁻¹⁰ |
| Rho | $0.178 | −$0.219 | $17.83 per 1% | 5 × 10⁻¹¹ |

![Greeks](outputs/greeks.svg)

The Greeks also satisfy the Black-Scholes PDE, Θ + ½σ²S²Γ + (r − q)SΔ − rV = 0: the residual is about 10⁻¹⁴, and a test checks it stays below 10⁻⁹. Deep in-the-money put theta turns positive (below about $88): the put is worth close to K e^{−rT} − S, and that discounted strike grows as time passes.

**Choosing the bump size.** Finite differences trade truncation error (grows with h) against floating-point round-off (grows as h shrinks). Theory puts the best relative bump near ε^{1/2} ≈ 10⁻⁸ for a forward difference, ε^{1/3} ≈ 6 × 10⁻⁶ for a central first derivative and ε^{1/4} ≈ 10⁻⁴ for a second derivative; the chart shows minima in those places. The code bumps spot by 0.01%.

![Finite-difference error vs bump size](outputs/fd_bump_error.svg)

## 5. Bonus: implied volatility smile

Implied vol is the σ that makes Black-Scholes match the market mid. BS price rises strictly with σ, so inside the no-arbitrage bounds there is one root; Brent's method finds it. Each strike uses the out-of-the-money side (puts below the forward, calls above), which is the liquid side and is barely affected by early exercise. Quotes are for the 4 Dec close, January and March 2027 expiries.

- **Not flat.** March implied vol runs from 77% at the $70 strike down to 54.5% at the money and 52.7% at $180, then back up to 56.5% at $240. January runs from 89% at $80 to 57.5% at $160 and back to 68% at $220.
- **Call or put at the same strike.** The $140 strike sits just below the forward ($140.27), so the smile takes the put there: 54.5%. The $140 call implies 55.5%, the figure quoted at the top. The one-point gap is inside the bid-ask spread.
- **Implied above historical.** At-the-money implied vol (about 55% for March, 58.5% for January) is above the one-year historical 51.1% but far below the 20-day 126.5%. Short-dated vol is higher than long-dated: the market expects the recent turbulence to calm down.
- **Data checks.** Our implied vols match the data vendor's to within 0.5 vol points for every strike, and put-call parity holds inside the bid-ask for every March strike from $70 to $190. The three that fail are the deep in-the-money puts in the table above.

## Conclusions

- **The three methods agree; the inputs are what matter.** BS $15.214, Monte Carlo $15.214 ± 0.026, tree $15.215. Choosing the volatility moves the price far more: 51.1% (one year) gives $15.21, 55.5% (implied) $16.50, 78.5% (60 days) $23.21 and 126.5% (20 days) $36.89.
- **Black-Scholes with historical vol is not the market price.** Vega is $0.29 per vol point, so the 4.4-point gap between implied and historical vol is the whole $1.29 gap between model and market.
- **Each method has its job.** Black-Scholes is exact and instant for European options, the tree handles early exercise, and Monte Carlo handles path dependence where neither of the others applies.
- **One volatility cannot fit all strikes.** The smile and the parity breaks for deep in-the-money puts show where the model's assumptions part from the market.

## Interview notes

### Black-Scholes assumptions and where they fail

| Assumption | Reality for NVDA |
|---|---|
| Log returns are normal with constant volatility | Excess kurtosis of daily returns over the year is 22 (0 for a normal). Volatility is 51.1% over a year but 126.5% over the last 20 days. |
| Prices move continuously | 20 Nov 2026: −14%. 23 Nov: +31%. Jumps cannot be hedged by trading the stock continuously. |
| Continuous, costless hedging | Hedges are rebalanced in discrete steps and every trade pays the bid-ask spread; the replication argument only holds approximately. |
| Constant, known rate and dividend | Rates move; dividends are discrete $0.25 payments on fixed dates. |
| European exercise | Listed US equity options are American (see the parity breaks above). |
| No arbitrage, free borrowing and short selling | Short selling costs a borrow fee and can be restricted. |

**Why there is a smile.** If Black-Scholes were right, every strike would imply the same volatility. It does not because:
1. **Fat tails and jumps.** Large moves happen more often than a normal distribution allows, so far out-of-the-money options are worth more than the lognormal model says, which lifts both wings.
2. **Skew.** Volatility rises when prices fall (leverage: equity becomes a smaller cushion; and fear itself raises volatility), so low strikes carry higher implied vol.
3. **Demand.** Shareholders buy puts for protection and sell covered calls, which pushes put prices up relative to calls. For single stocks with jump risk the upside wing rises too, which is what the January expiry shows after the +31% day.

### Why Monte Carlo is slow, and why it is still used

- Error falls like 1/√n: each extra decimal place costs 100× the paths. The tree's error falls like 1/N for O(N²) work; Black-Scholes is exact and instant.
- Each Greek by bump-and-revalue needs another full simulation (with the same random numbers, or the noise swamps the difference).
- American exercise needs extra machinery (Longstaff-Schwartz regression), because at each date you need the continuation value, which a forward simulation does not give you.
- **Why use it anyway:** the convergence rate does not depend on dimension. Path-dependent payoffs (Asian, barrier, lookback), baskets of many underlyings, and richer models (stochastic volatility, jumps) only need you to simulate paths. Trees grow exponentially with the number of underlyings; Monte Carlo does not. The Asian option above is the example.

### What each Greek means for a trader

- **Delta (0.56): direction.** One call contract (100 shares) behaves like 56 shares. A market maker who sells the contract buys 56 shares to be delta neutral.
- **Gamma (0.010): how fast the hedge goes stale.** A $10 move changes delta by about 0.10, i.e. 10 shares per contract to re-hedge. Long gamma gains from large moves either way; short gamma loses. Gamma peaks near the strike and grows as expiry approaches.
- **Vega ($0.29 per vol point): volatility.** $29 per contract per point. After an event such as earnings, implied vol often falls sharply and long options lose value even if the stock barely moves.
- **Theta (−$0.077 a day): the cost of holding gamma.** For a delta-hedged position Θ ≈ −½ΓS²σ²: here gamma earns $0.071 a day if the stock moves as much as σ implies, against $0.077 of decay. Long options pay theta to own gamma; short options collect it and carry the gamma risk.
- **Rho ($0.18 per 1%): interest rates.** Small for a three-month option; matters for long-dated options.

## Limitations

- One volatility for all strikes and the whole life of the option; the historical window is a choice, and the market's own number is implied vol.
- Quotes are one end-of-day snapshot, copied from a data vendor; mids in the wings sit inside wide bid-ask spreads.
- Implied vols come from European Black-Scholes applied to American options. Using the out-of-the-money side keeps the bias small, but deep in-the-money puts would be overstated.
- The dividend is a continuous yield rather than discrete $0.25 payments; the rate comes from T-bill auctions rather than an OIS curve.
- CRR is the simplest tree. Leisen-Reimer trees or Richardson extrapolation converge faster and without the odd-even swing.

## Sources

- NVDA daily prices, 5 Dec 2025 to 4 Dec 2026, and dividend dates: Yahoo Finance historical data ([`data/nvda_daily_2025-12-05_2026-12-04.csv`](data/nvda_daily_2025-12-05_2026-12-04.csv))
- NVDA option quotes (bid, ask, open interest, vendor IV), January and March 2027 expiries, 4 Dec 2026 close: optioncharts.io ([`data/`](data))
- T-bill rates: US Treasury bill auction results, 13-week (30 Nov 2026) and 17-week (2 Dec 2026)
- Test values: J. Hull, *Options, Futures, and Other Derivatives* (Black-Scholes, dividend-yield, Greeks and American put examples)

## Repository layout

```
data/            daily prices and option quotes (CSV)
pricing/         inputs.py, bs.py, mc.py, tree.py, greeks.py, implied_vol.py, plots.py
outputs/         generated CSVs and charts
tests/           pytest checks
run_options.py   entry point
```

*Student project for learning purposes; not investment advice.*
