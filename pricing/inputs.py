"""Market inputs for the NVDA option, as of the close on Friday 4 Dec 2026.

Every number the model uses lives here; change one and re-run `python run_options.py`.
"""
from __future__ import annotations

from datetime import date
from math import log
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

TICKER = "NVDA"
VALUATION_DATE = date(2026, 12, 4)     # Friday; Nasdaq close
SPOT = 138.81                          # NVDA close, 4 Dec 2026 (down 7.8% on the day)

# The option: nearest listed strike to spot, March 2027 monthly expiry.
STRIKE = 140.0
EXPIRY = date(2027, 3, 19)
DAY_COUNT = 365.0
T = (EXPIRY - VALUATION_DATE).days / DAY_COUNT           # 105 calendar days = 0.2877 years

# ---- Risk-free rate: US Treasury bills bracketing the option's life.
# Investment (bond-equivalent) rates from the latest auctions:
#   13-week bill, auctioned 30 Nov 2026: 4.325%  (91 days)
#   17-week bill, auctioned  2 Dec 2026: 4.438%  (119 days)
# Interpolate linearly to 105 days, then convert the simple rate to continuous compounding.
BILL_13W = (91, 0.04325)
BILL_17W = (119, 0.04438)


def bill_rate_to_continuous(days: int) -> float:
    """Bill investment rate interpolated to `days` (held flat outside 91-119 days),
    as a continuously compounded rate."""
    (d1, y1), (d2, y2) = BILL_13W, BILL_17W
    w = min(max((days - d1) / (d2 - d1), 0.0), 1.0)
    y = y1 + w * (y2 - y1)
    t = days / DAY_COUNT
    return log(1 + y * t) / t


RISK_FREE_RATE = bill_rate_to_continuous((EXPIRY - VALUATION_DATE).days)   # ~4.35%

# ---- Dividends: $0.25 a quarter since June 2026 (ex-dates 4 Jun, 10 Sep, 2 Dec 2026),
# treated as a continuous yield. With a dividend an American call can be worth more than a
# European one; at 0.72% against a 4.35% rate the difference here is nil.
ANNUAL_DIVIDEND = 4 * 0.25
DIVIDEND_YIELD = ANNUAL_DIVIDEND / SPOT                  # ~0.72%

# ---- Volatility: historical, from one year of daily closes.
PRICE_FILE = DATA / "nvda_daily_2025-12-05_2026-12-04.csv"
TRADING_DAYS = 252

# ---- Market quotes for the implied-volatility smile (bid/ask at the 4 Dec close).
CHAIN_FILES = {
    date(2027, 1, 15): DATA / "nvda_options_2027-01-15.csv",
    date(2027, 3, 19): DATA / "nvda_options_2027-03-19.csv",
}


def load_prices(path: Path = PRICE_FILE) -> pd.DataFrame:
    """Daily OHLCV, oldest first. AdjClose is adjusted for dividends."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%b %d, %Y")
    return df.sort_values("Date").set_index("Date")


def log_returns(prices: pd.DataFrame) -> pd.Series:
    return np.log(prices["AdjClose"]).diff().dropna()


def historical_vol(prices: pd.DataFrame, window: int | None = None) -> float:
    """Annualised close-to-close volatility: sample std of daily log returns x sqrt(252).

    window=None uses the whole file (one year); otherwise the last `window` returns.
    """
    r = log_returns(prices)
    if window is not None:
        r = r.iloc[-window:]
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
