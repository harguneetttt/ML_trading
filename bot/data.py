"""Download market and fundamental data from Yahoo Finance."""
import pandas as pd
import yfinance as yf

from .config import BENCHMARK, DATA_DIR, PERIOD, TICKERS

FUNDAMENTAL_KEYS = {
    "trailing_pe": "trailingPE",
    "price_to_book": "priceToBook",
    "profit_margin": "profitMargins",
    "debt_to_equity": "debtToEquity",
    "roe": "returnOnEquity",
}


def download_market(tickers=TICKERS + [BENCHMARK], period=PERIOD) -> pd.DataFrame:
    """Long table of adjusted daily OHLCV: Date, Ticker, Open, High, Low, Close, Volume."""
    frames = []
    for ticker in tickers:
        hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if hist.empty:
            print(f"warning: no data for {ticker}")
            continue
        hist = hist.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
        hist["Date"] = hist["Date"].dt.tz_localize(None)
        hist.insert(1, "Ticker", ticker)
        frames.append(hist)
    if not frames:
        raise RuntimeError("Yahoo Finance returned no data")
    raw = pd.concat(frames, ignore_index=True)
    DATA_DIR.mkdir(exist_ok=True)
    raw.to_csv(DATA_DIR / "raw_market.csv", index=False)
    return raw


def download_fundamentals(tickers=TICKERS) -> pd.DataFrame:
    """Current fundamental snapshot (NOT point-in-time, see README)."""
    rows = []
    for ticker in tickers:
        info = yf.Ticker(ticker).info
        rows.append({"Ticker": ticker, **{k: info.get(v) for k, v in FUNDAMENTAL_KEYS.items()}})
    table = pd.DataFrame(rows)
    DATA_DIR.mkdir(exist_ok=True)
    table.to_csv(DATA_DIR / "fundamentals.csv", index=False)
    return table
