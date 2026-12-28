"""Long-only, volatility-aware allocation and a simple backtest."""
import numpy as np
import pandas as pd

from .config import COST_BPS, HORIZON, MAX_WEIGHT, MIN_PROBABILITY


def allocate(signals: pd.DataFrame, min_probability=MIN_PROBABILITY, max_weight=MAX_WEIGHT) -> pd.Series:
    """signals needs Ticker, probability, vol_20d. Weights may sum to < 1 (rest is cash)."""
    s = signals.set_index("Ticker")
    edge = (s["probability"] - min_probability).clip(lower=0)
    score = (edge / s["vol_20d"].replace(0, np.nan)).fillna(0)
    score = score[score > 0]
    if score.empty:
        return pd.Series(dtype=float)
    weights = score / score.sum()
    # Cap, then hand the excess to uncapped names.
    for _ in range(len(weights)):
        over = weights > max_weight + 1e-12
        if not over.any():
            break
        excess = (weights[over] - max_weight).sum()
        weights[over] = max_weight
        under = weights < max_weight - 1e-12
        if not under.any():
            break
        weights[under] += excess * weights[under] / weights[under].sum()
    return weights.sort_values(ascending=False)


def backtest(test: pd.DataFrame, benchmark: pd.DataFrame, **kwargs):
    """Rebalance every HORIZON days on out-of-sample predictions."""
    dates = sorted(test["Date"].unique())[::HORIZON]
    bench = benchmark.set_index("Date")["Close"]
    bench = bench.shift(-HORIZON) / bench - 1
    previous = pd.Series(dtype=float)
    rows, trades = [], 0
    for date in dates:
        day = test[test["Date"] == date]
        weights = allocate(day, **kwargs)
        change = weights.sub(previous, fill_value=0).abs()
        returns = day.set_index("Ticker")["fwd_ret"]
        gross = float((weights * returns.reindex(weights.index)).sum())
        net = gross - float(change.sum()) * COST_BPS / 10_000
        trades += int((change > 1e-6).sum())
        rows.append({"Date": date, "strategy": net, "benchmark": float(bench.get(date, 0.0))})
        previous = weights
    curve = pd.DataFrame(rows).set_index("Date")
    equity = (1 + curve).cumprod()
    peak = equity.cummax().clip(lower=1)
    summary = {
        "cumulative_return": float(equity["strategy"].iloc[-1] - 1),
        "benchmark_return": float(equity["benchmark"].iloc[-1] - 1),
        "max_drawdown": float((equity["strategy"] / peak["strategy"] - 1).min()),
        "annualised_volatility": float(curve["strategy"].std() * np.sqrt(252 / HORIZON)),
        "trade_count": trades,
    }
    return summary, equity
