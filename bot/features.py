"""Feature engineering and the five-day forward-return label."""
import numpy as np
import pandas as pd

from .config import HORIZON


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 * gain / (gain + loss)


def _one_ticker(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("Date").copy()
    close, volume = g["Close"], g["Volume"]
    g["ret_1d"] = close.pct_change(1)
    g["ret_5d"] = close.pct_change(5)
    g["ret_20d"] = close.pct_change(20)
    g["sma_gap_20"] = close / close.rolling(20).mean() - 1
    g["vol_20d"] = g["ret_1d"].rolling(20).std()
    g["rsi_14"] = rsi(close)
    std = volume.rolling(20).std().replace(0, np.nan)
    g["volume_z"] = (volume - volume.rolling(20).mean()) / std
    g["fwd_ret"] = close.shift(-HORIZON) / close - 1
    # Unknown future stays unknown (NaN), not "0".
    g["LABEL"] = (g["fwd_ret"] > 0).astype(float).where(g["fwd_ret"].notna())
    return g


def build_features(clean: pd.DataFrame, fundamentals: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.concat([_one_ticker(g) for _, g in clean.groupby("Ticker")], ignore_index=True)
    if fundamentals is not None:
        out = out.merge(fundamentals, on="Ticker", how="left")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna(subset=["ret_20d", "vol_20d"]).sort_values(["Date", "Ticker"]).reset_index(drop=True)
