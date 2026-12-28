import numpy as np
import pandas as pd

from bot.cleaning import clean_market_data
from bot.features import build_features
from bot.model import chronological_split
from bot.portfolio import allocate


def sample(n=120):
    close = 100 + np.arange(n, dtype=float)
    return pd.DataFrame({
        "Date": pd.bdate_range("2024-01-01", periods=n), "Ticker": "AAA",
        "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
        "Volume": 1000 + np.arange(n),
    })


def test_cleaning_removes_bad_rows():
    raw = sample()
    raw.loc[5, "Close"] = -1
    raw.loc[6, "Volume"] = -5
    raw.loc[7, "High"] = raw.loc[7, "Low"] - 1
    raw = pd.concat([raw, raw.iloc[[10]]])
    clean, report = clean_market_data(raw)
    assert len(clean) == 117
    assert report["exact_duplicate"] == 1
    assert report["non_positive_price"] == 1
    assert report["negative_volume"] == 1
    assert report["inconsistent_ohlc"] == 1


def test_no_label_without_future():
    data = build_features(sample())
    assert data["LABEL"].tail(5).isna().all()


def test_split_is_chronological_with_gap():
    train, valid, test = chronological_split(build_features(sample()))
    assert train["Date"].max() < valid["Date"].min()
    assert valid["Date"].max() < test["Date"].min()


def test_weights_respect_cap():
    signals = pd.DataFrame({"Ticker": list("ABCDE"), "probability": [0.9, 0.6, 0.6, 0.6, 0.4],
                            "vol_20d": [0.01] * 5})
    weights = allocate(signals, 0.55, 0.3)
    assert weights.max() <= 0.3 + 1e-9
    assert "E" not in weights.index
    assert weights.sum() <= 1 + 1e-9
