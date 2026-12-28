"""Run the whole pipeline: download -> audit -> clean -> train -> evaluate -> save."""
import argparse
import hashlib
import json

import joblib
import pandas as pd

from bot import config
from bot.cleaning import audit_data, clean_market_data
from bot.data import download_fundamentals, download_market
from bot.features import build_features
from bot.model import train_and_select
from bot.portfolio import backtest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true", help="reuse data/raw_market.csv")
    parser.add_argument("--with-fundamentals", action="store_true",
                        help="add today's fundamentals (leaks future information, see README)")
    args = parser.parse_args()

    raw_path = config.DATA_DIR / "raw_market.csv"
    raw = pd.read_csv(raw_path) if args.cached else download_market()

    audit_data(raw, "BEFORE")
    clean, report = clean_market_data(raw)
    audit_data(clean, "AFTER")
    print("\n--- cleaning report ---")
    print(json.dumps(report, indent=2))
    clean.to_csv(config.DATA_DIR / "clean_market.csv", index=False)

    features = list(config.TECHNICAL_FEATURES)
    fundamentals = None
    if args.with_fundamentals:
        fundamentals = download_fundamentals()
        features += config.FUNDAMENTAL_FEATURES

    stocks = clean[clean["Ticker"] != config.BENCHMARK]
    data = build_features(stocks, fundamentals)
    model, metrics, test = train_and_select(data, features)
    metrics["backtest"], equity = backtest(test, clean[clean["Ticker"] == config.BENCHMARK])

    out = config.ARTIFACT_DIR
    out.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": features}, out / "model.joblib")
    metrics["model_sha256"] = hashlib.sha256((out / "model.joblib").read_bytes()).hexdigest()
    metrics["data_sha256"] = hashlib.sha256((config.DATA_DIR / "clean_market.csv").read_bytes()).hexdigest()
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    equity.to_csv(out / "equity_curve.csv")

    # Latest signals, used by the Lambda function.
    latest = data[data["Date"] == data["Date"].max()]
    signals = latest[["Ticker", "vol_20d"]].assign(
        probability=model.predict_proba(latest[features])[:, 1],
        as_of=str(latest["Date"].max().date()))
    signals.to_json(out / "signals.json", orient="records")
    print("\n--- metrics ---")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
