"""Auditable market-data cleaning (submission sections 2 to 4)."""
import pandas as pd

PRICE_COLS = ["Open", "High", "Low", "Close"]


def audit_data(df: pd.DataFrame, label: str = "dataset") -> None:
    print(f"\n--- {label} audit ---")
    print("shape:", df.shape)
    print("duplicates:", int(df.duplicated().sum()))
    print("missing values:")
    print(df.isna().sum().to_string())
    print("dtypes:")
    print(df.dtypes.to_string())


def clean_market_data(df: pd.DataFrame):
    """Return (clean_df, report). report counts the rows removed by each rule."""
    df = df.copy()
    report = {"rows_before": len(df)}

    def keep(mask, rule):
        report[rule] = int((~mask).sum())
        return df[mask]

    df.columns = [str(c).strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = keep(df["Date"].notna(), "bad_date")
    df = keep(~df.duplicated(), "exact_duplicate")
    for col in PRICE_COLS + ["Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = keep(df[PRICE_COLS + ["Volume"]].notna().all(axis=1), "missing_ohlcv")
    df = keep((df[PRICE_COLS] > 0).all(axis=1), "non_positive_price")
    df = keep(df["Volume"] >= 0, "negative_volume")
    valid_ohlc = (
        (df["Low"] <= df[["Open", "Close"]].min(axis=1))
        & (df["High"] >= df[["Open", "Close"]].max(axis=1))
    )
    df = keep(valid_ohlc, "inconsistent_ohlc")
    # Two different rows for one ticker and date: keep the earliest.
    df = keep(~df.duplicated(subset=["Ticker", "Date"]), "conflicting_duplicate")

    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    # Report gaps; never invent candles.
    gaps = df.groupby("Ticker")["Date"].diff().dt.days
    report["largest_calendar_gap_days"] = int(gaps.max()) if gaps.notna().any() else 0
    report["rows_after"] = len(df)
    validate(df)
    return df, report


def validate(df: pd.DataFrame) -> None:
    """Hard acceptance checks (submission section 4)."""
    assert df["Date"].notna().all()
    assert not df.duplicated(subset=["Ticker", "Date"]).any()
    assert (df[PRICE_COLS] > 0).all().all()
    assert (df["Volume"] >= 0).all()
    assert df.groupby("Ticker")["Date"].apply(lambda d: d.is_monotonic_increasing).all()
