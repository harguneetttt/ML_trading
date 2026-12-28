"""Project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

# 50 liquid large-cap US equities. The submission does not list its tickers,
# so this universe was chosen for the reconstruction. Edit as needed.
TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "BRK-B", "JPM",
    "LLY", "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "WMT",
    "ABBV", "NFLX", "CRM", "BAC", "ORCL", "CVX", "MRK", "KO", "AMD", "PEP",
    "ADBE", "TMO", "LIN", "MCD", "CSCO", "ACN", "ABT", "WFC", "GE", "IBM",
    "DIS", "QCOM", "CAT", "TXN", "VZ", "INTU", "AMGN", "PFE", "NKE", "GS",
]
BENCHMARK = "SPY"
PERIOD = "5y"
HORIZON = 5  # trading days
SEED = 42

TECHNICAL_FEATURES = ["ret_1d", "ret_5d", "ret_20d", "sma_gap_20", "vol_20d", "rsi_14", "volume_z"]
FUNDAMENTAL_FEATURES = ["trailing_pe", "price_to_book", "profit_margin", "debt_to_equity", "roe"]

MIN_PROBABILITY = 0.55
MAX_WEIGHT = 0.10
COST_BPS = 10  # per unit of turnover
