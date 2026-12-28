# Adaptive ML Trading Bot

A research-only pipeline that estimates the probability of a positive five-day return
for 50 large-cap US stocks and builds a long-only research portfolio. It places no orders.

**This code was reconstructed from the revised submission PDF. It is not the original source code.**

## Run
    python -m venv .venv
    .venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python -m pytest
    python train.py                 # downloads data, cleans, trains, evaluates
    streamlit run app.py

## Layout
    bot/        data, cleaning, features, model, portfolio
    train.py    full pipeline; writes artifacts/
    app.py      Streamlit dashboard
    aws/        Lex V2 + Lambda handler
    tests/      unit tests

## Evidence for the submission
The `python train.py` output shows the before/after audit and rows removed per rule.
Results are saved in artifacts/cleaning_report.json and artifacts/metrics.json.

## Choices made where the PDF was silent or risky
- The ticker list, thresholds, costs (10 bps) and model hyperparameters other than 300 trees are new choices.
- Model selection uses a validation period; the test period is scored separately (60/20/20),
  with a five-day gap at the boundaries.
- Fundamentals are off by default. Yahoo gives today's values, so attaching them to past
  rows leaks future information. `--with-fundamentals` enables them, but those metrics
  should not be reported as out-of-sample evidence.
- The universe is today's large caps, so the backtest has survivorship bias.
- Sector exposure analysis and walk-forward testing are not implemented.
