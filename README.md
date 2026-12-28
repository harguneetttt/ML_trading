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
