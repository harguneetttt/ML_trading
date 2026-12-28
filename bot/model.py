"""Chronological training, model selection and evaluation."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import HORIZON, SEED


def candidates() -> dict:
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000)),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=50,
                                   random_state=SEED, n_jobs=-1)),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(l2_regularization=1.0, learning_rate=0.05,
                                           max_depth=4, early_stopping=False,
                                           random_state=SEED)),
    }


def chronological_split(df: pd.DataFrame, train=0.6, valid=0.2):
    """Split by date, dropping HORIZON days at each boundary so labels cannot overlap."""
    labelled = df.dropna(subset=["LABEL"])
    dates = labelled["Date"].drop_duplicates().sort_values().tolist()
    a, b = int(len(dates) * train), int(len(dates) * (train + valid))

    def part(start, end):
        return labelled[labelled["Date"].isin(dates[start:end])]

    return part(0, a - HORIZON), part(a, b - HORIZON), part(b, len(dates))


def train_and_select(df: pd.DataFrame, features: list):
    """Pick the model on validation ROC-AUC, then score it once on the test period."""
    train, valid, test = chronological_split(df)
    scores = {}
    for name, model in candidates().items():
        model.fit(train[features], train["LABEL"])
        scores[name] = roc_auc_score(valid["LABEL"], model.predict_proba(valid[features])[:, 1])
    best = max(scores, key=scores.get)

    both = pd.concat([train, valid])
    # Purge again so no training label reaches into the test period.
    cutoff = sorted(df.loc[df["Date"] < test["Date"].min(), "Date"].unique())[-HORIZON]
    both = both[both["Date"] < cutoff]
    model = candidates()[best].fit(both[features], both["LABEL"])
    proba = model.predict_proba(test[features])[:, 1]
    metrics = {
        "selected_model": best,
        "validation_roc_auc": {k: float(v) for k, v in scores.items()},
        "test_roc_auc": float(roc_auc_score(test["LABEL"], proba)),
        "test_accuracy": float(accuracy_score(test["LABEL"], proba >= 0.5)),
        "test_up_share": float(test["LABEL"].mean()),
        "confusion_matrix": confusion_matrix(test["LABEL"], proba >= 0.5).tolist(),
        "test_start": str(test["Date"].min().date()),
        "test_end": str(test["Date"].max().date()),
    }
    return model, metrics, test.assign(probability=proba)
