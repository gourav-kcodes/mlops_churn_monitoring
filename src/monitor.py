"""
Joins logged predictions with (eventually-arriving) ground truth, then
computes both halves of monitoring in fixed time windows: input drift
(PSI per feature vs. the training reference, needs no labels at all) and
outcome drift (accuracy / F1 / AUC vs. true churn, needs labels and is
therefore always reported with a lag in any real system).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.drift import compute_feature_drift
from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES

LOG_DIR = Path("monitoring_logs")
MODELS_DIR = Path("models")
WINDOW_SIZE_DAYS = 10


def load_joined_logs() -> pd.DataFrame:
    predictions = pd.read_csv(LOG_DIR / "predictions_log.csv")
    ground_truth = pd.read_csv(LOG_DIR / "ground_truth_log.csv")
    joined = predictions.merge(ground_truth, on=["customer_id", "day"], suffixes=("", "_truth"))
    joined["window"] = (joined["day"] - 1) // WINDOW_SIZE_DAYS
    return joined


def load_reference_data() -> pd.DataFrame:
    return pd.read_csv(MODELS_DIR / "training_reference.csv")


def drift_report_over_time(joined: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, per time window, vs. the fixed training reference.
    This needs no ground-truth labels at all — it's available the instant a
    window's traffic has been scored."""
    rows = []
    for window, window_df in joined.groupby("window"):
        drift = compute_feature_drift(reference, window_df, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
        drift["window"] = window
        drift["day_range"] = f"{window * WINDOW_SIZE_DAYS + 1}-{(window + 1) * WINDOW_SIZE_DAYS}"
        rows.append(drift)
    return pd.concat(rows, ignore_index=True)


def pooled_pre_post_comparison(joined: pd.DataFrame, drift_start_day: int) -> pd.DataFrame:
    """The per-window view above is noisy (only ~400 labeled examples per
    window, with churn as the minority class). Pooling everything before
    vs. after the drift point trades time resolution for a much larger,
    less noisy sample — useful for confirming a real effect exists, even
    though it can't say exactly when it started the way the windowed view
    can."""
    rows = []
    for label, subset in [("pre_drift", joined[joined["day"] < drift_start_day]),
                           ("post_drift", joined[joined["day"] >= drift_start_day])]:
        y_true, y_pred, y_proba = subset["churn"], subset["predicted_label"], subset["predicted_probability"]
        rows.append({
            "period": label,
            "n": len(subset),
            "actual_churn_rate": float(y_true.mean()),
            "predicted_positive_rate": float(y_pred.mean()),
            "auc": roc_auc_score(y_true, y_proba),
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        })
    return pd.DataFrame(rows)


def performance_report_over_time(joined: pd.DataFrame) -> pd.DataFrame:
    """Accuracy / F1 / AUC per time window, using the now-available true
    churn outcomes. In a real system, a given window's row here can only be
    computed once every label in that window has actually arrived — which
    is why this is reported separately from, and always later than, drift."""
    rows = []
    for window, window_df in joined.groupby("window"):
        y_true = window_df["churn"]
        y_pred = window_df["predicted_label"]
        y_proba = window_df["predicted_probability"]

        row = {
            "window": window,
            "day_range": f"{window * WINDOW_SIZE_DAYS + 1}-{(window + 1) * WINDOW_SIZE_DAYS}",
            "n": len(window_df),
            "actual_churn_rate": float(y_true.mean()),
            "predicted_positive_rate": float(y_pred.mean()),
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }
        # AUC is undefined with only one class present in a window; skip cleanly rather than crash.
        row["auc"] = roc_auc_score(y_true, y_proba) if y_true.nunique() > 1 else np.nan
        rows.append(row)

    return pd.DataFrame(rows)
