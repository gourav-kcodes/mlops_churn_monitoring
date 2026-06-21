"""
Trains both a logistic regression baseline and a gradient boosting model,
compares them on a held-out validation split, and saves whichever one wins
on AUC — refit on the full training set — along with a snapshot of the
training feature distribution. That snapshot is what the monitoring module
compares incoming production data against later; without saving it now,
"has the input distribution drifted from training?" wouldn't be answerable
at all once the original training run is long gone.

Run from the project root:
    python -m src.train
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data_generator import generate_training_data
from src.features import build_pipeline, ALL_FEATURES

MODELS_DIR = Path("models")


def find_best_threshold(y_true, pred_proba) -> float:
    """The default 0.5 cutoff is arbitrary and, with churn at roughly 8% of
    the data, produces a classifier that almost never predicts the positive
    class — high accuracy, near-zero F1, and not actually useful for
    flagging at-risk customers. Scanning thresholds and picking the one
    that maximizes F1 on validation data is a deliberate choice that needs
    to be saved alongside the model, not a constant hidden in serving
    code."""
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (pred_proba >= threshold).astype(int))
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1
    return float(best_threshold)


def evaluate(pipeline, X_val, y_val, threshold: float = 0.5) -> dict:
    pred_proba = pipeline.predict_proba(X_val)[:, 1]
    pred = (pred_proba >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y_val, pred_proba),
        "accuracy": accuracy_score(y_val, pred),
        "f1": f1_score(y_val, pred),
        "threshold": threshold,
    }


def main():
    MODELS_DIR.mkdir(exist_ok=True)

    df = generate_training_data(n=5000, seed=42)
    X = df[ALL_FEATURES]
    y = df["churn"]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    candidates = {}
    for model_type in ["logistic_regression", "gradient_boosting"]:
        pipeline = build_pipeline(model_type)
        pipeline.fit(X_train, y_train)
        val_proba = pipeline.predict_proba(X_val)[:, 1]
        threshold = find_best_threshold(y_val, val_proba)
        metrics = evaluate(pipeline, X_val, y_val, threshold=threshold)
        candidates[model_type] = metrics
        print(f"{model_type:20s} AUC={metrics['auc']:.3f}  accuracy={metrics['accuracy']:.3f}  "
              f"F1={metrics['f1']:.3f}  (threshold={threshold:.2f})")

    best_model_type = max(candidates, key=lambda name: candidates[name]["auc"])
    best_threshold = candidates[best_model_type]["threshold"]
    print(f"\nSelected: {best_model_type} (highest validation AUC)")

    final_pipeline = build_pipeline(best_model_type)
    final_pipeline.fit(X, y)  # refit on the full training set for deployment

    joblib.dump(final_pipeline, MODELS_DIR / "churn_model.joblib")
    df[ALL_FEATURES].to_csv(MODELS_DIR / "training_reference.csv", index=False)

    metadata = {
        "model_type": best_model_type,
        "decision_threshold": best_threshold,
        "validation_metrics": candidates[best_model_type],
        "all_candidates": candidates,
        "features": ALL_FEATURES,
        "n_training_rows": len(df),
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved model, training reference data, and metadata to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
