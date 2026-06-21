"""
A single sklearn Pipeline bundling preprocessing + model together, so the
exact same fitted transformation logic that ran at training time also runs
at serving time. Reimplementing feature engineering separately in the API
layer is a classic, easy-to-miss source of training/serving skew — the
training code says one thing, the serving code says something subtly
different, and the bug only shows up as unexplained production accuracy
drift. Shipping one object that does both raw-input-in, prediction-out
eliminates that failure mode by construction, not by discipline.
"""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "total_charges",
    "num_support_tickets", "has_addon", "avg_usage_hours", "payment_delay_days",
]
CATEGORICAL_FEATURES = ["contract_type"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def build_pipeline(model_type: str = "gradient_boosting") -> Pipeline:
    if model_type == "logistic_regression":
        model = LogisticRegression(max_iter=1000, class_weight="balanced")
    elif model_type == "gradient_boosting":
        model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])
