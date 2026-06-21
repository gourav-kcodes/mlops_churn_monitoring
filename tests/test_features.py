"""
Checks the feature pipeline does what it needs to for safe serving:
produces the right shape, and doesn't crash on a category it never saw
during training — which will happen eventually in any real deployment.
"""

import numpy as np
import pandas as pd
import pytest

from src.features import build_pipeline, ALL_FEATURES


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "tenure_months": rng.uniform(1, 72, n),
        "contract_type": rng.choice(["month_to_month", "one_year", "two_year"], n),
        "monthly_charges": rng.uniform(20, 150, n),
        "total_charges": rng.uniform(100, 5000, n),
        "num_support_tickets": rng.poisson(1, n),
        "has_addon": rng.binomial(1, 0.4, n),
        "avg_usage_hours": rng.uniform(0, 100, n),
        "payment_delay_days": rng.uniform(0, 30, n),
    })
    y = rng.binomial(1, 0.2, n)
    return df, y


def test_pipeline_fits_and_predicts(toy_data):
    X, y = toy_data
    pipeline = build_pipeline("logistic_regression")
    pipeline.fit(X[ALL_FEATURES], y)
    predictions = pipeline.predict_proba(X[ALL_FEATURES])
    assert predictions.shape == (len(X), 2)
    assert np.all((predictions >= 0) & (predictions <= 1))


def test_pipeline_handles_unseen_category_without_crashing(toy_data):
    """handle_unknown='ignore' on the encoder should mean a category the
    pipeline never saw during training doesn't blow up serving — it just
    gets encoded as all-zeros for that feature instead."""
    X, y = toy_data
    pipeline = build_pipeline("logistic_regression")
    pipeline.fit(X[ALL_FEATURES], y)

    new_row = X.iloc[[0]].copy()
    new_row["contract_type"] = "lifetime_deal"  # never seen during fit
    prediction = pipeline.predict_proba(new_row[ALL_FEATURES])
    assert prediction.shape == (1, 2)


def test_unknown_model_type_raises():
    from src.features import build_pipeline as bp
    with pytest.raises(ValueError):
        bp("not_a_real_model")
