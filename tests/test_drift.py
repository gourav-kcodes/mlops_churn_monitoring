"""
Sanity checks for PSI — same philosophy as the rest of this portfolio:
verify the formula against cases where the correct answer is known, not
just that the code runs without crashing.
"""

import numpy as np
import pandas as pd

from src.drift import psi_numeric, psi_categorical, compute_feature_drift, PSI_ALERT_THRESHOLD


def test_psi_identical_distributions_is_near_zero():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 3000))
    current = pd.Series(rng.normal(0, 1, 3000))
    assert psi_numeric(reference, current) < 0.05


def test_psi_shifted_distribution_exceeds_alert_threshold():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 3000))
    shifted = pd.Series(rng.normal(3, 1, 3000))  # a large, unambiguous shift
    assert psi_numeric(reference, shifted) > PSI_ALERT_THRESHOLD


def test_psi_categorical_identical_proportions_is_near_zero():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.choice(["a", "b", "c"], 3000, p=[0.5, 0.3, 0.2]))
    current = pd.Series(rng.choice(["a", "b", "c"], 3000, p=[0.5, 0.3, 0.2]))
    assert psi_categorical(reference, current) < 0.05


def test_psi_categorical_shifted_proportions_exceeds_alert_threshold():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.choice(["a", "b", "c"], 3000, p=[0.5, 0.3, 0.2]))
    shifted = pd.Series(rng.choice(["a", "b", "c"], 3000, p=[0.05, 0.05, 0.9]))
    assert psi_categorical(reference, shifted) > PSI_ALERT_THRESHOLD


def test_compute_feature_drift_flags_only_the_shifted_feature():
    """The core claim this whole project rests on: PSI should flag a
    feature whose distribution actually shifted, and stay quiet on one
    whose distribution didn't — even if that second feature's relationship
    to the outcome changed (concept drift), since PSI never looks at the
    outcome at all."""
    rng = np.random.default_rng(0)
    n = 3000
    reference = pd.DataFrame({
        "shifted_feature": rng.normal(0, 1, n),
        "stable_feature": rng.normal(0, 1, n),
        "category_feature": rng.choice(["x", "y"], n),
    })
    current = pd.DataFrame({
        "shifted_feature": rng.normal(4, 1, n),  # distribution actually moved
        "stable_feature": rng.normal(0, 1, n),   # distribution did NOT move
        "category_feature": rng.choice(["x", "y"], n),
    })

    drift = compute_feature_drift(reference, current, ["shifted_feature", "stable_feature"], ["category_feature"])

    shifted_row = drift[drift["feature"] == "shifted_feature"].iloc[0]
    stable_row = drift[drift["feature"] == "stable_feature"].iloc[0]

    assert shifted_row["status"] == "alert"
    assert stable_row["status"] == "stable"
