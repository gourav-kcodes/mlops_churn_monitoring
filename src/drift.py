"""
Population Stability Index (PSI), implemented from scratch — the same
philosophy as the other two projects in this portfolio: the formula is
short enough that importing it from a library would hide more than it
saves.

PSI compares a reference distribution (training data) against a current
distribution (recent production data) for one feature at a time. It buckets
both into the same bins, then sums (actual% - expected%) * ln(actual% /
expected%) across bins. The result is roughly:

    PSI < 0.1   -> no meaningful shift
    0.1 - 0.25  -> moderate shift, worth watching
    > 0.25      -> significant shift, worth investigating

These thresholds are an informal industry convention (originally from
credit-scoring model monitoring), not a statistical guarantee — see the
README's Limitations section for what that does and doesn't mean.
"""

import numpy as np
import pandas as pd

PSI_WATCH_THRESHOLD = 0.1
PSI_ALERT_THRESHOLD = 0.25
EPSILON = 1e-6  # avoids divide-by-zero / log(0) for empty bins


def _bucket_edges(reference: pd.Series, n_bins: int = 10) -> np.ndarray:
    """Quantile-based bin edges from the reference distribution, so each
    reference bin holds roughly equal mass by construction. Using the
    reference (not current) data to define bins is deliberate: the bins
    have to stay fixed across every comparison, or PSI would be comparing
    against a constantly shifting yardstick."""
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(reference.quantile(quantiles).values)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def psi_numeric(reference: pd.Series, current: pd.Series, n_bins: int = 10) -> float:
    edges = _bucket_edges(reference, n_bins)
    ref_counts = pd.cut(reference, bins=edges).value_counts(sort=False)
    cur_counts = pd.cut(current, bins=edges).value_counts(sort=False)

    ref_pct = (ref_counts / len(reference)).clip(lower=EPSILON)
    cur_pct = (cur_counts / len(current)).reindex(ref_pct.index, fill_value=0).clip(lower=EPSILON)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """Same formula, but bucketed by category instead of quantile bins."""
    categories = reference.unique()
    ref_pct = reference.value_counts(normalize=True).reindex(categories, fill_value=0).clip(lower=EPSILON)
    cur_pct = current.value_counts(normalize=True).reindex(categories, fill_value=0).clip(lower=EPSILON)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_feature_drift(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, numeric_features: list, categorical_features: list
) -> pd.DataFrame:
    """PSI for every feature, reference vs. current, as one tidy table."""
    rows = []
    for col in numeric_features:
        psi = psi_numeric(reference_df[col], current_df[col])
        rows.append({"feature": col, "type": "numeric", "psi": psi})
    for col in categorical_features:
        psi = psi_categorical(reference_df[col], current_df[col])
        rows.append({"feature": col, "type": "categorical", "psi": psi})

    df = pd.DataFrame(rows)
    df["status"] = pd.cut(
        df["psi"],
        bins=[-np.inf, PSI_WATCH_THRESHOLD, PSI_ALERT_THRESHOLD, np.inf],
        labels=["stable", "watch", "alert"],
    )
    return df.sort_values("psi", ascending=False).reset_index(drop=True)
