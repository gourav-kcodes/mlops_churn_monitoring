"""
Synthetic subscription-churn data, built deliberately rather than pulled
from a real dataset — same reasoning as the RAG project's hand-built eval
set: this lets drift be injected at a known point with a known mechanism,
so the monitoring system built later in this project can be checked against
ground truth instead of just trusted to work.

Two distinct kinds of drift are injected into the production stream at
day 60, on purpose, because they behave completely differently and a real
monitoring system needs to handle both:

1. COVARIATE DRIFT: monthly_charges shifts upward (a simulated price
   increase). The *input* distribution changes. This is detectable
   immediately, without needing any labels at all — that's the whole
   point of input drift monitoring.

2. CONCEPT DRIFT: the relationship between num_support_tickets and churn
   gets stronger (simulated support-quality drop), but the distribution of
   num_support_tickets itself does NOT change. Input drift monitoring will
   see nothing wrong here. The only way to catch this is by eventually
   comparing predictions to real outcomes — which is also why production
   ML systems need outcome monitoring, not just input monitoring, even
   though outcome labels are usually delayed in the real world.
"""

import numpy as np
import pandas as pd

CONTRACT_TYPES = ["month_to_month", "one_year", "two_year"]
CONTRACT_CHURN_EFFECT = {"month_to_month": 0.8, "one_year": -0.3, "two_year": -0.9}
DRIFT_START_DAY = 60
LABEL_DELAY_DAYS = 14


def _generate_features(n: int, drifted: bool, rng: np.random.Generator) -> pd.DataFrame:
    tenure_months = np.clip(rng.gamma(shape=2.0, scale=12, size=n), 1, 72)
    contract_type = rng.choice(CONTRACT_TYPES, size=n, p=[0.5, 0.3, 0.2])

    base_monthly = rng.normal(70, 20, n)
    if drifted:
        base_monthly += 25  # the simulated price increase — covariate drift
    monthly_charges = np.clip(base_monthly, 20, 200)

    num_support_tickets = rng.poisson(1.0, n)  # distribution NEVER changes — concept drift only
    has_addon = rng.binomial(1, 0.4, n)
    avg_usage_hours = np.clip(rng.normal(40, 15, n), 0, 100)
    payment_delay_days = np.clip(rng.exponential(2.0, n), 0, 30)
    total_charges = tenure_months * monthly_charges + rng.normal(0, 50, n)

    return pd.DataFrame({
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_support_tickets": num_support_tickets,
        "has_addon": has_addon,
        "avg_usage_hours": avg_usage_hours,
        "payment_delay_days": payment_delay_days,
    })


def _generate_labels(df: pd.DataFrame, drifted: bool, rng: np.random.Generator) -> tuple:
    support_ticket_coef = 0.9 if drifted else 0.35  # the concept-drift mechanism
    contract_effect = df["contract_type"].map(CONTRACT_CHURN_EFFECT).values

    logit = (
        -2.0
        - 0.04 * df["tenure_months"].values
        + 0.015 * (df["monthly_charges"].values - 70)
        + support_ticket_coef * df["num_support_tickets"].values
        + contract_effect
        - 0.3 * df["has_addon"].values
        - 0.01 * df["avg_usage_hours"].values
        + 0.05 * df["payment_delay_days"].values
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, prob)
    return churn, prob


def generate_training_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Training data is always drawn from the non-drifted process — exactly
    what a model would have been trained on before any of this happened."""
    rng = np.random.default_rng(seed)
    df = _generate_features(n, drifted=False, rng=rng)
    churn, prob = _generate_labels(df, drifted=False, rng=rng)
    df["churn"] = churn
    df["true_churn_prob"] = prob
    return df


def generate_production_stream(
    n_days: int = 120, customers_per_day: int = 40, seed: int = 123
) -> pd.DataFrame:
    """One row per scored customer per day, across n_days. Drift switches on
    at DRIFT_START_DAY. label_available_day marks when the real outcome
    would actually be known — LABEL_DELAY_DAYS after scoring, simulating
    real-world ground-truth latency."""
    rng = np.random.default_rng(seed)
    all_days = []

    for day in range(1, n_days + 1):
        drifted = day >= DRIFT_START_DAY
        df_day = _generate_features(customers_per_day, drifted=drifted, rng=rng)
        churn, prob = _generate_labels(df_day, drifted=drifted, rng=rng)
        df_day["churn"] = churn
        df_day["true_churn_prob"] = prob
        df_day["day"] = day
        df_day["drift_active"] = drifted
        df_day["label_available_day"] = day + LABEL_DELAY_DAYS
        all_days.append(df_day)

    return pd.concat(all_days, ignore_index=True)


if __name__ == "__main__":
    train = generate_training_data()
    prod = generate_production_stream()
    print(f"Training data: {train.shape}, churn rate {train['churn'].mean():.3f}")
    print(f"Production stream: {prod.shape}, days 1-{prod['day'].max()}")
    print(f"Drift starts on day {DRIFT_START_DAY}")
    pre_drift_churn = prod[prod["day"] < DRIFT_START_DAY]["churn"].mean()
    post_drift_churn = prod[prod["day"] >= DRIFT_START_DAY]["churn"].mean()
    print(f"Churn rate before drift: {pre_drift_churn:.3f}, after drift: {post_drift_churn:.3f}")
