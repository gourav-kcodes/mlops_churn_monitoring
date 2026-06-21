"""
Replays 120 simulated days of customer scoring against the *actual running*
API over real HTTP — not by calling the model directly in-process — so the
logging path being tested is the exact one a real deployment would use.

True outcomes are written to a separate "ground truth" log, completely
disconnected from what gets sent to the API, mirroring how outcome labels
genuinely aren't known at prediction time in production and only become
available later (here: LABEL_DELAY_DAYS after scoring, per the data
generator).

Run with the API already up at the given --url:
    python -m scripts.simulate_production_traffic
"""

import argparse
from pathlib import Path

import requests

from src.data_generator import generate_production_stream

PREDICTION_LOG_PATH = Path("monitoring_logs") / "predictions_log.csv"
GROUND_TRUTH_LOG_PATH = Path("monitoring_logs") / "ground_truth_log.csv"


def clear_stale_prediction_log() -> bool:
    """The API's own log is append-only by design (a real server shouldn't
    silently truncate its own logs), so a script intentionally replaying a
    full simulation from day 1 needs to clear it itself first — otherwise a
    second run silently doubles up on top of whatever was logged before it.
    Returns True if a stale log was found and removed."""
    if PREDICTION_LOG_PATH.exists():
        PREDICTION_LOG_PATH.unlink()
        return True
    return False


def main(base_url: str, n_days: int, customers_per_day: int):
    if clear_stale_prediction_log():
        print(f"Cleared existing {PREDICTION_LOG_PATH} before this run.")

    stream = generate_production_stream(n_days=n_days, customers_per_day=customers_per_day)
    stream = stream.reset_index(drop=True)
    stream["customer_id"] = [f"day{row.day}_cust{i}" for i, row in stream.iterrows()]

    session = requests.Session()
    sent, failed = 0, 0

    for _, row in stream.iterrows():
        payload = {
            "tenure_months": row["tenure_months"],
            "contract_type": row["contract_type"],
            "monthly_charges": row["monthly_charges"],
            "total_charges": row["total_charges"],
            "num_support_tickets": int(row["num_support_tickets"]),
            "has_addon": int(row["has_addon"]),
            "avg_usage_hours": row["avg_usage_hours"],
            "payment_delay_days": row["payment_delay_days"],
            "customer_id": row["customer_id"],
            "day": int(row["day"]),
        }
        try:
            response = session.post(f"{base_url}/predict", json=payload, timeout=5)
            response.raise_for_status()
            sent += 1
        except requests.RequestException as e:
            failed += 1
            if failed <= 3:
                print(f"Request failed for {row['customer_id']}: {e}")

        if sent % 1000 == 0 and sent > 0:
            print(f"  ...{sent} requests sent")

    print(f"\nDone: {sent} requests sent successfully, {failed} failed.")

    ground_truth = stream[["customer_id", "day", "drift_active", "label_available_day", "churn", "true_churn_prob"]]
    GROUND_TRUTH_LOG_PATH.parent.mkdir(exist_ok=True)
    ground_truth.to_csv(GROUND_TRUTH_LOG_PATH, index=False)
    print(f"Ground truth log saved to {GROUND_TRUTH_LOG_PATH} ({len(ground_truth)} rows).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n-days", type=int, default=120)
    parser.add_argument("--customers-per-day", type=int, default=40)
    args = parser.parse_args()
    main(args.url, args.n_days, args.customers_per_day)
