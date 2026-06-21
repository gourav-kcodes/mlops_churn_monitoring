"""
Generates the full monitoring report from the logs left behind by
app/main.py and scripts/simulate_production_traffic.py: drift over time,
performance over time, and the figures for both.

Run after the API has served the simulated production traffic:
    python run_monitoring.py
"""

import json

from src.monitor import (
    load_joined_logs, load_reference_data, drift_report_over_time,
    performance_report_over_time, pooled_pre_post_comparison,
)
from src.visualize import drift_over_time_plot, performance_over_time_plot
from src.data_generator import DRIFT_START_DAY

RESULTS_DIR = "results"
FIGURES_DIR = "results/figures"


def main():
    joined = load_joined_logs()
    reference = load_reference_data()
    print(f"Loaded {len(joined)} scored-and-labeled requests across {joined['day'].max()} simulated days.")

    drift_df = drift_report_over_time(joined, reference)
    drift_df.to_csv(f"{RESULTS_DIR}/drift_over_time.csv", index=False)
    drift_over_time_plot(drift_df, f"{FIGURES_DIR}/drift_over_time.png")

    alerts = drift_df[drift_df["status"] == "alert"]
    first_alert_window = alerts["window"].min() if len(alerts) else None
    print(f"\nFirst window with an ALERT-level PSI: window {first_alert_window}"
          f" (day {first_alert_window * 10 + 1 if first_alert_window is not None else '-'})")
    if first_alert_window is not None:
        print(alerts[alerts["window"] == first_alert_window][["feature", "psi", "status"]].to_string(index=False))

    perf_df = performance_report_over_time(joined)
    perf_df.to_csv(f"{RESULTS_DIR}/performance_over_time.csv", index=False)

    with open("models/model_metadata.json") as f:
        training_auc = json.load(f)["validation_metrics"]["auc"]
    performance_over_time_plot(perf_df, training_auc, f"{FIGURES_DIR}/performance_over_time.png")

    print(f"\nTraining-time AUC: {training_auc:.3f}")
    print("Production AUC by window:")
    print(perf_df[["window", "day_range", "n", "accuracy", "f1", "auc"]].to_string(index=False))

    pooled = pooled_pre_post_comparison(joined, DRIFT_START_DAY)
    pooled.to_csv(f"{RESULTS_DIR}/pre_post_drift_summary.csv", index=False)
    print(f"\nPooled comparison (larger sample, less noisy than per-window view above):")
    print(pooled.to_string(index=False))

    print(f"\nDone. Results saved to {RESULTS_DIR}/, figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
