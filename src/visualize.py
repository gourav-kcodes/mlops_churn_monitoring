"""Plots for the monitoring report."""

import matplotlib.pyplot as plt
import pandas as pd

from src.data_generator import DRIFT_START_DAY
from src.drift import PSI_WATCH_THRESHOLD, PSI_ALERT_THRESHOLD

plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 10


def drift_over_time_plot(drift_df: pd.DataFrame, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    drift_start_window = (DRIFT_START_DAY - 1) // 10

    for feature, group in drift_df.groupby("feature"):
        group = group.sort_values("window")
        ax.plot(group["window"], group["psi"], marker="o", markersize=3, label=feature)

    ax.axhline(PSI_WATCH_THRESHOLD, color="orange", linestyle="--", linewidth=1, label="Watch threshold (0.1)")
    ax.axhline(PSI_ALERT_THRESHOLD, color="red", linestyle="--", linewidth=1, label="Alert threshold (0.25)")
    ax.axvline(
        drift_start_window, color="gray", linestyle=":", linewidth=1.5,
        label="Drift injected here (ground truth, not used by detector)",
    )

    ax.set_xlabel("Time window (10-day buckets)")
    ax.set_ylabel("PSI vs. training reference")
    ax.set_title("Input Drift (PSI) Over Time, By Feature")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def performance_over_time_plot(perf_df: pd.DataFrame, training_auc: float, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    drift_start_window = (DRIFT_START_DAY - 1) // 10

    perf_df = perf_df.sort_values("window")
    ax.plot(perf_df["window"], perf_df["auc"], marker="o", label="AUC (production)", color="#4c72b0")
    ax.plot(perf_df["window"], perf_df["f1"], marker="s", label="F1 (production)", color="#dd8452")

    ax.axhline(training_auc, color="#4c72b0", linestyle="--", linewidth=1, label="AUC at training time")
    ax.axvline(
        drift_start_window, color="gray", linestyle=":", linewidth=1.5,
        label="Drift injected here (ground truth, not used by detector)",
    )

    ax.set_xlabel("Time window (10-day buckets)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Performance Over Time (Using Delayed Ground-Truth Labels)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
