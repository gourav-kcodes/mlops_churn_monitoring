"""
Tests the windowing and aggregation logic in src/monitor.py directly on
small constructed DataFrames — the file-reading wrappers (load_joined_logs,
load_reference_data) are thin I/O and not worth testing in isolation; what
matters is whether the joining, windowing, and metric computation logic is
correct.
"""

from pathlib import Path

import pandas as pd

from src.monitor import performance_report_over_time, pooled_pre_post_comparison, WINDOW_SIZE_DAYS
from scripts.simulate_production_traffic import clear_stale_prediction_log, PREDICTION_LOG_PATH


def test_clear_stale_prediction_log_removes_existing_file(tmp_path, monkeypatch):
    """Regression test for a real bug: a stale log left over from a
    previous run silently doubled every count when a fresh simulation
    appended on top of it instead of starting clean."""
    fake_log_dir = tmp_path / "monitoring_logs"
    fake_log_dir.mkdir()
    fake_log_path = fake_log_dir / "predictions_log.csv"
    fake_log_path.write_text("some,stale,data\n1,2,3\n")

    monkeypatch.setattr("scripts.simulate_production_traffic.PREDICTION_LOG_PATH", fake_log_path)

    was_cleared = clear_stale_prediction_log()
    assert was_cleared is True
    assert not fake_log_path.exists()


def test_clear_stale_prediction_log_is_a_no_op_when_nothing_to_clear(tmp_path, monkeypatch):
    fake_log_path = tmp_path / "monitoring_logs" / "predictions_log.csv"  # deliberately never created
    monkeypatch.setattr("scripts.simulate_production_traffic.PREDICTION_LOG_PATH", fake_log_path)

    was_cleared = clear_stale_prediction_log()
    assert was_cleared is False


def _make_joined(n_days: int = 20, per_day: int = 5) -> pd.DataFrame:
    rows = []
    for day in range(1, n_days + 1):
        for i in range(per_day):
            # deliberately perfect predictions so accuracy/F1/AUC are unambiguous
            churn = 1 if i == 0 else 0
            rows.append({
                "day": day,
                "churn": churn,
                "predicted_label": churn,
                "predicted_probability": 0.9 if churn else 0.1,
            })
    return pd.DataFrame(rows).assign(window=lambda d: (d["day"] - 1) // WINDOW_SIZE_DAYS)


def test_performance_report_has_one_row_per_window():
    joined = _make_joined(n_days=20, per_day=5)
    report = performance_report_over_time(joined)
    assert len(report) == 2  # 20 days / 10-day windows = 2 windows
    assert set(report["window"]) == {0, 1}


def test_performance_report_perfect_predictions_score_perfectly():
    joined = _make_joined(n_days=10, per_day=5)
    report = performance_report_over_time(joined)
    row = report.iloc[0]
    assert row["accuracy"] == 1.0
    assert row["f1"] == 1.0
    assert row["auc"] == 1.0


def test_pooled_comparison_splits_correctly_on_drift_day():
    joined = _make_joined(n_days=20, per_day=5)
    pooled = pooled_pre_post_comparison(joined, drift_start_day=11)
    pre = pooled[pooled["period"] == "pre_drift"].iloc[0]
    post = pooled[pooled["period"] == "post_drift"].iloc[0]
    assert pre["n"] == 50   # days 1-10, 5 rows/day
    assert post["n"] == 50  # days 11-20, 5 rows/day


def test_pooled_comparison_actual_churn_rate_matches_construction():
    # exactly 1 in 5 rows per day is churn=1 by construction in _make_joined
    joined = _make_joined(n_days=20, per_day=5)
    pooled = pooled_pre_post_comparison(joined, drift_start_day=11)
    for _, row in pooled.iterrows():
        assert abs(row["actual_churn_rate"] - 0.2) < 1e-9
