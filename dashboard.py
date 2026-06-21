"""
Interactive view over the monitoring report — lets you actually move the
"current window" slider and see exactly what a monitoring on-call engineer
would see at that point in time: which features are drifting, and how
performance compares to training, using only the labels that would have
actually arrived by that point.

Run with: streamlit run dashboard.py
(Run scripts/simulate_production_traffic.py and run_monitoring.py first to
generate the logs and report this dashboard reads.)
"""

import json

import pandas as pd
import streamlit as st

from src.monitor import load_joined_logs, load_reference_data, drift_report_over_time, performance_report_over_time
from src.drift import PSI_WATCH_THRESHOLD, PSI_ALERT_THRESHOLD
from src.data_generator import DRIFT_START_DAY

st.set_page_config(page_title="Churn Model Monitoring", layout="wide")


@st.cache_data
def load_data():
    joined = load_joined_logs()
    reference = load_reference_data()
    drift_df = drift_report_over_time(joined, reference)
    perf_df = performance_report_over_time(joined)
    with open("models/model_metadata.json") as f:
        metadata = json.load(f)
    return joined, drift_df, perf_df, metadata


try:
    joined, drift_df, perf_df, metadata = load_data()
except FileNotFoundError:
    st.error(
        "No monitoring logs found. Run the API, then "
        "`python -m scripts.simulate_production_traffic`, then `python run_monitoring.py` first."
    )
    st.stop()

st.title("Churn Model Monitoring Dashboard")
st.caption(
    "Reference period: training data. Drift was injected into the simulated production "
    f"stream starting day {DRIFT_START_DAY} (for demo purposes — a real dashboard wouldn't "
    "have this line)."
)

max_window = int(drift_df["window"].max())
selected_window = st.slider("Time window (10-day buckets)", 0, max_window, max_window)

window_drift = drift_df[drift_df["window"] == selected_window].sort_values("psi", ascending=False)
window_perf = perf_df[perf_df["window"] == selected_window].iloc[0]

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Input Drift — window {selected_window} (days {window_perf['day_range']})")
    n_alerts = (window_drift["status"] == "alert").sum()
    n_watch = (window_drift["status"] == "watch").sum()
    if n_alerts:
        st.error(f"{n_alerts} feature(s) at ALERT-level drift")
    elif n_watch:
        st.warning(f"{n_watch} feature(s) at WATCH-level drift")
    else:
        st.success("All features stable")

    st.dataframe(
        window_drift[["feature", "psi", "status"]].style.format({"psi": "{:.3f}"}),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"Watch threshold: {PSI_WATCH_THRESHOLD} · Alert threshold: {PSI_ALERT_THRESHOLD}")

with col2:
    st.subheader(f"Performance — window {selected_window}")
    training_auc = metadata["validation_metrics"]["auc"]
    auc_delta = window_perf["auc"] - training_auc if pd.notna(window_perf["auc"]) else None

    st.metric("AUC", f"{window_perf['auc']:.3f}" if pd.notna(window_perf["auc"]) else "n/a",
              delta=f"{auc_delta:+.3f} vs. training" if auc_delta is not None else None)
    st.metric("F1", f"{window_perf['f1']:.3f}")
    st.metric("Accuracy", f"{window_perf['accuracy']:.3f}")
    st.caption(
        "Performance metrics require true outcomes, which are only available with a delay "
        "in any real system — these reflect labels that have already arrived as of this window."
    )

st.subheader("Drift Over Time, All Features")
pivot = drift_df.pivot(index="window", columns="feature", values="psi")
st.line_chart(pivot)

st.subheader("Performance Over Time")
st.line_chart(perf_df.set_index("window")[["auc", "f1"]])
