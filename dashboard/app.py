
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EDA_DIR = PROCESSED_DIR / "eda"
LOG_DIR = PROJECT_ROOT / "logs"

SUMMARY_FILE = LOG_DIR / "pipeline_summary.json"
HISTORY_FILE = LOG_DIR / "pipeline_history.jsonl"
LOG_FILE = LOG_DIR / "pipeline.log"


st.set_page_config(
    page_title="Diabetes Risk Platform | Monitoring",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_json_file(file_path):
    if not file_path.exists():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return None


def load_execution_history():
    records = []

    if not HISTORY_FILE.exists():
        return records

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except OSError:
        return []

    return records


def load_recent_logs(number_of_lines=30):
    if not LOG_FILE.exists():
        return "No log file found."

    try:
        with open(LOG_FILE, "r", encoding="utf-8") as file:
            lines = file.readlines()

        return "".join(lines[-number_of_lines:])
    except OSError:
        return "Unable to read the log file."


# --------------------------------------------------
# Dashboard header
# --------------------------------------------------

st.title("📊 Diabetes Risk Platform")
st.subheader("DataOps Pipeline Monitoring")

st.caption(
    "Monitor data preprocessing, exploratory analysis, "
    "pipeline execution history and system logs."
)

if st.button("🔄 Refresh Dashboard"):
    st.rerun()


# --------------------------------------------------
# Load latest execution data
# --------------------------------------------------

summary = load_json_file(SUMMARY_FILE)
history = load_execution_history()

if not summary:
    st.warning(
        "Pipeline summary not found. Run the pipeline first "
        "using: python -m src.pipeline"
    )
    st.stop()


# --------------------------------------------------
# Pipeline status
# --------------------------------------------------

st.header("Pipeline Overview")

status = summary.get("status", "UNKNOWN")
duration = summary.get("duration_seconds", 0)

if status == "SUCCESS":
    st.success("Latest pipeline execution: SUCCESS")
elif status == "FAILED":
    st.error("Latest pipeline execution: FAILED")
else:
    st.warning(f"Pipeline status: {status}")


col1, col2, col3, col4 = st.columns(4)

preprocessing = summary.get("preprocessing", {})

with col1:
    st.metric("Execution Status", status)

with col2:
    st.metric("Execution Duration", f"{duration:.2f} sec")

with col3:
    st.metric(
        "Original Records",
        f"{preprocessing.get('original_records', 0):,}"
    )

with col4:
    st.metric(
        "Cleaned Records",
        f"{preprocessing.get('records_after_cleaning', 0):,}"
    )


# --------------------------------------------------
# Preprocessing metrics
# --------------------------------------------------

st.divider()
st.header("Data Preprocessing")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Duplicates Removed",
        f"{preprocessing.get('duplicate_records_removed', 0):,}"
    )

with col2:
    st.metric(
        "Missing Values Before",
        preprocessing.get("missing_values_before_imputation", 0)
    )

with col3:
    st.metric(
        "Missing Values After",
        preprocessing.get("missing_values_after_imputation", 0)
    )

with col4:
    st.metric(
        "Transformed Columns",
        preprocessing.get("transformed_columns", 0)
    )


# --------------------------------------------------
# Execution history
# --------------------------------------------------

st.divider()
st.header("Execution History")

if history:
    history_df = pd.DataFrame(history)

    display_columns = [
        column for column in [
            "execution_id",
            "execution_start",
            "duration_seconds",
            "status",
            "error"
        ]
        if column in history_df.columns
    ]

    if "execution_start" in history_df.columns:
        history_df = history_df.sort_values(
            "execution_start",
            ascending=False
        )

    st.dataframe(
        history_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    successful_runs = sum(
        1 for record in history
        if record.get("status") == "SUCCESS"
    )

    failed_runs = sum(
        1 for record in history
        if record.get("status") == "FAILED"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Executions", len(history))

    with col2:
        st.metric("Successful Executions", successful_runs)

    with col3:
        st.metric("Failed Executions", failed_runs)

else:
    st.info("No execution history available yet.")


# --------------------------------------------------
# EDA visualisations
# --------------------------------------------------

st.divider()
st.header("Exploratory Data Analysis")

charts = [
    ("Numerical Distributions", "numerical_distributions.png"),
    ("Numerical Boxplots", "numerical_boxplots.png"),
    ("Categorical Distributions", "categorical_distributions.png"),
    ("Correlation Heatmap", "correlation_heatmap.png"),
    ("Diabetes Bivariate Analysis", "diabetes_bivariate_analysis.png"),
    ("Categorical Diabetes Analysis", "categorical_diabetes_analysis.png"),
]

for index in range(0, len(charts), 2):
    col1, col2 = st.columns(2)

    for column, chart in zip(
        [col1, col2],
        charts[index:index + 2]
    ):
        title, filename = chart
        chart_path = EDA_DIR / filename

        with column:
            st.subheader(title)

            if chart_path.exists():
                st.image(
                    str(chart_path),
                    use_container_width=True
                )
            else:
                st.warning(f"Chart not found: {filename}")


# --------------------------------------------------
# Error information
# --------------------------------------------------

if summary.get("error"):
    st.divider()
    st.error(f"Pipeline error: {summary['error']}")


# --------------------------------------------------
# System logs
# --------------------------------------------------

st.divider()
st.header("Recent Pipeline Logs")

with st.expander("View latest log entries"):
    st.code(load_recent_logs(), language="text")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()
st.caption("Diabetes Risk Platform | DataOps Monitoring Dashboard")
