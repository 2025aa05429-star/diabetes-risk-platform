
import json
import time
import traceback

from datetime import datetime, timezone
from pathlib import Path

from src.preprocessing.preprocess import preprocess_data
from src.eda.analyze import run_eda
from src.monitoring.logger import log_execution

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = PROJECT_ROOT / "logs"
PIPELINE_SUMMARY_PATH = LOG_DIR / "pipeline_summary.json"


def run_pipeline():

    start_time = time.perf_counter()

    execution_start = datetime.now(timezone.utc)

    status = "SUCCESS"
    error_message = None
    preprocessing_summary = None

    print("\n" + "=" * 55)
    print("DIABETES RISK PLATFORM - DATAOPS PIPELINE")
    print("=" * 55)

    print("Execution started:", execution_start.isoformat())

    try:

        # -------------------------------------
        # STEP 1: DATA PREPROCESSING
        # -------------------------------------

        print("\n[STEP 1/2] Starting preprocessing...")

        cleaned_df, transformed_df, preprocessing_summary = (
            preprocess_data()
        )

        print("[STEP 1/2] Preprocessing successful.")

        # -------------------------------------
        # STEP 2: EXPLORATORY DATA ANALYSIS
        # -------------------------------------

        print("\n[STEP 2/2] Starting EDA...")

        run_eda()

        print("[STEP 2/2] EDA successful.")

    except Exception as error:

        status = "FAILED"

        error_message = str(error)

        print("\nPIPELINE EXECUTION FAILED!")
        print("Error:", error_message)

        traceback.print_exc()

    finally:

        end_time = datetime.now(timezone.utc)

        execution_duration = round(
            time.perf_counter() - start_time,
            3
        )

        # -------------------------------------
        # STEP 3: EXECUTION SUMMARY
        # -------------------------------------

        LOG_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        summary = {
            "execution_start": execution_start.isoformat(),
            "execution_end": end_time.isoformat(),
            "duration_seconds": execution_duration,
            "status": status,
            "error": error_message,
            "preprocessing": preprocessing_summary
        }

        with open(
            PIPELINE_SUMMARY_PATH,
            "w"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        # Save execution to historical logs
        log_execution(summary)

        print("\n" + "=" * 55)
        print("PIPELINE EXECUTION SUMMARY")
        print("=" * 55)

        print(json.dumps(summary, indent=4))

        print("\nPipeline status:", status)
        print("Execution duration:", execution_duration, "seconds")
        print("=" * 55)

    return summary


if __name__ == "__main__":

    run_pipeline()
