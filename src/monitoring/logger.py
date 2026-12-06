
import json
import logging

from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = PROJECT_ROOT / "logs"

HISTORY_FILE = LOG_DIR / "pipeline_history.jsonl"
APPLICATION_LOG_FILE = LOG_DIR / "pipeline.log"


def get_logger():

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("diabetes_pipeline")

    logger.setLevel(logging.INFO)

    # Avoid adding duplicate handlers
    if not logger.handlers:

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )

        file_handler = logging.FileHandler(
            APPLICATION_LOG_FILE,
            encoding="utf-8"
        )

        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()

        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger


def log_execution(summary):

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = get_logger()

    # Add a unique execution identifier
    history_record = {
        "execution_id": datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S%fZ"),
        **summary
    }

    # Append execution to historical JSONL file
    with open(
        HISTORY_FILE,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(history_record) + "\n"
        )

    # Write human-readable application log
    if summary["status"] == "SUCCESS":

        logger.info(
            "Pipeline completed successfully | Duration: %s seconds",
            summary["duration_seconds"]
        )

    else:

        logger.error(
            "Pipeline failed | Error: %s",
            summary.get("error")
        )

    return history_record
