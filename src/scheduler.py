
import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger

from src.pipeline import run_pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("pipeline_scheduler")


def scheduled_pipeline():

    logger.info("Scheduled pipeline execution started.")

    try:
        summary = run_pipeline()

        logger.info(
            "Scheduled execution finished. Status: %s",
            summary["status"]
        )

    except Exception:
        logger.exception("Unexpected scheduler execution error.")


def start_scheduler():

    scheduler = BlockingScheduler()

    scheduler.add_job(
        scheduled_pipeline,
        trigger=IntervalTrigger(minutes=2),
        id="diabetes_pipeline",
        name="Diabetes DataOps Pipeline",
        max_instances=1,
        coalesce=True,
        next_run_time=None
    )

    logger.info(
        "Scheduler started. Pipeline interval: 2 minutes."
    )

    # Execute once immediately
    scheduled_pipeline()

    try:
        scheduler.start()

    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")

        scheduler.shutdown(wait=False)


if __name__ == "__main__":
    start_scheduler()
