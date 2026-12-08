"""Structured logging: one JSON object per line on standard output.

Only the application's own log lines are JSON. Uvicorn's and MLflow's lines
are not, which is expected.
"""

import logging
import os

import structlog


def configure_logging() -> None:
    """Configure structlog; the level comes from the LOG_LEVEL variable."""
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO

    # Keeps third-party libraries (MLflow, Uvicorn) at the same level.
    logging.basicConfig(level=level)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,  # adds request_id
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        # PrintLoggerFactory writes to the current sys.stdout.
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )
