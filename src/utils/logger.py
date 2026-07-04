"""Reusable logging helpers for the project."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path


DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
LOGS_DIR: Path = PROJECT_ROOT / "outputs" / "logs"
RUN_TIMESTAMP: str = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_LOG_PATH: Path = LOGS_DIR / f"run_{RUN_TIMESTAMP}.log"


def _has_console_handler(logger: logging.Logger) -> bool:
    """Return True when a logger already has a console handler."""
    return any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )


def _has_file_handler(logger: logging.Logger) -> bool:
    """Return True when a logger already has a file handler."""
    return any(isinstance(handler, logging.FileHandler) for handler in logger.handlers)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger.

    Args:
        name: Logger name, usually ``__name__``.

    Returns:
        A logger configured with a stream handler.
    """
    logger = logging.getLogger(name)
    formatter = logging.Formatter(DEFAULT_LOG_FORMAT)

    if not _has_console_handler(logger):
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    if not _has_file_handler(logger):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(RUN_LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
