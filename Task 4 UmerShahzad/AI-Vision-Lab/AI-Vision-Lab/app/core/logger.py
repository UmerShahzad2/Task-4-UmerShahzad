"""Application-wide logging configuration.

Technical details (stack traces, low-level errors) are written to a
rotating log file for developers, while the UI only ever shows short,
friendly messages derived from the custom exception hierarchy.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from app.core.config import LOGS_DIR, ensure_runtime_directories

_LOGGER_NAME = "ai_vision_lab"
_CONFIGURED = False


def get_logger(name: str = _LOGGER_NAME) -> logging.Logger:
    """Return a configured logger. Safe to call repeatedly."""
    global _CONFIGURED
    logger = logging.getLogger(name)

    if not _CONFIGURED:
        ensure_runtime_directories()
        logger.setLevel(logging.DEBUG)

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        try:
            file_handler = RotatingFileHandler(
                LOGS_DIR / "ai_vision_lab.log",
                maxBytes=2_000_000,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            # Filesystem may be read-only in some deployment sandboxes -
            # fall back to console-only logging rather than crashing.
            pass

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.WARNING)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        logger.propagate = False
        _CONFIGURED = True

    return logger
