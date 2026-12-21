"""Rotating on-disk application logging."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(path: str | Path, *, level: int = logging.INFO) -> logging.Logger:
    """Configure the shared logger once per output location."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("skyscope")
    logger.setLevel(level)
    logger.propagate = False

    resolved = destination.resolve()
    for existing in list(logger.handlers):
        if (
            isinstance(existing, RotatingFileHandler)
            and Path(existing.baseFilename).resolve() != resolved
        ):
            logger.removeHandler(existing)
            existing.close()
    if not any(
        isinstance(handler, RotatingFileHandler)
        and Path(handler.baseFilename).resolve() == resolved
        for handler in logger.handlers
    ):
        handler = RotatingFileHandler(
            destination,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)

    if sys.stderr is not None and not any(
        getattr(handler, "_skyscope_console", False) for handler in logger.handlers
    ):
        console = logging.StreamHandler(sys.stderr)
        console._skyscope_console = True  # type: ignore[attr-defined]
        console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(console)
    return logger
