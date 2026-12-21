"""Atomic JSON checkpoint persistence."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def load_checkpoint(path: str | Path) -> dict[str, Any] | None:
    """Read a checkpoint if one exists; malformed files are reported to the caller."""
    source = Path(path)
    if not source.is_file():
        return None
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("checkpoint must contain a JSON object")
    return data


def save_checkpoint(path: str | Path, values: dict[str, Any]) -> Path:
    """Write a checkpoint to a temporary file and atomically replace the old one."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(values, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)
    return destination
