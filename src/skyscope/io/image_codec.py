"""Unicode-safe raster image I/O for Windows and other platforms."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    """Read via Python's Unicode-aware file API, then decode bytes with OpenCV.

    ``cv2.imread(path)`` uses narrow path handling in some Windows/OpenCV builds and
    fails on Cyrillic or other non-ASCII directory names. Reading bytes with pathlib
    avoids that limitation while still keeping the decoded image in OpenCV.
    """
    source = Path(path)
    try:
        encoded = source.read_bytes()
    except OSError as exc:
        raise OSError(f"Cannot read image file {source}: {exc}") from exc
    if not encoded:
        raise OSError(f"Image file is empty: {source}")
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"OpenCV could not decode image file: {source}")
    return image


def write_image(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> None:
    """Encode with OpenCV and write using pathlib so Unicode output paths work."""
    destination = Path(path)
    extension = destination.suffix.lower()
    if not extension:
        raise ValueError(f"Image output needs a file extension: {destination}")
    success, encoded = cv2.imencode(extension, image, params or [])
    if not success:
        raise OSError(f"OpenCV could not encode image as {extension}: {destination}")
    try:
        destination.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise OSError(f"Cannot write image file {destination}: {exc}") from exc
