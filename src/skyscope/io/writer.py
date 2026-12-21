"""CSV report, compact previews, disputed-frame masks, and resumable output handling."""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from skyscope.core.classifier import ClassifiedComponent
from skyscope.io.image_codec import write_image
from skyscope.io.loader import Frame

LOGGER = logging.getLogger("skyscope")
_FRAME_FILE = re.compile(r"^frame_(\d+)_")


def _preview_uint8(image: np.ndarray, max_side: int) -> np.ndarray:
    """Create a bounded 8-bit view for previews without scaling a whole 4K frame."""
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        small = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image
    if small.dtype == np.uint8:
        return np.ascontiguousarray(small)
    values = np.asarray(small, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    low, high = np.percentile(finite, (1.0, 99.5))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = np.clip((values - low) * (255.0 / (high - low)), 0.0, 255.0)
    return scaled.astype(np.uint8)


class OutputWriter:
    """Own only SkyScope's output files; source images are never copied."""

    CSV_COLUMNS = ("frame", "timestamp", "class", "bbox", "score", "source")

    def __init__(
        self,
        output_dir: str | Path,
        *,
        preview_max_side: int = 1_024,
        resume: bool = False,
        csv_offset: int | None = None,
        last_completed_index: int = -1,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.preview_dir = self.output_dir / "previews"
        self.mask_dir = self.output_dir / "masks"
        self.csv_path = self.output_dir / "events.csv"
        self.preview_max_side = preview_max_side
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir.mkdir(parents=True, exist_ok=True)

        if resume:
            self._truncate_csv(csv_offset)
            self._remove_artifacts_after(last_completed_index)
            self._csv_file = self.csv_path.open("a", newline="", encoding="utf-8")
        else:
            self._remove_all_owned_previews()
            self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
            csv.writer(self._csv_file).writerow(self.CSV_COLUMNS)
            self._csv_file.flush()

        self._csv_writer = csv.writer(self._csv_file)

    def _truncate_csv(self, csv_offset: int | None) -> None:
        if not self.csv_path.exists():
            if csv_offset not in (None, 0):
                raise ValueError("checkpoint refers to a report that no longer exists")
            self.csv_path.write_text(",".join(self.CSV_COLUMNS) + "\n", encoding="utf-8")
            return
        if csv_offset is None:
            raise ValueError("checkpoint is missing its CSV byte offset")
        size = self.csv_path.stat().st_size
        if csv_offset < 0 or csv_offset > size:
            raise ValueError("checkpoint CSV offset is outside the report file")
        with self.csv_path.open("r+b") as stream:
            stream.truncate(csv_offset)

    def _remove_artifacts_after(self, last_completed_index: int) -> None:
        for folder in (self.preview_dir, self.mask_dir):
            for path in folder.glob("frame_*.png"):
                match = _FRAME_FILE.match(path.name)
                if match and int(match.group(1)) > last_completed_index:
                    path.unlink(missing_ok=True)

    def _remove_all_owned_previews(self) -> None:
        for folder in (self.preview_dir, self.mask_dir):
            for path in folder.glob("frame_*.png"):
                path.unlink(missing_ok=True)

    def write_frame(
        self,
        frame: Frame,
        events: Iterable[ClassifiedComponent],
        *,
        change_mask: np.ndarray | None = None,
    ) -> int:
        """Append event rows and preview crops; return the number of written events."""
        event_list = list(events)
        index = frame.ref.index
        for ordinal, event in enumerate(event_list, start=1):
            component = event.component
            bbox = f"{component.x},{component.y},{component.width},{component.height}"
            self._csv_writer.writerow(
                (
                    index,
                    frame.ref.timestamp,
                    event.category,
                    bbox,
                    f"{event.score:.3f}",
                    frame.ref.path,
                )
            )
            self._write_crop(frame, event, ordinal)

        if change_mask is not None and any(event.ambiguous for event in event_list):
            filename = self.mask_dir / f"frame_{index:08d}_changes.png"
            mask_image = np.asarray(change_mask, dtype=np.uint8) * np.uint8(255)
            try:
                write_image(filename, mask_image)
            except OSError as exc:
                LOGGER.warning("Could not write change mask %s: %s", filename, exc)
        return len(event_list)

    def _write_crop(self, frame: Frame, event: ClassifiedComponent, ordinal: int) -> None:
        component = event.component
        x, y, width, height = component.bbox
        margin = max(4, int(round(max(width, height) * 0.08)))
        left = max(0, x - margin)
        top = max(0, y - margin)
        right = min(frame.image.shape[1], x + width + margin)
        bottom = min(frame.image.shape[0], y + height + margin)
        crop = frame.image[top:bottom, left:right]
        preview = _preview_uint8(crop, self.preview_max_side)
        if preview.ndim == 2:
            preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        color = (50, 125, 46) if event.category == "bird" else (55, 64, 93)
        cv2.rectangle(preview, (0, 0), (preview.shape[1] - 1, preview.shape[0] - 1), color, 2)
        filename = self.preview_dir / (
            f"frame_{frame.ref.index:08d}_{event.category}_{ordinal:03d}.png"
        )
        try:
            write_image(filename, preview)
        except OSError as exc:
            LOGGER.warning("Could not write preview crop %s: %s", filename, exc)

    def flush(self) -> int:
        """Flush CSV buffers and return the byte offset for the next checkpoint."""
        self._csv_file.flush()
        return self._csv_file.tell()

    def close(self) -> None:
        if not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()

    def __enter__(self) -> OutputWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
