"""Robust frame differencing using a tiled median/MAD background."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from skyscope.config import AppConfig


@dataclass(frozen=True, slots=True)
class Component:
    """Measurements for one connected change region."""

    component_id: int
    x: int
    y: int
    width: int
    height: int
    area: int
    centroid_x: float
    centroid_y: float
    elongation: float
    mean_z: float
    max_z: float
    brightness: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


@dataclass(slots=True)
class DetectionResult:
    """Full change mask plus a bounded list of connected components."""

    mask: np.ndarray
    label_map: np.ndarray
    components: list[Component]


class ChangeDetector:
    """Find pixels that differ significantly from the prior robust background.

    Median and MAD are computed in horizontal tiles, so the detector does not create a
    10-frame float32 copy of a 4K image. A compact quantized z-map is retained for
    component scoring. Strong isolated points are restored after morphology so hot
    pixels and point-like artifacts remain classifiable.
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        size = self.config.morphology_kernel
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    def _process_tile(
        self,
        current: np.ndarray,
        history: tuple[np.ndarray, ...] | list[np.ndarray],
        y0: int,
        y1: int,
        mask: np.ndarray,
        z_map: np.ndarray,
        z_scale: float,
    ) -> None:
        tile_height = y1 - y0
        work = np.empty((len(history), tile_height, current.shape[1]), dtype=np.float32)
        for frame_slot, previous in enumerate(history):
            np.copyto(work[frame_slot], previous[y0:y1], casting="unsafe")

        background = np.median(work, axis=0, overwrite_input=True)
        np.subtract(work, background, out=work)
        np.abs(work, out=work)
        mad = np.median(work, axis=0, overwrite_input=True)
        np.multiply(mad, np.float32(1.4826), out=mad)
        np.add(mad, np.float32(self.config.noise_floor), out=mad)

        residual = np.empty_like(background)
        np.subtract(current[y0:y1], background, out=residual, casting="unsafe")
        np.abs(residual, out=residual)
        np.divide(residual, mad, out=residual)
        mask[y0:y1] = residual >= self.config.z_threshold
        np.multiply(residual, np.float32(z_scale), out=residual)
        np.clip(residual, 0.0, 255.0, out=residual)
        z_map[y0:y1] = residual

    def detect(
        self, current: np.ndarray, history: tuple[np.ndarray, ...] | list[np.ndarray]
    ) -> DetectionResult:
        """Return the thresholded mask and components for ``current``.

        ``history`` must contain only preceding frames with the same dimensions. It may
        contain fewer than the configured window for unit tests, but production scanning
        calls this only after the complete history window has been collected.
        """
        if current.ndim != 2 or current.size == 0:
            raise ValueError("current frame must be a non-empty grayscale image")
        if not history:
            raise ValueError("at least one previous frame is required")
        if any(previous.shape != current.shape for previous in history):
            raise ValueError("all frames must have the same dimensions")

        height, width = current.shape
        mask = np.zeros((height, width), dtype=np.uint8)
        # Preserve 1/8-z precision at ordinary thresholds while keeping the full-frame
        # score map at one byte per pixel. Scale down only for unusually high thresholds.
        z_scale = min(8.0, 255.0 / max(2.0 * self.config.z_threshold, 1.0))
        z_map = np.zeros((height, width), dtype=np.uint8)
        tile_ranges = [
            (y0, min(height, y0 + self.config.tile_rows))
            for y0 in range(0, height, self.config.tile_rows)
        ]

        def run_tile(bounds: tuple[int, int]) -> None:
            self._process_tile(
                current,
                history,
                bounds[0],
                bounds[1],
                mask,
                z_map,
                z_scale,
            )

        if self.config.cpu_workers > 1 and len(tile_ranges) > 1:
            with ThreadPoolExecutor(max_workers=self.config.cpu_workers) as pool:
                list(pool.map(run_tile, tile_ranges))
        else:
            for tile_range in tile_ranges:
                run_tile(tile_range)
        if self.config.morphology_kernel > 1:
            cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, dst=mask)
            strong_points = np.empty((height, width), dtype=np.bool_)
            np.greater_equal(
                z_map,
                self.config.z_threshold * 2.0 * z_scale,
                out=strong_points,
            )
            np.bitwise_or(mask, strong_points.view(np.uint8), out=mask)
            del strong_points

        label_type = cv2.CV_16U if cv2.countNonZero(mask) < 65_535 else cv2.CV_32S
        label_count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8, ltype=label_type
        )
        if label_count <= 1:
            return DetectionResult(mask=mask, label_map=labels, components=[])

        areas = stats[1:, cv2.CC_STAT_AREA]
        candidate_positions = np.flatnonzero(areas >= self.config.min_component_area)
        if candidate_positions.size > self.config.max_components:
            largest = np.argpartition(areas[candidate_positions], -self.config.max_components)[
                -self.config.max_components :
            ]
            candidate_positions = candidate_positions[largest]
        component_ids = (candidate_positions + 1).tolist()
        component_ids.sort(key=lambda item: int(stats[item, cv2.CC_STAT_AREA]), reverse=True)

        components: list[Component] = []
        for component_id in component_ids:
            x, y, box_width, box_height, area = (int(value) for value in stats[component_id])
            if box_width <= 0 or box_height <= 0:
                continue
            region_labels = labels[y : y + box_height, x : x + box_width]
            component_pixels = region_labels == component_id
            z_values = z_map[y : y + box_height, x : x + box_width][component_pixels]
            signal_values = current[y : y + box_height, x : x + box_width][component_pixels]
            if z_values.size == 0:
                continue
            elongation = max(box_width, box_height) / max(1, min(box_width, box_height))
            components.append(
                Component(
                    component_id=component_id,
                    x=x,
                    y=y,
                    width=box_width,
                    height=box_height,
                    area=area,
                    centroid_x=float(centroids[component_id, 0]),
                    centroid_y=float(centroids[component_id, 1]),
                    elongation=float(elongation),
                    mean_z=float(np.mean(z_values, dtype=np.float32) / z_scale),
                    max_z=float(np.max(z_values) / z_scale),
                    brightness=float(np.mean(signal_values, dtype=np.float64)),
                )
            )

        return DetectionResult(mask=mask, label_map=labels, components=components)
