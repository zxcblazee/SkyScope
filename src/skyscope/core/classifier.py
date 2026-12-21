"""Lightweight component classification and temporal position tracking."""

from __future__ import annotations

import math
import os
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from skyscope.config import AppConfig
from skyscope.core.detector import Component


@dataclass(frozen=True, slots=True)
class ClassifiedComponent:
    component: Component
    category: str
    confidence: float
    ambiguous: bool

    @property
    def score(self) -> float:
        """Robust z-score used as the event's numeric score."""
        return self.component.max_z


@dataclass(slots=True)
class _Track:
    track_id: int
    points: deque[tuple[int, float, float]]
    last_frame: int


class ObjectClassifier:
    """Classify change regions using shape, signal, repeat positions, and a hot map."""

    CATEGORIES = {"bird", "artifact", "hotpixel", "noise"}

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self._shape: tuple[int, int] | None = None
        self._hot_counts: np.ndarray | None = None
        self._tracks: list[_Track] = []
        self._next_track_id = 1

    @property
    def hot_counts(self) -> np.ndarray | None:
        """Per-pixel repeat counts; non-zero locations form the hot-pixel map."""
        return self._hot_counts

    def reset(self, shape: tuple[int, int]) -> None:
        self._shape = tuple(shape)
        self._hot_counts = np.zeros(shape, dtype=np.uint8)
        self._tracks.clear()
        self._next_track_id = 1

    def _ensure_shape(self, shape: tuple[int, int]) -> None:
        if self._shape != tuple(shape):
            self.reset(tuple(shape))

    def _expire_tracks(self, frame_index: int) -> None:
        oldest_allowed = frame_index - self.config.track_window
        self._tracks = [track for track in self._tracks if track.last_frame >= oldest_allowed]

    def _match_track(self, component: Component, frame_index: int, claimed: set[int]) -> _Track:
        best: _Track | None = None
        best_distance = self.config.track_radius_px
        for track in self._tracks:
            if (
                track.track_id in claimed
                or frame_index - track.last_frame > self.config.track_window
            ):
                continue
            _, old_x, old_y = track.points[-1]
            distance = math.hypot(component.centroid_x - old_x, component.centroid_y - old_y)
            if distance <= best_distance:
                best, best_distance = track, distance
        if best is None:
            best = _Track(
                track_id=self._next_track_id,
                points=deque(maxlen=self.config.track_window + 1),
                last_frame=frame_index,
            )
            self._next_track_id += 1
            self._tracks.append(best)
        best.points.append((frame_index, component.centroid_x, component.centroid_y))
        best.last_frame = frame_index
        claimed.add(best.track_id)
        return best

    @staticmethod
    def _movement(track: _Track) -> tuple[int, float]:
        if len(track.points) < 2:
            return len(track.points), 0.0
        first_frame, first_x, first_y = track.points[0]
        last_frame, last_x, last_y = track.points[-1]
        elapsed = max(1, last_frame - first_frame)
        displacement = math.hypot(last_x - first_x, last_y - first_y)
        return len(track.points), displacement / elapsed

    def _update_hot_map(
        self,
        component: Component,
        label_map: np.ndarray,
    ) -> bool:
        """Return whether a small component overlaps a previously repeated pixel."""
        if self._hot_counts is None or component.area > self.config.hotpixel_max_area:
            return False
        x, y, width, height = component.bbox
        roi_labels = label_map[y : y + height, x : x + width]
        pixels = roi_labels == component.component_id
        if not np.any(pixels):
            return False
        counts = self._hot_counts[y : y + height, x : x + width]
        previous = counts[pixels]
        known = bool(np.any(previous >= self.config.hotpixel_repeats - 1))
        counts[pixels] = np.minimum(previous.astype(np.uint16) + 1, 255).astype(np.uint8)
        return known

    def classify(
        self,
        components: list[Component],
        *,
        frame_index: int,
        label_map: np.ndarray,
    ) -> list[ClassifiedComponent]:
        """Classify one frame's components and update the temporal state."""
        self._ensure_shape(label_map.shape)
        self._expire_tracks(frame_index)
        claimed_tracks: set[int] = set()
        results: list[ClassifiedComponent] = []

        for component in components:
            track = self._match_track(component, frame_index, claimed_tracks)
            persistence, speed = self._movement(track)
            known_hot = self._update_hot_map(component, label_map)
            compact = component.elongation < self.config.bird_min_elongation
            moving_track = (
                persistence >= 2
                and speed >= 2.0
                and component.area >= max(3, self.config.bird_min_area // 2)
            )
            elongated_track = (
                component.elongation >= self.config.bird_min_elongation
                and component.area >= self.config.bird_min_area
            )

            if known_hot and compact:
                category = "hotpixel"
                confidence = 0.97
            elif elongated_track or moving_track:
                category = "bird"
                shape_strength = min(0.25, max(0.0, component.elongation - 1.0) * 0.035)
                motion_strength = 0.08 if moving_track else 0.0
                confidence = min(0.98, 0.68 + shape_strength + motion_strength)
            elif (
                component.area <= self.config.hotpixel_max_area
                and component.max_z >= self.config.z_threshold * 1.5
            ):
                category = "artifact"
                confidence = 0.62
            elif component.mean_z < self.config.z_threshold * 1.2 or component.area <= 3:
                category = "noise"
                confidence = 0.52
            else:
                category = "artifact"
                confidence = min(0.91, 0.62 + min(0.25, component.mean_z / 100.0))

            results.append(
                ClassifiedComponent(
                    component=component,
                    category=category,
                    confidence=confidence,
                    ambiguous=confidence < self.config.ambiguous_confidence,
                )
            )
        return results

    def state_dict(self) -> dict[str, Any]:
        """Small JSON-safe temporal state; pixel counts are saved separately."""
        return {
            "shape": list(self._shape) if self._shape is not None else None,
            "next_track_id": self._next_track_id,
            "tracks": [
                {
                    "track_id": track.track_id,
                    "last_frame": track.last_frame,
                    "points": [list(point) for point in track.points],
                }
                for track in self._tracks
            ],
        }

    def load_state_dict(self, values: dict[str, Any]) -> None:
        """Restore position tracks after validating their dimensions."""
        shape = values.get("shape")
        if shape is not None:
            self._ensure_shape(tuple(int(item) for item in shape))
        self._next_track_id = max(1, int(values.get("next_track_id", 1)))
        self._tracks.clear()
        for item in values.get("tracks", []):
            points: deque[tuple[int, float, float]] = deque(
                (
                    (int(point[0]), float(point[1]), float(point[2]))
                    for point in item.get("points", [])
                ),
                maxlen=self.config.track_window + 1,
            )
            if points:
                self._tracks.append(
                    _Track(
                        track_id=int(item["track_id"]),
                        points=points,
                        last_frame=int(item["last_frame"]),
                    )
                )

    def save_hot_map(self, path: str | Path) -> Path | None:
        """Atomically write the compact per-pixel repeat map for checkpoint recovery."""
        if self._hot_counts is None:
            return None
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            with temp_path.open("wb") as stream:
                np.savez_compressed(stream, hot_counts=self._hot_counts)
            os.replace(temp_path, destination)
        finally:
            temp_path.unlink(missing_ok=True)
        return destination

    def load_hot_map(self, path: str | Path) -> bool:
        """Load a checkpoint map; return False when it is missing or incompatible."""
        source = Path(path)
        if not source.is_file():
            return False
        try:
            with np.load(source, allow_pickle=False) as data:
                counts = data["hot_counts"]
            if counts.ndim != 2 or counts.dtype != np.uint8:
                return False
            if self._shape is not None and tuple(counts.shape) != self._shape:
                return False
            self._shape = tuple(counts.shape)
            self._hot_counts = np.array(counts, copy=True)
            return True
        except (OSError, ValueError, KeyError):
            return False
