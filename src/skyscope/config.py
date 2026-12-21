"""Validated application settings with small JSON import/export helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Tunable scan parameters.

    Frames are stored in their original numeric precision where possible. The detector
    casts only small tiles to float32 when it calculates the robust background.
    """

    history_size: int = 10
    z_threshold: float = 6.0
    noise_floor: float = 2.0
    min_component_area: int = 1
    morphology_kernel: int = 3
    tile_rows: int = 64
    cpu_workers: int = 2
    compute_backend: str = "auto"
    max_components: int = 2_000
    align_frames: bool = False
    preview_max_side: int = 1_024
    hotpixel_repeats: int = 2
    hotpixel_max_area: int = 2
    track_window: int = 10
    track_radius_px: float = 48.0
    bird_min_area: int = 8
    bird_min_elongation: float = 2.4
    ambiguous_confidence: float = 0.58
    checkpoint_interval: int = 25

    def __post_init__(self) -> None:
        if self.history_size < 1:
            raise ValueError("history_size must be positive")
        if self.z_threshold <= 0 or self.noise_floor <= 0:
            raise ValueError("z_threshold and noise_floor must be positive")
        if self.min_component_area < 1 or self.max_components < 1:
            raise ValueError("component limits must be positive")
        if self.morphology_kernel < 1 or self.morphology_kernel % 2 == 0:
            raise ValueError("morphology_kernel must be a positive odd number")
        if self.tile_rows < 1 or self.preview_max_side < 1 or self.cpu_workers < 1:
            raise ValueError("tile_rows, cpu_workers, and preview_max_side must be positive")
        if self.compute_backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("compute_backend must be auto, cpu, or cuda")
        if self.hotpixel_repeats < 2 or self.hotpixel_max_area < 1:
            raise ValueError("invalid hot-pixel settings")
        if self.track_window < 1 or self.track_radius_px <= 0:
            raise ValueError("invalid track settings")
        if self.bird_min_area < 1 or self.bird_min_elongation <= 1:
            raise ValueError("invalid bird classification settings")
        if not 0.0 <= self.ambiguous_confidence <= 1.0:
            raise ValueError("ambiguous_confidence must be between zero and one")
        if self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy of the settings."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> AppConfig:
        """Build settings from JSON data, rejecting misspelled keys."""
        allowed = {item.name for item in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown configuration key(s): {', '.join(sorted(unknown))}")
        return cls(**values)


def save_config(config: AppConfig, path: str | Path) -> Path:
    """Write settings as readable UTF-8 JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a JSON settings file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("configuration file must contain a JSON object")
    return AppConfig.from_dict(data)
