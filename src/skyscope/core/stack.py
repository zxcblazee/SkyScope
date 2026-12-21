"""Bounded temporal frame storage."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator

from skyscope.io.loader import Frame


class FrameStack:
    """Keep at most ``window_size`` prior frames, never the full input sequence."""

    def __init__(self, window_size: int = 10) -> None:
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._frames: deque[Frame] = deque(maxlen=window_size)

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[Frame]:
        return iter(self._frames)

    @property
    def frames(self) -> tuple[Frame, ...]:
        """A shallow snapshot; the underlying image arrays are not copied."""
        return tuple(self._frames)

    @property
    def images(self) -> tuple:
        return tuple(frame.image for frame in self._frames)

    @property
    def ready(self) -> bool:
        return len(self._frames) == self.window_size

    def clear(self) -> None:
        self._frames.clear()

    def push(self, frame: Frame) -> bool:
        """Append a frame and return True when a dimension change reset the history."""
        shape_changed = bool(self._frames and self._frames[-1].image.shape != frame.image.shape)
        if shape_changed:
            self._frames.clear()
        self._frames.append(frame)
        return shape_changed

    def restore(self, frames: Iterable[Frame]) -> None:
        """Restore the last checkpoint's history, applying the usual shape checks."""
        self.clear()
        for frame in frames:
            self.push(frame)
