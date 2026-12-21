"""Optional translation-only registration using OpenCV phase correlation."""

from __future__ import annotations

import math

import cv2
import numpy as np


class PhaseAligner:
    """Align a current frame to the latest aligned reference (disabled by default)."""

    def __init__(self, *, max_side: int = 512, min_response: float = 0.08) -> None:
        self.max_side = max_side
        self.min_response = min_response

    def align_to_reference(
        self,
        current: np.ndarray,
        reference: np.ndarray,
    ) -> tuple[np.ndarray, tuple[float, float], float]:
        """Return an aligned image, applied translation, and phase-correlation response.

        The measured shift is calculated at a reduced resolution, then scaled back to
        the full frame. Large or low-confidence shifts are ignored rather than risking
        a bad registration on a nearly blank sky.
        """
        if current.shape != reference.shape or current.ndim != 2:
            raise ValueError("alignment requires two grayscale images of equal dimensions")
        height, width = current.shape
        scale = min(1.0, self.max_side / max(height, width))
        small_size = (max(32, round(width * scale)), max(32, round(height * scale)))
        ref_small = cv2.resize(
            reference.astype(np.float32, copy=False), small_size, interpolation=cv2.INTER_AREA
        )
        cur_small = cv2.resize(
            current.astype(np.float32, copy=False), small_size, interpolation=cv2.INTER_AREA
        )
        ref_small -= np.mean(ref_small, dtype=np.float64)
        cur_small -= np.mean(cur_small, dtype=np.float64)
        window = cv2.createHanningWindow(small_size, cv2.CV_32F)
        (shift_x, shift_y), response = cv2.phaseCorrelate(ref_small, cur_small, window)
        response = float(response)
        if not math.isfinite(response) or response < self.min_response:
            return current, (0.0, 0.0), response

        full_x = float(shift_x * width / small_size[0])
        full_y = float(shift_y * height / small_size[1])
        if max(abs(full_x), abs(full_y)) > min(width, height) * 0.05:
            return current, (0.0, 0.0), response

        transform = np.asarray([[1.0, 0.0, -full_x], [0.0, 1.0, -full_y]], dtype=np.float32)
        aligned = cv2.warpAffine(
            current,
            transform,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return aligned, (-full_x, -full_y), response
