"""Optional CuPy implementation of the full-resolution median/MAD stage.

This module does not import CuPy until a CUDA backend is requested. The CPU-only
installation therefore keeps working without CUDA or any GPU-related dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class CudaMedianMadBackend:
    """Run the detector's median/MAD map calculation on the first CUDA device."""

    def __init__(self) -> None:
        try:
            import cupy as cp
        except Exception as exc:
            raise RuntimeError(
                f"CuPy could not be loaded ({exc}); install SkyScope with the [gpu] extra"
            ) from exc

        try:
            device_count = int(cp.cuda.runtime.getDeviceCount())
            if device_count < 1:
                raise RuntimeError("CUDA found no compatible GPU")
            properties = cp.cuda.runtime.getDeviceProperties(0)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"CUDA could not initialize: {exc}") from exc

        self._cp = cp
        name = properties.get("name", "CUDA device")
        self.device_name = name.decode(errors="replace") if isinstance(name, bytes) else str(name)
        # Keep only frames currently in the CPU history window plus the current frame.
        # This avoids uploading the same nine historical images on every detection.
        self._device_frames: dict[int, tuple[np.ndarray, Any]] = {}

    def compute_maps(
        self,
        current: np.ndarray,
        history: tuple[np.ndarray, ...] | list[np.ndarray],
        *,
        z_threshold: float,
        noise_floor: float,
        z_scale: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return CPU uint8 mask and scaled z-map, matching the CPU detector."""
        cp = self._cp
        active_ids: set[int] = set()

        def get_device_frame(image: np.ndarray) -> Any:
            key = id(image)
            cached = self._device_frames.get(key)
            if cached is None or cached[0] is not image:
                cached = (image, cp.asarray(image))
                self._device_frames[key] = cached
            active_ids.add(key)
            return cached[1]

        device_history = [get_device_frame(image) for image in history]
        device_current = get_device_frame(current)
        self._device_frames = {
            key: value for key, value in self._device_frames.items() if key in active_ids
        }

        height, width = current.shape
        work = cp.empty((len(history), height, width), dtype=cp.float32)
        for slot, previous in enumerate(device_history):
            work[slot] = previous

        background = cp.median(work, axis=0, overwrite_input=True)
        cp.subtract(work, background, out=work)
        cp.abs(work, out=work)
        mad = cp.median(work, axis=0, overwrite_input=True)
        cp.multiply(mad, cp.float32(1.4826), out=mad)
        cp.add(mad, cp.float32(noise_floor), out=mad)

        residual = cp.empty((height, width), dtype=cp.float32)
        cp.subtract(device_current, background, out=residual)
        cp.abs(residual, out=residual)
        cp.divide(residual, mad, out=residual)
        mask = (residual >= z_threshold).astype(cp.uint8)
        z_map = cp.clip(residual * z_scale, 0.0, 255.0).astype(cp.uint8)
        return cp.asnumpy(mask), cp.asnumpy(z_map)

    def close(self) -> None:
        """Release cached device-frame references and reusable CuPy allocations."""
        self._device_frames.clear()
        self._cp.get_default_memory_pool().free_all_blocks()
