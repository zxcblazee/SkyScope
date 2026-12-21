import sys
from types import SimpleNamespace

import numpy as np

from skyscope.config import AppConfig
from skyscope.core.detector import ChangeDetector
from skyscope.pipeline import _config_signature


class _FakeCudaRuntime:
    @staticmethod
    def getDeviceCount():
        return 1

    @staticmethod
    def getDeviceProperties(_device):
        return {"name": b"test CUDA device"}


class _FakeMemoryPool:
    @staticmethod
    def free_all_blocks():
        pass


def _fake_cupy():
    return SimpleNamespace(
        cuda=SimpleNamespace(runtime=_FakeCudaRuntime),
        float32=np.float32,
        uint8=np.uint8,
        abs=np.abs,
        add=np.add,
        asarray=np.asarray,
        asnumpy=np.asarray,
        clip=np.clip,
        divide=np.divide,
        empty=np.empty,
        median=np.median,
        multiply=np.multiply,
        subtract=np.subtract,
        stack=np.stack,
        get_default_memory_pool=lambda: _FakeMemoryPool(),
    )


def test_auto_backend_falls_back_to_cpu_when_cupy_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)

    detector = ChangeDetector(AppConfig(compute_backend="auto"))

    assert detector.backend_name == "CPU"


def test_backend_selection_does_not_change_scan_compatibility():
    cpu = AppConfig(compute_backend="cpu")
    cuda = AppConfig(compute_backend="cuda")

    assert _config_signature(cpu) == _config_signature(cuda)


def test_cuda_backend_maps_match_cpu_maps_for_uint8_images(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy())
    rng = np.random.default_rng(4)
    history = tuple(rng.integers(0, 256, (32, 48), dtype=np.uint8) for _ in range(10))
    current = rng.integers(0, 256, (32, 48), dtype=np.uint8)
    config = AppConfig(compute_backend="cuda", tile_rows=8, cpu_workers=2)
    cpu_detector = ChangeDetector(AppConfig(compute_backend="cpu", tile_rows=8, cpu_workers=2))
    cuda_detector = ChangeDetector(config)
    z_scale = min(8.0, 255.0 / max(2.0 * config.z_threshold, 1.0))

    cpu_mask, cpu_z_map = cpu_detector._compute_cpu_maps(current, history, z_scale)
    cuda_mask, cuda_z_map = cuda_detector._cuda_backend.compute_maps(
        current,
        history,
        z_threshold=config.z_threshold,
        noise_floor=config.noise_floor,
        z_scale=z_scale,
    )

    assert cuda_detector.backend_name == "CUDA (test CUDA device)"
    assert np.array_equal(cuda_mask, cpu_mask)
    assert np.array_equal(cuda_z_map, cpu_z_map)
    cuda_detector.close()
