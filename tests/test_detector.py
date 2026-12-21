import numpy as np

from skyscope.config import AppConfig
from skyscope.core.detector import ChangeDetector


def test_median_mad_finds_an_elongated_track_and_a_strong_point():
    height, width = 64, 96
    background = np.full((height, width), 24, dtype=np.uint8)
    yy, xx = np.ogrid[:height, :width]
    for star_x, star_y in ((18, 16), (71, 21), (45, 52)):
        star = np.maximum(0, 90 - 12 * np.hypot(xx - star_x, yy - star_y))
        background = np.maximum(background, star.astype(np.uint8))

    history = [background.copy() for _ in range(10)]
    current = background.copy()
    current[30:33, 16:59] = 230
    current[9, 84] = 255

    detector = ChangeDetector(
        AppConfig(
            compute_backend="cpu",
            z_threshold=5.0,
            noise_floor=1.0,
            morphology_kernel=3,
            tile_rows=16,
            min_component_area=1,
        )
    )
    result = detector.detect(current, history)

    assert result.mask[31, 30] != 0
    assert result.mask[9, 84] != 0  # morphology preserves high-significance isolated pixels
    track = max(result.components, key=lambda item: item.area)
    assert track.width > track.height * 5
    assert track.area > 30
    assert track.max_z >= 5.0
