import numpy as np

from skyscope.config import AppConfig
from skyscope.core.classifier import ObjectClassifier
from skyscope.core.detector import Component


def make_component(
    component_id: int,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    area: int,
    elongation: float,
    mean_z: float = 9.0,
    max_z: float = 20.0,
) -> Component:
    return Component(
        component_id=component_id,
        x=x,
        y=y,
        width=width,
        height=height,
        area=area,
        centroid_x=x + width / 2,
        centroid_y=y + height / 2,
        elongation=elongation,
        mean_z=mean_z,
        max_z=max_z,
        brightness=120.0,
    )


def test_repeated_point_is_promoted_to_hotpixel():
    config = AppConfig(z_threshold=6.0, noise_floor=1.0, hotpixel_repeats=2)
    classifier = ObjectClassifier(config)
    point = make_component(1, x=7, y=8, width=1, height=1, area=1, elongation=1.0, max_z=30.0)

    labels = np.zeros((20, 20), dtype=np.int32)
    labels[8, 7] = 1
    first = classifier.classify([point], frame_index=10, label_map=labels)
    second = classifier.classify([point], frame_index=11, label_map=labels)

    assert first[0].category == "artifact"
    assert second[0].category == "hotpixel"
    assert classifier.hot_counts[8, 7] == 2


def test_elongated_component_is_classified_as_bird():
    classifier = ObjectClassifier(AppConfig(bird_min_area=8, bird_min_elongation=2.4))
    track = make_component(
        1,
        x=5,
        y=9,
        width=35,
        height=2,
        area=58,
        elongation=17.5,
        mean_z=12.0,
        max_z=22.0,
    )
    labels = np.zeros((30, 50), dtype=np.int32)
    labels[9:11, 5:40] = 1

    result = classifier.classify([track], frame_index=1, label_map=labels)

    assert result[0].category == "bird"
    assert result[0].confidence >= 0.68
