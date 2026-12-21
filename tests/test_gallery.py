import numpy as np
import pytest

from skyscope.core.classifier import ObjectClassifier
from skyscope.gui.gallery_data import (
    CATEGORY_LABELS,
    discover_gallery_photos,
    export_gallery_photos,
    parse_gallery_photo,
)
from skyscope.io.image_codec import write_image


def test_gallery_categories_follow_the_classifier():
    assert set(CATEGORY_LABELS) == ObjectClassifier.CATEGORIES


def test_gallery_discovers_only_generated_category_crops(tmp_path):
    previews = tmp_path / "previews"
    previews.mkdir()
    image = np.full((8, 12), 40, dtype=np.uint8)
    write_image(previews / "frame_00000012_bird_001.png", image)
    write_image(previews / "frame_00000015_hotpixel_002.png", image)
    write_image(previews / "frame_00000016_unclassified_001.png", image)
    write_image(previews / "frame_00000017_changes.png", image)

    photos = discover_gallery_photos(previews)

    assert [(photo.frame_index, photo.category) for photo in photos] == [
        (15, "hotpixel"),
        (12, "bird"),
    ]
    assert parse_gallery_photo(previews / "frame_00000017_changes.png") is None


def test_export_copies_only_preview_crops_into_category_folders(tmp_path):
    previews = tmp_path / "previews"
    previews.mkdir()
    image = np.full((8, 12), 40, dtype=np.uint8)
    bird_preview = previews / "frame_00000012_bird_001.png"
    noise_preview = previews / "frame_00000013_noise_001.png"
    write_image(bird_preview, image)
    write_image(noise_preview, image)
    source_image = tmp_path / "original.png"
    write_image(source_image, image)
    photos = discover_gallery_photos(previews)

    copied = export_gallery_photos(photos, tmp_path / "export", preview_root=previews)

    assert copied == 2
    assert (tmp_path / "export" / "Птицы" / bird_preview.name).is_file()
    assert (tmp_path / "export" / "Шум" / noise_preview.name).is_file()
    assert source_image.is_file()
    assert not (tmp_path / "export" / source_image.name).exists()
    assert bird_preview.is_file()


def test_export_can_limit_to_one_category_and_rejects_gallery_subfolders(tmp_path):
    previews = tmp_path / "previews"
    previews.mkdir()
    image = np.full((8, 12), 40, dtype=np.uint8)
    bird_preview = previews / "frame_00000012_bird_001.png"
    write_image(bird_preview, image)
    write_image(previews / "frame_00000013_noise_001.png", image)
    photos = discover_gallery_photos(previews)

    copied = export_gallery_photos(
        photos,
        tmp_path / "bird-export",
        preview_root=previews,
        category="bird",
    )

    assert copied == 1
    assert (tmp_path / "bird-export" / "Птицы" / bird_preview.name).is_file()
    assert not (tmp_path / "bird-export" / "Шум").exists()
    with pytest.raises(ValueError, match="вне каталога previews"):
        export_gallery_photos(
            photos,
            previews / "export",
            preview_root=previews,
        )
