"""Pure data helpers for discovering and exporting generated gallery crops."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

CATEGORY_LABELS = {
    "bird": "Птицы",
    "artifact": "Артефакты",
    "hotpixel": "Горячие пиксели",
    "noise": "Шум",
}
CATEGORY_FOLDERS = {
    "bird": "Птицы",
    "artifact": "Артефакты",
    "hotpixel": "Горячие пиксели",
    "noise": "Шум",
}
_CATEGORY_ORDER = {name: index for index, name in enumerate(CATEGORY_LABELS)}
_PREVIEW_NAME = re.compile(r"^frame_(\d+)_([a-z]+)_(\d+)\.png$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class GalleryPhoto:
    """Metadata for one generated preview crop, never an original source frame."""

    path: Path
    frame_index: int
    category: str
    ordinal: int


def parse_gallery_photo(path: str | Path) -> GalleryPhoto | None:
    """Parse a preview filename into its frame/category metadata."""
    image_path = Path(path)
    match = _PREVIEW_NAME.fullmatch(image_path.name)
    if match is None:
        return None
    category = match.group(2).lower()
    if category not in CATEGORY_LABELS:
        return None
    return GalleryPhoto(
        path=image_path,
        frame_index=int(match.group(1)),
        category=category,
        ordinal=int(match.group(3)),
    )


def _photo_sort_key(photo: GalleryPhoto) -> tuple[int, int, int]:
    return (
        -photo.frame_index,
        _CATEGORY_ORDER[photo.category],
        photo.ordinal,
    )


def discover_gallery_photos(preview_dir: str | Path) -> list[GalleryPhoto]:
    """List generated crops only; original frame files are never added to the gallery."""
    folder = Path(preview_dir)
    if not folder.is_dir():
        return []
    photos = [
        photo
        for path in folder.glob("frame_*.png")
        if (photo := parse_gallery_photo(path)) is not None
    ]
    return sorted(photos, key=_photo_sort_key)


def export_gallery_photos(
    photos: Iterable[GalleryPhoto],
    destination: str | Path,
    *,
    preview_root: str | Path,
    category: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Copy generated preview crops into Russian-named category folders.

    Only PNG crops located below ``preview_root`` are eligible; raw source frames are
    deliberately not copied. An export directory inside the gallery source is rejected
    to avoid feeding exports back into the gallery.
    """
    root = Path(preview_root).expanduser().resolve()
    target = Path(destination).expanduser().resolve()
    if category is not None and category not in CATEGORY_FOLDERS:
        raise ValueError(f"unknown gallery category: {category}")
    if target == root or root in target.parents:
        raise ValueError("Выберите папку экспорта вне каталога previews.")

    selected = [photo for photo in photos if category is None or photo.category == category]
    total = len(selected)
    copied = 0
    for index, photo in enumerate(selected, start=1):
        source = photo.path.expanduser().resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError("Экспортировать можно только созданные превью из галереи.") from exc
        if not source.is_file():
            continue
        folder = target / CATEGORY_FOLDERS[photo.category]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, folder / source.name)
        copied += 1
        if on_progress is not None and (index % 25 == 0 or index == total):
            on_progress(index, total)
    return copied
