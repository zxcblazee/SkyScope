"""Lazy frame discovery and loading for common astronomical image formats.

Only one image plane is decoded at a time. FITS cubes and multi-page TIFFs are exposed
as a sequence of Frame objects instead of being materialized as a complete stack.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from skyscope.io.image_codec import read_image

LOGGER = logging.getLogger("skyscope")
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".fits", ".fit", ".fts"}
FITS_SUFFIXES = {".fits", ".fit", ".fts"}


@dataclass(frozen=True, slots=True)
class FrameRef:
    """A small, serializable address for one 2-D plane in an input source."""

    index: int
    path: str
    timestamp: str
    page_index: int | None = None
    hdu_index: int | None = None
    slice_index: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> FrameRef:
        return cls(
            index=int(values["index"]),
            path=str(values["path"]),
            timestamp=str(values["timestamp"]),
            page_index=(None if values.get("page_index") is None else int(values["page_index"])),
            hdu_index=(None if values.get("hdu_index") is None else int(values["hdu_index"])),
            slice_index=(None if values.get("slice_index") is None else int(values["slice_index"])),
        )


@dataclass(slots=True)
class Frame:
    """One grayscale frame and its input address."""

    ref: FrameRef
    image: np.ndarray


def _supported(path: Path) -> bool:
    name = path.name.lower()
    return path.suffix.lower() in SUPPORTED_SUFFIXES or name.endswith(
        (".fits.gz", ".fit.gz", ".fts.gz")
    )


def _excluded(path: Path, excluded: Sequence[Path]) -> bool:
    resolved = path.resolve(strict=False)
    for item in excluded:
        try:
            resolved.relative_to(item)
            return True
        except ValueError:
            continue
    return False


def discover_image_files(
    source: str | Path,
    *,
    exclude_paths: Sequence[str | Path] = (),
) -> Iterator[Path]:
    """Yield supported files in deterministic directory/file order.

    The list of decoded frames is never retained. Directory entries are sorted one
    directory at a time; this is stable across runs and avoids a second full path list.
    """
    root = Path(source).expanduser().resolve()
    excluded = tuple(Path(item).expanduser().resolve(strict=False) for item in exclude_paths)
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        if _supported(root) and not _excluded(root, excluded):
            yield root
        return
    if not root.is_dir():
        raise NotADirectoryError(root)

    for current, dirnames, filenames in os.walk(root):
        current_path = Path(current)
        dirnames[:] = sorted(
            name for name in dirnames if not _excluded(current_path / name, excluded)
        )
        for name in sorted(filenames):
            file_path = current_path / name
            if _supported(file_path) and not _excluded(file_path, excluded):
                yield file_path


def _relative_name(path: Path, root: Path) -> str:
    if root.is_dir():
        return path.relative_to(root).as_posix()
    return path.name


def _fallback_timestamp(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(timespec="milliseconds")


def _header_timestamp(value: object, fallback: str) -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    if not text:
        return fallback
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).isoformat(timespec="milliseconds")
    except ValueError:
        for pattern in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return (
                    datetime.strptime(text[:19], pattern)
                    .replace(tzinfo=UTC)
                    .isoformat(timespec="milliseconds")
                )
            except ValueError:
                pass
    return fallback


def _fits_memmap(path: Path) -> bool:
    return not path.name.lower().endswith((".fits.gz", ".fit.gz", ".fts.gz"))


def iter_frame_refs(
    source: str | Path,
    *,
    exclude_paths: Sequence[str | Path] = (),
) -> Iterator[FrameRef]:
    """Enumerate frame metadata without decoding image pixels."""
    root = Path(source).expanduser().resolve()
    index = 0
    for path in discover_image_files(root, exclude_paths=exclude_paths):
        fallback = _fallback_timestamp(path)
        suffix = path.suffix.lower()
        try:
            if suffix in {".tif", ".tiff"}:
                import tifffile

                with tifffile.TiffFile(path) as tif:
                    for page_index, page in enumerate(tif.pages):
                        page_time = fallback
                        try:
                            page_time = _header_timestamp(page.tags.get("DateTime").value, fallback)
                        except (AttributeError, KeyError, TypeError):
                            pass
                        yield FrameRef(
                            index=index,
                            path=_relative_name(path, root),
                            timestamp=page_time,
                            page_index=page_index,
                        )
                        index += 1
            elif suffix in FITS_SUFFIXES or path.name.lower().endswith(
                (".fits.gz", ".fit.gz", ".fts.gz")
            ):
                from astropy.io import fits

                with fits.open(
                    path,
                    memmap=_fits_memmap(path),
                    lazy_load_hdus=True,
                    do_not_scale_image_data=True,
                ) as hdus:
                    for hdu_index, hdu in enumerate(hdus):
                        if not getattr(hdu, "is_image", False):
                            continue
                        data = hdu.data
                        if data is None or data.ndim < 2:
                            continue
                        shape = tuple(int(size) for size in data.shape)
                        planes = math.prod(shape[:-2]) if len(shape) > 2 else 1
                        timestamp = _header_timestamp(hdu.header.get("DATE-OBS"), fallback)
                        for slice_index in range(planes):
                            yield FrameRef(
                                index=index,
                                path=_relative_name(path, root),
                                timestamp=timestamp,
                                hdu_index=hdu_index,
                                slice_index=(slice_index if len(shape) > 2 else None),
                            )
                            index += 1
            else:
                yield FrameRef(
                    index=index,
                    path=_relative_name(path, root),
                    timestamp=fallback,
                )
                index += 1
        except Exception:
            LOGGER.exception("Could not inspect image source: %s", path)


def _resolve_ref_path(ref: FrameRef, source: str | Path) -> Path:
    root = Path(source).expanduser().resolve()
    if root.is_file():
        return root
    return root / Path(ref.path)


def _to_grayscale(image: np.ndarray, path: Path) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[-1] in (3, 4):
            if array.dtype not in (np.uint8, np.uint16, np.float32):
                array = array.astype(np.float32)
            code = cv2.COLOR_BGRA2GRAY if array.shape[-1] == 4 else cv2.COLOR_BGR2GRAY
            array = cv2.cvtColor(array, code)
        elif array.shape[0] in (3, 4):
            channels = array[:3].astype(np.float32, copy=False)
            array = np.mean(channels, axis=0, dtype=np.float32)
        else:
            raise ValueError(f"expected a grayscale or RGB image, got shape {array.shape}")
    elif array.ndim != 2:
        raise ValueError(f"expected a 2-D image plane, got shape {array.shape}")

    if array.size == 0:
        raise ValueError("empty image")
    if array.dtype == np.bool_:
        array = array.astype(np.uint8)
    elif array.dtype in (np.uint8, np.uint16, np.int16):
        pass
    elif array.dtype.kind == "f":
        array = array.astype(np.float32, copy=False)
        if not np.isfinite(array).all():
            array = np.nan_to_num(array, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        array = array.astype(np.float32)

    array = np.ascontiguousarray(array)
    if array.ndim != 2:
        raise ValueError(f"grayscale conversion failed for {path}")
    return array


def load_frame(ref: FrameRef, source: str | Path) -> Frame:
    """Decode one referenced image plane into a contiguous grayscale ndarray."""
    path = _resolve_ref_path(ref, source)
    if ref.page_index is not None:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            pixels = tif.pages[ref.page_index].asarray()
    elif ref.hdu_index is not None:
        from astropy.io import fits

        with fits.open(
            path,
            memmap=_fits_memmap(path),
            lazy_load_hdus=True,
            do_not_scale_image_data=True,
        ) as hdus:
            hdu = hdus[ref.hdu_index]
            data = hdu.data
            if data is None:
                raise ValueError(f"FITS HDU {ref.hdu_index} has no image data")
            if ref.slice_index is None:
                pixels = data
            else:
                prefix_shape = data.shape[:-2]
                prefix = np.unravel_index(ref.slice_index, prefix_shape)
                pixels = data[prefix]
            bscale = float(hdu.header.get("BSCALE", 1.0))
            bzero = float(hdu.header.get("BZERO", 0.0))
            raw = np.asarray(pixels)
            if raw.dtype == np.int16 and bscale == 1.0 and bzero == 32768.0:
                pixels = (raw.astype(np.int32) + 32768).astype(np.uint16)
            elif bscale != 1.0 or bzero != 0.0:
                pixels = raw.astype(np.float32) * bscale + bzero
    else:
        pixels = read_image(path, cv2.IMREAD_UNCHANGED)

    try:
        image = _to_grayscale(pixels, path)
    except Exception as exc:
        raise ValueError(f"invalid image plane in {path}: {exc}") from exc
    return Frame(ref=ref, image=image)


def iter_frames(
    source: str | Path,
    *,
    start_index: int = 0,
    exclude_paths: Sequence[str | Path] = (),
) -> Iterator[Frame]:
    """Yield decoded frames one at a time, optionally skipping committed frame indices."""
    skipped = 0
    for ref in iter_frame_refs(source, exclude_paths=exclude_paths):
        if ref.index < start_index:
            continue
        try:
            yield load_frame(ref, source)
        except Exception as exc:
            skipped += 1
            if skipped <= 5:
                LOGGER.warning("Skipping unreadable frame %s (%s): %s", ref.index, ref.path, exc)
            elif skipped % 1_000 == 0:
                LOGGER.warning("Skipped %d unreadable frames so far", skipped)
    if skipped > 5:
        LOGGER.warning("Skipped %d unreadable frames in total", skipped)


def count_frames(source: str | Path, *, exclude_paths: Sequence[str | Path] = ()) -> int:
    """Count image planes from headers only; no raster is loaded into memory."""
    return sum(1 for _ in iter_frame_refs(source, exclude_paths=exclude_paths))


def source_signature(source: str | Path, *, exclude_paths: Sequence[str | Path] = ()) -> str:
    """Hash relative names, sizes, and mtimes to invalidate stale checkpoints cheaply."""
    root = Path(source).expanduser().resolve()
    digest = hashlib.sha256()
    digest.update(os.fspath(root).encode("utf-8", errors="surrogatepass"))
    count = 0
    for path in discover_image_files(root, exclude_paths=exclude_paths):
        stat = path.stat()
        relative = _relative_name(path, root)
        digest.update(relative.encode("utf-8", errors="surrogatepass"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b":")
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\n")
        count += 1
    if count == 0:
        raise ValueError(f"no supported images found under {root}")
    return digest.hexdigest()
