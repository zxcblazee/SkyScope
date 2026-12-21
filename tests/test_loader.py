import cv2
import numpy as np
import tifffile
from astropy.io import fits

from skyscope.io.image_codec import write_image
from skyscope.io.loader import count_frames, iter_frames


def test_png_loads_from_unicode_path_without_cv2_imread(tmp_path, monkeypatch):
    source = tmp_path / "Практика" / "НИИ" / "2025-09-11"
    source.mkdir(parents=True)
    expected = np.arange(12 * 16, dtype=np.uint16).reshape(12, 16)
    write_image(source / "кадр.png", expected)

    def reject_imread(*_args, **_kwargs):
        raise AssertionError("Unicode-path raster reads must not use cv2.imread")

    monkeypatch.setattr(cv2, "imread", reject_imread)

    frames = list(iter_frames(source))

    assert len(frames) == 1
    assert np.array_equal(frames[0].image, expected)


def test_png_multipage_tiff_and_fits_cube_are_yielded_one_plane_at_a_time(tmp_path):
    source = tmp_path / "Папка снимков"
    source.mkdir()
    write_image(source / "00.png", np.full((12, 16), 10, np.uint8))
    tifffile.imwrite(
        source / "01.tif",
        np.stack(
            [
                np.full((12, 16), 20, np.uint16),
                np.full((12, 16), 30, np.uint16),
            ]
        ),
    )
    fits.writeto(
        source / "02.fits",
        np.stack(
            [
                np.full((12, 16), 40, np.int16),
                np.full((12, 16), 50, np.int16),
            ]
        ),
        overwrite=True,
    )

    frames = list(iter_frames(source))

    assert count_frames(source) == 5
    assert [frame.ref.index for frame in frames] == list(range(5))
    assert [int(frame.image[0, 0]) for frame in frames] == [10, 20, 30, 40, 50]
    assert all(frame.image.shape == (12, 16) for frame in frames)
