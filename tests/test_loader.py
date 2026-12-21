import cv2
import numpy as np
import tifffile
from astropy.io import fits

from skyscope.io.loader import count_frames, iter_frames


def test_png_multipage_tiff_and_fits_cube_are_yielded_one_plane_at_a_time(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    assert cv2.imwrite(str(source / "00.png"), np.full((12, 16), 10, np.uint8))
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
