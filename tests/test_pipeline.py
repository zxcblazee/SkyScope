import csv
import threading

import cv2
import numpy as np

from skyscope.config import AppConfig
from skyscope.pipeline import run_scan


def _make_sequence(folder, frame_count=12):
    base = np.full((48, 64), 20, dtype=np.uint8)
    yy, xx = np.ogrid[:48, :64]
    base[np.hypot(xx - 30, yy - 20) < 2] = 100
    for index in range(frame_count):
        frame = base.copy()
        if index >= 6:
            frame[30:33, 8 + (index - 6) : 30 + (index - 6)] = 240
        assert cv2.imwrite(str(folder / f"frame_{index:04d}.png"), frame)


def test_scan_can_stop_and_resume_without_duplicate_report_rows(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "out"
    source.mkdir()
    _make_sequence(source)
    stop = threading.Event()

    def stop_after_five(current, _total):
        if current >= 5:
            stop.set()

    settings = AppConfig(
        history_size=3,
        z_threshold=5.0,
        noise_floor=1.0,
        checkpoint_interval=2,
        tile_rows=16,
        preview_max_side=128,
    )
    partial = run_scan(
        source,
        output,
        config=settings,
        stop_event=stop,
        on_progress=stop_after_five,
    )
    assert partial.stopped
    assert partial.processed_frames == 5

    complete = run_scan(source, output, config=settings, resume=True)
    assert not complete.stopped
    assert complete.processed_frames == 12
    assert complete.report_path.is_file()

    with complete.report_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    keys = [(row["frame"], row["bbox"], row["class"]) for row in rows]
    assert len(keys) == len(set(keys))

    repeated = run_scan(source, output, config=settings, resume=True)
    assert repeated.already_complete
