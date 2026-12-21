import csv
import json
import threading

import numpy as np
import pytest

import skyscope.pipeline as pipeline_module
from skyscope.config import AppConfig
from skyscope.io.image_codec import write_image
from skyscope.pipeline import run_scan


def _make_sequence(folder, frame_count=12):
    base = np.full((48, 64), 20, dtype=np.uint8)
    yy, xx = np.ogrid[:48, :64]
    base[np.hypot(xx - 30, yy - 20) < 2] = 100
    for index in range(frame_count):
        frame = base.copy()
        if index >= 6:
            frame[30:33, 8 + (index - 6) : 30 + (index - 6)] = 240
        write_image(folder / f"кадр_{index:04d}.png", frame)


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
        compute_backend="cpu",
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


def test_scan_refuses_to_complete_when_no_frames_decode(tmp_path, monkeypatch):
    source = tmp_path / "input"
    output = tmp_path / "out"
    source.mkdir()
    _make_sequence(source, frame_count=2)
    monkeypatch.setattr(pipeline_module, "iter_frames", lambda *_args, **_kwargs: iter(()))

    with pytest.raises(RuntimeError, match="Could not decode input frame"):
        run_scan(source, output, config=AppConfig(compute_backend="cpu"))

    assert not (output / "checkpoint.json").exists()


def test_scan_retries_legacy_checkpoint_that_claimed_zero_frames_complete(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "out"
    source.mkdir()
    _make_sequence(source, frame_count=4)
    settings = AppConfig(
        compute_backend="cpu",
        history_size=3,
        z_threshold=5.0,
        noise_floor=1.0,
        checkpoint_interval=2,
        tile_rows=16,
        preview_max_side=128,
    )

    initial = run_scan(source, output, config=settings)
    assert initial.processed_frames == 4

    checkpoint_path = output / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["last_completed_index"] = -1
    checkpoint["complete"] = True
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    retried = run_scan(source, output, config=settings)

    assert not retried.already_complete
    assert retried.processed_frames == 4
    repaired = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert repaired["last_completed_index"] == 3
    assert repaired["complete"]
