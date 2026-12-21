"""Shared scan orchestration used by both the CLI and the desktop worker."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skyscope.config import AppConfig
from skyscope.core.align import PhaseAligner
from skyscope.core.classifier import ClassifiedComponent, ObjectClassifier
from skyscope.core.detector import ChangeDetector
from skyscope.core.stack import FrameStack
from skyscope.io.loader import (
    Frame,
    FrameRef,
    count_frames,
    iter_frames,
    load_frame,
    source_signature,
)
from skyscope.io.writer import OutputWriter
from skyscope.utils.checkpoint import load_checkpoint, save_checkpoint
from skyscope.utils.logging import setup_logging

ProgressCallback = Callable[[int, int], None]
EventCallback = Callable[[dict[str, Any]], None]
FrameCallback = Callable[[Frame, list[ClassifiedComponent]], None]


@dataclass(frozen=True, slots=True)
class ScanResult:
    total_frames: int
    processed_frames: int
    event_count: int
    stopped: bool
    already_complete: bool
    report_path: Path
    elapsed_seconds: float


def _config_signature(config: AppConfig) -> str:
    values = config.to_dict()
    # CPU and CUDA are execution choices; they must not invalidate a compatible scan.
    values.pop("compute_backend", None)
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _checkpoint_matches(
    state: dict[str, Any] | None,
    *,
    source_path: Path,
    source_id: str,
    config_id: str,
    total_frames: int,
) -> bool:
    if not (
        state
        and state.get("version") == 1
        and state.get("source_path") == str(source_path)
        and state.get("source_signature") == source_id
        and state.get("config_signature") == config_id
        and isinstance(state.get("last_completed_index"), int)
    ):
        return False
    last_completed = int(state["last_completed_index"])
    return -1 <= last_completed < total_frames and (
        not state.get("complete") or last_completed == total_frames - 1
    )


def _restore_history(
    state: dict[str, Any],
    source: Path,
    stack: FrameStack,
    aligner: PhaseAligner,
    align_enabled: bool,
    logger: logging.Logger,
) -> None:
    restored: list[Frame] = []
    try:
        refs = [FrameRef.from_dict(item) for item in state.get("history", [])]
        for ref in refs[-stack.window_size :]:
            frame = load_frame(ref, source)
            if align_enabled and restored:
                image, _, _ = aligner.align_to_reference(frame.image, restored[-1].image)
                frame = Frame(ref=frame.ref, image=image)
            restored.append(frame)
        stack.restore(restored)
    except Exception:
        logger.exception("Checkpoint history could not be restored; warming up again")
        stack.clear()


def _restore_classifier(
    classifier: ObjectClassifier,
    state: dict[str, Any],
    output_dir: Path,
    logger: logging.Logger,
) -> None:
    try:
        classifier.load_state_dict(state.get("classifier", {}))
        map_name = state.get("classifier_map")
        if map_name and not classifier.load_hot_map(output_dir / str(map_name)):
            logger.warning("Hot-pixel map missing or incompatible; classifier map reset")
    except Exception:
        logger.exception("Classifier checkpoint could not be restored")


def _save_progress_checkpoint(
    *,
    checkpoint_path: Path,
    output_dir: Path,
    source_path: Path,
    source_id: str,
    config_id: str,
    last_completed_index: int,
    event_count: int,
    stack: FrameStack,
    classifier: ObjectClassifier,
    writer: OutputWriter,
    complete: bool,
    old_map_name: str | None,
) -> str | None:
    csv_offset = writer.flush()
    map_name: str | None = None
    if classifier.hot_counts is not None:
        map_name = f"checkpoint_classifier_{last_completed_index:08d}.npz"
        classifier.save_hot_map(output_dir / map_name)
    payload = {
        "version": 1,
        "source_path": str(source_path),
        "source_signature": source_id,
        "config_signature": config_id,
        "last_completed_index": last_completed_index,
        "event_count": event_count,
        "csv_offset": csv_offset,
        "history": [frame.ref.to_dict() for frame in stack.frames],
        "classifier": classifier.state_dict(),
        "classifier_map": map_name,
        "complete": complete,
    }
    save_checkpoint(checkpoint_path, payload)
    if old_map_name and old_map_name != map_name:
        (output_dir / old_map_name).unlink(missing_ok=True)
    return map_name


def _clean_old_classifier_maps(output_dir: Path) -> None:
    for path in output_dir.glob("checkpoint_classifier_*.npz"):
        path.unlink(missing_ok=True)


def _event_payload(frame: Frame, event: ClassifiedComponent) -> dict[str, Any]:
    component = event.component
    return {
        "frame": frame.ref.index,
        "timestamp": frame.ref.timestamp,
        "class": event.category,
        "bbox": component.bbox,
        "score": event.score,
        "confidence": event.confidence,
        "source": frame.ref.path,
    }


def run_scan(
    source: str | Path,
    output_dir: str | Path,
    *,
    config: AppConfig | None = None,
    resume: bool = True,
    stop_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
    on_event: EventCallback | None = None,
    on_frame: FrameCallback | None = None,
) -> ScanResult:
    """Analyze an input tree in frame order with bounded image memory.

    Checkpoints are committed after the CSV flush. If a process dies between commits,
    resume truncates both the report and owned previews back to the previous checkpoint,
    preventing duplicate CSV rows.
    """
    started = time.monotonic()
    settings = config or AppConfig()
    source_path = Path(source).expanduser().resolve()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_path / "skyscope.log")
    stop_event = stop_event or threading.Event()

    excluded = (out_path,)
    total = count_frames(source_path, exclude_paths=excluded)
    if total < 1:
        raise ValueError(f"No readable image frames found in {source_path}")
    source_id = source_signature(source_path, exclude_paths=excluded)
    config_id = _config_signature(settings)
    checkpoint_path = out_path / "checkpoint.json"

    previous_state: dict[str, Any] | None = None
    if resume:
        try:
            previous_state = load_checkpoint(checkpoint_path)
        except (OSError, ValueError, json.JSONDecodeError):
            logger.exception("Checkpoint file is invalid; starting a clean scan")
    can_resume = resume and _checkpoint_matches(
        previous_state,
        source_path=source_path,
        source_id=source_id,
        config_id=config_id,
        total_frames=total,
    )
    if can_resume and not (out_path / "events.csv").is_file():
        logger.warning("Checkpoint report is missing; starting a clean scan")
        can_resume = False

    if previous_state and resume and not can_resume:
        logger.warning("Input, settings, or checkpoint state changed; ignoring the old checkpoint")
    if can_resume and previous_state and previous_state.get("complete"):
        if on_progress:
            on_progress(total, total)
        return ScanResult(
            total_frames=total,
            processed_frames=total,
            event_count=int(previous_state.get("event_count", 0)),
            stopped=False,
            already_complete=True,
            report_path=out_path / "events.csv",
            elapsed_seconds=time.monotonic() - started,
        )

    last_completed = -1
    event_count = 0
    old_map_name: str | None = None
    stack = FrameStack(settings.history_size)
    classifier = ObjectClassifier(settings)
    aligner = PhaseAligner()
    detector = ChangeDetector(settings)
    logger.info("Compute backend: %s", detector.backend_name)

    if can_resume and previous_state:
        last_completed = int(previous_state["last_completed_index"])
        event_count = int(previous_state.get("event_count", 0))
        old_map_name = previous_state.get("classifier_map")
        writer = OutputWriter(
            out_path,
            preview_max_side=settings.preview_max_side,
            resume=True,
            csv_offset=int(previous_state.get("csv_offset", 0)),
            last_completed_index=last_completed,
        )
        _restore_history(previous_state, source_path, stack, aligner, settings.align_frames, logger)
        _restore_classifier(classifier, previous_state, out_path, logger)
        first_index = last_completed + 1
    else:
        checkpoint_path.unlink(missing_ok=True)
        _clean_old_classifier_maps(out_path)
        writer = OutputWriter(
            out_path,
            preview_max_side=settings.preview_max_side,
            resume=False,
        )
        first_index = 0

    processed = max(0, last_completed + 1)
    if on_progress:
        on_progress(min(processed, total), total)
    committed_map_name = old_map_name
    frames_since_checkpoint = 0
    expected_index = first_index
    exhausted_input = False
    was_stopped = False

    try:
        for source_frame in iter_frames(
            source_path,
            start_index=first_index,
            exclude_paths=excluded,
        ):
            if source_frame.ref.index != expected_index:
                message = (
                    f"Could not decode input frame(s) {expected_index} through "
                    f"{source_frame.ref.index - 1}; see {out_path / 'skyscope.log'}"
                )
                logger.error(message)
                raise RuntimeError(message)
            if stop_event.is_set():
                was_stopped = True
                break

            image = source_frame.image
            if stack and stack.frames[-1].image.shape != image.shape:
                logger.warning(
                    "Frame dimensions changed at %s; resetting temporal history",
                    source_frame.ref.index,
                )
                stack.clear()
                classifier.reset(image.shape)

            if settings.align_frames and stack:
                try:
                    image, shift, response = aligner.align_to_reference(
                        image, stack.frames[-1].image
                    )
                    if shift != (0.0, 0.0):
                        logger.debug(
                            "Aligned frame %s by %s (response %.3f)",
                            source_frame.ref.index,
                            shift,
                            response,
                        )
                except Exception:
                    logger.exception("Alignment failed for frame %s", source_frame.ref.index)
                    image = source_frame.image

            frame = Frame(ref=source_frame.ref, image=image)
            del source_frame
            if classifier.hot_counts is None or classifier.hot_counts.shape != frame.image.shape:
                classifier.reset(frame.image.shape)

            classified: list[ClassifiedComponent] = []
            detection = None
            if stack.ready:
                detection = detector.detect(frame.image, stack.images)
                classified = classifier.classify(
                    detection.components,
                    frame_index=frame.ref.index,
                    label_map=detection.label_map,
                )
                event_count += writer.write_frame(
                    frame,
                    classified,
                    change_mask=detection.mask,
                )
                if on_event:
                    for event in classified:
                        on_event(_event_payload(frame, event))

            if on_frame:
                on_frame(frame, classified)
            if detection is not None:
                del detection
            stack.push(frame)
            last_completed = frame.ref.index
            expected_index = last_completed + 1
            processed = min(total, last_completed + 1)
            frames_since_checkpoint += 1
            if on_progress:
                on_progress(processed, total)

            if frames_since_checkpoint >= settings.checkpoint_interval:
                committed_map_name = _save_progress_checkpoint(
                    checkpoint_path=checkpoint_path,
                    output_dir=out_path,
                    source_path=source_path,
                    source_id=source_id,
                    config_id=config_id,
                    last_completed_index=last_completed,
                    event_count=event_count,
                    stack=stack,
                    classifier=classifier,
                    writer=writer,
                    complete=False,
                    old_map_name=committed_map_name,
                )
                frames_since_checkpoint = 0
        else:
            exhausted_input = True

        if exhausted_input and expected_index != total:
            if expected_index < total:
                message = (
                    f"Could not decode input frame(s) {expected_index} through {total - 1}; "
                    f"see {out_path / 'skyscope.log'}"
                )
            else:
                message = (
                    f"Input changed during the scan: expected {total} frames but encountered "
                    f"frame index {expected_index - 1}"
                )
            logger.error(message)
            raise RuntimeError(message)

        complete = exhausted_input
        if stop_event.is_set() and not exhausted_input:
            was_stopped = True
        committed_map_name = _save_progress_checkpoint(
            checkpoint_path=checkpoint_path,
            output_dir=out_path,
            source_path=source_path,
            source_id=source_id,
            config_id=config_id,
            last_completed_index=last_completed,
            event_count=event_count,
            stack=stack,
            classifier=classifier,
            writer=writer,
            complete=complete,
            old_map_name=committed_map_name,
        )
        if complete and on_progress:
            on_progress(total, total)
        logger.info(
            "%s scan: %d/%d frames, %d events, %.2f seconds",
            "Completed" if complete else "Paused",
            processed,
            total,
            event_count,
            time.monotonic() - started,
        )
    finally:
        try:
            writer.close()
        finally:
            detector.close()

    return ScanResult(
        total_frames=total,
        processed_frames=processed,
        event_count=event_count,
        stopped=was_stopped or not exhausted_input,
        already_complete=False,
        report_path=out_path / "events.csv",
        elapsed_seconds=time.monotonic() - started,
    )
