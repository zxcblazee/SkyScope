"""PySide6 desktop interface for streaming scans and the internal result gallery."""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from skyscope.config import AppConfig
from skyscope.gui.gallery import PhotoGalleryWidget
from skyscope.io.loader import Frame
from skyscope.pipeline import ScanResult, run_scan


def _display_frame(frame: Frame, events: list, max_side: int) -> np.ndarray:
    """Return a small RGB preview with detector boxes drawn in the worker thread."""
    image = frame.image
    height, width = image.shape
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    if image.dtype == np.uint8:
        gray = np.ascontiguousarray(image)
    else:
        values = np.asarray(image, dtype=np.float32)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            gray = np.zeros(values.shape, dtype=np.uint8)
        else:
            low, high = np.percentile(finite, (1.0, 99.5))
            if high <= low:
                low, high = float(np.min(finite)), float(np.max(finite))
            if high <= low:
                gray = np.zeros(values.shape, dtype=np.uint8)
            else:
                gray = np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    scale_x = rgb.shape[1] / width
    scale_y = rgb.shape[0] / height
    for event in events:
        component = event.component
        x, y, box_width, box_height = component.bbox
        color = (60, 220, 190) if event.category == "bird" else (255, 188, 88)
        cv2.rectangle(
            rgb,
            (round(x * scale_x), round(y * scale_y)),
            (round((x + box_width) * scale_x), round((y + box_height) * scale_y)),
            color,
            2,
        )
    return np.ascontiguousarray(rgb)


class ScanWorker(QObject):
    """Run one scan in a worker QThread and send only lightweight UI updates."""

    progress = Signal(int, int)
    frame_ready = Signal(object)
    scan_completed = Signal(object)
    scan_failed = Signal(str)
    task_finished = Signal()

    def __init__(self, source: Path, output_dir: Path, config: AppConfig) -> None:
        super().__init__()
        self.source = source
        self.output_dir = output_dir
        self.config = config
        self._stop_event = threading.Event()
        self._last_preview_at = 0.0
        self._last_progress_at = 0.0

    def request_stop(self) -> None:
        self._stop_event.set()

    def _on_progress(self, current: int, total: int) -> None:
        now = time.monotonic()
        if current >= total or now - self._last_progress_at >= 0.1:
            self.progress.emit(current, total)
            self._last_progress_at = now

    def _on_frame(self, frame: Frame, events: list) -> None:
        now = time.monotonic()
        if now - self._last_preview_at >= 0.1:
            self.frame_ready.emit(_display_frame(frame, events, self.config.preview_max_side))
            self._last_preview_at = now

    @Slot()
    def run(self) -> None:
        try:
            result = run_scan(
                self.source,
                self.output_dir,
                config=self.config,
                resume=True,
                stop_event=self._stop_event,
                on_progress=self._on_progress,
                on_frame=self._on_frame,
            )
            self.scan_completed.emit(result)
        except Exception:
            logging.getLogger("skyscope").exception("Desktop scan failed")
            self.scan_failed.emit(traceback.format_exc())
        finally:
            self.task_finished.emit()


class PreviewLabel(QLabel):
    """Scaled live frame view; it holds only the most recent preview."""

    def __init__(self) -> None:
        super().__init__("Ожидание кадров…")
        self._source_pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setObjectName("previewLabel")

    def set_preview(self, image: np.ndarray) -> None:
        height, width, _ = image.shape
        qimage = QImage(
            image.data,
            width,
            height,
            int(image.strides[0]),
            QImage.Format.Format_RGB888,
        ).copy()
        self._source_pixmap = QPixmap.fromImage(qimage)
        self._refresh()

    def _refresh(self) -> None:
        if self._source_pixmap is not None:
            self.setPixmap(
                self._source_pixmap.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override naming
        super().resizeEvent(event)
        self._refresh()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SkyScope — анализ ночного неба")
        self.resize(1_280, 820)
        self.setMinimumSize(960, 660)
        self._thread: QThread | None = None
        self._worker: ScanWorker | None = None

        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Папка со снимками PNG / JPG / TIFF / FITS")
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Папка результатов и превью")
        self.input_browse = QPushButton("Обзор…")
        self.output_browse = QPushButton("Обзор…")
        self.start_button = QPushButton("Начать анализ")
        self.start_button.setObjectName("primaryButton")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.status_label = QLabel("Выберите папку со снимками и запустите анализ.")
        self.status_label.setObjectName("mutedLabel")
        self.preview = PreviewLabel()
        self.gallery = PhotoGalleryWidget()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.gallery, "Фотогалерея")
        self.tabs.addTab(self.preview, "Живой просмотр")

        self._build_layout()
        self.input_browse.clicked.connect(self._choose_input)
        self.output_browse.clicked.connect(self._choose_output)
        self.start_button.clicked.connect(self._toggle_scan)
        self.output_edit.editingFinished.connect(self._sync_gallery_path)
        self.gallery.export_state_changed.connect(self._on_export_state_changed)

        theme = Path(__file__).with_name("theme.qss")
        try:
            self.setStyleSheet(theme.read_text(encoding="utf-8"))
        except OSError:
            pass

    def _build_layout(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(14)

        heading_row = QHBoxLayout()
        heading_stack = QVBoxLayout()
        heading = QLabel("SkyScope")
        heading.setObjectName("appTitle")
        subtitle = QLabel("Потоковый анализ ночного неба")
        subtitle.setObjectName("subtitle")
        heading_stack.addWidget(heading)
        heading_stack.addWidget(subtitle)
        heading_row.addLayout(heading_stack)
        heading_row.addStretch(1)
        outer.addLayout(heading_row)

        paths_group = QGroupBox("Источник и результаты")
        paths = QGridLayout(paths_group)
        paths.setContentsMargins(16, 20, 16, 14)
        paths.setHorizontalSpacing(12)
        paths.setVerticalSpacing(10)
        paths.addWidget(QLabel("Папка снимков"), 0, 0)
        paths.addWidget(self.input_edit, 0, 1)
        paths.addWidget(self.input_browse, 0, 2)
        paths.addWidget(QLabel("Папка результатов"), 1, 0)
        paths.addWidget(self.output_edit, 1, 1)
        paths.addWidget(self.output_browse, 1, 2)
        paths.addWidget(self.start_button, 0, 3, 2, 1)
        paths.setColumnStretch(1, 1)
        outer.addWidget(paths_group)

        outer.addWidget(self.tabs, stretch=1)

        status_row = QHBoxLayout()
        status_row.addWidget(self.status_label, stretch=2)
        status_row.addWidget(self.progress_bar, stretch=3)
        outer.addLayout(status_row)
        self.setCentralWidget(central)

    @Slot()
    def _choose_input(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Выберите папку со снимками")
        if selected:
            self.input_edit.setText(selected)
            if not self.output_edit.text().strip():
                output = Path(selected) / "skyscope_out"
                self.output_edit.setText(str(output))
            self._sync_gallery_path()

    @Slot()
    def _choose_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Выберите папку результатов")
        if selected:
            self.output_edit.setText(selected)
            self._sync_gallery_path()

    @Slot()
    def _sync_gallery_path(self) -> None:
        output = self.output_edit.text().strip()
        self.gallery.set_preview_dir(Path(output).expanduser() / "previews" if output else None)

    def _set_scan_controls(self, enabled: bool) -> None:
        self.input_edit.setEnabled(enabled)
        self.output_edit.setEnabled(enabled)
        self.input_browse.setEnabled(enabled)
        self.output_browse.setEnabled(enabled)

    @Slot()
    def _toggle_scan(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self.start_button.setEnabled(False)
            self.start_button.setText("Остановка…")
            self.status_label.setText("Остановка после текущего кадра; чекпоинт сохраняется.")
            return

        source = Path(self.input_edit.text().strip()).expanduser()
        if not source.is_dir():
            QMessageBox.warning(self, "SkyScope", "Выберите существующую папку со снимками.")
            return
        output_text = self.output_edit.text().strip()
        if not output_text:
            output_text = str(source / "skyscope_out")
            self.output_edit.setText(output_text)
        output_dir = Path(output_text).expanduser()
        source_resolved = source.resolve()
        output_resolved = output_dir.resolve()
        if source_resolved == output_resolved or source_resolved.is_relative_to(output_resolved):
            QMessageBox.warning(
                self,
                "SkyScope",
                "Папка результатов не может совпадать с папкой снимков или быть её родительской. "
                "Выберите внутреннюю папку результатов либо отдельное место.",
            )
            return

        self.gallery.set_preview_dir(output_dir / "previews")
        self.gallery.set_busy(True)
        self._set_scan_controls(False)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.status_label.setText("Подготовка кадров…")
        self.start_button.setText("Остановить")
        self.start_button.setEnabled(True)

        self._thread = QThread(self)
        self._worker = ScanWorker(source, output_dir, AppConfig())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._update_progress)
        self._worker.frame_ready.connect(self.preview.set_preview)
        self._worker.scan_completed.connect(self._scan_completed)
        self._worker.scan_failed.connect(self._scan_failed)
        self._worker.task_finished.connect(self._thread.quit)
        self._worker.task_finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread_finished)
        self._thread.start()

    @Slot(int, int)
    def _update_progress(self, current: int, total: int) -> None:
        total = max(1, total)
        current = min(current, total)
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(current)
        percentage = 100.0 * current / total
        self.status_label.setText(f"Обработано {current:,} / {total:,} кадров · {percentage:.1f}%")

    @Slot(object)
    def _scan_completed(self, result: ScanResult) -> None:
        self.gallery.refresh()
        self.gallery.set_busy(False)
        if result.already_complete:
            self.status_label.setText("Сканирование уже было завершено; галерея обновлена.")
        elif result.stopped:
            self.status_label.setText(
                f"Остановлено после {result.processed_frames:,} кадров; результаты сохранены."
            )
        else:
            self.status_label.setText(
                f"Готово: {result.processed_frames:,} кадров · {result.event_count:,} событий."
            )

    @Slot(str)
    def _scan_failed(self, details: str) -> None:
        self.gallery.refresh()
        self.gallery.set_busy(False)
        self.status_label.setText("Ошибка анализа. Подробности записаны в skyscope.log.")
        QMessageBox.critical(
            self,
            "Ошибка SkyScope",
            details.splitlines()[-1] if details else "Неизвестная ошибка",
        )

    @Slot()
    def _thread_finished(self) -> None:
        self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = None
        self.gallery.set_busy(False)
        self._set_scan_controls(True)
        self.start_button.setEnabled(True)
        self.start_button.setText("Начать анализ")

    @Slot(bool)
    def _on_export_state_changed(self, exporting: bool) -> None:
        self._set_scan_controls(not exporting)
        self.start_button.setEnabled(not exporting)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override naming
        if self._worker is not None:
            self._worker.request_stop()
            QMessageBox.information(
                self,
                "SkyScope",
                "Запрошена остановка. Дождитесь сохранения чекпоинта, затем закройте окно.",
            )
            event.ignore()
            return
        if self.gallery.export_in_progress:
            QMessageBox.information(
                self,
                "SkyScope",
                "Дождитесь завершения экспорта превью, затем закройте окно.",
            )
            event.ignore()
            return
        event.accept()


def run_gui() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
