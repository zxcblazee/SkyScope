"""PySide6 desktop shell; all image work runs in a worker QThread."""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPixmap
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
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from skyscope.config import AppConfig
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
        color = (46, 125, 50) if event.category == "bird" else (93, 64, 55)
        cv2.rectangle(
            rgb,
            (round(x * scale_x), round(y * scale_y)),
            (round((x + box_width) * scale_x), round((y + box_height) * scale_y)),
            color,
            2,
        )
    return np.ascontiguousarray(rgb)


class ScanWorker(QObject):
    """QObject-like scan worker moved to QThread; callbacks become queued Qt signals."""

    progress = Signal(int, int)
    event_batch = Signal(object)
    frame_ready = Signal(object)
    scan_completed = Signal(object)
    scan_failed = Signal(str)
    task_finished = Signal()

    def __init__(
        self,
        source: Path,
        output_dir: Path,
        config: AppConfig,
    ) -> None:
        super().__init__()
        self.source = source
        self.output_dir = output_dir
        self.config = config
        self._stop_event = threading.Event()
        self._pending_events: list[dict] = []
        self._last_preview_at = 0.0

    def request_stop(self) -> None:
        self._stop_event.set()

    def _queue_event(self, event: dict) -> None:
        self._pending_events.append(event)

    def _on_frame(self, frame: Frame, events: list) -> None:
        if self._pending_events:
            self.event_batch.emit(tuple(self._pending_events))
            self._pending_events.clear()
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
                on_progress=self.progress.emit,
                on_event=self._queue_event,
                on_frame=self._on_frame,
            )
            self.scan_completed.emit(result)
        except Exception:
            logging.getLogger("skyscope").exception("Desktop scan failed")
            self.scan_failed.emit(traceback.format_exc())
        finally:
            self.task_finished.emit()


class PreviewLabel(QLabel):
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
        self.resize(1_360, 860)
        self._thread: QThread | None = None
        self._worker: ScanWorker | None = None
        self._last_report: Path | None = None

        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Папка со снимками PNG / JPG / TIFF / FITS")
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Папка для CSV, превью и чекпоинта")
        self.start_button = QPushButton("Старт")
        self.start_button.setObjectName("primaryButton")
        self.report_button = QPushButton("Открыть отчёт")
        self.report_button.setEnabled(False)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.status_label = QLabel("Выберите папку с кадрами и начните анализ.")
        self.preview = PreviewLabel()
        self.events_table = QTableWidget(0, 5)
        self.events_table.setHorizontalHeaderLabels(("Кадр", "Время", "Класс", "BBox", "Score"))
        self.events_table.setAlternatingRowColors(True)
        self.events_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.events_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.events_table.verticalHeader().setVisible(False)
        self.events_table.horizontalHeader().setStretchLastSection(True)
        self.events_table.setColumnWidth(0, 74)
        self.events_table.setColumnWidth(1, 168)
        self.events_table.setColumnWidth(2, 100)
        self.events_table.setColumnWidth(3, 142)

        self._build_layout()
        theme = Path(__file__).with_name("theme.qss")
        try:
            self.setStyleSheet(theme.read_text(encoding="utf-8"))
        except OSError:
            pass

    def _build_layout(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(14)

        heading = QLabel("SkyScope")
        heading.setObjectName("appTitle")
        subtitle = QLabel("Потоковый анализ серий ночных снимков")
        subtitle.setObjectName("subtitle")
        outer.addWidget(heading)
        outer.addWidget(subtitle)

        controls = QGridLayout()
        controls.setHorizontalSpacing(10)
        controls.setVerticalSpacing(9)
        controls.addWidget(QLabel("Папка кадров"), 0, 0)
        controls.addWidget(self.input_edit, 0, 1)
        input_browse = QPushButton("Обзор…")
        input_browse.clicked.connect(self._choose_input)
        controls.addWidget(input_browse, 0, 2)
        controls.addWidget(QLabel("Папка результата"), 1, 0)
        controls.addWidget(self.output_edit, 1, 1)
        output_browse = QPushButton("Обзор…")
        output_browse.clicked.connect(self._choose_output)
        controls.addWidget(output_browse, 1, 2)
        controls.addWidget(self.start_button, 0, 3, 2, 1)
        controls.addWidget(self.report_button, 0, 4, 2, 1)
        self.start_button.clicked.connect(self._toggle_scan)
        self.report_button.clicked.connect(self._open_report)
        outer.addLayout(controls)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        preview_group = QGroupBox("Текущий кадр")
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.addWidget(self.preview)
        events_group = QGroupBox("Найденные события")
        events_layout = QVBoxLayout(events_group)
        events_layout.addWidget(self.events_table)
        splitter.addWidget(preview_group)
        splitter.addWidget(events_group)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        outer.addWidget(splitter, stretch=1)

        status_row = QHBoxLayout()
        status_row.addWidget(self.status_label, stretch=1)
        status_row.addWidget(self.progress_bar, stretch=1)
        outer.addLayout(status_row)
        self.setCentralWidget(central)

    @Slot()
    def _choose_input(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Выберите папку со снимками")
        if selected:
            self.input_edit.setText(selected)
            if not self.output_edit.text().strip():
                self.output_edit.setText(str(Path(selected) / "skyscope_out"))

    @Slot()
    def _choose_output(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Выберите папку результата")
        if selected:
            self.output_edit.setText(selected)

    @Slot()
    def _toggle_scan(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self.start_button.setEnabled(False)
            self.start_button.setText("Остановка…")
            self.status_label.setText("Остановка после текущего кадра; чекпоинт будет сохранён.")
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

        self._last_report = output_dir / "events.csv"
        self.report_button.setEnabled(self._last_report.is_file())
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.status_label.setText("Подготовка списка кадров…")
        self.start_button.setText("Стоп")
        self.start_button.setEnabled(True)

        self._thread = QThread(self)
        self._worker = ScanWorker(source, output_dir, AppConfig())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._update_progress)
        self._worker.event_batch.connect(self._append_events)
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
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(min(current, total))
        self.status_label.setText(f"Обработано кадров: {min(current, total):,} / {total:,}")

    @Slot(object)
    def _append_events(self, events: tuple[dict, ...]) -> None:
        for event in events:
            self._append_event(event)

    def _append_event(self, event: dict) -> None:
        if self.events_table.rowCount() >= 1_000:
            self.events_table.removeRow(0)
        row = self.events_table.rowCount()
        self.events_table.insertRow(row)
        bbox = ",".join(str(value) for value in event["bbox"])
        values = (
            str(event["frame"]),
            str(event["timestamp"]),
            str(event["class"]),
            bbox,
            f"{float(event['score']):.2f}",
        )
        color = "#2E7D32" if event["class"] == "bird" else "#5D4037"
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setForeground(QColor(color))
            self.events_table.setItem(row, column, item)
        self.events_table.scrollToBottom()

    @Slot(object)
    def _scan_completed(self, result: ScanResult) -> None:
        self._last_report = result.report_path
        self.report_button.setEnabled(result.report_path.is_file())
        if result.already_complete:
            self.status_label.setText("Сканирование уже завершено — отчёт готов.")
        elif result.stopped:
            self.status_label.setText(
                f"Остановлено на кадре {result.processed_frames:,}; чекпоинт сохранён."
            )
        else:
            self.status_label.setText(
                f"Готово: {result.processed_frames:,} кадров, {result.event_count:,} событий."
            )

    @Slot(str)
    def _scan_failed(self, details: str) -> None:
        self.status_label.setText("Ошибка анализа. Подробности записаны в skyscope.log.")
        QMessageBox.critical(
            self, "Ошибка SkyScope", details.splitlines()[-1] if details else "Неизвестная ошибка"
        )

    @Slot()
    def _thread_finished(self) -> None:
        self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = None
        self.start_button.setEnabled(True)
        self.start_button.setText("Старт")
        if self._last_report is not None:
            self.report_button.setEnabled(self._last_report.is_file())

    @Slot()
    def _open_report(self) -> None:
        if self._last_report and self._last_report.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_report.resolve())))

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
        event.accept()


def run_gui() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
