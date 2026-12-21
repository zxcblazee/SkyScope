"""Internal gallery for generated event crops and category exports."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from skyscope.gui.gallery_data import (
    CATEGORY_LABELS,
    GalleryPhoto,
    discover_gallery_photos,
    export_gallery_photos,
)

_CARD_WIDTH = 204
_CARD_HEIGHT = 168
_PAGE_SIZE = 48


class PhotoDetailDialog(QDialog):
    def __init__(self, photo: GalleryPhoto, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{CATEGORY_LABELS[photo.category]} · кадр {photo.frame_index:08d}")
        self.resize(1_000, 720)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)

        title = QLabel(f"{CATEGORY_LABELS[photo.category]}  ·  кадр {photo.frame_index:08d}")
        title.setObjectName("detailTitle")
        layout.addWidget(title)

        image = QLabel()
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image.setObjectName("detailImage")
        pixmap = QPixmap(str(photo.path))
        if not pixmap.isNull():
            image.setPixmap(
                pixmap.scaled(
                    QSize(940, 600),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            image.setText("Не удалось открыть изображение превью.")
        layout.addWidget(image, stretch=1)

        footer = QHBoxLayout()
        filename = QLabel(photo.path.name)
        filename.setObjectName("mutedLabel")
        close_button = QPushButton("Закрыть")
        close_button.clicked.connect(self.accept)
        footer.addWidget(filename, stretch=1)
        footer.addWidget(close_button)
        layout.addLayout(footer)


class _ExportWorker(QObject):
    progress = Signal(int, int)
    completed = Signal(int, str)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        photos: tuple[GalleryPhoto, ...],
        destination: Path,
        preview_root: Path,
        category: str | None,
    ) -> None:
        super().__init__()
        self.photos = photos
        self.destination = destination
        self.preview_root = preview_root
        self.category = category

    @Slot()
    def run(self) -> None:
        try:
            copied = export_gallery_photos(
                self.photos,
                self.destination,
                preview_root=self.preview_root,
                category=self.category,
                on_progress=self.progress.emit,
            )
            self.completed.emit(copied, str(self.destination))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class PhotoGalleryWidget(QWidget):
    """Paginated category gallery with background export of generated preview crops."""

    export_state_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._preview_dir: Path | None = None
        self._photos: list[GalleryPhoto] = []
        self._filtered: list[GalleryPhoto] = []
        self._visible_count = 0
        self._columns = 1
        self._busy = False
        self._export_thread: QThread | None = None
        self._export_worker: _ExportWorker | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(12)

        toolbar = QHBoxLayout()
        title = QLabel("Галерея событий")
        title.setObjectName("sectionTitle")
        self.category_filter = QComboBox()
        self.category_filter.setMinimumWidth(220)
        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.setObjectName("secondaryButton")
        self.export_button = QPushButton("Экспортировать")
        self.export_button.setObjectName("primaryButton")
        self.export_button.setToolTip(
            "Сохранить превью выбранной категории или разложить все превью по папкам"
        )
        toolbar.addWidget(title)
        toolbar.addStretch(1)
        toolbar.addWidget(QLabel("Категория"))
        toolbar.addWidget(self.category_filter)
        toolbar.addWidget(self.refresh_button)
        toolbar.addWidget(self.export_button)
        outer.addLayout(toolbar)

        self.info_label = QLabel("Откройте папку результатов, чтобы увидеть найденные превью.")
        self.info_label.setObjectName("mutedLabel")
        outer.addWidget(self.info_label)

        self.empty_label = QLabel(
            "Пока нет превью событий\n\nПосле анализа снимков найденные объекты появятся здесь."
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setObjectName("emptyGallery")
        outer.addWidget(self.empty_label, stretch=1)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setObjectName("galleryScroll")
        self.scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(8, 8, 8, 16)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(14)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.scroll_area.setWidget(self.grid_host)
        outer.addWidget(self.scroll_area, stretch=1)

        self.more_button = QPushButton("Загрузить ещё")
        self.more_button.setObjectName("secondaryButton")
        self.more_button.setVisible(False)
        outer.addWidget(self.more_button, alignment=Qt.AlignmentFlag.AlignHCenter)

        self.status_label = QLabel("Экспортируются только превью; исходные кадры не копируются.")
        self.status_label.setObjectName("mutedLabel")
        outer.addWidget(self.status_label)

        self.category_filter.currentIndexChanged.connect(self._apply_filter)
        self.refresh_button.clicked.connect(self.refresh)
        self.export_button.clicked.connect(self._choose_export_destination)
        self.more_button.clicked.connect(self._load_more)
        self._update_filter_options(None)
        self._set_empty(True)

    @property
    def export_in_progress(self) -> bool:
        return self._export_thread is not None

    def set_preview_dir(self, preview_dir: str | Path | None) -> None:
        self._preview_dir = Path(preview_dir).expanduser() if preview_dir else None
        self.refresh()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.refresh_button.setEnabled(not busy)
        self.export_button.setEnabled(not busy and bool(self._filtered))
        self.category_filter.setEnabled(not busy)

    def refresh(self) -> None:
        if self._preview_dir is None:
            self._photos = []
        else:
            self._photos = discover_gallery_photos(self._preview_dir)
        selected = self.category_filter.currentData()
        self._update_filter_options(selected)
        self._apply_filter()

    def _update_filter_options(self, selected: str | None) -> None:
        counts = Counter(photo.category for photo in self._photos)
        previous_block = self.category_filter.blockSignals(True)
        self.category_filter.clear()
        self.category_filter.addItem(f"Все категории · {len(self._photos)}", None)
        for category, label in CATEGORY_LABELS.items():
            self.category_filter.addItem(f"{label} · {counts[category]}", category)
        index = self.category_filter.findData(selected)
        self.category_filter.setCurrentIndex(index if index >= 0 else 0)
        self.category_filter.blockSignals(previous_block)

    @Slot()
    def _apply_filter(self, *_args: object) -> None:
        category = self.category_filter.currentData()
        self._filtered = [
            photo for photo in self._photos if category is None or photo.category == category
        ]
        self._visible_count = min(_PAGE_SIZE, len(self._filtered))
        self._columns = self._column_count()
        self._render_visible()
        selected_name = "Все категории" if category is None else CATEGORY_LABELS[category]
        self.info_label.setText(
            f"{selected_name}: {len(self._filtered):,} превью · "
            f"показано {self._visible_count:,}"
        )
        self.export_button.setEnabled(not self._busy and bool(self._filtered))

    def _column_count(self) -> int:
        available = max(1, self.scroll_area.viewport().width())
        return max(1, available // (_CARD_WIDTH + self.grid.horizontalSpacing()))

    def _clear_grid(self) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _render_visible(self) -> None:
        self._clear_grid()
        for index, photo in enumerate(self._filtered[: self._visible_count]):
            self._add_photo_card(photo, index)
        self._set_empty(not self._filtered)
        self.more_button.setVisible(self._visible_count < len(self._filtered))

    def _add_photo_card(self, photo: GalleryPhoto, index: int) -> None:
        card = QToolButton()
        card.setObjectName("galleryCard")
        card.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        card.setIconSize(QSize(184, 112))
        card.setFixedSize(_CARD_WIDTH, _CARD_HEIGHT)
        card.setText(f"Кадр {photo.frame_index:08d}\n{CATEGORY_LABELS[photo.category]}")
        pixmap = QPixmap(str(photo.path))
        if not pixmap.isNull():
            card.setIcon(
                QIcon(
                    pixmap.scaled(
                        QSize(184, 112),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            )
        card.clicked.connect(lambda _checked=False, selected=photo: self._open_photo(selected))
        row, column = divmod(index, self._columns)
        self.grid.addWidget(card, row, column, alignment=Qt.AlignmentFlag.AlignTop)

    def _set_empty(self, empty: bool) -> None:
        self.empty_label.setVisible(empty)
        self.scroll_area.setVisible(not empty)
        self.more_button.setVisible(not empty and self._visible_count < len(self._filtered))

    @Slot()
    def _load_more(self) -> None:
        start = self._visible_count
        self._visible_count = min(len(self._filtered), start + _PAGE_SIZE)
        for index in range(start, self._visible_count):
            self._add_photo_card(self._filtered[index], index)
        self.more_button.setVisible(self._visible_count < len(self._filtered))
        self.info_label.setText(
            f"{self._selected_category_label()}: {len(self._filtered):,} превью · "
            f"показано {self._visible_count:,}"
        )

    def _selected_category_label(self) -> str:
        category = self.category_filter.currentData()
        return "Все категории" if category is None else CATEGORY_LABELS[category]

    def _open_photo(self, photo: GalleryPhoto) -> None:
        dialog = PhotoDetailDialog(photo, self)
        dialog.exec()

    @Slot()
    def _choose_export_destination(self) -> None:
        if not self._filtered or self._preview_dir is None:
            return
        initial = self._preview_dir.parent if self._preview_dir.parent.is_dir() else Path.home()
        selected = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку для экспорта превью",
            str(initial),
        )
        if not selected:
            return

        category = self.category_filter.currentData()
        self._start_export(Path(selected), category)

    def _start_export(self, destination: Path, category: str | None) -> None:
        if self._preview_dir is None:
            return
        self.set_busy(True)
        self.status_label.setText("Экспорт превью…")
        self._export_thread = QThread(self)
        self._export_worker = _ExportWorker(
            tuple(self._filtered),
            destination,
            self._preview_dir,
            category,
        )
        self._export_worker.moveToThread(self._export_thread)
        self._export_thread.started.connect(self._export_worker.run)
        self._export_worker.progress.connect(self._export_progress)
        self._export_worker.completed.connect(self._export_completed)
        self._export_worker.failed.connect(self._export_failed)
        self._export_worker.finished.connect(self._export_thread.quit)
        self._export_worker.finished.connect(self._export_worker.deleteLater)
        self._export_thread.finished.connect(self._export_thread_finished)
        self._export_thread.start()
        self.export_state_changed.emit(True)

    @Slot(int, int)
    def _export_progress(self, current: int, total: int) -> None:
        self.status_label.setText(f"Экспортировано {current:,} из {total:,} превью…")

    @Slot(int, str)
    def _export_completed(self, count: int, destination: str) -> None:
        self.status_label.setText(f"Экспортировано превью: {count:,} · {destination}")
        QMessageBox.information(
            self,
            "Экспорт завершён",
            f"Сохранено превью: {count:,}\nФайлы разложены по папкам категорий в:\n{destination}",
        )

    @Slot(str)
    def _export_failed(self, message: str) -> None:
        self.status_label.setText("Не удалось экспортировать превью.")
        QMessageBox.warning(self, "Ошибка экспорта", message)

    @Slot()
    def _export_thread_finished(self) -> None:
        if self._export_thread is not None:
            self._export_thread.deleteLater()
        self._export_worker = None
        self._export_thread = None
        self.set_busy(False)
        self.export_state_changed.emit(False)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override naming
        super().resizeEvent(event)
        columns = self._column_count()
        if columns != self._columns and self._visible_count:
            self._columns = columns
            self._render_visible()
