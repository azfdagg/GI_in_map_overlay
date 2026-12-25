from typing import List, Optional, Set

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QColorDialog, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QVBoxLayout,
)

from ..storage import Mark
from .category_panel import CategoryFilterPanel
from .theme import WINDOW_QSS


class FilterDialog(QDialog):
    """Выбор отслеживаемых категорий точек HoYoLAB (дерево как во вкладке карты)."""

    def __init__(self, categories: dict, active_types: Set[int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Отслеживаемые цели")
        self.resize(480, 680)
        self.setStyleSheet(WINDOW_QSS)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Что отслеживать на карте")
        title.setObjectName("title")
        layout.addWidget(title)

        self.panel = CategoryFilterPanel(categories, active_types, self)
        layout.addWidget(self.panel, 1)

        btns = QHBoxLayout()
        btn_cancel = QPushButton("Отмена")
        btn_cancel.clicked.connect(self.reject)
        btns.addStretch(1)
        btns.addWidget(btn_cancel)
        btn_save = QPushButton("Применить")
        btn_save.setObjectName("primary")
        btn_save.clicked.connect(self.accept)
        btns.addWidget(btn_save)
        layout.addLayout(btns)

    @property
    def tree(self):
        return self.panel.tree

    def get_selected_types(self) -> Set[int]:
        return self.panel.get_selected_types()


class MarkEditDialog(QDialog):
    """Создание/редактирование пользовательской метки."""

    def __init__(self, parent=None, mark: Optional[Mark] = None,
                 layers: Optional[List[str]] = None, default_layer: str = "Метки"):
        super().__init__(parent)
        self.setWindowTitle("Редактировать метку" if mark else "Новая метка")
        self.resize(400, 380)
        self.setStyleSheet(WINDOW_QSS)
        self._color = mark.color if mark else "#ffb340"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        layout.addWidget(QLabel("Название"))
        self.title_edit = QLineEdit(mark.title if mark else "")
        self.title_edit.setPlaceholderText("Например: сундук за водопадом")
        layout.addWidget(self.title_edit)

        layout.addWidget(QLabel("Заметка"))
        self.note_edit = QTextEdit(mark.note if mark else "")
        self.note_edit.setPlaceholderText("Произвольное описание, подсказка, как пройти…")
        self.note_edit.setFixedHeight(90)
        layout.addWidget(self.note_edit)

        row = QHBoxLayout()
        col_layer = QVBoxLayout()
        col_layer.addWidget(QLabel("Слой"))
        self.layer_combo = QComboBox()
        self.layer_combo.setEditable(True)
        for layer in (layers or []):
            self.layer_combo.addItem(layer)
        if self.layer_combo.findText(default_layer) < 0:
            self.layer_combo.addItem(default_layer)
        self.layer_combo.setCurrentText(mark.layer if mark else default_layer)
        col_layer.addWidget(self.layer_combo)
        row.addLayout(col_layer, 1)

        col_color = QVBoxLayout()
        col_color.addWidget(QLabel("Цвет"))
        self.color_btn = QPushButton()
        self.color_btn.setFixedHeight(30)
        self.color_btn.clicked.connect(self._pick_color)
        col_color.addWidget(self.color_btn)
        row.addLayout(col_color)
        layout.addLayout(row)
        self._update_color_btn()

        layout.addStretch(1)
        btns = QHBoxLayout()
        btn_cancel = QPushButton("Отмена")
        btn_cancel.clicked.connect(self.reject)
        btns.addStretch(1)
        btns.addWidget(btn_cancel)
        btn_ok = QPushButton("Сохранить")
        btn_ok.setObjectName("primary")
        btn_ok.clicked.connect(self.accept)
        btns.addWidget(btn_ok)
        layout.addLayout(btns)

    def _update_color_btn(self):
        c = QColor(self._color)
        text_color = "#0b0f14" if c.lightness() > 140 else "#ffffff"
        self.color_btn.setText(self._color.upper())
        self.color_btn.setStyleSheet(
            f"background: {self._color}; color: {text_color}; border: 1px solid #ffffff55; "
            f"border-radius: 6px; font-weight: bold; padding: 6px;"
        )

    def _pick_color(self):
        c = QColorDialog.getColor(QColor(self._color), self, "Цвет метки")
        if c.isValid():
            self._color = c.name()
            self._update_color_btn()

    def values(self) -> dict:
        title = self.title_edit.text().strip() or "Метка"
        layer = self.layer_combo.currentText().strip() or "Метки"
        return {
            "title": title,
            "note": self.note_edit.toPlainText().strip(),
            "layer": layer,
            "color": self._color,
        }

    def accept(self):
        if not self.title_edit.text().strip():
            self.title_edit.setText("Метка")
        super().accept()
