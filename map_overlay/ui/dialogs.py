from typing import Set

from PyQt6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from .category_panel import CategoryFilterPanel
from .theme import WINDOW_QSS


class FilterDialog(QDialog):
    """Выбор отслеживаемых категорий и слоя точек HoYoLAB."""

    def __init__(self, categories: dict, active_types: Set[int], parent=None,
                 layer: str = "all", data_dir: str = "data"):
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

        self.panel = CategoryFilterPanel(categories, active_types, self, layer=layer,
                                         data_dir=data_dir)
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

    def get_selected_layer(self) -> str:
        return self.panel.get_selected_layer()
