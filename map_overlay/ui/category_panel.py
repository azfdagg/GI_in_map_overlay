"""Дерево категорий точек HoYoLAB.

Используется и внутри окна карты (вкладка «Точки HoYoLAB»), и в отдельном
диалоге фильтра из меню HUD, чтобы выбор категорий вёл себя одинаково.
"""

import os
from typing import Dict, List, Optional, Set

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..points import PRESETS


class CategoryFilterPanel(QWidget):
    """Поиск, пресеты и дерево категорий с трёхпозиционными группами.

    Сигнал ``selection_changed(set[int])`` испускается после изменения выбора
    пользователем или программно через :meth:`check_all` / :meth:`uncheck_all` /
    :meth:`apply_preset`. :meth:`set_selected_types` сигнал не испускает.
    """

    selection_changed = pyqtSignal(object)
    layer_changed = pyqtSignal(str)

    # (подпись, код слоя) — надземные/подземные цели (например, сундуки).
    LAYERS = (
        ("Все слои (надземные + подземные)", "all"),
        ("Только надземные", "surface"),
        ("Только подземные", "underground"),
    )

    def __init__(self, categories: dict, active_types: Set[int], parent=None,
                 layer: str = "all", data_dir: str = "data"):
        super().__init__(parent)
        self.categories: Dict[str, dict] = {
            str(k): dict(v) for k, v in (categories or {}).items()
        }
        self.data_dir = data_dir
        self._icon_cache: Dict[str, QIcon] = {}
        self.items_map: Dict[int, QTreeWidgetItem] = {}
        self._group_items: Dict[str, QTreeWidgetItem] = {}
        self._updating = False
        self._updating_layer = True
        self._emit_timer = QTimer(self)
        self._emit_timer.setSingleShot(True)
        self._emit_timer.setInterval(0)
        self._emit_timer.timeout.connect(self._emit_now)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Поиск категории: сундук, анемокул, фея, руда…")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(self.filter_tree)
        layout.addWidget(self.search_box)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("— готовый набор —")
        for name in PRESETS:
            self.preset_combo.addItem(name)
        preset_row.addWidget(self.preset_combo, 1)
        self.btn_preset = QPushButton("Применить")
        self.btn_preset.setToolTip("Заменить выбранные категории готовым набором")
        self.btn_preset.clicked.connect(self.apply_preset)
        preset_row.addWidget(self.btn_preset)
        layout.addLayout(preset_row)

        layer_row = QHBoxLayout()
        layer_row.setSpacing(6)
        layer_lbl = QLabel("Слой целей:")
        layer_lbl.setObjectName("muted")
        layer_row.addWidget(layer_lbl)
        self.layer_combo = QComboBox()
        for label, code in self.LAYERS:
            self.layer_combo.addItem(label, code)
        self.layer_combo.setToolTip(
            "Группировка целей (в т.ч. сундуков) по подземным и надземным слоям: "
            "действует на карту, HUD и радар"
        )
        layer_row.addWidget(self.layer_combo, 1)
        layout.addLayout(layer_row)
        self.set_layer(layer, emit=False)
        self._updating_layer = False
        self.layer_combo.currentIndexChanged.connect(self._on_layer_changed)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setIconSize(QSize(18, 18))
        self.tree.setUniformRowHeights(True)
        self.tree.setMinimumHeight(180)
        layout.addWidget(self.tree, 1)

        self.count_lbl = QLabel("")
        self.count_lbl.setObjectName("muted")
        self.count_lbl.setWordWrap(True)
        layout.addWidget(self.count_lbl)

        btns = QHBoxLayout()
        btns.setSpacing(6)
        self.btn_all = QPushButton("Отметить все")
        self.btn_all.clicked.connect(self.check_all)
        btns.addWidget(self.btn_all)
        self.btn_clear = QPushButton("Снять все")
        self.btn_clear.clicked.connect(self.uncheck_all)
        btns.addWidget(self.btn_clear)
        btns.addStretch(1)
        layout.addLayout(btns)

        self._build_tree(set(active_types))
        self.tree.itemChanged.connect(self._on_item_changed)
        self._update_count()

    # --------------------------------------------------------------- build
    def _icon_for_category(self, info: dict) -> Optional[QIcon]:
        rel = str((info or {}).get("icon") or "").strip()
        if not rel:
            return None
        if rel in self._icon_cache:
            return self._icon_cache[rel]
        path = rel if os.path.isabs(rel) else os.path.join(self.data_dir, rel)
        if not os.path.isfile(path):
            return None
        icon = QIcon(path)
        if icon.isNull():
            return None
        self._icon_cache[rel] = icon
        return icon

    def _build_tree(self, active_types: Set[int]):
        grouped: Dict[str, List[tuple]] = {}
        for cid_str, info in self.categories.items():
            try:
                cid = int(cid_str)
            except (TypeError, ValueError):
                continue
            gname = str(info.get("group") or "Прочее")
            name = str(info.get("name") or f"Категория {cid}")
            grouped.setdefault(gname, []).append((name, cid, info))

        self._updating = True
        self.tree.clear()
        self.items_map.clear()
        self._group_items.clear()
        for gname in sorted(grouped, key=lambda s: s.lower()):
            entries = sorted(grouped[gname], key=lambda pair: (pair[0].lower(), pair[1]))
            g_item = QTreeWidgetItem(self.tree, [f"{gname} ({len(entries)})"])
            g_item.setFlags(g_item.flags() | Qt.ItemFlag.ItemIsAutoTristate
                            | Qt.ItemFlag.ItemIsUserCheckable)
            g_item.setCheckState(0, Qt.CheckState.Unchecked)
            g_item.setData(0, Qt.ItemDataRole.UserRole, None)
            g_item.setData(0, Qt.ItemDataRole.UserRole + 1, gname.lower())
            self._group_items[gname] = g_item
            for name, cid, info in entries:
                c_item = QTreeWidgetItem(g_item, [name])
                c_item.setFlags(c_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                c_item.setCheckState(0, Qt.CheckState.Checked if cid in active_types
                                    else Qt.CheckState.Unchecked)
                c_item.setData(0, Qt.ItemDataRole.UserRole, cid)
                c_item.setToolTip(0, f"{name} — {gname}")
                icon = self._icon_for_category(info)
                if icon is not None:
                    c_item.setIcon(0, icon)
                self.items_map[cid] = c_item
            g_item.setExpanded(False)
        self._updating = False
        self._refresh_group_states()

    def _refresh_group_states(self):
        for g_item in self._group_items.values():
            states = [g_item.child(i).checkState(0) for i in range(g_item.childCount())]
            if not states or all(s == Qt.CheckState.Unchecked for s in states):
                state = Qt.CheckState.Unchecked
            elif all(s == Qt.CheckState.Checked for s in states):
                state = Qt.CheckState.Checked
            else:
                state = Qt.CheckState.PartiallyChecked
            g_item.setCheckState(0, state)

    # ------------------------------------------------------------- selection
    def _on_item_changed(self, item: QTreeWidgetItem, column: int):
        if self._updating:
            return
        self._update_count()
        if not self._emit_timer.isActive():
            self._emit_timer.start()

    def _emit_now(self):
        self._emit_timer.stop()
        self._update_count()
        self.selection_changed.emit(set(self.get_selected_types()))

    def _update_count(self):
        total = len(self.items_map)
        self.count_lbl.setText(f"Выбрано категорий: {len(self.get_selected_types())} из {total}")

    def get_selected_types(self) -> Set[int]:
        return {cid for cid, item in self.items_map.items()
                if item.checkState(0) == Qt.CheckState.Checked}

    def set_selected_types(self, active_types: Set[int], emit: bool = False):
        """Программно выставить галочки (без сигнала, если emit=False)."""
        active = {int(x) for x in (active_types or [])}
        self._updating = True
        for cid, item in self.items_map.items():
            item.setCheckState(0, Qt.CheckState.Checked if cid in active
                               else Qt.CheckState.Unchecked)
        self._updating = False
        self._refresh_group_states()
        if emit:
            self._emit_now()
        else:
            self._update_count()

    def _set_selection(self, selected: Set[int]):
        self.set_selected_types(selected, emit=True)

    # ------------------------------------------------------------------ layer
    def get_selected_layer(self) -> str:
        code = self.layer_combo.currentData()
        return str(code) if code in ("all", "surface", "underground") else "all"

    def set_layer(self, layer: str, emit: bool = False):
        """Выставить фильтр слоя целей (all/surface/underground)."""
        code = layer if layer in ("all", "surface", "underground") else "all"
        idx = self.layer_combo.findData(code)
        if idx >= 0:
            was = self._updating_layer
            self._updating_layer = True
            try:
                self.layer_combo.setCurrentIndex(idx)
            finally:
                self._updating_layer = was
        if emit:
            self.layer_changed.emit(code)

    def _on_layer_changed(self, _index: int):
        if self._updating_layer:
            return
        self.layer_changed.emit(self.get_selected_layer())

    def check_all(self):
        self._set_selection(set(self.items_map.keys()))

    def uncheck_all(self):
        self._set_selection(set())

    def apply_preset(self):
        idx = self.preset_combo.currentIndex()
        if idx <= 0:
            return
        name = self.preset_combo.itemText(idx)
        keywords = [kw.lower() for kw in PRESETS.get(name, [])]
        matched: Set[int] = set()
        for cid_str, info in self.categories.items():
            try:
                cid = int(cid_str)
            except (TypeError, ValueError):
                continue
            if cid not in self.items_map:
                continue
            text = f"{info.get('name', '')} {info.get('group', '')}".lower()
            if any(kw in text for kw in keywords):
                matched.add(cid)
        if not matched:
            self.count_lbl.setText(f"Пресет «{name}»: подходящих категорий нет")
            return
        self._set_selection(matched)
        self.count_lbl.setText(
            f"Пресет «{name}»: выбрано категорий — {len(matched)} "
            f"(из {len(self.items_map)})"
        )

    # ---------------------------------------------------------------- search
    def filter_tree(self, text: str):
        q = text.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            g_item = self.tree.topLevelItem(i)
            gname = str(g_item.data(0, Qt.ItemDataRole.UserRole + 1) or "")
            group_match = bool(q) and q in gname
            any_visible = False
            for j in range(g_item.childCount()):
                c_item = g_item.child(j)
                match = (not q) or group_match or (q in c_item.text(0).lower())
                c_item.setHidden(not match)
                any_visible = any_visible or match
            g_item.setHidden(not any_visible)
            g_item.setExpanded(bool(q) and any_visible)
