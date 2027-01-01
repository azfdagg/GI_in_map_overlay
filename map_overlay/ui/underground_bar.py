"""Компактное переключение подземных карт на холсте карты (F9).

Вместо постоянно висящей панели с поиском и списком локаций показываем
вертикальную «полоску» этажей справа — как переключатель слоёв в игре:
круглая кнопка-значок слоёв и под ней компактные кнопки уровней (B1/B2/...).
Активный этаж подсвечен синим. Полноценная панель со списком/поиском остаётся
скрытой (её элементы сохранены для совместимости и поиска локаций), а выбор
подземной локации происходит автоматически при выборе входа/метки или через
поиск по точкам.
"""

from typing import Dict, Iterable, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QToolButton, QVBoxLayout, QWidget,
)

from .theme import COLORS


def make_layers_icon(size: int = 26, color: str = "#e6edf3") -> QIcon:
    """Нарисовать значок «слои/этажи» без внешних файлов."""
    pm = QPixmap(int(size), int(size))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        s = float(size)
        col = QColor(color)
        cx = s * 0.5

        # три ромба друг под другом (верхний — залитый)
        def diamond(cy: float, half_w: float, half_h: float) -> QPolygonF:
            return QPolygonF([
                QPointF(cx, cy - half_h),
                QPointF(cx + half_w, cy),
                QPointF(cx, cy + half_h),
                QPointF(cx - half_w, cy),
            ])

        p.setPen(QPen(col, max(1.4, s * 0.06)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(diamond(s * 0.64, s * 0.30, s * 0.15))
        p.drawPolygon(diamond(s * 0.77, s * 0.30, s * 0.15))
        p.setBrush(col)
        p.drawPolygon(diamond(s * 0.42, s * 0.34, s * 0.18))
    finally:
        p.end()
    return QIcon(pm)


class UndergroundBar(QWidget):
    """Круглая кнопка слоёв и компактная вертикальная полоска этажей."""

    toggle_requested = pyqtSignal(bool)
    group_selected = pyqtSignal(int)
    floor_selected = pyqtSignal(int)
    multi_level_toggled = pyqtSignal(bool)
    surface_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._updating = False
        self._canvas_w = 0
        self._canvas_h = 0
        self._floor_buttons: Dict[int, QPushButton] = {}
        self._groups: List[Tuple[int, str, str]] = []
        self._has_floors = False

        # --- скрытая полноразмерная панель (совместимость API/поиска) --------
        self.panel = QFrame(self)
        self.panel.setObjectName("undergroundPanel")
        self.panel.setStyleSheet(
            "QFrame#undergroundPanel {"
            "  background: rgba(13, 17, 23, 240);"
            "  border: 1px solid rgba(77, 184, 255, 110);"
            "  border-radius: 10px;"
            "}"
            "QFrame#undergroundPanel QLabel { background: transparent; }"
            "QFrame#undergroundPanel QCheckBox { color: #e6edf3; font-size: 12px; }"
            "QFrame#undergroundPanel QListWidget {"
            "  background: rgba(9, 13, 20, 220);"
            "  border: 1px solid rgba(77, 184, 255, 55);"
            "  border-radius: 6px;"
            "  color: #e6edf3;"
            "  font-size: 12px;"
            "}"
            "QFrame#undergroundPanel QListWidget::item { padding: 4px 5px; }"
            "QFrame#undergroundPanel QListWidget::item:selected {"
            "  background: #1f6feb; color: #ffffff;"
            "}"
        )
        pl = QVBoxLayout(self.panel)
        pl.setContentsMargins(10, 9, 10, 10)
        pl.setSpacing(6)

        self.title_lbl = QLabel("ПОДЗЕМНАЯ КАРТА")
        self.title_lbl.setStyleSheet(
            f"color: {COLORS['accent']}; font-size: 10px; font-weight: bold; "
            "letter-spacing: 0.6px; background: transparent;"
        )
        pl.addWidget(self.title_lbl)

        self.chk_multi = QCheckBox("Многоуровневая карта")
        self.chk_multi.setToolTip(
            "Выкл. — обычная карта: подземные слои скрыты и открываются только при "
            "выборе входа или подземной метки.\n"
            "Вкл. — многоуровневый режим: можно свободно выбирать подземные локации и этажи."
        )
        self.chk_multi.toggled.connect(self._on_multi_toggled)
        pl.addWidget(self.chk_multi)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Поиск подземной локации…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_filter)
        self.search_edit.returnPressed.connect(self._select_first_visible)
        pl.addWidget(self.search_edit)

        self.list_groups = QListWidget()
        self.list_groups.setFixedHeight(188)
        self.list_groups.setUniformItemSizes(True)
        self.list_groups.setToolTip("Выберите подземную локацию HoYoLAB")
        self.list_groups.itemClicked.connect(self._on_item_clicked)
        pl.addWidget(self.list_groups)

        self.floor_caption = QLabel("Этаж")
        self.floor_caption.setStyleSheet(
            f"color: {COLORS['muted']}; font-size: 11px; background: transparent;"
        )
        pl.addWidget(self.floor_caption)

        self.floor_row = QHBoxLayout()
        self.floor_row.setContentsMargins(0, 0, 0, 0)
        self.floor_row.setSpacing(4)
        pl.addLayout(self.floor_row)

        self.btn_surface = QPushButton("↩ Наземная карта")
        self.btn_surface.setToolTip("Скрыть подземный слой и вернуться на карту Тейвата")
        self.btn_surface.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_surface.setFixedHeight(28)
        self.btn_surface.clicked.connect(self._on_surface_clicked)
        pl.addWidget(self.btn_surface)

        self.hint_lbl = QLabel(
            "Подземные этажи видны только в этом окне карты (F9)."
        )
        self.hint_lbl.setWordWrap(True)
        self.hint_lbl.setStyleSheet(
            f"color: {COLORS['muted']}; font-size: 10px; background: transparent;"
        )
        pl.addWidget(self.hint_lbl)

        # --- компактная полоска этажей ---------------------------------------
        self.strip = QFrame(self)
        self.strip.setObjectName("undergroundStrip")
        self.strip.setStyleSheet(
            "QFrame#undergroundStrip {"
            "  background: rgba(18, 24, 34, 228);"
            "  border: 1px solid rgba(77, 184, 255, 70);"
            "  border-radius: 18px;"
            "}"
            "QFrame#undergroundStrip QPushButton {"
            "  background: rgba(27, 36, 50, 230);"
            "  color: #cfd9e6;"
            "  border: 1px solid rgba(77, 184, 255, 45);"
            "  border-radius: 12px;"
            "  padding: 3px 4px;"
            "  font-size: 11px;"
            "  font-weight: bold;"
            "}"
            "QFrame#undergroundStrip QPushButton:hover {"
            "  background: rgba(40, 55, 76, 245);"
            "  border-color: rgba(124, 196, 255, 180);"
            "}"
            "QFrame#undergroundStrip QPushButton:checked {"
            "  background: #1f8fff;"
            "  color: #ffffff;"
            "  border-color: #9fd4ff;"
            "}"
            "QFrame#undergroundStrip QPushButton#stripSurface {"
            "  background: transparent;"
            "  color: #9fb4cc;"
            "  border: 1px dashed rgba(124, 196, 255, 80);"
            "  font-size: 10px;"
            "}"
        )
        sl = QVBoxLayout(self.strip)
        sl.setContentsMargins(5, 5, 5, 5)
        sl.setSpacing(4)
        self.floors_layout = QVBoxLayout()
        self.floors_layout.setContentsMargins(0, 0, 0, 0)
        self.floors_layout.setSpacing(4)
        sl.addLayout(self.floors_layout)
        self.btn_surface_compact = QPushButton("↩")
        self.btn_surface_compact.setObjectName("stripSurface")
        self.btn_surface_compact.setToolTip("Вернуться на наземную карту")
        self.btn_surface_compact.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_surface_compact.setFixedSize(34, 24)
        self.btn_surface_compact.clicked.connect(self._on_surface_clicked)
        sl.addWidget(self.btn_surface_compact, 0, Qt.AlignmentFlag.AlignHCenter)

        self.btn_toggle = QToolButton(self)
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.setFixedSize(44, 44)
        self.btn_toggle.setIcon(make_layers_icon(25))
        self.btn_toggle.setIconSize(QSize(25, 25))
        self.btn_toggle.setToolTip("Подземные карты: показать/скрыть слои подземелий")
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setStyleSheet(
            "QToolButton {"
            "  background: rgba(20, 26, 36, 235);"
            "  border: 1px solid rgba(77, 184, 255, 90);"
            "  border-radius: 22px;"
            "  padding: 8px;"
            "}"
            "QToolButton:hover { background: rgba(31, 42, 58, 245);"
            "  border-color: #4db8ff; }"
            "QToolButton:checked { background: #1f6feb;"
            "  border-color: #9fd4ff; }"
            "QToolButton:disabled { background: rgba(20, 26, 36, 160);"
            "  border-color: #2a3444; }"
        )
        self.btn_toggle.clicked.connect(self._on_toggle_clicked)

        self.panel.setVisible(False)
        self.strip.setVisible(False)
        self.set_groups([])

    # ------------------------------------------------------------- public API
    def set_groups(self, entries: Iterable[Tuple[int, str]]):
        """Заполнить список подземных локаций: пары (group_id, название)."""
        self._updating = True
        try:
            self.list_groups.clear()
            self._groups = []
            seen: Dict[str, int] = {}
            for gid, title in entries:
                base = str(title).strip() or f"Локация {gid}"
                label = base
                if base in seen:
                    label = f"{base}  #{gid}"
                seen[base] = seen.get(base, 0) + 1
                self._groups.append((int(gid), label, base))
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, int(gid))
                item.setToolTip(base)
                self.list_groups.addItem(item)
            self._apply_filter(self.search_edit.text())
        finally:
            self._updating = False
        self.refresh_geometry()

    def _strip_wanted(self) -> bool:
        # Не зависим от isVisible(): пока родитель (холст/окно) ещё не показан,
        # strip формально невидим, но геометрию кнопок всё равно надо считать
        # правильно, иначе кнопки этажей и «↩» накладываются друг на друга.
        return bool(self.btn_toggle.isChecked()) and bool(self._has_floors)

    def set_enabled_state(self, enabled: bool):
        enabled = bool(enabled)
        self.btn_toggle.setChecked(enabled)
        # Полноразмерная панель с поиском больше не показывается.
        self.panel.setVisible(False)
        self.strip.setVisible(self._strip_wanted())
        self.refresh_geometry()

    def set_multi_level(self, enabled: bool):
        was = self._updating
        self._updating = True
        try:
            self.chk_multi.setChecked(bool(enabled))
        finally:
            self._updating = was

    def set_group(self, group_id: Optional[int], floors: List[Tuple[int, str, str]],
                  active_floor_id: Optional[int]):
        """Показать кнопки этажей выбранной группы (вертикальная полоска)."""
        self._updating = True
        try:
            if group_id is not None:
                gid = int(group_id)
                for row in range(self.list_groups.count()):
                    item = self.list_groups.item(row)
                    if item.data(Qt.ItemDataRole.UserRole) == gid:
                        if self.list_groups.currentRow() != row:
                            self.list_groups.setCurrentRow(row)
                        self.list_groups.scrollToItem(item)
                        break
            for btn in self._floor_buttons.values():
                btn.setParent(None)
                btn.deleteLater()
            self._floor_buttons.clear()
            while self.floors_layout.count():
                item = self.floors_layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
            # Показываем кнопки в обратном порядке? Нет: сверху верхний этаж,
            # как в игре (B1 выше B2), активный подсвечен синим.
            self._has_floors = bool(floors)
            for fid, short, tip in floors:
                label = str(short)
                if len(label) > 5:
                    label = label[:4] + "…"
                btn = QPushButton(label)
                btn.setCheckable(True)
                btn.setFixedSize(36, 28)
                btn.setToolTip(tip)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setChecked(int(fid) == active_floor_id)
                btn.clicked.connect(lambda _checked=False, f=int(fid): self._on_floor_clicked(f))
                self.floors_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)
                self._floor_buttons[int(fid)] = btn
            self.floor_caption.setVisible(False)
        finally:
            self._updating = False
        self.strip.setVisible(self._strip_wanted())
        if self.strip.layout() is not None:
            self.strip.layout().activate()
        self.refresh_geometry()

    def set_active_floor(self, floor_id: Optional[int]):
        for fid, btn in self._floor_buttons.items():
            btn.setChecked(fid == floor_id)

    def set_available(self, available: bool):
        self.btn_toggle.setEnabled(bool(available))

    def refresh_geometry(self):
        if self._canvas_w > 0 and self._canvas_h > 0:
            self.place(self._canvas_w, self._canvas_h)

    # ---------------------------------------------------------------- layout
    def place(self, canvas_w: int, canvas_h: int):
        self._canvas_w = int(canvas_w)
        self._canvas_h = int(canvas_h)
        margin = 14
        toggle = 44
        # старую панель никогда не размещаем
        self.panel.setVisible(False)

        strip_visible = self._strip_wanted()
        if strip_visible:
            # Геометрию считаем сами (а не по sizeHint/isVisible): у скрытого
            # родителя sizeHint раскладки может быть устаревшим/нулевым.
            n = len(self._floor_buttons)
            # 1px рамка + 5px отступы: кнопка 36px -> ширина 1+5+36+5+1 = 48.
            sw = 48
            # 1+5 + n*28 + (n-1)*4 + 4 + 24 + 5+1
            sh = 12 + n * 28 + max(0, n - 1) * 4 + 4 + 24
            total_w = max(toggle, sw)
            total_h = toggle + 6 + sh
            x = max(0, int(self._canvas_w - total_w - margin))
            y = max(0, int((self._canvas_h - total_h) // 2))
            self.setGeometry(x, y, total_w, total_h)
            self.btn_toggle.move((total_w - toggle) // 2, 0)
            self.strip.setGeometry((total_w - sw) // 2, toggle + 6, sw, sh)
            # Раскладываем кнопки явно: QLayout у скрытого/только что
            # показанного родителя может применить геометрию с задержкой, и
            # тогда кнопки этажей и «↩» на миг (или до следующего layout)
            # накладываются в одной точке.
            fy = 6
            for btn in self._floor_buttons.values():
                btn.setGeometry(6, fy, 36, 28)
                fy += 28 + 4
            self.btn_surface_compact.setGeometry(7, fy, 34, 24)
            self.strip.raise_()
            self.btn_toggle.raise_()
        else:
            x = max(0, int(self._canvas_w - toggle - margin))
            y = max(0, int((self._canvas_h - toggle) // 2))
            self.setGeometry(x, y, toggle, toggle)
            self.btn_toggle.move(0, 0)
            self.strip.setGeometry(0, 0, 0, 0)

    # --------------------------------------------------------------- signals
    def _apply_filter(self, text: str):
        q = str(text or "").strip().lower()
        for row in range(self.list_groups.count()):
            item = self.list_groups.item(row)
            gid = item.data(Qt.ItemDataRole.UserRole)
            base = ""
            for g, _label, b in self._groups:
                if g == gid:
                    base = b
                    break
            item.setHidden(bool(q) and q not in base.lower())

    def _select_first_visible(self):
        for row in range(self.list_groups.count()):
            item = self.list_groups.item(row)
            if not item.isHidden():
                self.list_groups.setCurrentRow(row)
                self._on_item_clicked(item)
                return

    def _on_toggle_clicked(self, checked: bool):
        self.toggle_requested.emit(bool(checked))

    def _on_multi_toggled(self, checked: bool):
        if self._updating:
            return
        self.multi_level_toggled.emit(bool(checked))

    def _on_item_clicked(self, item: QListWidgetItem):
        if self._updating or item is None:
            return
        gid = item.data(Qt.ItemDataRole.UserRole)
        if gid is not None:
            self.group_selected.emit(int(gid))

    def _on_floor_clicked(self, floor_id: int):
        if self._updating:
            return
        self.floor_selected.emit(int(floor_id))

    def _on_surface_clicked(self):
        self.surface_requested.emit()
