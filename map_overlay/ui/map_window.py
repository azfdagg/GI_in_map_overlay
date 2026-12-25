import ctypes
import ctypes.wintypes as wt
import math
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush, QColor, QKeyEvent, QPainter, QPainterPath, QPen, QPixmap,
)
from PyQt6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMenu, QMessageBox, QPushButton, QTabWidget, QVBoxLayout,
    QWidget,
)

from ..points import base_map_type_ids
from ..shapes import shape_glyph
from ..storage import Mark
from .category_panel import CategoryFilterPanel
from .dialogs import MarkEditDialog
from .markers import draw_marker
from .theme import WINDOW_QSS

MIN_SCALE = 0.10
MAX_SCALE = 5.0
MARK_COLOR_DEFAULT = "#ffb340"

if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    _user32.SetWindowPos.restype = wt.BOOL
    _user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wt.BOOL
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wt.HWND
    _user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wt.DWORD
    _user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
    _user32.AttachThreadInput.restype = wt.BOOL
    _user32.BringWindowToTop.argtypes = [wt.HWND]
    _user32.BringWindowToTop.restype = wt.BOOL
    _user32.SetForegroundWindow.argtypes = [wt.HWND]
    _user32.SetForegroundWindow.restype = wt.BOOL
    _user32.SetActiveWindow.argtypes = [wt.HWND]
    _user32.SetActiveWindow.restype = wt.HWND
    _user32.SetFocus.argtypes = [wt.HWND]
    _user32.SetFocus.restype = wt.HWND
    _kernel32.GetCurrentThreadId.argtypes = []
    _kernel32.GetCurrentThreadId.restype = wt.DWORD


def _force_window_foreground(widget: QWidget):
    """Вывести окно поверх игры и попытаться отдать ему фокус ввода (Windows)."""
    if sys.platform != "win32":
        return
    try:
        hwnd_int = int(widget.winId())
        hwnd = wt.HWND(hwnd_int)
        # SW_SHOW + HWND_TOPMOST (без изменения позиции/размера)
        _user32.ShowWindow(hwnd, 5)
        _user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040)
        fg = _user32.GetForegroundWindow()
        if fg == hwnd_int:
            return
        cur_tid = _kernel32.GetCurrentThreadId()
        fg_tid = _user32.GetWindowThreadProcessId(fg, None) if fg else 0
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(_user32.AttachThreadInput(cur_tid, fg_tid, True))
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
        _user32.SetActiveWindow(hwnd)
        _user32.SetFocus(hwnd)
        if attached:
            _user32.AttachThreadInput(cur_tid, fg_tid, False)
    except Exception as exc:
        print(f"[map] Не удалось активировать окно карты: {exc}")


class MapCanvas(QWidget):
    """Интерактивная карта: панорама/зум, точки HoYoLAB, пользовательские метки."""

    MAX_POINTS_DRAWN = 700
    MAX_BASE_POINTS_DRAWN = 900

    def __init__(self, controller, window: "MapWindow"):
        super().__init__(window)
        self.app = controller
        self.win = window
        self.mapdata = controller.mapdata
        self.pixmap = QPixmap(self.mapdata.map_path)

        self.scale = 0.14
        self.center = QPointF(self.mapdata.map_w * 0.5, self.mapdata.map_h * 0.5)
        self.marks: List[Mark] = []
        self.hidden_layers: set = set()
        self.selected_mark_id: Optional[int] = None
        self.highlight_point: Optional[Tuple[float, float]] = None
        self.mode = "normal"  # normal | add | pick
        self.show_hoyolab = True

        self._panning = False
        self._pan_last: Optional[QPointF] = None
        self._drag_mark_id: Optional[int] = None
        self._drag_pos: Optional[Tuple[float, float]] = None
        self._drag_moved = False
        self._drawn_marks: dict = {}
        self._hover_point_idx: Optional[int] = None

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setMinimumSize(640, 480)

    # ------------------------------------------------------------- geometry
    @property
    def _w(self) -> float:
        return float(max(1, self.width()))

    @property
    def _h(self) -> float:
        return float(max(1, self.height()))

    def map_to_screen(self, mx: float, my: float) -> QPointF:
        return QPointF((mx - self.center.x()) * self.scale + self._w / 2.0,
                       (my - self.center.y()) * self.scale + self._h / 2.0)

    def screen_to_map(self, pos: QPointF) -> Tuple[float, float]:
        return ((pos.x() - self._w / 2.0) / self.scale + self.center.x(),
                (pos.y() - self._h / 2.0) / self.scale + self.center.y())

    def visible_map_rect(self):
        hw = self._w / (2.0 * self.scale)
        hh = self._h / (2.0 * self.scale)
        return (self.center.x() - hw, self.center.y() - hh,
                self.center.x() + hw, self.center.y() + hh)

    def _clamp_center(self):
        cx = float(np.clip(self.center.x(), 0.0, float(self.mapdata.map_w)))
        cy = float(np.clip(self.center.y(), 0.0, float(self.mapdata.map_h)))
        self.center = QPointF(cx, cy)

    def center_on(self, mx: float, my: float, scale: Optional[float] = None):
        self.center = QPointF(float(mx), float(my))
        if scale is not None:
            self.scale = float(np.clip(scale, MIN_SCALE, MAX_SCALE))
        self._clamp_center()
        self.win.on_zoom_changed(self.scale)
        self.update()

    def fit_all(self):
        md = self.mapdata
        s = min(self._w / float(md.map_w), self._h / float(md.map_h)) * 0.95
        self.scale = float(np.clip(s, MIN_SCALE, MAX_SCALE))
        self.center = QPointF(md.map_w * 0.5, md.map_h * 0.5)
        self.win.on_zoom_changed(self.scale)
        self.update()

    def set_scale(self, new_scale: float, anchor_screen: Optional[QPointF] = None):
        new_scale = float(np.clip(new_scale, MIN_SCALE, MAX_SCALE))
        if anchor_screen is None:
            anchor_screen = QPointF(self._w / 2.0, self._h / 2.0)
        ax, ay = self.screen_to_map(anchor_screen)
        self.scale = new_scale
        self.center = QPointF(ax - (anchor_screen.x() - self._w / 2.0) / new_scale,
                              ay - (anchor_screen.y() - self._h / 2.0) / new_scale)
        self._clamp_center()
        self.win.on_zoom_changed(self.scale)
        self.update()

    # --------------------------------------------------------------- data
    def set_marks(self, marks: List[Mark]):
        self.marks = list(marks)
        self._drawn_marks = {}
        self.update()

    def set_mode(self, mode: str):
        self.mode = mode
        if mode == "normal":
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.win.on_mode_changed(mode)
        self.update()

    def visible_point_layers(self):
        """Индексы точек для отрисовки: (выбранные цели, базовые значки).

        Базовые точки (ТП, статуи, подземелья) рисуются всегда, но без подписей и
        только для категорий, которые сейчас НЕ выбраны как отслеживаемые. Если
        категория выбрана, её точки приходят из filtered_idx и рисуются как обычные
        цели — с названиями на крупном масштабе и с попаданием в HUD/радар.
        """
        pd = self.app.points_db
        active = getattr(self.app, "filtered_idx", None)
        if active is None:
            active = np.zeros(0, dtype=np.int64)
        active = np.asarray(active, dtype=np.int64)

        base = getattr(pd, "base_map_idx", None)
        if base is None:
            label_ids = getattr(pd, "label_ids", None)
            types = base_map_type_ids(getattr(pd, "categories", None))
            if label_ids is not None and types:
                base = np.nonzero(np.isin(
                    np.asarray(label_ids),
                    np.fromiter(types, dtype=np.int64),
                ))[0]
            else:
                base = np.zeros(0, dtype=np.int64)
        base = np.asarray(base, dtype=np.int64)
        if len(base) == 0:
            return active, base

        label_ids = getattr(pd, "label_ids", None)
        active_types = getattr(self.app, "active_types", None) or ()
        if label_ids is not None and active_types:
            active_arr = np.fromiter((int(x) for x in active_types), dtype=np.int64)
            base_labels = np.asarray(label_ids)[base]
            base = base[~np.isin(base_labels, active_arr)]

        collected = getattr(self.app, "collected_ids", None) or ()
        if len(base) > 0 and collected:
            ids = getattr(pd, "ids", None)
            if ids is not None:
                collected_arr = np.fromiter((int(x) for x in collected), dtype=np.int64)
                base = base[~np.isin(np.asarray(ids)[base], collected_arr)]
        return active, base

    # --------------------------------------------------------------- paint
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self._w, self._h
        p.fillRect(self.rect(), QColor("#0a0f16"))
        md = self.mapdata

        # 1. видимая часть эталонной карты
        vx0, vy0, vx1, vy1 = self.visible_map_rect()
        mx0, my0 = max(0.0, vx0), max(0.0, vy0)
        mx1, my1 = min(float(md.map_w), vx1), min(float(md.map_h), vy1)
        if mx1 > mx0 and my1 > my0:
            tl = self.map_to_screen(mx0, my0)
            br = self.map_to_screen(mx1, my1)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 1.4)
            p.drawPixmap(QRectF(tl, br), self.pixmap, QRectF(mx0, my0, mx1 - mx0, my1 - my0))
        p.setClipRect(QRectF(0, 0, w, h))

        # 2. точки HoYoLAB: базовые значки ТП/статуй/подземелий (без подписей)
        #    и выбранные в фильтре цели (с подписями на крупном масштабе)
        pd = self.app.points_db
        if self.show_hoyolab:
            active_idx, base_idx = self.visible_point_layers()
            colors = self.app.group_colors
            shapes_arr = getattr(pd, "shape_index", None)

            def _draw_layer(layer_idx, *, labeled: bool, max_drawn: int):
                if layer_idx is None or len(layer_idx) == 0:
                    return
                px = np.asarray(pd.px[layer_idx], dtype=np.float64)
                py = np.asarray(pd.py[layer_idx], dtype=np.float64)
                sel = np.nonzero((px >= vx0) & (px <= vx1) & (py >= vy0) & (py <= vy1))[0]
                if len(sel) > max_drawn:
                    step = int(math.ceil(len(sel) / float(max_drawn)))
                    sel = sel[::step]
                if len(sel) == 0:
                    return
                sx = (px[sel] - self.center.x()) * self.scale + w / 2.0
                sy = (py[sel] - self.center.y()) * self.scale + h / 2.0
                radius = 4.0 if len(sel) < 260 else 3.0
                for j in range(len(sel)):
                    i = int(layer_idx[sel[j]])
                    gi = int(pd.group_index[i])
                    sh = int(shapes_arr[i]) if shapes_arr is not None else 0
                    draw_marker(p, sh, float(sx[j]), float(sy[j]), radius,
                                QColor(*colors[gi % len(colors)]),
                                outline=QColor(8, 12, 18, 210), outline_width=1.2)
                if labeled and self.scale > 0.42 and len(sel) <= 90:
                    f = p.font()
                    f.setPointSizeF(8.0)
                    p.setFont(f)
                    for j in range(len(sel)):
                        name = pd.names[int(layer_idx[sel[j]])]
                        if len(name) > 26:
                            name = name[:25] + "…"
                        tx, ty = float(sx[j]) + 6.0, float(sy[j]) - 4.0
                        p.setPen(QColor(0, 0, 0, 210))
                        p.drawText(QPointF(tx + 1, ty + 1), name)
                        p.setPen(QColor(236, 242, 248, 235))
                        p.drawText(QPointF(tx, ty), name)

            # сначала фоновые базовые значки, поверх — выбранные цели
            _draw_layer(base_idx, labeled=False, max_drawn=self.MAX_BASE_POINTS_DRAWN)
            _draw_layer(active_idx, labeled=True, max_drawn=self.MAX_POINTS_DRAWN)

        # 3. подсвеченная точка из поиска
        if self.highlight_point is not None:
            hp = self.map_to_screen(*self.highlight_point)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 230), 2.2))
            p.drawEllipse(hp, 11.0, 11.0)
            p.setPen(QPen(QColor(77, 184, 255, 230), 1.6))
            p.drawEllipse(hp, 15.0, 15.0)

        # 4. пользовательские метки
        self._drawn_marks = {}
        f = p.font()
        for m in self.marks:
            if m.layer in self.hidden_layers:
                continue
            if self._drag_mark_id == m.id and self._drag_pos is not None:
                x, y = self._drag_pos
            else:
                x, y = m.x, m.y
            sp = self.map_to_screen(x, y)
            self._drawn_marks[m.id] = sp
            selected = (m.id == self.selected_mark_id)
            col = QColor(m.color)
            if not col.isValid():
                col = QColor(MARK_COLOR_DEFAULT)
            if selected:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(255, 255, 255, 150), 1.4))
                p.drawEllipse(sp, 13.0, 13.0)
            p.setPen(QPen(QColor(255, 255, 255, 235), 2.0 if selected else 1.4))
            p.setBrush(col)
            r = 8.0 if selected else 7.0
            p.drawEllipse(sp, r, r)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 240))
            p.drawEllipse(sp, 2.2, 2.2)
            if self.scale > 0.22 or selected:
                f.setPointSizeF(8.6)
                f.setBold(selected)
                p.setFont(f)
                text = m.title if len(m.title) <= 30 else m.title[:29] + "…"
                tx, ty = sp.x() + 11.0, sp.y() + 4.0
                p.setPen(QColor(0, 0, 0, 215))
                p.drawText(QPointF(tx + 1, ty + 1), text)
                p.setPen(QColor("#ffffff"))
                p.drawText(QPointF(tx, ty), text)
        f.setBold(False)
        p.setFont(f)

        # 5. игрок
        snap = self.app.service.get_snapshot()
        if snap.has_position and snap.status not in ("no_position", "no_window"):
            sp = self.map_to_screen(snap.map_x, snap.map_y)
            stale = snap.status in ("uncertain", "lost")
            accent = QColor(160, 170, 185, 220) if stale else QColor("#4db8ff")
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(accent, 1.6))
            p.drawEllipse(sp, 13.0, 13.0)
            p.setPen(QPen(QColor(255, 255, 255, 235), 2.0))
            p.setBrush(QColor("#2f9bff") if not stale else QColor("#8794a6"))
            p.drawEllipse(sp, 6.5, 6.5)
            f.setPointSizeF(8.6)
            f.setBold(True)
            p.setFont(f)
            label = "Вы" if not stale else "Вы (нет сигнала)"
            p.setPen(QColor(0, 0, 0, 215))
            p.drawText(QPointF(sp.x() + 16.0 + 1, sp.y() - 8.0 + 1), label)
            p.setPen(QColor("#dff1ff"))
            p.drawText(QPointF(sp.x() + 16.0, sp.y() - 8.0), label)
            f.setBold(False)
            p.setFont(f)

        # 6. подсказка режима
        banner = None
        if self.mode == "add":
            banner = "Кликните по карте, чтобы поставить метку  ·  Esc — отмена"
        elif self.mode == "pick":
            banner = "Кликните по карте в месте, где сейчас игрок  ·  Esc — отмена"
        if banner:
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(banner)
            br = QRectF((w - tw) / 2.0 - 14.0, 12.0, tw + 28.0, 30.0)
            path = QPainterPath()
            path.addRoundedRect(br, 8.0, 8.0)
            p.fillPath(path, QColor(10, 15, 22, 228))
            p.setPen(QPen(QColor(77, 184, 255, 140), 1.2))
            p.drawPath(path)
            p.setPen(QColor("#e6edf3"))
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, banner)

    # --------------------------------------------------------------- hit-test
    def mark_at(self, pos: QPointF) -> Optional[Mark]:
        best = None
        best_d = 12.0
        for m in self.marks:
            if m.layer in self.hidden_layers:
                continue
            sp = self._drawn_marks.get(m.id)
            if sp is None:
                if self._drag_mark_id == m.id and self._drag_pos is not None:
                    sp = self.map_to_screen(*self._drag_pos)
                else:
                    sp = self.map_to_screen(m.x, m.y)
            d = math.hypot(sp.x() - pos.x(), sp.y() - pos.y())
            if d <= best_d:
                best_d = d
                best = m
        return best

    def hoyo_at(self, pos: QPointF) -> Optional[int]:
        if not self.show_hoyolab:
            return None
        active_idx, base_idx = self.visible_point_layers()
        parts = [x for x in (active_idx, base_idx) if x is not None and len(x) > 0]
        if not parts:
            return None
        idx_all = np.concatenate(parts)
        pd = self.app.points_db
        mx, my = self.screen_to_map(pos)
        r_map = 9.0 / self.scale
        px = pd.px[idx_all]
        py = pd.py[idx_all]
        d2 = (px - mx) ** 2 + (py - my) ** 2
        mask = d2 <= r_map * r_map
        if not mask.any():
            return None
        cand = np.nonzero(mask)[0]
        j = int(cand[int(np.argmin(d2[cand]))])
        return int(idx_all[j])

    # --------------------------------------------------------------- mouse
    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        factor = 1.25 ** steps
        self.set_scale(self.scale * factor, event.position())
        event.accept()

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            mx, my = self.screen_to_map(pos)
            if self.mode == "pick":
                if 0 <= mx <= self.mapdata.map_w and 0 <= my <= self.mapdata.map_h:
                    self.set_mode("normal")
                    self.app.set_player_position_from_map(mx, my)
                return
            if self.mode == "add":
                if 0 <= mx <= self.mapdata.map_w and 0 <= my <= self.mapdata.map_h:
                    self.set_mode("normal")
                    self.app.add_mark_at(mx, my)
                return
            mark = self.mark_at(pos)
            if mark is not None:
                self.selected_mark_id = mark.id
                self._drag_mark_id = mark.id
                self._drag_pos = (mark.x, mark.y)
                self._drag_moved = False
                self.win.on_mark_selected(mark.id)
                self.update()
                return
            point_idx = self.hoyo_at(pos)
            if point_idx is not None:
                pd = self.app.points_db
                self.highlight_point = (float(pd.px[point_idx]), float(pd.py[point_idx]))
                self.win.on_point_picked(point_idx)
                self.update()
                return
            # панорама
            self._panning = True
            self._pan_last = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position()
        mx, my = self.screen_to_map(pos)
        if self._drag_mark_id is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self._drag_pos = (float(mx), float(my))
            self._drag_moved = True
            self.update()
        elif self._panning and self._pan_last is not None:
            delta = pos - self._pan_last
            self._pan_last = pos
            self.center = QPointF(self.center.x() - delta.x() / self.scale,
                                  self.center.y() - delta.y() / self.scale)
            self._clamp_center()
            self.update()
        self.win.on_canvas_hover(mx, my, self.hoyo_at(pos), self.mark_at(pos))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self._drag_mark_id is not None:
                mark_id = self._drag_mark_id
                new_pos = self._drag_pos
                moved = self._drag_moved
                self._drag_mark_id = None
                self._drag_pos = None
                self._drag_moved = False
                if moved and new_pos is not None:
                    mx = float(np.clip(new_pos[0], 0.0, float(self.mapdata.map_w - 1)))
                    my = float(np.clip(new_pos[1], 0.0, float(self.mapdata.map_h - 1)))
                    self.app.move_mark(mark_id, mx, my)
                else:
                    self.update()
            if self._panning:
                self._panning = False
                self._pan_last = None
                self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode == "normal" else Qt.CursorShape.CrossCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            mark = self.mark_at(event.position())
            if mark is not None:
                self.app.edit_mark(mark.id)
                return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event):
        pos = QPointF(event.pos())
        mx, my = self.screen_to_map(pos)
        inside = 0 <= mx <= self.mapdata.map_w and 0 <= my <= self.mapdata.map_h
        mark = self.mark_at(pos)
        menu = QMenu(self)
        if mark is not None:
            act_edit = menu.addAction("Редактировать метку")
            act_delete = menu.addAction("Удалить метку")
            menu.addSeparator()
        else:
            act_edit = act_delete = None
        act_add = menu.addAction("Добавить метку здесь")
        act_pick = menu.addAction("Указать здесь позицию игрока")
        act_copy = menu.addAction("Скопировать координаты")
        for act in (act_add, act_pick, act_copy):
            act.setEnabled(inside)
        chosen = menu.exec(event.globalPos())
        if chosen is None:
            return
        if chosen is act_edit and mark is not None:
            self.app.edit_mark(mark.id)
        elif chosen is act_delete and mark is not None:
            self.app.delete_mark(mark.id)
        elif chosen is act_add and inside:
            self.app.add_mark_at(mx, my)
        elif chosen is act_pick and inside:
            self.app.set_player_position_from_map(mx, my)
        elif chosen is act_copy and inside:
            from PyQt6.QtWidgets import QApplication
            QApplication.clipboard().setText(f"{mx:.1f}, {my:.1f}")

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Escape:
            if self.mode != "normal":
                self.set_mode("normal")
                return
        if event.key() == Qt.Key.Key_Delete and self.selected_mark_id is not None:
            self.app.delete_mark(self.selected_mark_id)
            return
        super().keyPressEvent(event)


class MapWindow(QWidget):
    """Окно интерактивной карты: поиск, слои, пользовательские метки."""

    def __init__(self, controller):
        super().__init__()
        self.app = controller
        self.setWindowTitle("Genshin Smart Overlay — карта и метки")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.resize(1320, 820)
        self.setMinimumSize(980, 640)
        self.setStyleSheet(WINDOW_QSS)
        self._syncing = False
        self._syncing_categories = False
        self._initial_centered = False

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        self.canvas = MapCanvas(controller, self)
        root.addWidget(self.canvas, 1)

        side = QWidget()
        side.setFixedWidth(370)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)

        title = QLabel("Карта и метки")
        title.setObjectName("title")
        sl.addWidget(title)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        sl.addWidget(self.tabs, 1)

        # ------------------------------------------------ вкладка «Метки и поиск»
        tab_marks = QWidget()
        tm = QVBoxLayout(tab_marks)
        tm.setContentsMargins(0, 6, 0, 0)
        tm.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Поиск: сундук, фея, название метки…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self.on_search_changed)
        tm.addWidget(self.search_edit)

        self.result_count_lbl = QLabel("")
        self.result_count_lbl.setObjectName("muted")
        tm.addWidget(self.result_count_lbl)

        self.result_list = QListWidget()
        self.result_list.setMaximumHeight(170)
        self.result_list.itemClicked.connect(self.on_result_clicked)
        self.result_list.hide()
        tm.addWidget(self.result_list)

        tm.addWidget(self._section("МОИ МЕТКИ"))
        self.marks_list = QListWidget()
        self.marks_list.setMinimumHeight(100)
        self.marks_list.itemSelectionChanged.connect(self.on_marks_selection_changed)
        self.marks_list.itemDoubleClicked.connect(lambda _item: self.edit_selected_mark())
        tm.addWidget(self.marks_list, 1)

        row1 = QHBoxLayout()
        self.btn_add = QPushButton("Добавить метку")
        self.btn_add.setObjectName("primary")
        self.btn_add.clicked.connect(self.toggle_add_mode)
        row1.addWidget(self.btn_add)
        self.btn_pick = QPushButton("Указать мою позицию")
        self.btn_pick.clicked.connect(self.toggle_pick_mode)
        row1.addWidget(self.btn_pick)
        tm.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_edit = QPushButton("Изменить")
        self.btn_edit.clicked.connect(self.edit_selected_mark)
        row2.addWidget(self.btn_edit)
        self.btn_center = QPushButton("К метке")
        self.btn_center.clicked.connect(self.center_on_selected_mark)
        row2.addWidget(self.btn_center)
        self.btn_delete = QPushButton("Удалить")
        self.btn_delete.setObjectName("danger")
        self.btn_delete.clicked.connect(self.delete_selected_mark)
        row2.addWidget(self.btn_delete)
        tm.addLayout(row2)

        tm.addWidget(self._section("СЛОИ МЕТОК"))
        self.layers_list = QListWidget()
        self.layers_list.setMaximumHeight(84)
        self.layers_list.itemChanged.connect(self.on_layer_item_changed)
        tm.addWidget(self.layers_list)

        row3 = QHBoxLayout()
        btn_export = QPushButton("Экспорт…")
        btn_export.clicked.connect(self.export_marks)
        row3.addWidget(btn_export)
        btn_import = QPushButton("Импорт…")
        btn_import.clicked.connect(self.import_marks)
        row3.addWidget(btn_import)
        btn_fit = QPushButton("Вся карта")
        btn_fit.clicked.connect(self.canvas.fit_all)
        row3.addWidget(btn_fit)
        tm.addLayout(row3)

        row4 = QHBoxLayout()
        self.zoom_lbl = QLabel("Масштаб: 14%")
        self.zoom_lbl.setObjectName("muted")
        row4.addWidget(self.zoom_lbl)
        row4.addStretch(1)
        self.btn_undo = QPushButton("Отменить последний сбор")
        self.btn_undo.clicked.connect(self.app.undo_last_collect)
        row4.addWidget(self.btn_undo)
        tm.addLayout(row4)

        self.tabs.addTab(tab_marks, "Метки и поиск")

        # --------------------------------------------- вкладка «Точки HoYoLAB»
        tab_points = QWidget()
        tp = QVBoxLayout(tab_points)
        tp.setContentsMargins(0, 6, 0, 0)
        tp.setSpacing(8)

        self.chk_points = QCheckBox("Показывать точки HoYoLAB на карте")
        self.chk_points.setChecked(True)
        self.chk_points.setToolTip("Общий показ точек; какие именно категории видны — выбирается ниже")
        self.chk_points.toggled.connect(self.on_toggle_points)
        tp.addWidget(self.chk_points)

        hint = QLabel("Отметьте категории — их точки станут целями HUD/радара и появятся "
                      "на карте с названиями. Точки телепортации, статуй и подземелий всегда "
                      "показаны на карте значками без подписей; выбор сохраняется в "
                      "data/filters.json.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        tp.addWidget(hint)

        self.category_panel = CategoryFilterPanel(
            self.app.points_db.categories, self.app.active_types, self
        )
        self.category_panel.selection_changed.connect(self.on_categories_changed)
        tp.addWidget(self.category_panel, 1)

        self.tabs.addTab(tab_points, "Точки HoYoLAB")
        self._update_points_tab_title()

        self.info_lbl = QLabel("ЛКМ — панорама/выбор · Колесо — зум · ПКМ — меню · 2×ЛКМ — редактировать")
        self.info_lbl.setObjectName("muted")
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setMinimumHeight(44)
        self.info_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        sl.addWidget(self.info_lbl)

        root.addWidget(side)

        hidden = self.app.storage.get_setting("hidden_layers", [])
        if isinstance(hidden, list):
            self.canvas.hidden_layers = set(str(x) for x in hidden)
        self.refresh_marks()

    @staticmethod
    def _section(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("sectionTitle")
        return lbl

    # ------------------------------------------------------------- visibility
    def show_window(self):
        snap = self.app.service.get_snapshot()
        if not self._initial_centered:
            self._initial_centered = True
            if snap.has_position:
                self.canvas.center_on(snap.map_x, snap.map_y, scale=0.55)
            else:
                QWidget.show(self)
                self.canvas.fit_all()
        self.refresh_marks()
        self.show()
        self.raise_()
        self.activateWindow()
        _force_window_foreground(self)

    def show_on_categories(self):
        """Открыть окно карты сразу на вкладке выбора категорий точек."""
        self.show_window()
        self.tabs.setCurrentIndex(1)

    def toggle(self):
        if self.isVisible():
            self.hide()
        else:
            self.show_window()

    def _update_points_tab_title(self):
        self.tabs.setTabText(1, f"Точки HoYoLAB ({len(self.app.active_types)})")

    def on_categories_changed(self, types):
        if self._syncing_categories:
            return
        self.app.set_active_types(types)

    def on_active_types_changed(self):
        """Вызов из контроллера после изменения active_types (в т.ч. из HUD-фильтра)."""
        self._syncing_categories = True
        try:
            self.category_panel.set_selected_types(self.app.active_types)
        finally:
            self._syncing_categories = False
        self._update_points_tab_title()
        self.canvas.update()

    def hide_to_tray(self):
        """Скрыть карту вместе с зависимым оверлеем (приложение остаётся в трее)."""
        hide = getattr(self.app, "hide_map_window", None)
        if callable(hide):
            hide()
        else:
            self.hide()

    def closeEvent(self, event):
        event.ignore()
        self.hide_to_tray()

    def showEvent(self, event):
        super().showEvent(event)
        self.app.service.set_paused(True)
        shown = getattr(self.app, "on_map_window_shown", None)
        if callable(shown):
            shown()

    def hideEvent(self, event):
        super().hideEvent(event)
        self.app.service.set_paused(False)
        hidden = getattr(self.app, "on_map_window_hidden", None)
        if callable(hidden):
            hidden()

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Escape:
            if self.canvas.mode != "normal":
                self.canvas.set_mode("normal")
            else:
                self.hide_to_tray()
            return
        super().keyPressEvent(event)

    # ---------------------------------------------------------------- marks
    def refresh_marks(self):
        marks = self.app.storage.list_marks()
        self.canvas.set_marks(marks)
        if self.canvas.selected_mark_id is not None and not any(m.id == self.canvas.selected_mark_id for m in marks):
            self.canvas.selected_mark_id = None
        self._syncing = True
        self.marks_list.clear()
        for m in marks:
            item = QListWidgetItem(f"◆  {m.title}  ·  {m.layer}")
            item.setData(Qt.ItemDataRole.UserRole, m.id)
            item.setForeground(QColor(m.color if QColor(m.color).isValid() else MARK_COLOR_DEFAULT))
            item.setToolTip(m.note or m.title)
            self.marks_list.addItem(item)
            if m.id == self.canvas.selected_mark_id:
                item.setSelected(True)
                self.marks_list.setCurrentItem(item)
        self._syncing = False
        self._rebuild_layers(marks)
        self._update_buttons()
        self.canvas.update()

    def _rebuild_layers(self, marks: List[Mark]):
        layers = []
        for m in marks:
            if m.layer not in layers:
                layers.append(m.layer)
        self._syncing = True
        self.layers_list.clear()
        for layer in layers:
            item = QListWidgetItem(layer)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked if layer in self.canvas.hidden_layers else Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, layer)
            self.layers_list.addItem(item)
        self._syncing = False

    def on_layer_item_changed(self, item: QListWidgetItem):
        if self._syncing:
            return
        layer = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.canvas.hidden_layers.discard(layer)
        else:
            self.canvas.hidden_layers.add(layer)
        self.app.storage.set_setting("hidden_layers", sorted(self.canvas.hidden_layers))
        self.canvas.update()

    def _mark_layers(self):
        layers = []
        for m in self.app.storage.list_marks():
            if m.layer not in layers:
                layers.append(m.layer)
        return layers

    def selected_mark_id(self) -> Optional[int]:
        if self.canvas.selected_mark_id is not None:
            return self.canvas.selected_mark_id
        items = self.marks_list.selectedItems()
        if items:
            return int(items[0].data(Qt.ItemDataRole.UserRole))
        return None

    def _select_mark_in_list(self, mark_id: Optional[int]):
        self._syncing = True
        self.marks_list.clearSelection()
        if mark_id is not None:
            for i in range(self.marks_list.count()):
                it = self.marks_list.item(i)
                if it.data(Qt.ItemDataRole.UserRole) == mark_id:
                    it.setSelected(True)
                    self.marks_list.setCurrentItem(it)
                    break
        self._syncing = False

    def on_mark_selected(self, mark_id: int):
        if self._syncing:
            return
        self._select_mark_in_list(mark_id)
        self._update_buttons()
        mark = self.app.storage.get_mark(mark_id)
        if mark is not None:
            self.info_lbl.setText(
                f"◆ {mark.title}\nСлой: {mark.layer} · X: {mark.x:.1f}, Y: {mark.y:.1f}"
                + (f"\n{mark.note}" if mark.note else "")
            )

    def on_marks_selection_changed(self):
        if self._syncing:
            return
        items = self.marks_list.selectedItems()
        mark_id = int(items[0].data(Qt.ItemDataRole.UserRole)) if items else None
        self.canvas.selected_mark_id = mark_id
        self._update_buttons()
        self.canvas.update()
        if mark_id is not None:
            mark = self.app.storage.get_mark(mark_id)
            if mark is not None:
                self.info_lbl.setText(
                    f"◆ {mark.title}\nСлой: {mark.layer} · X: {mark.x:.1f}, Y: {mark.y:.1f}"
                    + (f"\n{mark.note}" if mark.note else "")
                )

    def _update_buttons(self):
        has = self.selected_mark_id() is not None
        self.btn_edit.setEnabled(has)
        self.btn_delete.setEnabled(has)
        self.btn_center.setEnabled(has)

    # ---------------------------------------------------------------- search
    def on_search_changed(self, text: str):
        q = text.strip()
        self.result_list.clear()
        self.result_count_lbl.setText("")
        if not q:
            self.result_list.hide()
            return
        ql = q.lower()
        for m in self.app.storage.list_marks():
            if ql in m.title.lower() or ql in m.note.lower() or ql in m.layer.lower():
                item = QListWidgetItem(f"◆  {m.title}  ·  слой «{m.layer}»")
                item.setData(Qt.ItemDataRole.UserRole, ("mark", m.id))
                item.setForeground(QColor(m.color if QColor(m.color).isValid() else MARK_COLOR_DEFAULT))
                self.result_list.addItem(item)
        pd = self.app.points_db
        shapes_arr = getattr(pd, "shape_index", None)
        for idx in pd.search(q, limit=60):
            sh = int(shapes_arr[idx]) if shapes_arr is not None else 0
            item = QListWidgetItem(f"{shape_glyph(sh)}  {pd.names[idx]}  ·  {pd.groups[idx]}")
            item.setData(Qt.ItemDataRole.UserRole, ("point", int(idx)))
            gi = int(pd.group_index[idx])
            colors = self.app.group_colors
            item.setForeground(QColor(*colors[gi % len(colors)]))
            self.result_list.addItem(item)
        self.result_count_lbl.setText(f"Найдено: {self.result_list.count()}")
        self.result_list.setVisible(self.result_list.count() > 0)

    def on_result_clicked(self, item: QListWidgetItem):
        kind, ident = item.data(Qt.ItemDataRole.UserRole)
        if kind == "mark":
            self._select_mark_in_list(ident)
            self.canvas.selected_mark_id = ident
            self.canvas.setFocus()
            self.on_mark_selected(ident)
            mark = self.app.storage.get_mark(ident)
            if mark is not None:
                self.canvas.center_on(mark.x, mark.y, scale=max(self.canvas.scale, 0.5))
        else:
            pd = self.app.points_db
            self.canvas.highlight_point = (float(pd.px[ident]), float(pd.py[ident]))
            self.canvas.center_on(float(pd.px[ident]), float(pd.py[ident]), scale=max(self.canvas.scale, 0.55))
            self.on_point_picked(int(ident))

    def on_point_picked(self, point_idx: int):
        pd = self.app.points_db
        name, group = pd.names[point_idx], pd.groups[point_idx]
        snap = self.app.service.get_snapshot()
        extra = ""
        if snap.has_position:
            d = math.hypot(pd.px[point_idx] - snap.map_x, pd.py[point_idx] - snap.map_y) * self.app.mapdata.meters_per_px
            extra = f"\nДо игрока: {d:.0f} м"
        shapes_arr = getattr(pd, "shape_index", None)
        sh = int(shapes_arr[point_idx]) if shapes_arr is not None else 0
        self.info_lbl.setText(f"{shape_glyph(sh)} {name}\n{group}{extra}")

    # ---------------------------------------------------------------- modes
    def toggle_add_mode(self):
        self.canvas.set_mode("normal" if self.canvas.mode == "add" else "add")
        self.canvas.setFocus()

    def toggle_pick_mode(self):
        self.canvas.set_mode("normal" if self.canvas.mode == "pick" else "pick")
        self.canvas.setFocus()

    def on_mode_changed(self, mode: str):
        self.btn_add.setText("Отмена" if mode == "add" else "Добавить метку")
        self.btn_pick.setText("Отмена" if mode == "pick" else "Указать мою позицию")

    def on_zoom_changed(self, scale: float):
        self.zoom_lbl.setText(f"Масштаб: {int(round(scale * 100))}%")

    def on_toggle_points(self, checked: bool):
        self.canvas.show_hoyolab = bool(checked)
        self.canvas.update()

    # ---------------------------------------------------------------- actions
    def edit_selected_mark(self):
        mark_id = self.selected_mark_id()
        if mark_id is not None:
            self.app.edit_mark(mark_id)

    def delete_selected_mark(self):
        mark_id = self.selected_mark_id()
        if mark_id is None:
            return
        mark = self.app.storage.get_mark(mark_id)
        if mark is None:
            return
        ans = QMessageBox.question(
            self, "Удалить метку", f"Удалить метку «{mark.title}»?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.app.delete_mark(mark_id)

    def center_on_selected_mark(self):
        mark_id = self.selected_mark_id()
        if mark_id is None:
            return
        mark = self.app.storage.get_mark(mark_id)
        if mark is not None:
            self.canvas.center_on(mark.x, mark.y, scale=max(self.canvas.scale, 0.45))

    def export_marks(self):
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт меток", "marks_export.json", "JSON (*.json)")
        if path:
            self.app.export_marks(path)

    def import_marks(self):
        path, _ = QFileDialog.getOpenFileName(self, "Импорт меток", "", "JSON (*.json)")
        if path:
            self.app.import_marks(path)

    # ---------------------------------------------------------------- info
    def on_canvas_hover(self, mx: float, my: float, point_idx: Optional[int], mark: Optional[Mark]):
        parts = [f"X: {mx:.0f}  Y: {my:.0f}"]
        snap = self.app.service.get_snapshot()
        if snap.has_position:
            d = math.hypot(mx - snap.map_x, my - snap.map_y) * self.app.mapdata.meters_per_px
            parts.append(f"до игрока: {d:.0f} м")
        line = " · ".join(parts)
        if mark is not None:
            line = f"◆ {mark.title} [{mark.layer}] · {line}"
            if mark.note:
                line += f"\n{mark.note}"
        elif point_idx is not None:
            pd = self.app.points_db
            shapes_arr = getattr(pd, "shape_index", None)
            sh = int(shapes_arr[point_idx]) if shapes_arr is not None else 0
            line = f"{shape_glyph(sh)} {pd.names[point_idx]} ({pd.groups[point_idx]}) · {line}"
        else:
            line += "\nЛКМ — панорама · Колесо — зум · ПКМ — меню · 2×ЛКМ по метке — редактировать"
        self.info_lbl.setText(line)
