import ctypes
import ctypes.wintypes as wt
import math
import sys
from collections import OrderedDict
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import (
    QColor, QIcon, QKeyEvent, QPainter, QPainterPath, QPen, QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMenu, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from ..points import base_map_type_ids
from ..shapes import shape_glyph
from .category_panel import CategoryFilterPanel
from .markers import draw_marker
from .theme import WINDOW_QSS
from .badges import draw_level_badge
from .underground_bar import UndergroundBar, make_layers_icon

MIN_SCALE = 0.10
MAX_SCALE = 5.0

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
    """Интерактивная карта: панорама/зум, точки и подземные слои HoYoLAB."""

    MAX_POINTS_DRAWN = 700
    MAX_BASE_POINTS_DRAWN = 900
    MAX_OVERLAY_CACHE = 6

    def __init__(self, controller, window: "MapWindow"):
        super().__init__(window)
        self.app = controller
        self.win = window
        self.mapdata = controller.mapdata
        self.pixmap = QPixmap(self.mapdata.map_path)

        self.scale = 0.14
        self.center = QPointF(self.mapdata.map_w * 0.5, self.mapdata.map_h * 0.5)
        self.highlight_point: Optional[Tuple[float, float]] = None
        self.selected_point_idx: Optional[int] = None
        self.mode = "normal"  # normal | pick
        self.show_hoyolab = True

        # Подземные карты HoYoLAB
        self.underground_data = getattr(controller.points_db, "underground_data", None)
        self.underground_enabled = False
        self.multi_level_mode = False
        self.active_group_id: Optional[int] = None
        self.active_floor_id: Optional[int] = None
        self._context_group_id: Optional[int] = None
        self._overlay_cache: "OrderedDict[int, QPixmap]" = OrderedDict()
        self._icon_cache = {}
        self._surface_view: Optional[Tuple[float, float, float]] = None
        self._cave_cache: Optional[List[Tuple[int, str, float, float]]] = None
        self._selected_cave_gid: Optional[int] = None

        # Скрытые (собранные) метки: показываются полупрозрачными, клик возвращает метку.
        self.show_hidden = bool(self._stored_setting("show_hidden", False))
        self.multi_level_mode = bool(self._stored_setting("multi_level", False))

        self._panning = False
        self._pan_last: Optional[QPointF] = None
        self._hover_point_idx: Optional[int] = None

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setMinimumSize(640, 480)

        # Плавающий переключатель подземных карт (справа по центру холста)
        self.underground_bar = UndergroundBar(self)
        self.underground_bar.toggle_requested.connect(self._on_underground_toggle)
        self.underground_bar.group_selected.connect(self._on_bar_group_selected)
        self.underground_bar.floor_selected.connect(self._on_bar_floor_selected)
        self.underground_bar.multi_level_toggled.connect(self._on_bar_multi_toggled)
        self.underground_bar.surface_requested.connect(self._on_bar_surface_clicked)
        self._populate_underground_groups()
        self.underground_bar.set_multi_level(self.multi_level_mode)

        # Кнопка «Подземная карта: …» сверху по центру при выборе ТП/входа
        self.btn_underground_ctx = QPushButton(self)
        self.btn_underground_ctx.setIcon(make_layers_icon(18))
        self.btn_underground_ctx.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_underground_ctx.setStyleSheet(
            "QPushButton {"
            "  background: rgba(13, 17, 23, 235);"
            "  color: #e6edf3;"
            "  border: 1px solid rgba(77, 184, 255, 120);"
            "  border-radius: 16px;"
            "  padding: 7px 14px;"
            "  font-size: 12px;"
            "}"
            "QPushButton:hover { background: #1f6feb; border-color: #7cc4ff; }"
        )
        self.btn_underground_ctx.clicked.connect(self.open_underground_for_context)
        self.btn_underground_ctx.hide()

    def _stored_setting(self, key: str, default=None):
        storage = getattr(self.app, "storage", None)
        getter = getattr(storage, "get_setting", None)
        if not callable(getter):
            return default
        try:
            return getter(key, default)
        except Exception:
            return default

    def _store_setting(self, key: str, value):
        storage = getattr(self.app, "storage", None)
        setter = getattr(storage, "set_setting", None)
        if not callable(setter):
            return
        try:
            setter(key, value)
        except Exception:
            pass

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

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_overlays()

    def _place_overlays(self):
        try:
            self.underground_bar.place(self.width(), self.height())
            if self.btn_underground_ctx.isVisible():
                self.btn_underground_ctx.adjustSize()
                x = max(8, (self.width() - self.btn_underground_ctx.width()) // 2)
                self.btn_underground_ctx.move(x, 14)
        except Exception:
            pass

    # ---------------------------------------------------------- underground
    def _ud(self):
        return self.underground_data

    def _populate_underground_groups(self):
        ud = self._ud()
        bar = getattr(self, "underground_bar", None)
        if bar is None:
            return
        if ud is not None and getattr(ud, "groups", None):
            entries = [(g.id, g.title) for g in ud.groups]
            entries.sort(key=lambda pair: (pair[1].lower(), pair[0]))
            bar.set_groups(entries)
            bar.set_available(True)
            bar.btn_toggle.setToolTip(
                "Подземные карты: показать/скрыть слои подземелий и выбрать этаж"
            )
        else:
            bar.set_groups([])
            bar.set_available(False)
            bar.btn_toggle.setToolTip(
                "Подземные карты недоступны: нет data/underground.json "
                "(запустите setup_data.py)"
            )

    def _nearest_group_to_view(self) -> Optional[int]:
        ud = self._ud()
        if ud is None or not getattr(ud, "groups", None):
            return None
        cx, cy = self.center.x(), self.center.y()
        best_gid = None
        best_d = None
        for g in ud.groups:
            if not g.floors:
                continue
            min_lx = min(f.lx for f in g.floors)
            max_rx = max(f.rx for f in g.floors)
            min_ly = min(f.ly for f in g.floors)
            max_ry = max(f.ry for f in g.floors)
            hx = (min_lx + max_rx) * 0.5
            hy = (min_ly + max_ry) * 0.5
            mx, my = self.mapdata.hoyolab_to_map(hx, hy)
            inside = min_lx <= self.mapdata.map_to_hoyolab(cx, cy)[0] <= max_rx and \
                min_ly <= self.mapdata.map_to_hoyolab(cx, cy)[1] <= max_ry
            d = 0.0 if inside else (mx - cx) ** 2 + (my - cy) ** 2
            if best_d is None or d < best_d:
                best_d = d
                best_gid = g.id
        return best_gid

    # ------------------------------------------------------ слой «только подземные»
    def _is_underground_layer(self) -> bool:
        return getattr(self.app, "target_layer", "all") == "underground"

    def cave_markers(self) -> List[Tuple[int, str, float, float]]:
        """Все подземные локации (пещеры) в координатах наземной карты.

        Возвращает список ``(group_id, название, map_x, map_y)``. Точка входа
        берётся из ``entrance_x/entrance_y`` группы, а если её нет — центр
        подложки этажа по умолчанию.
        """
        if self._cave_cache is not None:
            return self._cave_cache
        ud = self._ud()
        out: List[Tuple[int, str, float, float]] = []
        if ud is not None and getattr(ud, "groups", None):
            md = self.mapdata
            for g in ud.groups:
                if not g.floors:
                    continue
                hx, hy = float(g.entrance_x), float(g.entrance_y)
                if hx == 0.0 and hy == 0.0:
                    f = g.default_floor()
                    if f is None:
                        continue
                    hx = (float(f.lx) + float(f.rx)) * 0.5
                    hy = (float(f.ly) + float(f.ry)) * 0.5
                try:
                    mx, my = md.hoyolab_to_map(hx, hy)
                except Exception:
                    continue
                out.append((int(g.id), g.title, float(mx), float(my)))
        self._cave_cache = out
        return out

    def cave_at(self, pos: QPointF) -> Optional[int]:
        """group_id пещеры под курсором (только в слое «Только подземные»)."""
        if not self._is_underground_layer() or self._active_floor() is not None:
            return None
        mx, my = self.screen_to_map(pos)
        r_map = 13.0 / max(1e-6, float(self.scale))
        r2 = r_map * r_map
        best = None
        best_d = r2
        for gid, _title, cx, cy in self.cave_markers():
            d2 = (cx - mx) ** 2 + (cy - my) ** 2
            if d2 <= best_d:
                best_d = d2
                best = int(gid)
        return best

    def select_cave(self, group_id: int) -> bool:
        """Выделить пещеру и показать кнопку «Войти в эту пещеру»."""
        ud = self._ud()
        g = ud.group(group_id) if ud is not None else None
        if g is None:
            return False
        self._selected_cave_gid = int(g.id)
        for gid, _title, mx, my in self.cave_markers():
            if gid == int(g.id):
                self.highlight_point = (mx, my)
                break
        self._context_group_id = int(g.id)
        title = g.title
        if len(title) > 34:
            title = title[:33] + "…"
        suffix = f" ({len(g.floors)} эт.)" if len(g.floors) > 1 else ""
        self.btn_underground_ctx.setText(f"Войти в эту пещеру: {title}{suffix}")
        self.btn_underground_ctx.setVisible(self.mode == "normal")
        self.btn_underground_ctx.adjustSize()
        self._place_overlays()
        self.update()
        win = getattr(self, "win", None)
        if win is not None and hasattr(win, "on_cave_selected"):
            win.on_cave_selected(int(g.id))
        return True

    def _draw_cave_markers(self, p: QPainter, vx0: float, vy0: float,
                           vx1: float, vy1: float):
        markers = self.cave_markers()
        if not markers:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pad = 14.0 / max(1e-6, float(self.scale))
        visible = [m for m in markers
                   if vx0 - pad <= m[2] <= vx1 + pad and vy0 - pad <= m[3] <= vy1 + pad]
        if not visible:
            return
        show_labels = len(visible) <= 60 and self.scale >= 0.24
        f = p.font()
        f.setPointSizeF(8.0)
        p.setFont(f)
        for gid, title, mx, my in visible:
            sp = self.map_to_screen(mx, my)
            sx, sy = float(sp.x()), float(sp.y())
            selected = (gid == self._selected_cave_gid)
            r = 9.5 if selected else 7.0
            p.setPen(QPen(QColor(255, 255, 255, 235) if selected else QColor(8, 12, 18, 230),
                          2.0 if selected else 1.4))
            p.setBrush(QColor("#ffd166") if selected else QColor("#2f9bff"))
            p.drawEllipse(QPointF(sx, sy), r, r)
            # арочный значок пещеры внутри маркера
            p.setPen(QPen(QColor(10, 15, 22, 235), 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawArc(QRectF(sx - r * 0.45, sy - r * 0.42, r * 0.9, r * 0.95),
                      0, 180 * 16)
            if selected or show_labels:
                name = title if len(title) <= 24 else title[:23] + "…"
                tx, ty = sx + r + 4.0, sy + 3.0
                p.setPen(QColor(0, 0, 0, 215))
                p.drawText(QPointF(tx + 1, ty + 1), name)
                p.setPen(QColor("#dff1ff") if selected else QColor(226, 237, 248, 235))
                p.drawText(QPointF(tx, ty), name)

    def _bar_sync(self):
        ud = self._ud()
        bar = getattr(self, "underground_bar", None)
        if bar is None:
            return
        if ud is None or not getattr(ud, "groups", None):
            bar.set_enabled_state(False)
            return
        g = ud.group(self.active_group_id) if self.active_group_id is not None else None
        floors = []
        if g is not None:
            for idx, f in enumerate(g.floors):
                short = f.short or f"{idx + 1}"
                floors.append((f.id, short, f.name or f"Этаж {idx + 1}"))
        bar.set_multi_level(bool(self.multi_level_mode))
        bar.set_enabled_state(bool(self.underground_enabled))
        bar.set_group(g.id if g is not None else None, floors,
                      self.active_floor_id if self.underground_enabled else None)

    def _focus_floor(self, floor):
        """Показать выбранный подземный этаж целиком (bbox overlay в центре)."""
        if floor is None:
            return
        md = self.mapdata
        try:
            ox0, oy0 = md.hoyolab_to_map(float(floor.lx), float(floor.ly))
            ox1, oy1 = md.hoyolab_to_map(float(floor.rx), float(floor.ry))
        except Exception:
            return
        x0, x1 = sorted((float(ox0), float(ox1)))
        y0, y1 = sorted((float(oy0), float(oy1)))
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        fit = min(self._w / bw, self._h / bh) * 0.86
        self.center_on(cx, cy, float(np.clip(fit, MIN_SCALE, MAX_SCALE)))

    def set_underground_group(self, group_id: int, floor_id: Optional[int] = None) -> bool:
        ud = self._ud()
        g = ud.group(group_id) if ud is not None else None
        if g is None or not g.floors:
            return False
        floor = None
        if floor_id is not None:
            floor = ud.floor_in_group(g.id, int(floor_id))
        if floor is None:
            floor = g.default_floor()
        new_fid = int(floor.id) if floor is not None else None
        changed = (not self.underground_enabled
                   or self.active_group_id != int(g.id)
                   or self.active_floor_id != new_fid)
        if not self.underground_enabled:
            # запомним наземный вид, чтобы вернуться к нему при выключении слоя
            self._surface_view = (float(self.center.x()), float(self.center.y()),
                                  float(self.scale))
        self.active_group_id = int(g.id)
        self.active_floor_id = new_fid
        self.underground_enabled = True
        self.canvas_clear_context()
        if changed:
            self._focus_floor(floor)
        self._bar_sync()
        self.update()
        self.win.on_underground_changed(self.underground_enabled, floor)
        return True

    def set_underground_enabled(self, enabled: bool) -> bool:
        ud = self._ud()
        if enabled:
            if ud is None or not getattr(ud, "groups", None):
                self.underground_bar.set_enabled_state(False)
                return False
            if self.multi_level_mode and not self.underground_enabled:
                # Многоуровневый режим: открываем панель и остаёмся на обзоре —
                # подземные цели видны на наземной карте, этаж выбирается в панели.
                self.underground_enabled = True
                self._bar_sync()
                self.update()
                self.win.on_underground_changed(True, None)
                return True
            if self.active_group_id is not None and ud.group(self.active_group_id) is not None:
                return self.set_underground_group(self.active_group_id, self.active_floor_id)
            if self._context_group_id is not None and ud.group(self._context_group_id) is not None:
                return self.set_underground_group(self._context_group_id)
            gid = self._nearest_group_to_view()
            if gid is None:
                return False
            return self.set_underground_group(gid)
        was = self.underground_enabled
        self.underground_enabled = False
        self.active_floor_id = None
        if self.multi_level_mode:
            self.multi_level_mode = False
            self.underground_bar.set_multi_level(False)
            self._store_setting("multi_level", False)
        if was and self._surface_view is not None:
            cx, cy, sc = self._surface_view
            self.center_on(cx, cy, sc)
        self._bar_sync()
        self.update()
        if was:
            self.win.on_underground_changed(False, None)
        return True

    def set_multi_level(self, enabled: bool, persist: bool = True) -> bool:
        """Переключатель режима карты: обычная / многоуровневая.

        В обычном режиме подземные слои скрыты и открываются только при выборе
        входа или подземной метки. В многоуровневом режиме слой доступен для
        свободного выбора локаций/этажей, а подземные цели видны на обзоре.
        """
        enabled = bool(enabled)
        if self.multi_level_mode == enabled:
            self.underground_bar.set_multi_level(enabled)
            if enabled and not self.underground_enabled:
                return self.set_underground_enabled(True)
            if not enabled and self.underground_enabled:
                return self.set_underground_enabled(False)
            return True
        self.multi_level_mode = enabled
        self.underground_bar.set_multi_level(enabled)
        if persist:
            self._store_setting("multi_level", enabled)
        if enabled:
            ok = self.set_underground_enabled(True)
            if not ok:
                self.multi_level_mode = False
                self.underground_bar.set_multi_level(False)
                if persist:
                    self._store_setting("multi_level", False)
                return False
            return True
        if self.underground_enabled:
            return self.set_underground_enabled(False)
        self._bar_sync()
        self.update()
        return True

    def set_active_floor(self, floor_id: int) -> bool:
        ud = self._ud()
        g = ud.group(self.active_group_id) if ud is not None else None
        if g is None:
            return False
        floor = ud.floor_in_group(g.id, int(floor_id))
        if floor is None:
            return False
        changed = (not self.underground_enabled) or self.active_floor_id != int(floor.id)
        if not self.underground_enabled:
            self._surface_view = (float(self.center.x()), float(self.center.y()),
                                  float(self.scale))
        self.active_floor_id = int(floor.id)
        self.underground_enabled = True
        if changed:
            self._focus_floor(floor)
        self._bar_sync()
        self.update()
        self.win.on_underground_changed(True, floor)
        return True

    def _on_underground_toggle(self, checked: bool):
        if checked:
            if not self.multi_level_mode:
                ok = self.set_multi_level(True)
            else:
                ok = self.set_underground_enabled(True)
            if not ok:
                self.underground_bar.set_enabled_state(False)
        else:
            if self.multi_level_mode:
                self.set_multi_level(False)
            else:
                self.set_underground_enabled(False)

    def _on_bar_multi_toggled(self, checked: bool):
        self.set_multi_level(bool(checked))

    def _on_bar_surface_clicked(self):
        if self.multi_level_mode:
            self.set_multi_level(False)
        else:
            self.set_underground_enabled(False)

    def _on_bar_group_selected(self, group_id: int):
        self.set_underground_group(int(group_id))

    def _on_bar_floor_selected(self, floor_id: int):
        self.set_active_floor(int(floor_id))

    def open_underground_for_point(self, point_idx: Optional[int]) -> bool:
        """Если точка лежит на подземном этаже — открыть её этаж."""
        if point_idx is None:
            return False
        ud = self._ud()
        pd = self.app.points_db
        if ud is None or not hasattr(pd, "is_underground") or not pd.is_underground(point_idx):
            return False
        try:
            fid = int(pd.floor_id[int(point_idx)])
        except (IndexError, TypeError, ValueError):
            return False
        floor = ud.floor(fid)
        if floor is None:
            return False
        return self.set_underground_group(floor.group_id, floor.id)

    def set_context_point(self, point_idx: Optional[int], auto_open: bool = True):
        """Обработать выбор точки: вход/подземная метка открывает свою подземную карту.

        Как на официальной карте: выбор входа (ТП/пещеры) или метки на подземном
        этаже автоматически показывает соответствующую подземную локацию/этаж.
        При ``auto_open=False`` только запоминает контекст и показывает кнопку.
        """
        self.selected_point_idx = point_idx
        self._context_group_id = None
        self._selected_cave_gid = None
        ud = self._ud()
        pd = self.app.points_db
        if ud is None or point_idx is None or not hasattr(pd, "groups_for_index"):
            self.btn_underground_ctx.hide()
            return
        if hasattr(pd, "is_underground") and pd.is_underground(int(point_idx)):
            self.btn_underground_ctx.hide()
            if auto_open:
                self.open_underground_for_point(int(point_idx))
            return
        groups = pd.groups_for_index(int(point_idx))
        if not groups:
            self.btn_underground_ctx.hide()
            return
        gid = int(groups[0])
        g = ud.group(gid)
        if g is None or not g.floors:
            self.btn_underground_ctx.hide()
            return
        if auto_open:
            # Официальное поведение: выбор входа сразу открывает подземную карту.
            self.btn_underground_ctx.hide()
            self.set_underground_group(gid)
            return
        self._context_group_id = gid
        title = g.title
        if len(title) > 34:
            title = title[:33] + "…"
        suffix = f" ({len(g.floors)} эт.)" if len(g.floors) > 1 else ""
        self.btn_underground_ctx.setText(f"Подземная карта: {title}{suffix}")
        self.btn_underground_ctx.setVisible(self.mode == "normal")
        self.btn_underground_ctx.adjustSize()
        self._place_overlays()

    def open_underground_for_context(self):
        if self._context_group_id is not None:
            self.set_underground_group(self._context_group_id)
            self.canvas_clear_context()

    def canvas_clear_context(self):
        self._context_group_id = None
        self._selected_cave_gid = None
        self.btn_underground_ctx.hide()

    def _active_floor(self):
        if not self.underground_enabled or self.active_floor_id is None:
            return None
        ud = self._ud()
        if ud is None:
            return None
        floor = ud.floor(self.active_floor_id)
        if floor is None:
            return None
        if self.active_group_id is not None and floor.group_id != self.active_group_id:
            return None
        return floor

    def _point_level_badge(self, point_idx: int, active_floor):
        """Есть ли у точки несколько уровней и совпадает ли она с активным.

        Возвращает (показывать_значок_слоёв, тот_же_уровень). Значок синий,
        когда точка находится на текущем уровне (как в игре), и тёмный — когда
        уровень другой (например, поверхностный вход при открытом подземном
        этаже или подземная метка на другом этаже).
        """
        pd = self.app.points_db
        ud = self._ud()
        if ud is None:
            return False, False
        try:
            i = int(point_idx)
        except (TypeError, ValueError):
            return False, False
        is_ug = bool(pd.is_underground(i)) if hasattr(pd, "is_underground") else False
        groups = pd.groups_for_index(i) if hasattr(pd, "groups_for_index") else []
        if not is_ug and not groups:
            return False, False
        if is_ug:
            try:
                p_floor = int(pd.floor_id[i])
            except Exception:
                p_floor = 0
            if active_floor is not None:
                same = (p_floor == int(active_floor.id))
            else:
                same = False
            return True, same
        # Поверхностный вход/ТП, связанный с подземной локацией.
        same = active_floor is None
        return True, same

    def background_floors(self, floor) -> List:
        """Этажи-соседи, рисуемые затемнённым фоном под активным уровнем.

        Как в игре: активный уровень (например B1) показывается полностью, а
        следующий за ним (B2) — затемнённым фоном. Для последнего этажа фоном
        берём предыдущий, чтобы стопка уровней всегда читалась.
        """
        if floor is None:
            return []
        ud = self._ud()
        if ud is None:
            return []
        g = ud.group(getattr(floor, "group_id", None))
        if g is None or len(g.floors) < 2:
            return []
        ids = [int(f.id) for f in g.floors]
        try:
            idx = ids.index(int(floor.id))
        except ValueError:
            return []
        if idx + 1 < len(g.floors):
            return [g.floors[idx + 1]]
        if idx - 1 >= 0:
            return [g.floors[idx - 1]]
        return []

    def _overlay_pixmap(self, floor) -> Optional[QPixmap]:
        if floor is None:
            return None
        fid = int(floor.id)
        cached = self._overlay_cache.get(fid)
        if cached is None:
            path = getattr(floor, "image_path", "")
            cached = QPixmap(path) if path else QPixmap()
            self._overlay_cache[fid] = cached
        else:
            self._overlay_cache.move_to_end(fid)
        # Крупные PNG-подложки не копим бесконечно: держим последние показанные.
        while len(self._overlay_cache) > self.MAX_OVERLAY_CACHE:
            self._overlay_cache.popitem(last=False)
        return cached if not cached.isNull() else None

    # --------------------------------------------------------------- data
    def set_mode(self, mode: str):
        self.mode = mode
        if mode == "normal":
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            if self._context_group_id is not None:
                self.btn_underground_ctx.show()
                self._place_overlays()
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.btn_underground_ctx.hide()
        self.win.on_mode_changed(mode)
        self.update()

    def visible_point_layers(self):
        """Индексы точек для отрисовки: (выбранные цели, базовые значки).

        На наземной карте показываются выбранные цели, в том числе подземные
        (их отбирает «слой целей»: все / только надземные / только подземные);
        выход из многоуровневого режима синей кнопкой слоёв значки других
        уровней не убирает. На выбранном подземном этаже показываются
        выбранные категории как цели с подписями, базовые значки
        (ТП/статуи/подземелья) и входы этого этажа.
        """
        pd = self.app.points_db
        active_types = getattr(self.app, "active_types", None) or ()
        collected = getattr(self.app, "collected_ids", None) or ()
        label_ids = getattr(pd, "label_ids", None)
        ids = getattr(pd, "ids", None)

        # --- подземный этаж ---
        floor = self._active_floor()
        if floor is not None and hasattr(pd, "indices_for_floor"):
            floor_idx = np.asarray(pd.indices_for_floor(floor.id), dtype=np.int64)
            if len(floor_idx) == 0:
                return floor_idx, floor_idx
            labels_arr = np.asarray(label_ids) if label_ids is not None else None
            ids_arr = np.asarray(ids) if ids is not None else None
            sel_arr = (np.fromiter((int(x) for x in active_types), dtype=np.int64)
                       if active_types else np.zeros(0, dtype=np.int64))
            col_arr = (np.fromiter((int(x) for x in collected), dtype=np.int64)
                       if collected else np.zeros(0, dtype=np.int64))
            selected_mask = np.zeros(len(floor_idx), dtype=bool)
            if labels_arr is not None and len(sel_arr):
                selected_mask = np.isin(labels_arr[floor_idx], sel_arr)
            collected_mask = np.zeros(len(floor_idx), dtype=bool)
            if ids_arr is not None and len(col_arr):
                collected_mask = np.isin(ids_arr[floor_idx], col_arr)
            active = floor_idx[selected_mask & ~collected_mask]

            base_types = getattr(pd, "base_map_types", None)
            if base_types is None:
                base_types = base_map_type_ids(getattr(pd, "categories", None))
            keep_base = ~selected_mask & ~collected_mask
            if base_types and labels_arr is not None:
                base_arr = np.fromiter((int(x) for x in base_types), dtype=np.int64)
                keep_base &= np.isin(labels_arr[floor_idx], base_arr)
            else:
                keep_base[:] = False
            base = floor_idx[keep_base]

            # Входы/ТП, привязанные к этажу, тоже показываем как ориентиры.
            index_by_id = getattr(pd, "index_by_id", None)
            if isinstance(index_by_id, dict):
                ent_list = []
                for eid in getattr(floor, "entrance_ids", ()) or ():
                    ei = index_by_id.get(int(eid))
                    if ei is not None:
                        ent_list.append(int(ei))
                if ent_list:
                    ent = np.asarray(ent_list, dtype=np.int64)
                    if ids_arr is not None and len(col_arr):
                        ent = ent[~np.isin(ids_arr[ent], col_arr)]
                    base = np.unique(np.concatenate([base, ent]))
                    if len(active) > 0:
                        base = base[~np.isin(base, active)]
            return active, base

        # --- наземная карта ---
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

        if len(base) > 0:
            if label_ids is not None and active_types:
                active_arr = np.fromiter((int(x) for x in active_types), dtype=np.int64)
                base_labels = np.asarray(label_ids)[base]
                base = base[~np.isin(base_labels, active_arr)]

            if ids is not None and collected:
                collected_arr = np.fromiter((int(x) for x in collected), dtype=np.int64)
                base = base[~np.isin(np.asarray(ids)[base], collected_arr)]

        # Базовые значки (ТП/статуи/подземелья) на наземном обзоре — только
        # надземные. А выбранные цели (active) не прячем по уровню: при
        # выходе из многоуровневого режима синей кнопкой слоёв значки других
        # уровней остаются на карте, а фильтрует их «слой целей»
        # (active уже отфильтрован контроллером по target_layer).
        ug = getattr(pd, "underground", None)
        if ug is not None and len(base) > 0:
            ug_arr = np.asarray(ug, dtype=bool)
            base = base[~ug_arr[base]]
        return active, base

    def hidden_point_indices(self) -> np.ndarray:
        """Индексы собранных/скрытых точек активных (или базовых) категорий."""
        if not self.show_hidden:
            return np.zeros(0, dtype=np.int64)
        pd = self.app.points_db
        collected = getattr(self.app, "collected_ids", None) or ()
        if not collected:
            return np.zeros(0, dtype=np.int64)
        index_by_id = getattr(pd, "index_by_id", None)
        if not isinstance(index_by_id, dict):
            return np.zeros(0, dtype=np.int64)
        active_types = {int(x) for x in (getattr(self.app, "active_types", None) or ())}
        base_types = getattr(pd, "base_map_types", None)
        if base_types is None:
            base_types = base_map_type_ids(getattr(pd, "categories", None))
        base_types = {int(x) for x in (base_types or ())}
        if not active_types and not base_types:
            return np.zeros(0, dtype=np.int64)
        labels = getattr(pd, "label_ids", None)
        ug = getattr(pd, "underground", None)
        floor = self._active_floor()
        out = []
        for pid in collected:
            try:
                idx = index_by_id.get(int(pid))
            except (TypeError, ValueError):
                idx = None
            if idx is None:
                continue
            lab = int(labels[idx]) if labels is not None else -1
            if lab not in active_types and lab not in base_types:
                continue
            if floor is not None:
                try:
                    fid = int(pd.floor_id[idx])
                except Exception:
                    continue
                if fid != int(floor.id):
                    continue
            out.append(int(idx))
        if not out:
            return np.zeros(0, dtype=np.int64)
        return np.asarray(sorted(set(out)), dtype=np.int64)

    def _icon_for_label(self, label_id: int) -> Optional[QPixmap]:
        """QPixmap иконки категории (кэшируется); None -> рисуем фигуру."""
        key = int(label_id)
        if key in self._icon_cache:
            return self._icon_cache[key]
        pd = self.app.points_db
        path = None
        label_icons = getattr(pd, "label_icons", None)
        if isinstance(label_icons, dict):
            path = label_icons.get(key)
        pm = QPixmap(path) if path else QPixmap()
        if pm.isNull():
            self._icon_cache[key] = None
            return None
        self._icon_cache[key] = pm
        return pm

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

        # 1b. подложка подземного этажа: сначала затемнённый следующий уровень
        # (как фон-стопка в игре), затем активный уровень полностью.
        floor = self._active_floor()
        if floor is not None:
            p.fillRect(self.rect(), QColor(6, 10, 16, 145))
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            for bg_floor in self.background_floors(floor):
                pm_bg = self._overlay_pixmap(bg_floor)
                if pm_bg is None:
                    continue
                bx0, by0 = md.hoyolab_to_map(float(bg_floor.lx), float(bg_floor.ly))
                bx1, by1 = md.hoyolab_to_map(float(bg_floor.rx), float(bg_floor.ry))
                btl = self.map_to_screen(bx0, by0)
                bbr = self.map_to_screen(bx1, by1)
                p.save()
                p.setOpacity(0.32)
                p.drawPixmap(QRectF(btl, bbr), pm_bg, QRectF(pm_bg.rect()))
                p.restore()
            pm = self._overlay_pixmap(floor)
            if pm is not None:
                ox0, oy0 = md.hoyolab_to_map(float(floor.lx), float(floor.ly))
                ox1, oy1 = md.hoyolab_to_map(float(floor.rx), float(floor.ry))
                stl = self.map_to_screen(ox0, oy0)
                sbr = self.map_to_screen(ox1, oy1)
                p.save()
                p.setOpacity(1.0)
                p.drawPixmap(QRectF(stl, sbr), pm, QRectF(pm.rect()))
                p.restore()

        # 2. точки HoYoLAB: базовые значки ТП/статуй/подземелий (без подписей)
        #    и выбранные в фильтре цели (с подписями на крупном масштабе)
        pd = self.app.points_db
        if self.show_hoyolab:
            active_idx, base_idx = self.visible_point_layers()
            hidden_idx = self.hidden_point_indices() if self.show_hidden else None
            colors = self.app.group_colors
            shapes_arr = getattr(pd, "shape_index", None)
            labels_arr = getattr(pd, "label_ids", None)
            badge_cache = {}

            def _level_badge(point_idx: int):
                if point_idx in badge_cache:
                    return badge_cache[point_idx]
                res = self._point_level_badge(point_idx, floor)
                badge_cache[point_idx] = res
                return res

            def _draw_level_badge(sx: float, sy: float, size: float, same_level: bool):
                # PNG-иконка слоёв из игры (синяя — тот же уровень, тёмная — другой).
                r = max(5.5, size * 0.30)
                draw_level_badge(p, sx + size * 0.33, sy + size * 0.33, r, same_level)

            def _draw_layer(layer_idx, *, labeled: bool, max_drawn: int,
                            hidden: bool = False):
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
                    rgb = colors[gi % len(colors)]
                    icon_pm = None
                    if labels_arr is not None:
                        icon_pm = self._icon_for_label(int(labels_arr[i]))
                    if hidden:
                        if icon_pm is not None:
                            size = 20.0 if len(sel) < 260 else 15.0
                            p.save()
                            p.setOpacity(0.34)
                            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                            p.drawPixmap(
                                QRectF(float(sx[j]) - size / 2.0,
                                       float(sy[j]) - size / 2.0, size, size),
                                icon_pm, QRectF(icon_pm.rect()),
                            )
                            p.restore()
                        else:
                            rgba = QColor(*rgb)
                            rgba.setAlpha(80)
                            draw_marker(p, int(shapes_arr[i]) if shapes_arr is not None else 0,
                                        float(sx[j]), float(sy[j]), radius, rgba,
                                        outline=QColor(8, 12, 18, 90), outline_width=1.0)
                        continue
                    if icon_pm is not None:
                        size = 20.0 if len(sel) < 260 else 15.0
                        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                        p.drawPixmap(
                            QRectF(float(sx[j]) - size / 2.0,
                                   float(sy[j]) - size / 2.0, size, size),
                            icon_pm, QRectF(icon_pm.rect()),
                        )
                    else:
                        size = 14.0 if len(sel) < 260 else 11.0
                        sh = int(shapes_arr[i]) if shapes_arr is not None else 0
                        draw_marker(p, sh, float(sx[j]), float(sy[j]), radius,
                                    QColor(*rgb),
                                    outline=QColor(8, 12, 18, 210), outline_width=1.2)
                    has_levels, same_level = _level_badge(i)
                    if has_levels:
                        _draw_level_badge(float(sx[j]), float(sy[j]), max(14.0, size),
                                          same_level)
                if labeled and self.scale > 0.42 and len(sel) <= 90:
                    f = p.font()
                    f.setPointSizeF(8.0)
                    p.setFont(f)
                    for j in range(len(sel)):
                        i = int(layer_idx[sel[j]])
                        name = pd.names[i]
                        if len(name) > 26:
                            name = name[:25] + "…"
                        tx, ty = float(sx[j]) + 6.0, float(sy[j]) - 4.0
                        p.setPen(QColor(0, 0, 0, 210))
                        p.drawText(QPointF(tx + 1, ty + 1), name)
                        p.setPen(QColor(236, 242, 248, 235))
                        p.drawText(QPointF(tx, ty), name)

            # сначала полупрозрачные собранные метки, затем базовые значки и цели
            if hidden_idx is not None:
                _draw_layer(hidden_idx, labeled=False,
                            max_drawn=self.MAX_POINTS_DRAWN * 2, hidden=True)
            _draw_layer(base_idx, labeled=False, max_drawn=self.MAX_BASE_POINTS_DRAWN)
            _draw_layer(active_idx, labeled=True, max_drawn=self.MAX_POINTS_DRAWN)

        # 2b. слой «Только подземные»: все пещеры/подземные локации на карте
        if self._is_underground_layer() and floor is None:
            self._draw_cave_markers(p, vx0, vy0, vx1, vy1)

        # 3. подсвеченная точка из поиска
        if self.highlight_point is not None:
            hp = self.map_to_screen(*self.highlight_point)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 230), 2.2))
            p.drawEllipse(hp, 11.0, 11.0)
            p.setPen(QPen(QColor(77, 184, 255, 230), 1.6))
            p.drawEllipse(hp, 15.0, 15.0)

        # 4. игрок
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
            f = p.font()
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

        # 4b. бейдж активного подземного этажа
        if floor is not None:
            text = f"Подземная карта: {floor.name}"
            if len(text) > 54:
                text = text[:53] + "…"
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(text)
            br = QRectF(14.0, 14.0, tw + 26.0, 28.0)
            path = QPainterPath()
            path.addRoundedRect(br, 8.0, 8.0)
            p.fillPath(path, QColor(10, 15, 22, 228))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(124, 196, 255, 150), 1.2))
            p.drawPath(path)
            p.setPen(QColor("#dff1ff"))
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, text)

        # 5. подсказка режима
        banner = None
        if self.mode == "pick":
            banner = "Кликните по карте в месте, где сейчас игрок  ·  Esc — отмена"
        if banner:
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(banner)
            br = QRectF((w - tw) / 2.0 - 14.0, 12.0, tw + 28.0, 30.0)
            path = QPainterPath()
            path.addRoundedRect(br, 8.0, 8.0)
            p.fillPath(path, QColor(10, 15, 22, 228))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(77, 184, 255, 140), 1.2))
            p.drawPath(path)
            p.setPen(QColor("#e6edf3"))
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, banner)

    # --------------------------------------------------------------- hit-test
    def hoyo_at(self, pos: QPointF) -> Optional[int]:
        if not self.show_hoyolab:
            return None
        active_idx, base_idx = self.visible_point_layers()
        parts = [x for x in (active_idx, base_idx) if x is not None and len(x) > 0]
        if self.show_hidden:
            hid = self.hidden_point_indices()
            if hid is not None and len(hid) > 0:
                parts.append(hid)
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
            cave_gid = self.cave_at(pos)
            if cave_gid is not None:
                self.select_cave(int(cave_gid))
                return
            point_idx = self.hoyo_at(pos)
            if point_idx is not None:
                pd = self.app.points_db
                # Полупрозрачная собранная метка: клик возвращает её на карту.
                if self.show_hidden and self._is_collected(point_idx):
                    restore = getattr(self.app, "restore_collected", None)
                    if callable(restore):
                        restore(int(pd.ids[point_idx]))
                        self.update()
                        return
                # Ctrl+ЛКМ по метке на полной карте (F9): отметить собранной /
                # вернуть на карту (быстрая отметка без меню).
                if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                    toggle = getattr(self.app, "toggle_point_collected", None)
                    if callable(toggle):
                        toggle(int(point_idx))
                        self.update()
                        return
                self.highlight_point = (float(pd.px[point_idx]), float(pd.py[point_idx]))
                self.set_context_point(point_idx)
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
        if self._panning and self._pan_last is not None:
            delta = pos - self._pan_last
            self._pan_last = pos
            self.center = QPointF(self.center.x() - delta.x() / self.scale,
                                  self.center.y() - delta.y() / self.scale)
            self._clamp_center()
            self.update()
        self.win.on_canvas_hover(mx, my, self.hoyo_at(pos))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self._panning:
                self._panning = False
                self._pan_last = None
                self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode == "normal"
                               else Qt.CursorShape.CrossCursor)
        super().mouseReleaseEvent(event)

    def _is_collected(self, point_idx: int) -> bool:
        pd = self.app.points_db
        collected = getattr(self.app, "collected_ids", None) or ()
        try:
            return int(pd.ids[int(point_idx)]) in {int(x) for x in collected}
        except (IndexError, TypeError, ValueError):
            return False

    def contextMenuEvent(self, event):
        pos = QPointF(event.pos())
        mx, my = self.screen_to_map(pos)
        inside = 0 <= mx <= self.mapdata.map_w and 0 <= my <= self.mapdata.map_h
        menu = QMenu(self)
        act_pick = menu.addAction("Указать здесь позицию игрока")
        act_copy = menu.addAction("Скопировать координаты")
        for act in (act_pick, act_copy):
            act.setEnabled(inside)
        act_restore = None
        act_mark = None
        point_idx = self.hoyo_at(pos) if self.show_hoyolab else None
        if point_idx is not None:
            pd = self.app.points_db
            if self._is_collected(point_idx):
                act_restore = menu.addAction(
                    f"Вернуть метку «{pd.names[int(point_idx)]}» (снять сбор)"
                )
            else:
                act_mark = menu.addAction(
                    f"Отметить собранной: «{pd.names[int(point_idx)]}»"
                )
        act_cave = None
        cave_gid = self.cave_at(pos)
        if cave_gid is not None:
            ud = self._ud()
            g = ud.group(cave_gid) if ud is not None else None
            act_cave = menu.addAction(
                f"Войти в эту пещеру: {g.title if g is not None else cave_gid}"
            )
        chosen = menu.exec(event.globalPos())
        if chosen is None:
            return
        if chosen is act_pick and inside:
            self.app.set_player_position_from_map(mx, my)
        elif chosen is act_copy and inside:
            QApplication.clipboard().setText(f"{mx:.1f}, {my:.1f}")
        elif act_cave is not None and chosen is act_cave and cave_gid is not None:
            self.canvas_clear_context()
            self.set_underground_group(int(cave_gid))
            self.update()
        elif act_restore is not None and chosen is act_restore:
            restore = getattr(self.app, "restore_collected", None)
            if callable(restore) and point_idx is not None:
                restore(int(self.app.points_db.ids[point_idx]))
                self.update()
        elif act_mark is not None and chosen is act_mark:
            mark = getattr(self.app, "mark_point_collected", None)
            if callable(mark) and point_idx is not None:
                mark(int(point_idx))
                self.update()

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Escape:
            if self.mode != "normal":
                self.set_mode("normal")
                return
        super().keyPressEvent(event)


class MapWindow(QWidget):
    """Окно интерактивной карты: поиск, точки и подземные карты HoYoLAB."""

    def __init__(self, controller):
        super().__init__()
        self.app = controller
        self.setWindowTitle("Genshin Smart Overlay — карта и точки HoYoLAB")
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

        title = QLabel("Карта и точки HoYoLAB")
        title.setObjectName("title")
        sl.addWidget(title)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        sl.addWidget(self.tabs, 1)

        # ------------------------------------------------ вкладка «Поиск»
        tab_search = QWidget()
        self.tab_search = tab_search
        ts = QVBoxLayout(tab_search)
        ts.setContentsMargins(0, 6, 0, 0)
        ts.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Поиск: сундук, фея, точка телепортации…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self.on_search_changed)
        ts.addWidget(self.search_edit)

        self.result_count_lbl = QLabel("")
        self.result_count_lbl.setObjectName("muted")
        ts.addWidget(self.result_count_lbl)

        self.result_list = QListWidget()
        self.result_list.setIconSize(QSize(20, 20))
        self.result_list.itemClicked.connect(self.on_result_clicked)
        ts.addWidget(self.result_list, 1)

        hint = QLabel(
            "Поиск идёт по всем точкам HoYoLAB. Подземные точки открываются "
            "на своём этаже подземной карты; на наземной карте они скрыты."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        ts.addWidget(hint)

        row1 = QHBoxLayout()
        self.btn_pick = QPushButton("Указать мою позицию")
        self.btn_pick.clicked.connect(self.toggle_pick_mode)
        row1.addWidget(self.btn_pick)
        btn_fit = QPushButton("Вся карта")
        btn_fit.clicked.connect(self.canvas.fit_all)
        row1.addWidget(btn_fit)
        ts.addLayout(row1)

        row2 = QHBoxLayout()
        self.zoom_lbl = QLabel("Масштаб: 14%")
        self.zoom_lbl.setObjectName("muted")
        row2.addWidget(self.zoom_lbl)
        row2.addStretch(1)
        self.btn_undo = QPushButton("Отменить последний сбор")
        self.btn_undo.clicked.connect(self.app.undo_last_collect)
        row2.addWidget(self.btn_undo)
        ts.addLayout(row2)

        self.btn_mark_point = QPushButton("Отметить точку собранной")
        self.btn_mark_point.setEnabled(False)
        self.btn_mark_point.setToolTip(
            "Отмечает выбранную на карте или в поиске точку как собранную.\n"
            "На карте это также делается Ctrl+ЛКМ по метке или через ПКМ → "
            "«Отметить собранной»."
        )
        self.btn_mark_point.clicked.connect(self.on_mark_selected_clicked)
        ts.addWidget(self.btn_mark_point)

        # --------------------------------------------- вкладка «Точки HoYoLAB»
        tab_points = QWidget()
        self.tab_points = tab_points
        tp = QVBoxLayout(tab_points)
        tp.setContentsMargins(0, 6, 0, 0)
        tp.setSpacing(8)

        self.chk_points = QCheckBox("Показывать точки HoYoLAB на карте")
        self.chk_points.setChecked(True)
        self.chk_points.setToolTip("Общий показ точек; какие именно категории видны — выбирается ниже")
        self.chk_points.toggled.connect(self.on_toggle_points)
        tp.addWidget(self.chk_points)

        hint2 = QLabel("Отметьте категории — их точки станут целями HUD/радара и появятся "
                       "на карте с названиями. Слой «Только подземные» показывает все пещеры "
                       "с кнопкой «Войти в эту пещеру» (вкладка «Пещеры» и маркеры на карте). "
                       "Отметить точку собранной можно на карте: Ctrl+ЛКМ по метке, ПКМ → "
                       "«Отметить собранной» или кнопкой на вкладке «Поиск».")
        hint2.setObjectName("muted")
        hint2.setWordWrap(True)
        tp.addWidget(hint2)

        self.category_panel = CategoryFilterPanel(
            self.app.points_db.categories, self.app.active_types, self,
            layer=getattr(self.app, "target_layer", "all"),
            data_dir=getattr(self.app.points_db, "data_dir", "data"),
        )
        self.category_panel.selection_changed.connect(self.on_categories_changed)
        self.category_panel.layer_changed.connect(self.on_layer_changed)
        tp.addWidget(self.category_panel, 1)

        # --------------------------------------------- вкладка «Пещеры»
        self.tab_caves = QWidget()
        tc = QVBoxLayout(self.tab_caves)
        tc.setContentsMargins(0, 6, 0, 0)
        tc.setSpacing(8)
        cave_hint = QLabel(
            "Все подземные локации (пещеры) из базы HoYoLAB. Нажмите "
            "«Войти в эту пещеру», чтобы открыть её этаж на карте."
        )
        cave_hint.setObjectName("muted")
        cave_hint.setWordWrap(True)
        tc.addWidget(cave_hint)
        self.cave_search_edit = QLineEdit()
        self.cave_search_edit.setPlaceholderText("Поиск пещеры/подземной локации…")
        self.cave_search_edit.setClearButtonEnabled(True)
        self.cave_search_edit.textChanged.connect(self.on_cave_search_changed)
        tc.addWidget(self.cave_search_edit)
        self.cave_count_lbl = QLabel("")
        self.cave_count_lbl.setObjectName("muted")
        tc.addWidget(self.cave_count_lbl)
        self.cave_list = QListWidget()
        self.cave_list.setSpacing(3)
        tc.addWidget(self.cave_list, 1)
        self._cave_items = {}
        self._cave_buttons = {}
        self._populate_caves_tab()

        # Вкладка HoYoLAB-меток идёт ПЕРВОЙ, «Поиск» — второй, «Пещеры» — третьей.
        self.tabs.addTab(tab_points, "Точки HoYoLAB")
        self.tabs.addTab(tab_search, "Поиск")
        self.tabs.addTab(self.tab_caves, "Пещеры")
        self._update_points_tab_title()

        self.chk_hidden = QCheckBox("Скрытые метки")
        self.chk_hidden.setChecked(bool(self.canvas.show_hidden))
        self.chk_hidden.setToolTip(
            "Показывать собранные (скрытые) метки полупрозрачными. "
            "Клик по такой метке на карте или ПКМ → «Вернуть метку» снимает отметку сбора."
        )
        self.chk_hidden.toggled.connect(self.on_toggle_hidden)
        sl.addWidget(self.chk_hidden)

        self.info_lbl = QLabel("ЛКМ — панорама/выбор · Ctrl+ЛКМ — отметить собранной · "
                               "Колесо — зум · ПКМ — меню · значок справа — подземные карты")
        self.info_lbl.setObjectName("muted")
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setMinimumHeight(44)
        self.info_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        sl.addWidget(self.info_lbl)

        root.addWidget(side)

        # Восстановить сохранённый режим «Многоуровневая карта» (после создания
        # всех виджетов окна, чтобы on_underground_changed уже мог писать в info_lbl).
        if self.canvas.multi_level_mode:
            self.canvas.set_multi_level(True, persist=False)

    def _populate_caves_tab(self):
        """Заполнить вкладку «Пещеры»: все подземные локации + кнопка входа."""
        ud = getattr(self.canvas, "underground_data", None)
        groups = sorted(
            (getattr(ud, "groups", None) or []),
            key=lambda g: (g.title.lower(), int(g.id)),
        )
        self.cave_list.clear()
        self._cave_items.clear()
        self._cave_buttons.clear()
        for g in groups:
            gid = int(g.id)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, gid)
            item.setToolTip(f"{g.title} — этажей: {len(g.floors)}")
            item.setSizeHint(QSize(300, 44))
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(6, 3, 6, 3)
            hl.setSpacing(6)
            lbl = QLabel(f"{g.title}\nэтажей: {len(g.floors)}")
            lbl.setStyleSheet("color: #e6edf3; font-size: 11px; background: transparent;")
            lbl.setToolTip(g.title)
            hl.addWidget(lbl, 1)
            btn = QPushButton("Войти в эту пещеру")
            btn.setObjectName("primary")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(26)
            btn.setToolTip(f"Открыть подземную карту: {g.title}")
            btn.clicked.connect(lambda _checked=False, gid=gid: self.enter_cave(gid))
            hl.addWidget(btn)
            self.cave_list.addItem(item)
            self.cave_list.setItemWidget(item, row)
            self._cave_items[gid] = item
            self._cave_buttons[gid] = btn
        self._update_caves_count()

    def _update_caves_count(self, shown: Optional[int] = None):
        total = self.cave_list.count()
        if shown is None:
            shown = sum(1 for r in range(total) if not self.cave_list.item(r).isHidden())
        if hasattr(self, "cave_count_lbl"):
            self.cave_count_lbl.setText(f"Показано пещер: {shown} из {total}")
        if hasattr(self, "tabs"):
            self.tabs.setTabText(2, f"Пещеры ({total})")

    def on_cave_search_changed(self, text: str):
        q = str(text or "").strip().lower()
        shown = 0
        for gid, item in self._cave_items.items():
            title = item.toolTip().lower()
            hidden = bool(q) and q not in title
            item.setHidden(hidden)
            row = self.cave_list.itemWidget(item)
            if row is not None:
                row.setVisible(not hidden)
            if not hidden:
                shown += 1
        self._update_caves_count(shown)

    def enter_cave(self, group_id: int) -> bool:
        """Открыть выбранную пещеру (подземную локацию) на её этаже."""
        ok = bool(self.canvas.set_underground_group(int(group_id)))
        if ok:
            self.canvas.setFocus()
        return ok

    def on_cave_selected(self, group_id: int):
        """Синхронизировать выбор пещеры на карте со списком вкладки."""
        item = getattr(self, "_cave_items", {}).get(int(group_id))
        if item is not None:
            self.cave_list.setCurrentItem(item)
            self.cave_list.scrollToItem(item)

    def on_mark_selected_clicked(self):
        idx = self.canvas.selected_point_idx
        if idx is None:
            self.info_lbl.setText(
                "Сначала выберите точку на карте или в поиске (ЛКМ по метке)."
            )
            return
        toggle = getattr(self.app, "toggle_point_collected", None)
        if callable(toggle):
            toggle(int(idx))
            self.on_point_picked(int(idx))

    def on_collected_changed(self):
        """Обновить окно карты после отметки/возврата точки (F9)."""
        self._update_points_tab_title()
        if self.canvas.selected_point_idx is not None:
            try:
                self.on_point_picked(int(self.canvas.selected_point_idx))
            except Exception:
                pass
        self.canvas.update()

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
        self.show()
        self.raise_()
        self.activateWindow()
        self.canvas._place_overlays()
        _force_window_foreground(self)

    def show_on_categories(self):
        """Открыть окно карты сразу на вкладке выбора категорий точек."""
        self.show_window()
        self.tabs.setCurrentIndex(0)

    def toggle(self):
        if self.isVisible():
            self.hide()
        else:
            self.show_window()

    def _update_points_tab_title(self):
        self.tabs.setTabText(0, f"Точки HoYoLAB ({len(self.app.active_types)})")

    def on_toggle_hidden(self, checked: bool):
        self.canvas.show_hidden = bool(checked)
        self.canvas._store_setting("show_hidden", bool(checked))
        self.canvas.update()

    def on_categories_changed(self, types):
        if self._syncing_categories:
            return
        self.app.set_active_types(types)

    def on_layer_changed(self, layer):
        if self._syncing_categories:
            return
        fn = getattr(self.app, "set_target_layer", None)
        if callable(fn):
            fn(layer)

    def on_active_types_changed(self):
        """Вызов из контроллера после изменения active_types (в т.ч. из HUD-фильтра)."""
        self._syncing_categories = True
        try:
            self.category_panel.set_selected_types(self.app.active_types)
        finally:
            self._syncing_categories = False
        self._update_points_tab_title()
        self.canvas.update()

    def on_target_layer_changed(self):
        """Вызов из контроллера после изменения слоя целей."""
        self._syncing_categories = True
        try:
            self.category_panel.set_layer(getattr(self.app, "target_layer", "all"), emit=False)
        finally:
            self._syncing_categories = False
        layer = getattr(self.app, "target_layer", "all")
        # Слой «Только подземные»: показываем вкладку со ВСЕМИ пещерами и
        # кнопками «Войти в эту пещеру» у каждой.
        if layer == "underground":
            self.tabs.setCurrentWidget(self.tab_caves)
        elif self.tabs.currentWidget() is self.tab_caves:
            self.tabs.setCurrentWidget(self.tab_points)
        self.canvas.update()

    def hide_to_tray(self):
        """Скрыть карту в трей (приложение остаётся в трее)."""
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

    # ---------------------------------------------------------------- search
    def on_search_changed(self, text: str):
        q = text.strip()
        self.result_list.clear()
        self.result_count_lbl.setText("")
        if not q:
            return
        pd = self.app.points_db
        shapes_arr = getattr(pd, "shape_index", None)
        for idx in pd.search(q, limit=60):
            sh = int(shapes_arr[idx]) if shapes_arr is not None else 0
            icon_path = pd.icon_for_index(idx) if hasattr(pd, "icon_for_index") else None
            glyph = "   " if icon_path else f"{shape_glyph(sh)}  "
            line = f"{glyph}{pd.names[idx]}  ·  {pd.groups[idx]}"
            if hasattr(pd, "is_underground") and pd.is_underground(idx):
                line += f"  ·  подзем. {pd.floor_label(idx)}"
            item = QListWidgetItem(QIcon(icon_path), line) if icon_path else QListWidgetItem(line)
            item.setData(Qt.ItemDataRole.UserRole, ("point", int(idx)))
            gi = int(pd.group_index[idx])
            colors = self.app.group_colors
            item.setForeground(QColor(*colors[gi % len(colors)]))
            self.result_list.addItem(item)
        self.result_count_lbl.setText(f"Найдено: {self.result_list.count()}")

    def on_result_clicked(self, item: QListWidgetItem):
        data = item.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, ident = data
        if kind != "point":
            return
        idx = int(ident)
        pd = self.app.points_db
        self.canvas.setFocus()
        is_ug = hasattr(pd, "is_underground") and pd.is_underground(idx)
        linked = (not is_ug and hasattr(pd, "groups_for_index")
                  and bool(pd.groups_for_index(idx)))
        if not is_ug and not linked and self.canvas.underground_enabled:
            self.canvas.set_underground_enabled(False)
        self.canvas.highlight_point = (float(pd.px[idx]), float(pd.py[idx]))
        # Выбор подземной метки или входа сам открывает нужный этаж/локацию.
        self.canvas.set_context_point(idx)
        self.canvas.center_on(float(pd.px[idx]), float(pd.py[idx]),
                              scale=max(self.canvas.scale, 0.55))
        self.on_point_picked(idx)

    def on_point_picked(self, point_idx: int):
        pd = self.app.points_db
        name, group = pd.names[point_idx], pd.groups[point_idx]
        snap = self.app.service.get_snapshot()
        extra = ""
        if snap.has_position:
            d = math.hypot(pd.px[point_idx] - snap.map_x,
                           pd.py[point_idx] - snap.map_y) * self.app.mapdata.meters_per_px
            extra = f"\nДо игрока: {d:.0f} м"
        shapes_arr = getattr(pd, "shape_index", None)
        sh = int(shapes_arr[point_idx]) if shapes_arr is not None else 0
        floor_line = ""
        if hasattr(pd, "is_underground") and pd.is_underground(point_idx):
            floor_line = f"\nПодземный этаж: {pd.floor_names[point_idx]}"
        hidden_line = ""
        if self.canvas._is_collected(point_idx):
            hidden_line = ("\nМетка собрана (скрыта). Клик по ней при включённых "
                           "«Скрытых метках» вернёт метку на карту.")
        self.info_lbl.setText(
            f"{shape_glyph(sh)} {name}\n{group}{floor_line}{extra}{hidden_line}"
        )
        btn = getattr(self, "btn_mark_point", None)
        if btn is not None:
            collected = self.canvas._is_collected(point_idx)
            btn.setEnabled(True)
            btn.setText("Вернуть метку (снять сбор)" if collected
                        else "Отметить точку собранной")

    # ---------------------------------------------------------------- modes
    def toggle_pick_mode(self):
        self.canvas.set_mode("normal" if self.canvas.mode == "pick" else "pick")
        self.canvas.setFocus()

    def on_mode_changed(self, mode: str):
        self.btn_pick.setText("Отмена" if mode == "pick" else "Указать мою позицию")

    def on_zoom_changed(self, scale: float):
        self.zoom_lbl.setText(f"Масштаб: {int(round(scale * 100))}%")

    def on_toggle_points(self, checked: bool):
        self.canvas.show_hoyolab = bool(checked)
        self.canvas.update()

    def on_underground_changed(self, enabled: bool, floor):
        if enabled and floor is not None:
            self.info_lbl.setText(
                f"Подземная карта: {floor.name}\n"
                "Точки этажа показаны на подложке; значок справа переключает этажи. "
                "В игре трекинг подхватывает подземный этаж по карте/значкам слоёв."
            )
        elif enabled:
            self.info_lbl.setText(
                "Многоуровневая карта: выберите подземную локацию и этаж в панели справа.\n"
                "Подземные цели видны на обзоре; в игре трекинг подхватывает этаж по карте."
            )
        else:
            self.info_lbl.setText(
                "Карта Тейвата. Значок справа — подземные карты; слой «Только подземные» "
                "показывает все пещеры с кнопкой входа."
            )

    # ---------------------------------------------------------------- info
    def on_canvas_hover(self, mx: float, my: float, point_idx: Optional[int]):
        parts = [f"X: {mx:.0f}  Y: {my:.0f}"]
        snap = self.app.service.get_snapshot()
        if snap.has_position:
            d = math.hypot(mx - snap.map_x, my - snap.map_y) * self.app.mapdata.meters_per_px
            parts.append(f"до игрока: {d:.0f} м")
        line = " · ".join(parts)
        if point_idx is not None:
            pd = self.app.points_db
            shapes_arr = getattr(pd, "shape_index", None)
            sh = int(shapes_arr[point_idx]) if shapes_arr is not None else 0
            extra = ""
            if hasattr(pd, "is_underground") and pd.is_underground(point_idx):
                extra = f" · этаж {pd.floor_names[point_idx]}"
            if self.canvas._is_collected(point_idx):
                extra += " · собрана (клик — вернуть)"
            line = f"{shape_glyph(sh)} {pd.names[point_idx]} ({pd.groups[point_idx]}){extra} · {line}"
        else:
            line += ("\nЛКМ — панорама · Колесо — зум · ПКМ — меню · "
                     "значок справа — подземные карты")
        self.info_lbl.setText(line)
