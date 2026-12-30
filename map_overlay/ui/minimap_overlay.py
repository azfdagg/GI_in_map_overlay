"""Прозрачный click-through оверлей поверх игровой мини-карты.

Genshin рисует миникарту в левом верхнем углу клиентской области окна. Этот
виджет перекрывает всё окно игры, не принимает мышь/фокус и рисует только
маркеры выбранных целей, спроецированные на миникарту по текущей позиции и
масштабу ``snap.k``. Для телепортов/входов и подземных меток рисуется
маленький значок слоёв: синий — если мы на том же уровне, тёмный — если на
другом (как в игре).
"""

import ctypes
import os

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QWidget

from .markers import draw_marker

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011

_USER32 = None
_SetWindowPos = None
_GetLong = None
_SetLong = None
if os.name == "nt":
    try:
        _USER32 = ctypes.windll.user32
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            _GetLong = _USER32.GetWindowLongPtrW
            _SetLong = _USER32.SetWindowLongPtrW
            _GetLong.restype = ctypes.c_longlong
            _SetLong.restype = ctypes.c_longlong
            _GetLong.argtypes = [ctypes.c_void_p, ctypes.c_int]
            _SetLong.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong]
        else:
            _GetLong = _USER32.GetWindowLongW
            _SetLong = _USER32.SetWindowLongW
            _GetLong.restype = ctypes.c_long
            _SetLong.restype = ctypes.c_long
            _GetLong.argtypes = [ctypes.c_void_p, ctypes.c_int]
            _SetLong.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
        _SetWindowPos = _USER32.SetWindowPos
        _SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    except Exception:
        _USER32 = None


def _draw_level_badge(p: QPainter, cx: float, cy: float, r: float, same_level: bool):
    if same_level:
        fill = QColor("#1f8fff")
        edge = QColor(220, 242, 255, 235)
        ink = QColor(255, 255, 255, 245)
    else:
        fill = QColor(18, 24, 34, 235)
        edge = QColor(180, 195, 214, 220)
        ink = QColor(225, 235, 248, 230)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(fill)
    p.setPen(QPen(edge, max(1.0, r * 0.18)))
    p.drawEllipse(QPointF(cx, cy), r, r)
    p.setPen(QPen(ink, max(1.0, r * 0.18)))
    d = r * 0.52
    p.drawLine(QPointF(cx - d, cy + 0.15 * r), QPointF(cx, cy - d * 0.95))
    p.drawLine(QPointF(cx, cy - d * 0.95), QPointF(cx + d, cy + 0.15 * r))
    p.drawLine(QPointF(cx - d * 0.78, cy + 0.52 * r), QPointF(cx, cy + 1.10 * r))
    p.drawLine(QPointF(cx, cy + 1.10 * r), QPointF(cx + d * 0.78, cy + 0.52 * r))
    p.restore()


class MinimapOverlay(QWidget):
    """Оверлей меток поверх игровой мини-карты (не ловит клики)."""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self._snap = None
        self._icon_cache = {}
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet("background: transparent;")
        self._apply_click_through()

    # ------------------------------------------------------------- geometry
    def sync_window(self, snap) -> bool:
        """Подогнать оверлей под клиентскую область окна игры."""
        w = int(getattr(snap, "window_width", 0) or 0)
        h = int(getattr(snap, "window_height", 0) or 0)
        if w < 16 or h < 16:
            return False
        left = int(getattr(snap, "window_left", 0) or 0)
        top = int(getattr(snap, "window_top", 0) or 0)
        g = self.geometry()
        if g.x() != left or g.y() != top or g.width() != w or g.height() != h:
            self.setGeometry(left, top, w, h)
        return True

    def should_show(self, snap) -> bool:
        if snap is None:
            return False
        if int(getattr(snap, "window_width", 0) or 0) < 16:
            return False
        if not getattr(snap, "has_position", False):
            return False
        if getattr(snap, "map_open", False):
            return False
        return getattr(snap, "status", "") in ("tracking", "uncertain", "lost")

    def set_snapshot(self, snap):
        self._snap = snap
        if self.isVisible():
            self.update()

    @staticmethod
    def project_marker(dx_map: float, dy_map: float, k: float, scale: float):
        """Смещение метки в пикселях окна относительно центра миникарты.

        dx_map/dy_map — разница мировых координат (пиксели эталонной карты),
        k — масштаб миникарты (пикселей карты на нормированный пиксель экрана),
        scale — размер окна / нормированная высота (обычно window_h / 1080).
        """
        kk = max(float(k or 0.0), 0.02)
        return (float(dx_map) / kk * float(scale),
                float(dy_map) / kk * float(scale))

    # ------------------------------------------------------------ windows
    def _apply_click_through(self):
        if os.name != "nt" or _USER32 is None:
            return
        try:
            hwnd = int(self.winId())
            style = int(_GetLong(hwnd, GWL_EXSTYLE))
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
            _SetLong(hwnd, GWL_EXSTYLE, style)
            _SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
            try:
                _USER32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            except Exception:
                pass
        except Exception:
            pass

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_click_through()

    # -------------------------------------------------------------- paint
    def _icon_for_label(self, label_id: int):
        key = int(label_id)
        if key in self._icon_cache:
            return self._icon_cache[key]
        pd = getattr(self.app, "points_db", None)
        path = None
        if pd is not None:
            icons = getattr(pd, "label_icons", None)
            if isinstance(icons, dict):
                path = icons.get(key)
        pm = QPixmap(path) if path else QPixmap()
        if pm.isNull():
            self._icon_cache[key] = None
            return None
        self._icon_cache[key] = pm
        return pm

    def _marker_indices(self):
        app = self.app
        pd = getattr(app, "points_db", None)
        idx = getattr(app, "filtered_idx", None)
        if pd is None or idx is None or len(idx) == 0:
            return None, None
        return pd, idx

    def paintEvent(self, event):
        snap = self._snap
        if snap is None or not getattr(snap, "has_position", False):
            return
        if getattr(snap, "map_open", False):
            return
        pd, idx = self._marker_indices()
        if pd is None or idx is None:
            return
        w, h = float(self.width()), float(self.height())
        if w < 8 or h < 8:
            return
        settings = getattr(self.app, "settings", None) or {}
        layout = settings.get("layout", {}) if isinstance(settings, dict) else {}
        target_h = float(layout.get("target_height", 1080) or 1080)
        scale = h / target_h
        center_cfg = layout.get("minimap_center", [167.0, 126.0])
        radius_cfg = float(layout.get("minimap_radius", 96.0))
        cx = float(center_cfg[0]) * scale
        cy = float(center_cfg[1]) * scale
        radius = float(radius_cfg) * scale

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        circle = QPainterPath()
        circle.addEllipse(QPointF(cx, cy), radius, radius)
        p.save()
        p.setClipPath(circle)

        px = getattr(pd, "px", None)
        py = getattr(pd, "py", None)
        if px is None or py is None:
            p.restore()
            p.end()
            return
        import numpy as np
        dx = (np.asarray(px, dtype=np.float64)[idx] - float(snap.map_x))
        dy = (np.asarray(py, dtype=np.float64)[idx] - float(snap.map_y))
        off_x = dx / max(float(snap.k or 0.0), 0.02) * scale
        off_y = dy / max(float(snap.k or 0.0), 0.02) * scale
        dist = np.hypot(off_x, off_y)
        visible = np.nonzero(dist <= radius * 0.92)[0]
        if len(visible) == 0:
            p.restore()
            p.end()
            return
        # ближние рисуем последними (поверх)
        order = visible[np.argsort(-dist[visible])]
        colors = getattr(self.app, "group_colors", None) or [(255, 196, 61)]
        shapes_arr = getattr(pd, "shape_index", None)
        labels_arr = getattr(pd, "label_ids", None)
        groups_fn = getattr(pd, "groups_for_index", None)
        is_ug_fn = getattr(pd, "is_underground", None)
        floor_arr = getattr(pd, "floor_id", None)
        cur_floor = int(getattr(snap, "underground_floor_id", 0) or 0)
        icon_size = max(14.0, 19.0 * scale)
        badge_r = max(4.8, 6.0 * scale)

        for local in order:
            i = int(idx[int(local)])
            sx = cx + float(off_x[int(local)])
            sy = cy + float(off_y[int(local)])
            is_ug = bool(is_ug_fn(i)) if callable(is_ug_fn) else False
            try:
                linked = bool(groups_fn(i)) if callable(groups_fn) else False
            except Exception:
                linked = False
            same_level = False
            if is_ug:
                try:
                    p_floor = int(floor_arr[i])
                except Exception:
                    p_floor = 0
                same_level = cur_floor > 0 and p_floor == cur_floor
            elif linked:
                same_level = cur_floor == 0
            has_levels = is_ug or linked

            rgb = colors[int(getattr(pd, "group_index", [0] * (i + 1))[i]) % len(colors)]
            icon_pm = None
            if labels_arr is not None:
                icon_pm = self._icon_for_label(int(labels_arr[i]))
            p.save()
            if has_levels and not same_level:
                p.setOpacity(0.72)
            if icon_pm is not None:
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawPixmap(
                    QRectF(sx - icon_size / 2.0, sy - icon_size / 2.0,
                           icon_size, icon_size),
                    icon_pm, QRectF(icon_pm.rect()),
                )
            else:
                sh = int(shapes_arr[i]) if shapes_arr is not None else 0
                draw_marker(p, sh, sx, sy, max(3.6, 4.6 * scale), QColor(*rgb),
                            outline=QColor(8, 12, 18, 220), outline_width=1.3)
            p.restore()
            if has_levels:
                _draw_level_badge(p, sx + icon_size * 0.30, sy + icon_size * 0.30,
                                  badge_r, same_level)
        p.restore()
        p.end()
