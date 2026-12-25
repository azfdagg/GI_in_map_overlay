import cv2
import numpy as np
from PyQt6.QtCore import Qt, QPointF, QRectF
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from .markers import draw_marker


class RadarWidget(QWidget):
    """Мини-радар вокруг игрока: прямоугольный вырез эталонной карты + ближайшие цели.

    ``nearby`` — список кортежей ``(dx_m, dy_m, (r,g,b), shape)``; ``shape`` —
    номер фигуры категории (см. ``map_overlay/shapes.py``). Дальние цели
    (вне видимой области радара) прижимаются к его краю и рисуются контуром,
    чтобы было видно направление на ближайшую точку нужного типа.
    """

    def __init__(self, mapdata, parent=None):
        super().__init__(parent)
        self.mapdata = mapdata
        self.setFixedHeight(146)
        self.setMinimumWidth(200)
        self.range_m = 120.0
        self.snap = None
        self.nearby = []

    def update_scene(self, snap, nearby):
        self.snap = snap
        self.nearby = list(nearby or [])
        self.update()

    @staticmethod
    def _unpack_marker(item):
        dx, dy, color = item[0], item[1], item[2]
        shape = int(item[3]) if len(item) >= 4 else 0
        return float(dx), float(dy), color, shape

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 10, 10)
        p.setClipPath(path)
        p.fillRect(self.rect(), QColor(10, 14, 20, 240))

        snap = self.snap
        if snap is None or not snap.has_position:
            p.setPen(QColor("#8b98a9"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет привязки к карте")
            p.setClipping(False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(77, 184, 255, 90), 1.2))
            p.drawPath(path)
            return

        md = self.mapdata
        # высота радара = 2*range_m; ширина — пропорционально виджету
        h_px = int(round((2.0 * self.range_m) * md.px_per_meter))
        w_px = int(round(h_px * w / float(h)))
        crop = cv2.getRectSubPix(md.map_bgr, (max(4, w_px), max(4, h_px)),
                                 (float(snap.map_x), float(snap.map_y)))
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                      QImage.Format.Format_RGB888).copy()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(QRectF(0, 0, w, h), qimg)
        # лёгкое затемнение для контраста маркеров
        p.fillRect(self.rect(), QColor(8, 12, 18, 70))

        scale_ui = (h / 2.0) / self.range_m  # px на метр
        cx, cy = w / 2.0, h / 2.0
        margin = 8.0
        for item in self.nearby:
            dx, dy, color, shape = self._unpack_marker(item)
            sx = cx + dx * scale_ui
            sy = cy + dy * scale_ui
            clamped = not (margin <= sx <= w - margin and margin <= sy <= h - margin)
            if clamped:
                # прижимаем к краю радара по направлению на цель
                vx, vy = sx - cx, sy - cy
                tx = (w / 2.0 - margin) / abs(vx) if abs(vx) > 1e-6 else float("inf")
                ty = (h / 2.0 - margin) / abs(vy) if abs(vy) > 1e-6 else float("inf")
                t = min(tx, ty)
                sx, sy = cx + vx * t, cy + vy * t
                draw_marker(p, shape, sx, sy, 4.6, color, outline_width=1.6, filled=False)
            else:
                in_range = abs(dx) <= self.range_m and abs(dy) <= self.range_m
                r = 4.4 if in_range else 3.4
                draw_marker(p, shape, sx, sy, r, color,
                            outline=QColor(8, 10, 14, 220), outline_width=1.4, filled=True)

        # игрок в центре
        c = QPointF(cx, cy)
        p.setBrush(QColor("#ffffff"))
        p.setPen(QPen(QColor(10, 14, 20, 220), 1.5))
        p.drawEllipse(c, 6.0, 6.0)
        p.setBrush(QColor("#2f9bff"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(c, 3.6, 3.6)

        # подпись диапазона
        p.setPen(QColor(230, 237, 243, 210))
        font = p.font()
        font.setPointSize(8)
        p.setFont(font)
        p.drawText(QRectF(8, h - 20, 160, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   f"±{int(self.range_m)} м по вертикали")
        p.setClipping(False)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(77, 184, 255, 120), 1.2))
        p.drawPath(path)
