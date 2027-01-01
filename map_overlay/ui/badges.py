"""Значки уровней (слоёв) карты из ресурсов игры.

Используются PNG-иконки из ``data/ui/map_icons``:

* ``UI_MarkPoint_Sign_Inside02.png`` — синий кружок со слоями (точка на том же
  уровне, что и открытая карта);
* ``UI_MarkPoint_Sign_Inside.png`` — тёмный кружок со слоями (другой уровень).

Если файлов нет, рисуется векторный fallback.
"""

import os

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap

_ICON_DIR = os.path.join("data", "ui", "map_icons")
_CACHE = {}


def level_badge_pixmap(same_level: bool):
    """QPixmap значка слоёв (синий для того же уровня, тёмный для другого)."""
    key = bool(same_level)
    if key in _CACHE:
        return _CACHE[key]
    name = "UI_MarkPoint_Sign_Inside02.png" if key else "UI_MarkPoint_Sign_Inside.png"
    pm = QPixmap(os.path.join(_ICON_DIR, name))
    if pm.isNull():
        pm = None
    _CACHE[key] = pm
    return pm


def draw_level_badge(p: QPainter, cx: float, cy: float, radius: float,
                     same_level: bool):
    """Нарисовать значок слоёв с центром (cx, cy) и радиусом radius."""
    pm = level_badge_pixmap(same_level)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    if pm is not None:
        r = float(radius)
        p.drawPixmap(QRectF(cx - r, cy - r, r * 2.0, r * 2.0), pm,
                     QRectF(pm.rect()))
        p.restore()
        return
    # Векторный fallback, если PNG-иконки недоступны.
    if same_level:
        fill = QColor("#0d9fe1")
        edge = QColor(215, 240, 255, 235)
        ink = QColor(255, 255, 255, 245)
    else:
        fill = QColor(24, 28, 36, 235)
        edge = QColor(165, 182, 204, 220)
        ink = QColor(235, 242, 250, 235)
    p.setBrush(fill)
    p.setPen(QPen(edge, max(1.0, radius * 0.16)))
    p.drawEllipse(QPointF(cx, cy), radius, radius)
    p.setPen(QPen(ink, max(1.0, radius * 0.16)))
    d = radius * 0.52
    p.drawLine(QPointF(cx - d, cy + 0.15 * radius), QPointF(cx, cy - d * 0.95))
    p.drawLine(QPointF(cx, cy - d * 0.95), QPointF(cx + d, cy + 0.15 * radius))
    p.drawLine(QPointF(cx - d * 0.78, cy + 0.52 * radius), QPointF(cx, cy + 1.10 * radius))
    p.drawLine(QPointF(cx, cy + 1.10 * radius), QPointF(cx + d * 0.78, cy + 0.52 * radius))
    p.restore()


def clear_badge_cache():
    _CACHE.clear()
