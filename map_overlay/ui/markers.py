"""Отрисовка фигур-маркеров точек (QPainter) для радара и холста карты."""

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen

from ..shapes import SHAPE_NAMES, shape_for_index



def _as_color(value) -> QColor:
    if isinstance(value, QColor):
        return value
    return QColor(*value[:3])


def _poly_path(points) -> QPainterPath:
    path = QPainterPath()
    first = points[0]
    path.moveTo(float(first[0]), float(first[1]))
    for x, y in points[1:]:
        path.lineTo(float(x), float(y))
    path.closeSubpath()
    return path


def _regular_polygon(cx: float, cy: float, r: float, sides: int, start_angle: float = -math.pi / 2):
    pts = []
    for i in range(sides):
        a = start_angle + i * 2.0 * math.pi / sides
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _star_polygon(cx: float, cy: float, r: float, spikes: int, inner: float, start_angle: float = -math.pi / 2):
    pts = []
    for i in range(spikes * 2):
        a = start_angle + i * math.pi / spikes
        rr = r if i % 2 == 0 else r * inner
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def _rotate(points, cx: float, cy: float, angle: float):
    c, s = math.cos(angle), math.sin(angle)
    out = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return out


def shape_path(shape: int, cx: float, cy: float, r: float) -> QPainterPath:
    """Построить путь фигуры ``shape`` с центром (cx, cy) и радиусом r."""
    name = SHAPE_NAMES[shape_for_index(shape)]
    path = QPainterPath()
    if name == "circle":
        path.addEllipse(QPointF(cx, cy), r, r)
        return path
    if name == "square":
        half = r * 0.84
        path.addRect(QRectF(cx - half, cy - half, 2.0 * half, 2.0 * half))
        return path
    if name == "diamond":
        pts = [(cx, cy - r * 1.12), (cx + r * 1.0, cy),
               (cx, cy + r * 1.12), (cx - r * 1.0, cy)]
        return _poly_path(pts)
    if name == "triangle_up":
        pts = [(cx, cy - r * 1.05), (cx + r * 1.0, cy + r * 0.82),
               (cx - r * 1.0, cy + r * 0.82)]
        return _poly_path(pts)
    if name == "triangle_down":
        pts = [(cx, cy + r * 1.05), (cx + r * 1.0, cy - r * 0.82),
               (cx - r * 1.0, cy - r * 0.82)]
        return _poly_path(pts)
    if name == "star":
        return _poly_path(_star_polygon(cx, cy, r * 1.12, 5, 0.46))
    if name == "cross":
        t, s = r * 0.33, r * 1.0
        pts = [(cx + t, cy - s), (cx + t, cy - t), (cx + s, cy - t), (cx + s, cy + t),
               (cx + t, cy + t), (cx + t, cy + s), (cx - t, cy + s), (cx - t, cy + t),
               (cx - s, cy + t), (cx - s, cy - t), (cx - t, cy - t), (cx - t, cy - s)]
        return _poly_path(pts)
    if name == "hexagon":
        return _poly_path(_regular_polygon(cx, cy, r * 1.02, 6, 0.0))
    if name == "x":
        t, s = r * 0.33, r * 1.0
        pts = [(cx + t, cy - s), (cx + t, cy - t), (cx + s, cy - t), (cx + s, cy + t),
               (cx + t, cy + t), (cx + t, cy + s), (cx - t, cy + s), (cx - t, cy + t),
               (cx - s, cy + t), (cx - s, cy - t), (cx - t, cy - t), (cx - t, cy - s)]
        pts = _rotate(pts, cx, cy, math.radians(45.0))
        return _poly_path(pts)
    if name == "pentagon":
        return _poly_path(_regular_polygon(cx, cy, r * 1.05, 5))
    if name == "star4":
        return _poly_path(_star_polygon(cx, cy, r * 1.15, 4, 0.36))
    if name == "heart":
        path.moveTo(cx, cy + r * 0.98)
        path.cubicTo(cx - r * 1.35, cy + r * 0.12, cx - r * 1.02, cy - r * 1.02, cx - r * 0.42, cy - r * 0.86)
        path.cubicTo(cx - r * 0.18, cy - r * 0.80, cx, cy - r * 0.58, cx, cy - r * 0.37)
        path.cubicTo(cx, cy - r * 0.58, cx + r * 0.18, cy - r * 0.80, cx + r * 0.42, cy - r * 0.86)
        path.cubicTo(cx + r * 1.02, cy - r * 1.02, cx + r * 1.35, cy + r * 0.12, cx, cy + r * 0.98)
        path.closeSubpath()
        return path
    path.addEllipse(QPointF(cx, cy), r, r)
    return path


def draw_marker(painter: QPainter, shape: int, cx: float, cy: float, r: float,
                color, outline=None, outline_width: float = 1.2,
                filled: bool = True):
    """Нарисовать маркер-фигуру. ``filled=False`` — только контур (для целей вне радара)."""
    qcolor = _as_color(color)
    path = shape_path(shape, cx, cy, r)
    if filled:
        painter.setBrush(QBrush(qcolor))
        if outline is None:
            painter.setPen(Qt.PenStyle.NoPen)
        else:
            painter.setPen(QPen(_as_color(outline), outline_width))
    else:
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(qcolor, outline_width))
    painter.drawPath(path)
