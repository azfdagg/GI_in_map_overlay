"""Фигуры маркеров точек: у каждой категории HoYoLAB своя фигура.

Список общий для HUD (Unicode-глифы в списке целей) и для QPainter-отрисовки
на радаре и холсте карты (см. ``map_overlay/ui/markers.py``).
"""

# Порядок фигур должен совпадать с порядком в markers.shape_path().
SHAPE_GLYPHS = ("●", "■", "◆", "▲", "▼", "★", "✚", "⬢", "✖", "⬟", "✦", "♥")
SHAPE_NAMES = (
    "circle", "square", "diamond", "triangle_up", "triangle_down", "star",
    "cross", "hexagon", "x", "pentagon", "star4", "heart",
)
SHAPE_COUNT = len(SHAPE_GLYPHS)


def shape_for_index(index: int) -> int:
    """Нормализовать номер фигуры (по кругу)."""
    return int(index) % SHAPE_COUNT


def shape_glyph(shape: int) -> str:
    """Unicode-символ фигуры для HTML-списка целей HUD."""
    return SHAPE_GLYPHS[shape_for_index(shape)]
