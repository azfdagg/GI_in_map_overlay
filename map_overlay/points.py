import json
import os
from typing import Dict, List, Optional

import numpy as np

from .mapdata import MapData
from .shapes import SHAPE_COUNT
from .underground import UndergroundData

# Набор категорий по умолчанию (совместим с прежним filters.json).
DEFAULT_TYPES = {17, 44, 45, 46, 269, 8, 5, 6, 194, 403, 508, 626, 18, 64}

# Палитра цветов для групп точек.
GROUP_PALETTE = [
    (255, 196, 61),
    (86, 204, 242),
    (126, 231, 135),
    (255, 138, 128),
    (186, 154, 255),
    (77, 208, 225),
    (255, 167, 38),
    (244, 143, 177),
    (174, 213, 129),
    (144, 164, 174),
    (255, 213, 79),
    (128, 203, 196),
]

# Категории, которые чаще всего ищут. Используются для быстрых пресетов в фильтре.
PRESETS = {
    "Сундуки": ["сундук", "chest"],
    "Анемокулы/Геокулы и др.": ["окул", "oculus"],
    "Феи": ["фея", "seelie"],
    "Телепорты": ["точка телепортации", "статуя семи архонтов", "статуя вассалов",
                  "waypoint", "statue of the seven"],
    "Ресурсы": ["ресурс", "руда", "цветок", "растение", "specialty"],
}

# Базовые точки, которые всегда видны на карте как ориентиры (просто значки, без
# подписей и без попадания в цели HUD). В цели они превращаются только после
# выбора соответствующей категории в фильтре.
BASE_MAP_CATEGORY_NAMES = {
    "точка телепортации",
    "статуя семи архонтов",
    "статуя вассалов",
    "подземелье",
    # английские названия — на случай другой локализации базы
    "teleport waypoint",
    "statue of the seven",
    "statue of vassals",
    "domain",
}

# Радиус (в мировых координатах HoYoLAB), в котором поверхностная точка рядом с
# координатами входа группы считается входом в подземелье (ТП/пещера).
ENTRANCE_LINK_RADIUS = 60.0


def base_map_type_ids(categories) -> set:
    """id категорий ТП/статуй/подземелий (по точному названию категории)."""
    out = set()
    for key, info in (categories or {}).items():
        name = str((info or {}).get("name", "")).strip().lower().replace("ё", "е")
        if name in BASE_MAP_CATEGORY_NAMES:
            try:
                out.add(int(key))
            except (TypeError, ValueError):
                continue
    return out


class PointDatabase:
    """Все точки HoYoLAB, заранее переведённые в пиксели эталонной карты."""

    def __init__(self, mapdata: MapData, data_dir: str = "data"):
        self.mapdata = mapdata
        path = os.path.join(data_dir, "full_db.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.categories = raw["categories"]
        points = raw["points"]

        n = len(points)
        self.ids = np.empty(n, dtype=np.int64)
        self.label_ids = np.empty(n, dtype=np.int64)
        self.px = np.empty(n, dtype=np.float32)
        self.py = np.empty(n, dtype=np.float32)
        self.names: List[str] = [""] * n
        self.groups: List[str] = [""] * n
        self.group_index = np.zeros(n, dtype=np.int16)
        self.unique_groups: List[str] = []
        # Подземные слои HoYoLAB (data/underground.json).
        self.underground_data = UndergroundData(data_dir)
        self.underground = np.zeros(n, dtype=bool)
        self.floor_id = np.zeros(n, dtype=np.int64)
        self.group_id = np.zeros(n, dtype=np.int64)
        self.floor_names: List[str] = [""] * n
        self.floor_shorts: List[str] = [""] * n
        self._floor_indices: Dict[int, np.ndarray] = {}
        # У каждой категории (label_id) своя фигура маркера; одинаковые label_id
        # всегда получают одну фигуру. Порядок — по возрастанию id категории,
        # поэтому соседние категории не сливаются по фигуре.
        self.label_shapes = {}
        # Пути к скачанным иконкам категорий (data/icons/*), если они есть.
        self.label_icons: Dict[int, str] = {}
        self.data_dir = data_dir
        try:
            ordered_cats = sorted(self.categories, key=lambda k: int(k))
        except (TypeError, ValueError):
            ordered_cats = sorted(self.categories)
        for pos, key in enumerate(ordered_cats):
            try:
                cid = int(key)
            except (TypeError, ValueError):
                continue
            self.label_shapes[cid] = pos % SHAPE_COUNT
            info = self.categories.get(key) or {}
            rel = str(info.get("icon") or "").strip()
            if rel:
                icon_path = rel if os.path.isabs(rel) else os.path.join(data_dir, rel)
                if os.path.isfile(icon_path) and os.path.getsize(icon_path) > 0:
                    self.label_icons[cid] = icon_path
        self.shape_index = np.zeros(n, dtype=np.int16)
        self.base_map_types = base_map_type_ids(self.categories)

        group_to_idx = {}
        self.index_by_id: Dict[int, int] = {}
        for i, p in enumerate(points):
            label_id = int(p["label_id"])
            cat = self.categories.get(str(label_id), {})
            group = cat.get("group") or p.get("group", "")
            if group not in group_to_idx:
                group_to_idx[group] = len(self.unique_groups)
                self.unique_groups.append(group)
            mx, my = self.mapdata.hoyolab_to_map(float(p["x"]), float(p["y"]))
            pid = int(p["id"])
            self.index_by_id[pid] = i
            self.ids[i] = pid
            self.label_ids[i] = label_id
            self.px[i] = mx
            self.py[i] = my
            self.names[i] = cat.get("name") or p.get("name", "")
            self.groups[i] = group
            self.group_index[i] = group_to_idx[group]
            self.shape_index[i] = self.label_shapes.get(label_id, 0)

        self._attach_underground()
        self._names_lower: Optional[List[str]] = None

        if self.base_map_types and n > 0:
            base_ids = np.fromiter(sorted(self.base_map_types), dtype=np.int64)
            self.base_map_idx = np.nonzero(np.isin(self.label_ids, base_ids))[0].astype(np.int64)
        else:
            self.base_map_idx = np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------- underground
    def _attach_underground(self):
        """Разметить точки по подземным этажам и связать входы с группами."""
        ud = self.underground_data
        if ud is None or not ud.has_groups():
            return
        n = len(self.ids)
        if n == 0:
            return
        floor_by_point = ud.point_to_floor
        for pid, floor in floor_by_point.items():
            idx = self.index_by_id.get(int(pid))
            if idx is None:
                continue
            self.underground[idx] = True
            self.floor_id[idx] = int(floor.id)
            self.group_id[idx] = int(floor.group_id)
            self.floor_names[idx] = floor.name
            self.floor_shorts[idx] = floor.short or floor.name

        # Некоторые ТП/входы в API не перечислены в entrance_ids: связываем
        # группу с ближайшей поверхностной точкой около её координат входа.
        scale = float(getattr(self.mapdata.meta, "scale", 0.25) or 0.25)
        origin_x = float(self.mapdata.meta.origin_x)
        origin_y = float(self.mapdata.meta.origin_y)
        hx = self.px.astype(np.float64) / scale - origin_x
        hy = self.py.astype(np.float64) / scale - origin_y
        radius = float(ENTRANCE_LINK_RADIUS)
        for group in ud.groups:
            ex, ey = float(group.entrance_x), float(group.entrance_y)
            if ex == 0.0 and ey == 0.0:
                continue
            cand = np.nonzero(
                (~self.underground)
                & (np.abs(hx - ex) <= radius)
                & (np.abs(hy - ey) <= radius)
            )[0]
            if len(cand) == 0:
                continue
            d2 = (hx[cand] - ex) ** 2 + (hy[cand] - ey) ** 2
            best = int(cand[int(np.argmin(d2))])
            ud.add_point_group(int(self.ids[best]), int(group.id))

    def indices_for_floor(self, floor_id: int) -> np.ndarray:
        """Индексы точек, лежащих на подземном этаже floor_id."""
        fid = int(floor_id)
        cached = self._floor_indices.get(fid)
        if cached is not None:
            return cached
        ud = self.underground_data
        floor = ud.floor(fid) if ud is not None else None
        pids = floor.point_ids if floor is not None else ()
        out = [self.index_by_id[int(pid)] for pid in pids if int(pid) in self.index_by_id]
        arr = np.asarray(out, dtype=np.int64)
        self._floor_indices[fid] = arr
        return arr

    def is_underground(self, point_idx: int) -> bool:
        try:
            return bool(self.underground[int(point_idx)])
        except (IndexError, TypeError, ValueError):
            return False

    def floor_label(self, point_idx: int) -> str:
        """Подпись этажа для точки ('' для надземной)."""
        try:
            i = int(point_idx)
        except (TypeError, ValueError):
            return ""
        if not self.underground[i]:
            return ""
        return self.floor_shorts[i] or self.floor_names[i] or "подземелье"

    def groups_for_index(self, point_idx: int) -> List[int]:
        ud = self.underground_data
        if ud is None:
            return []
        try:
            pid = int(self.ids[int(point_idx)])
        except (IndexError, TypeError, ValueError):
            return []
        return ud.groups_for_point(pid)

    # --------------------------------------------------------------- helpers
    def group_color(self, group_idx: int):
        return GROUP_PALETTE[int(group_idx) % len(GROUP_PALETTE)]

    def shape_for_label(self, label_id: int) -> int:
        """Номер фигуры для категории (label_id)."""
        return int(self.label_shapes.get(int(label_id), 0))

    def icon_for_label(self, label_id: int) -> Optional[str]:
        """Путь к иконке категории (или None — тогда рисуется геометрическая фигура)."""
        try:
            return self.label_icons.get(int(label_id))
        except (TypeError, ValueError):
            return None

    def icon_for_index(self, point_idx: int) -> Optional[str]:
        try:
            return self.label_icons.get(int(self.label_ids[int(point_idx)]))
        except (IndexError, TypeError, ValueError):
            return None

    def search(self, query: str, limit: int = 60):
        """Поиск по названию/группе среди всех точек. Возвращает список индексов."""
        q = query.strip().lower()
        if not q:
            return []
        if self._names_lower is None:
            self._names_lower = [n.lower() for n in self.names]
        out = []
        for i, name in enumerate(self._names_lower):
            if q in name or q in self.groups[i].lower():
                out.append(i)
                if len(out) >= limit:
                    break
        return out
