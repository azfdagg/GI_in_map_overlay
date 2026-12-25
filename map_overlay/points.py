import json
import os
from typing import List, Optional

import numpy as np

from .mapdata import MapData
from .shapes import SHAPE_COUNT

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
        # У каждой категории (label_id) своя фигура маркера; одинаковые label_id
        # всегда получают одну фигуру. Порядок — по возрастанию id категории,
        # поэтому соседние категории не сливаются по фигуре.
        self.label_shapes = {}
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
        self.shape_index = np.zeros(n, dtype=np.int16)
        self.base_map_types = base_map_type_ids(self.categories)

        group_to_idx = {}
        for i, p in enumerate(points):
            label_id = int(p["label_id"])
            cat = self.categories.get(str(label_id), {})
            group = cat.get("group") or p.get("group", "")
            if group not in group_to_idx:
                group_to_idx[group] = len(self.unique_groups)
                self.unique_groups.append(group)
            mx, my = self.mapdata.hoyolab_to_map(float(p["x"]), float(p["y"]))
            self.ids[i] = int(p["id"])
            self.label_ids[i] = label_id
            self.px[i] = mx
            self.py[i] = my
            self.names[i] = cat.get("name") or p.get("name", "")
            self.groups[i] = group
            self.group_index[i] = group_to_idx[group]
            self.shape_index[i] = self.label_shapes.get(label_id, 0)

        self._names_lower: Optional[List[str]] = None

        if self.base_map_types and n > 0:
            base_ids = np.fromiter(sorted(self.base_map_types), dtype=np.int64)
            self.base_map_idx = np.nonzero(np.isin(self.label_ids, base_ids))[0].astype(np.int64)
        else:
            self.base_map_idx = np.zeros(0, dtype=np.int64)

    def group_color(self, group_idx: int):
        return GROUP_PALETTE[int(group_idx) % len(GROUP_PALETTE)]

    def shape_for_label(self, label_id: int) -> int:
        """Номер фигуры для категории (label_id)."""
        return int(self.label_shapes.get(int(label_id), 0))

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
