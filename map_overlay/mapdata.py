import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

# Сколько метров в одном пикселе официальной карты HoYoLAB (до масштабирования).
# В исходном оверлее использовалось 0.85 м на официальный пиксель.
METERS_PER_HOYOLAB_PX = 0.85


@dataclass
class MapMeta:
    origin_x: int
    origin_y: int
    scale: float
    total_w: int
    total_h: int


class MapData:
    """Эталонная карта Тейвата и преобразования координат.

    Системы координат:
      * официальные координаты HoYoLAB (x, y) из full_db.json;
      * пиксели эталонной карты ``teyvat_map.jpg`` (map_x, map_y);
      * нормированные координаты экрана: высота 1080, ширина зависит от соотношения сторон.
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.map_path = os.path.join(data_dir, "teyvat_map.jpg")
        self.meta_path = os.path.join(data_dir, "map_meta.json")
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.meta = MapMeta(
            origin_x=int(meta["origin_x"]),
            origin_y=int(meta["origin_y"]),
            scale=float(meta["scale"]),
            total_w=int(meta["total_w"]),
            total_h=int(meta["total_h"]),
        )
        self.map_bgr = cv2.imread(self.map_path, cv2.IMREAD_COLOR)
        if self.map_bgr is None:
            raise FileNotFoundError(f"Не найдена карта {self.map_path}. Запустите setup_data.py")
        self.map_h, self.map_w = self.map_bgr.shape[:2]
        self.meters_per_px = METERS_PER_HOYOLAB_PX / self.meta.scale
        self.px_per_meter = 1.0 / self.meters_per_px

    def hoyolab_to_map(self, x: float, y: float):
        return (x + self.meta.origin_x) * self.meta.scale, (y + self.meta.origin_y) * self.meta.scale

    def map_to_hoyolab(self, mx: float, my: float):
        return mx / self.meta.scale - self.meta.origin_x, my / self.meta.scale - self.meta.origin_y

    def in_bounds(self, mx: float, my: float, margin: float = 0.0) -> bool:
        return -margin <= mx <= self.map_w + margin and -margin <= my <= self.map_h + margin

    def clamp(self, mx: float, my: float):
        return float(np.clip(mx, 0.0, self.map_w - 1.0)), float(np.clip(my, 0.0, self.map_h - 1.0))

    def fingerprint(self) -> str:
        st = os.stat(self.map_path)
        return f"{self.map_w}x{self.map_h}:{st.st_size}"
