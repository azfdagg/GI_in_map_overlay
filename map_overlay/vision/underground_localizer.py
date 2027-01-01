"""Трекинг по миникарте на подземном этаже.

Когда игрок находится в пещере/подземелье, игровая миникарта показывает не
наземную карту Тейвата, а локальную подложку этажа. Поэтому обычный
``MinimapLocalizer`` по наземной карте там не работает.

Этот модуль оборачивает ``MinimapLocalizer`` так, чтобы он работал в **мировых
координатах эталонной карты** и с тем же масштабом ``k``, что и наземный
трекинг: подложка этажа HoYoLAB (PNG с прозрачностью) рисуется на тёмном фоне
и сопоставляется с кольцом миникарты, а найденная точка пересчитывается
обратно в мировые координаты по bbox этажа (``l_x..r_x``, ``l_y..r_y``).

Модуль не зависит от Qt.
"""

import math
from typing import Optional

import cv2
import numpy as np

from .minimap import MatchResult, MinimapGeometry, MinimapLocalizer, Template


class FloorMinimap:
    """Адаптер ``MinimapLocalizer`` для одного подземного этажа.

    Интерфейс совпадает с ``MinimapLocalizer``: ``build_template``,
    ``match`` и ``tune_scale`` принимают/возвращают мировые координаты карты
    и масштаб ``k`` в пикселях мировой карты на пиксель экрана.
    """

    def __init__(self, mapdata, floor, geom: MinimapGeometry,
                 weights=(0.50, 0.25, 0.25), max_side: int = 1400,
                 background=(22, 24, 28)):
        self.mapdata = mapdata
        self.floor = floor
        ox0, oy0 = mapdata.hoyolab_to_map(float(floor.lx), float(floor.ly))
        ox1, oy1 = mapdata.hoyolab_to_map(float(floor.rx), float(floor.ry))
        self.ox0, self.ox1 = sorted((float(ox0), float(ox1)))
        self.oy0, self.oy1 = sorted((float(oy0), float(oy1)))
        self.bw = max(1e-3, self.ox1 - self.ox0)
        self.bh = max(1e-3, self.oy1 - self.oy0)

        im = cv2.imread(getattr(floor, "image_path", ""), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] < 3:
            raise ValueError(f"Не удалось прочитать подложку этажа {floor.id}")
        h, w = im.shape[:2]
        if w < 2 or h < 2:
            raise ValueError(f"Подложка этажа {floor.id} слишком мала")
        s = min(1.0, float(max_side) / float(max(w, h)))
        if s < 0.999:
            nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        bgr = im[:, :, :3].astype(np.float32)
        if im.shape[2] >= 4:
            a = im[:, :, 3:4].astype(np.float32) / 255.0
            bg = np.asarray(background, dtype=np.float32).reshape(1, 1, 3)
            out = bgr * a + bg * (1.0 - a)
        else:
            out = bgr
        self.map_bgr = np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))
        self.local_w = int(w)
        self.local_h = int(h)
        self.ratio_x = float(self.local_w) / self.bw
        self.ratio_y = float(self.local_h) / self.bh
        self.ratio = max(1e-4, self.ratio_x)
        self.localizer = MinimapLocalizer(self.map_bgr, geom, weights=weights)

    # --------------------------------------------------------- transforms
    def world_to_local(self, mx: float, my: float):
        return ((float(mx) - self.ox0) * self.ratio_x,
                (float(my) - self.oy0) * self.ratio_y)

    def local_to_world(self, lx: float, ly: float):
        return (self.ox0 + float(lx) / self.ratio_x,
                self.oy0 + float(ly) / self.ratio_y)

    # ------------------------------------------------------------- API
    def build_template(self, frame_bgr: np.ndarray, k: float) -> Optional[Template]:
        if k is None or k <= 0.02:
            return None
        return self.localizer.build_template(frame_bgr, float(k) * self.ratio)

    def match(self, pred_x: float, pred_y: float, tpl: Template, search: int) -> Optional[MatchResult]:
        lx, ly = self.world_to_local(pred_x, pred_y)
        local_search = max(1, int(round(float(search) * self.ratio)))
        res = self.localizer.match(lx, ly, tpl, local_search)
        if res is None:
            return None
        wx, wy = self.local_to_world(res.x, res.y)
        world_k = float(res.k) / self.ratio
        offset = math.hypot(wx - float(pred_x), wy - float(pred_y))
        # metric пересчитываем в мировых пикселях: внутри localizer смещение
        # измеряется в локальных пикселях подложки (ratio≈4), и штраф -0.02
        # за локальное смещение в 70 px превращался в -1.4, из-за чего
        # tune_scale выбирал не лучший NCC, а масштаб с минимальным
        # смещением от старой (возможно, устаревшей) позиции.
        metric = (float(res.score) + 0.35 * float(res.margin)
                  - 0.02 * float(offset))
        return MatchResult(
            x=float(wx), y=float(wy), score=float(res.score), margin=float(res.margin),
            offset=float(offset), k=float(world_k), energy=float(res.energy),
            metric=float(metric),
        )

    def tune_scale(self, frame_bgr: np.ndarray, pred_x: float, pred_y: float,
                   k_min: float, k_max: float, step: float, min_energy: float,
                   search: int = 3) -> Optional[MatchResult]:
        best: Optional[MatchResult] = None
        k = float(k_min)
        while k <= k_max + 1e-9:
            tpl = self.build_template(frame_bgr, k)
            if tpl is not None and tpl.energy >= min_energy:
                res = self.match(pred_x, pred_y, tpl, search)
                if res is not None and (best is None or res.metric > best.metric):
                    best = res
            k += step
        return best
