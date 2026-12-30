"""Распознавание активной подземной карты по кадру с открытой картой игры.

В Genshin подземный слой рисуется поверх затемнённой наземной карты, поэтому
SIFT-привязка по наземной карте продолжает работать и даёт преобразование
экран -> мировые координаты. Зная это преобразование, можно перенести каждую
PNG-подложку подземного этажа HoYoLAB в экранные координаты и сравнить её цвет
с кадром на маске непрозрачности. Лучшая подложка и есть активный этаж.

Модуль не зависит от Qt. Крупные PNG декодируются лениво и один раз уменьшаются
до миниатюры, чтобы повторная проверка на каждом кадре занимала миллисекунды.
"""

import math
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ..underground import Floor, UndergroundData


@dataclass
class UndergroundMatch:
    floor_id: int
    group_id: int
    score: float
    margin: float = 0.0


def _color_ncc(floor_bgr: np.ndarray, frame_bgr: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 32:
        return -1.0
    vals = []
    for c in range(3):
        a = floor_bgr[:, :, c][mask].astype(np.float32)
        b = frame_bgr[:, :, c][mask].astype(np.float32)
        a = a - float(a.mean())
        b = b - float(b.mean())
        den = float(np.sqrt(np.dot(a, a) * np.dot(b, b))) + 1e-5
        vals.append(float(np.dot(a, b) / den))
    return float(np.mean(vals))


class UndergroundMatcher:
    """Сравнивает видимый кадр с подложками подземных этажей HoYoLAB."""

    def __init__(self, mapdata, data_dir: str = "data", max_thumb: int = 320):
        self.mapdata = mapdata
        self.data_dir = data_dir
        self.max_thumb = int(max_thumb)
        self.ud = UndergroundData(data_dir)
        self._thumbs: Dict[int, Optional[Tuple[np.ndarray, np.ndarray]]] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        return bool(self.ud.groups)

    def _thumb(self, floor: Floor) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        fid = int(floor.id)
        with self._lock:
            if fid in self._thumbs:
                return self._thumbs[fid]
            im = cv2.imread(floor.image_path, cv2.IMREAD_UNCHANGED)
            out = None
            if im is not None and im.ndim == 3 and im.shape[2] >= 4:
                h, w = im.shape[:2]
                scale = min(1.0, float(self.max_thumb) / float(max(h, w)))
                if scale < 0.999 and w > 1 and h > 1:
                    nw = max(1, int(round(w * scale)))
                    nh = max(1, int(round(h * scale)))
                    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                    im = cv2.resize(im, (nw, nh), interpolation=interp)
                bgr = np.ascontiguousarray(im[:, :, :3])
                alpha = np.ascontiguousarray(im[:, :, 3])
                if int((alpha > 140).sum()) >= 32:
                    out = (bgr, alpha)
            self._thumbs[fid] = out
            return out

    def match(self, frame_bgr: np.ndarray, cal,
              min_score: float = 0.30, min_margin: float = 0.04) -> Optional[UndergroundMatch]:
        """Найти активный подземный этаж на кадре.

        cal — CalibrationResult (screen -> map) по видимой наземной карте.
        """
        if frame_bgr is None or cal is None or not self.ud.groups:
            return None
        md = self.mapdata
        fh, fw = frame_bgr.shape[:2]
        if fh < 32 or fw < 32:
            return None

        scores = []
        for floor in self.ud.floors_by_id.values():
            # bbox этажа (HoYoLAB) -> экран через привязку наземной карты
            try:
                corners_lab = ((floor.lx, floor.ly), (floor.rx, floor.ly),
                               (floor.rx, floor.ry), (floor.lx, floor.ry))
                screen = []
                for hx, hy in corners_lab:
                    mx, my = md.hoyolab_to_map(float(hx), float(hy))
                    sx, sy = cal.map_to_screen(float(mx), float(my))
                    if not (math.isfinite(sx) and math.isfinite(sy)):
                        break
                    screen.append((float(sx), float(sy)))
                if len(screen) != 4:
                    continue
                xs = [p[0] for p in screen]
                ys = [p[1] for p in screen]
                bx0, bx1 = min(xs), max(xs)
                by0, by1 = min(ys), max(ys)
            except Exception:
                continue
            # этаж должен пересекать кадр и быть видимым хоть сколько-нибудь
            ix0 = max(0, int(math.floor(bx0)))
            iy0 = max(0, int(math.floor(by0)))
            ix1 = min(fw, int(math.ceil(bx1)))
            iy1 = min(fh, int(math.ceil(by1)))
            if ix1 - ix0 < 16 or iy1 - iy0 < 16:
                continue
            bw, bh = bx1 - bx0, by1 - by0
            if bw < 16 or bh < 16:
                continue
            # заведомо крошечные/гигантские проекции пропускаем
            if bw > fw * 8.0 or bh > fh * 8.0:
                continue
            thumb = self._thumb(floor)
            if thumb is None:
                continue
            bgr, alpha = thumb
            th, tw = bgr.shape[:2]
            if tw < 2 or th < 2:
                continue
            # thumb -> экран (3 точки задают аффинное преобразование)
            src = np.float32([[0.0, 0.0], [float(tw), 0.0], [0.0, float(th)]])
            dst = np.float32([
                [screen[0][0] - ix0, screen[0][1] - iy0],
                [screen[1][0] - ix0, screen[1][1] - iy0],
                [screen[3][0] - ix0, screen[3][1] - iy0],
            ])
            try:
                affine = cv2.getAffineTransform(src, dst)
            except cv2.error:
                continue
            pw, ph = ix1 - ix0, iy1 - iy0
            patch = cv2.warpAffine(bgr, affine, (pw, ph), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            apatch = cv2.warpAffine(alpha, affine, (pw, ph), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = apatch > 140
            area = int(mask.sum())
            if area < 220:
                continue
            # если непрозрачная часть почти не попала в кадр — пропускаем
            frame_patch = frame_bgr[iy0:iy1, ix0:ix1]
            score = _color_ncc(patch, frame_patch, mask)
            if not math.isfinite(score):
                continue
            scores.append((score, floor))

        if not scores:
            return None
        scores.sort(key=lambda item: item[0], reverse=True)
        best_score, best_floor = scores[0]
        second = scores[1][0] if len(scores) > 1 else -1.0
        margin = float(best_score - second)
        if best_score < float(min_score) or margin < float(min_margin):
            return None
        return UndergroundMatch(
            floor_id=int(best_floor.id),
            group_id=int(best_floor.group_id),
            score=float(best_score),
            margin=margin,
        )

    def floor(self, floor_id: Optional[int]) -> Optional[Floor]:
        return self.ud.floor(floor_id)
