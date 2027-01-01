"""Определение подземного режима карты по игровым значкам.

На полноэкранной карте Genshin подземный слой выдаёт себя двумя признаками:

* круглая синяя кнопка-переключатель слоёв у правого края (в наземном режиме
  она серая, в подземном — подсвечена синим);
* синие круглые значки «слоёв» рядом с телепортами, которые находятся на
  выбранном уровне (у телепортов на другом уровне значок тёмный).

Модуль не зависит от Qt и работает по нормированному кадру (высота 1080).
"""

import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class IconState:
    underground: bool
    blue_badges: int = 0
    toggle_active: bool = False
    score: float = 0.0
    levels_panel: bool = False
    # Активный этаж на правой панели слоёв: номер сверху вниз (1..N), 0 — не найден
    active_level: int = 0
    # Сколько кнопок этажей (без верхней кнопки «Гора/регион») на панели
    level_count: int = 0


def floor_for_panel_level(floors, active_level: int):
    """Сопоставить активную кнопку этажа на панели игры с этажом HoYoLAB.

    В панели игры кнопки слоёв идут сверху вниз в том же порядке, что и
    ``group.floors`` в данных HoYoLAB (например, «Горная пещера», затем
    «Уровень 2», «Уровень 3», «Уровень 4»). ``active_level`` — 1-based номер.
    """
    try:
        level = int(active_level or 0)
    except (TypeError, ValueError):
        return None
    if level <= 0:
        return None
    items = list(floors or ())
    idx = level - 1
    if idx < 0 or idx >= len(items):
        return None
    floor = items[idx]
    try:
        fid = int(getattr(floor, "id", 0) or 0)
    except (TypeError, ValueError):
        return None
    return fid if fid > 0 else None


# Заливка синего значка слоёв из UI_MarkPoint_Sign_Inside02.png: RGB(0,154,225)
_BADGE_BGR = (225, 154, 0)
_BADGE_TOL = 24

# Синяя подсветка кнопки слоёв у правого края (RGB ~ (24,154,184))
_TOGGLE_TOL = 34


class UndergroundIconDetector:
    """Ищет на кадре признаки открытого подземного слоя карты."""

    REGION_TEMPLATE = "UI_MapLevel_Region.png"
    LAYERS_TEMPLATE = "UI_MapLevel_Layers.png"
    ACTIVE_TEMPLATE = "UI_MapLevel_Active.png"

    def __init__(self, data_dir: str = "data"):
        self._tpl_dir = os.path.join(data_dir, "ui", "map_icons")
        self._templates_loaded = False
        self._tpl_region = None
        self._tpl_layers = None

    def _load_templates(self):
        if self._templates_loaded:
            return
        self._templates_loaded = True
        try:
            for name in (self.REGION_TEMPLATE, self.LAYERS_TEMPLATE):
                path = os.path.join(self._tpl_dir, name)
                im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if im is None or im.ndim != 3:
                    continue
                if im.shape[2] == 4:
                    # Внутри круга шаблон непрозрачный; прозрачные углы
                    # заполняем тёмным фоном панели, чтобы не ловить край.
                    bgr = im[:, :, :3].copy()
                else:
                    bgr = im
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                if name == self.REGION_TEMPLATE:
                    self._tpl_region = gray
                else:
                    self._tpl_layers = gray
        except Exception:
            self._tpl_region = None
            self._tpl_layers = None

    @staticmethod
    def _template_peaks(res: np.ndarray, threshold: float, min_dist: float,
                        limit: int = 12):
        """Локальные максимумы корреляционной карты с подавлением соседей."""
        out = []
        if res is None or res.size == 0:
            return out
        work = res.copy()
        h, w = work.shape[:2]
        r = max(1, int(round(min_dist)))
        for _ in range(limit):
            _mn, mx, _mnl, ml = cv2.minMaxLoc(work)
            if mx < threshold:
                break
            x, y = int(ml[0]), int(ml[1])
            out.append((x, y, float(mx)))
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            y0, y1 = max(0, y - r), min(h, y + r + 1)
            work[y0:y1, x0:x1] = -1.0
        return out

    def _detect_level_panel(self, frame_bgr: np.ndarray):
        """Найти правую вертикальную панель этажей и активный уровень.

        Возвращает ``(levels_panel, active_level, level_count)``. Верхняя
        круглая кнопка — «Гора/регион», ниже идут кнопки этажей; активная
        подсвечена ярко-синим (её и ищем по цвету), остальные серо-белые
        (шаблон ``UI_MapLevel_Layers.png``). Шаблоны обрезаны из игрового
        скриншота в ``data/ui/map_icons/``.
        """
        self._load_templates()
        if self._tpl_region is None and self._tpl_layers is None:
            return False, 0, 0
        h, w = frame_bgr.shape[:2]
        scale = max(0.5, min(2.0, float(h) / 1080.0))
        x0 = int(w * 0.55)
        y0 = int(h * 0.18)
        x1 = w
        y1 = int(h * 0.88)
        if x1 - x0 < 80 or y1 - y0 < 120:
            return False, 0, 0
        roi = frame_bgr[y0:y1, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        def prep(tpl):
            if tpl is None:
                return None
            if abs(scale - 1.0) > 0.02:
                tw = max(8, int(round(tpl.shape[1] * scale)))
                th = max(8, int(round(tpl.shape[0] * scale)))
                return cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
            return tpl

        tpl_region = prep(self._tpl_region)
        tpl_layers = prep(self._tpl_layers)

        region_peak = None
        if tpl_region is not None and gray.shape[0] >= tpl_region.shape[0] \
                and gray.shape[1] >= tpl_region.shape[1]:
            res = cv2.matchTemplate(gray, tpl_region, cv2.TM_CCOEFF_NORMED)
            peaks = self._template_peaks(res, 0.68, min(tpl_region.shape) * 0.75, limit=6)
            if peaks:
                px, py, ps = max(peaks, key=lambda t: t[2])
                region_peak = (x0 + px + tpl_region.shape[1] / 2.0,
                               y0 + py + tpl_region.shape[0] / 2.0, ps)

        layer_peaks = []
        if tpl_layers is not None and gray.shape[0] >= tpl_layers.shape[0] \
                and gray.shape[1] >= tpl_layers.shape[1]:
            res = cv2.matchTemplate(gray, tpl_layers, cv2.TM_CCOEFF_NORMED)
            peaks = self._template_peaks(res, 0.68, min(tpl_layers.shape) * 0.72, limit=14)
            for px, py, ps in peaks:
                layer_peaks.append((x0 + px + tpl_layers.shape[1] / 2.0,
                                    y0 + py + tpl_layers.shape[0] / 2.0, ps))

        col_x = region_peak[0] if region_peak is not None else None
        if col_x is None:
            # Панель без верхней кнопки: ищем самый длинный вертикальный столбец.
            best_col = []
            for i, (cx, cy, _s) in enumerate(layer_peaks):
                col = [(cx2, cy2) for cx2, cy2, _s2 in layer_peaks
                       if abs(cx2 - cx) <= 18.0 * scale]
                if len(col) >= 2 and (max(c[1] for c in col) - min(c[1] for c in col)) >= 35.0 * scale:
                    if len(col) > len(best_col):
                        best_col = col
            if len(best_col) >= 2:
                col_x = float(np.mean([c[0] for c in best_col]))
                region_peak = None
            else:
                return False, 0, 0

        # Кандидаты-кнопки этажей в найденном столбце ниже верхней кнопки.
        min_y = (region_peak[1] + 24.0 * scale) if region_peak is not None else 0.0
        col_layers = [(cx, cy, ps) for cx, cy, ps in layer_peaks
                      if abs(cx - col_x) <= 20.0 * scale and cy >= min_y]

        # Активная синяя кнопка этажа по цвету внутри столбца.
        half_w = max(8, int(round(22.0 * scale)))
        cx0 = max(0, int(round(col_x)) - half_w)
        cx1 = min(w, int(round(col_x)) + half_w + 1)
        sy0 = max(0, int(round(region_peak[1] + 25.0 * scale)) if region_peak is not None
                  else int(h * 0.18))
        sy1 = min(h, y1 + int(30.0 * scale))
        active_center = None
        if cx1 > cx0 and sy1 > sy0:
            sub = frame_bgr[sy0:sy1, cx0:cx1]
            b = sub[:, :, 0].astype(np.int16)
            g = sub[:, :, 1].astype(np.int16)
            r = sub[:, :, 2].astype(np.int16)
            blue = ((b > 130) & (b - r > 60) & (g > 110) & (b >= g - 20)).astype(np.uint8)
            num, _lab, stats, cen = cv2.connectedComponentsWithStats(blue, connectivity=8)
            best_area = 0
            min_side = max(9, int(round(13.0 * scale)))
            for i in range(1, num):
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                area = int(stats[i, cv2.CC_STAT_AREA])
                if bw < min_side or bh < min_side:
                    continue
                if bw > int(52 * scale) or bh > int(52 * scale):
                    continue
                aspect = bw / float(max(bh, 1))
                if aspect < 0.45 or aspect > 1.8:
                    continue
                if area < int(round(90 * scale * scale)):
                    continue
                if area > best_area:
                    best_area = area
                    active_center = (col_x, sy0 + float(cen[i][1]))

        # Объединяем серые кнопки (шаблон) и активную синюю в один список.
        centers = []
        for cx, cy, _ps in col_layers:
            centers.append((float(col_x), float(cy), False))
        if active_center is not None:
            ax, ay = active_center
            merged = False
            for i, (cx, cy, _is_act) in enumerate(centers):
                if abs(cy - ay) <= 16.0 * scale:
                    centers[i] = (cx, cy, True)
                    merged = True
                    break
            if not merged:
                centers.append((float(ax), float(ay), True))
        # Убираем дубли и сортируем сверху вниз.
        centers.sort(key=lambda t: t[1])
        dedup = []
        for c in centers:
            if dedup and abs(c[1] - dedup[-1][1]) < 16.0 * scale:
                if c[2] and not dedup[-1][2]:
                    dedup[-1] = c
                continue
            dedup.append(c)
        active_level = 0
        for idx, (_cx, _cy, is_act) in enumerate(dedup, start=1):
            if is_act:
                active_level = idx
                break
        level_count = len(dedup)
        if region_peak is not None:
            levels_panel = bool(level_count >= 1 or active_level > 0)
        else:
            levels_panel = bool(level_count >= 2)
        return levels_panel, active_level, level_count

    def detect(self, frame_bgr: np.ndarray) -> IconState:
        if frame_bgr is None or frame_bgr.ndim != 3:
            return IconState(False)
        h, w = frame_bgr.shape[:2]
        if h < 64 or w < 64:
            return IconState(False)
        area_scale = (float(w) * float(h)) / (1920.0 * 1080.0)

        b = frame_bgr[:, :, 0].astype(np.int16)
        g = frame_bgr[:, :, 1].astype(np.int16)
        r = frame_bgr[:, :, 2].astype(np.int16)

        # --- синие круглые значки слоёв рядом с телепортами ----------------
        b0, g0, r0 = _BADGE_BGR
        mask = ((np.abs(b - b0) <= _BADGE_TOL)
                & (np.abs(g - g0) <= _BADGE_TOL)
                & (np.abs(r - r0) <= _BADGE_TOL)).astype(np.uint8)
        # верхняя панель HUD нас не интересует
        mask[:int(h * 0.07), :] = 0
        white = ((b > 185) & (g > 185) & (r > 185)).astype(np.uint8)
        num, labels, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        badges = 0
        if num > 1:
            base = float(max(w, 1)) / 1920.0
            min_side = max(8, int(round(13 * base)))
            max_side = max(16, int(round(38 * base)))
            min_area = max(40, int(round(80 * area_scale)))
            max_area = max(200, int(round(1100 * area_scale)))
            for i in range(1, num):
                x = int(stats[i, cv2.CC_STAT_LEFT])
                y = int(stats[i, cv2.CC_STAT_TOP])
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                area = int(stats[i, cv2.CC_STAT_AREA])
                if not (min_area <= area <= max_area):
                    continue
                if not (min_side <= bw <= max_side and min_side <= bh <= max_side):
                    continue
                aspect = bw / float(max(bh, 1))
                if aspect < 0.68 or aspect > 1.48:
                    continue
                fill = area / float(max(bw * bh, 1))
                if fill < 0.32 or fill > 0.82:
                    continue
                glyph = int(white[y:y + bh, x:x + bw].sum())
                if glyph < max(6, int(round(8 * area_scale))):
                    continue
                badges += 1

        # --- синяя подсветка кнопки слоёв у правого края -------------------
        x0 = int(w * 0.94)
        y0, y1 = int(h * 0.33), int(h * 0.78)
        strip = frame_bgr[y0:y1, x0:]
        sb = strip[:, :, 0].astype(np.int16)
        sg = strip[:, :, 1].astype(np.int16)
        sr = strip[:, :, 2].astype(np.int16)
        # Сине-бирюзовая подсветка: B заметно больше R, G средне-высокий.
        blue = ((sb > 130) & (sb - sr > 70) & (sg > 100) & (sg - sr > 45)
                & (sb >= sg - 10))
        blue_px = int(blue.sum())
        toggle_active = blue_px >= max(80, int(round(160 * area_scale)))

        # --- панель уровней справа (вертикальный столбец кнопок этажей) -----
        # Шаблоны кнопок «Гора/регион» и серого этажа + поиск активной синей
        # кнопки по цвету. Активный этаж — номер кнопки сверху вниз (1..N).
        levels_panel = False
        active_level = 0
        level_count = 0
        try:
            levels_panel, active_level, level_count = self._detect_level_panel(frame_bgr)
        except Exception:
            levels_panel, active_level, level_count = False, 0, 0

        score = 0.0
        if badges:
            score = min(1.0, 0.55 + 0.15 * badges)
        if toggle_active:
            score = max(score, 0.75)
        if levels_panel and active_level > 0:
            score = max(score, 0.80)
        underground = bool(badges > 0 or toggle_active
                           or (levels_panel and active_level > 0))
        return IconState(
            underground=underground,
            blue_badges=int(badges),
            toggle_active=bool(toggle_active),
            score=float(score) if underground else 0.0,
            levels_panel=bool(levels_panel),
            active_level=int(active_level),
            level_count=int(level_count),
        )
