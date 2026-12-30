import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

# Голубая стрелка игрока (ярко-бирюзовая заливка). Вода на карте заметно менее
# насыщенная и тёмная, поэтому порог S/V её отсекает; телепорты имеют белый
# ободок, но их кристалл — ромб, а не наконечник стрелки.
ARROW_HSV_LO = np.array([84, 140, 175], dtype=np.uint8)
ARROW_HSV_HI = np.array([110, 255, 255], dtype=np.uint8)


@dataclass
class ArrowPose:
    """Положение и направление стрелки игрока в координатах кадра.

    heading — направление острого конца (в радианах, 0 — вправо/восток,
    pi/2 — вниз/юг; совпадает с системой координат эталонной карты).
    confidence — уверенность в направлении (0..1).
    """
    x: float
    y: float
    heading: float
    confidence: float
    iou: float
    area: float = 0.0


def _fit_center(mask: np.ndarray, box: int, inner: int) -> np.ndarray:
    """Вписать бинарную маску в квадрат box×box (по центру, inner — длинная сторона)."""
    h, w = mask.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((box, box), np.uint8)
    scale = inner / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize((mask > 0).astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((box, box), np.uint8)
    y0 = (box - nh) // 2
    x0 = (box - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return out


def estimate_heading(comp_mask: np.ndarray) -> Optional[Tuple[float, float, np.ndarray, np.ndarray, float]]:
    """Оценка направления острия по бинарной маске компоненты стрелки.

    У стрелки есть единственная глубокая вогнутость у основания; вектор от неё
    через центр тяжести задаёт ось, а самый дальний по этой оси конец контура —
    острие. Возвращает (angle_rad, confidence, nose_xy, centroid_xy, depth_px).
    """
    if comp_mask is None or comp_mask.size == 0:
        return None
    m = (np.asarray(comp_mask) > 0).astype(np.uint8) * 255
    if m.shape[0] < 4 or m.shape[1] < 4:
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 12.0:
        return None
    moments = cv2.moments(c)
    if moments["m00"] <= 1e-6:
        return None
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])
    pts = c.reshape(-1, 2).astype(np.float64)

    far_xy = None
    depth = 0.0
    hull = cv2.convexHull(c, returnPoints=False)
    if hull is not None and len(hull) >= 4:
        try:
            defects = cv2.convexityDefects(c, hull)
        except cv2.error:
            defects = None
        if defects is not None and len(defects) > 0:
            d = defects.reshape(-1, 4)
            row = d[int(np.argmax(d[:, 3]))]
            far_xy = c[int(row[2]), 0].astype(np.float64)
            depth = float(row[3]) / 256.0

    direction_ok = False
    if far_xy is not None:
        dvec = np.array([cx, cy], dtype=np.float64) - far_xy
        n = float(np.hypot(dvec[0], dvec[1]))
        if n > 1e-6:
            dvec /= n
            proj = (pts - np.array([cx, cy])) @ dvec
            best_proj = float(proj.max())
            nose = pts[proj >= best_proj - 1.5].mean(axis=0)
            direction_ok = True
    if not direction_ok:
        # запасной вариант: самая дальняя от центра точка контура
        d2 = ((pts - np.array([cx, cy])) ** 2).sum(axis=1)
        nose = pts[int(np.argmax(d2))]

    v = nose - np.array([cx, cy])
    if float(np.hypot(v[0], v[1])) < 1e-6:
        return None
    angle = math.atan2(float(v[1]), float(v[0]))
    if direction_ok:
        conf = min(1.0, depth / 3.0) * min(1.0, area / 150.0)
    else:
        conf = 0.15 * min(1.0, area / 150.0)
    return angle, float(conf), nose, np.array([cx, cy]), depth


class ArrowDetector:
    """Ищет стрелку игрока по форме (инвариантно к повороту и размеру)."""

    def __init__(self, sprite_path: str = "data/icon_arrow.png", threshold: float = 0.55):
        self.threshold = float(threshold)
        self.box = 32
        self.inner = 22
        self.templates = []
        self.template_angles = []
        self.base_heading = 0.0
        sprite = cv2.imread(sprite_path, cv2.IMREAD_COLOR) if os.path.exists(sprite_path) else None
        if sprite is None:
            return
        hsv = cv2.cvtColor(sprite, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([82, 120, 150]), np.array([112, 255, 255]))
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return
        crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        base_est = estimate_heading(crop > 0)
        if base_est is not None:
            self.base_heading = float(base_est[0])
        base = _fit_center(crop, self.box, self.inner)
        center = (self.box / 2.0 - 0.5, self.box / 2.0 - 0.5)
        for angle in range(0, 360, 12):
            mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot = cv2.warpAffine(base, mat, (self.box, self.box), flags=cv2.INTER_NEAREST, borderValue=0)
            self.templates.append((rot > 127).astype(bool))
            self.template_angles.append(angle)

    def _shape_match(self, comp_mask: np.ndarray) -> Tuple[float, int]:
        if not self.templates:
            return 0.0, 0
        norm = _fit_center(comp_mask, self.box, self.inner) > 127
        best = 0.0
        best_idx = 0
        for idx, tmpl in enumerate(self.templates):
            inter = np.logical_and(norm, tmpl).sum()
            union = np.logical_or(norm, tmpl).sum()
            if union > 0:
                val = float(inter) / float(union)
                if val > best:
                    best = val
                    best_idx = idx
        return best, best_idx

    def shape_iou(self, comp_mask: np.ndarray) -> float:
        return self._shape_match(comp_mask)[0]

    def _arrow_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, ARROW_HSV_LO, ARROW_HSV_HI)
        # отсекаем самые края кадра (там только HUD)
        edge_x, edge_y = int(w * 0.03), int(h * 0.03)
        mask[:edge_y, :] = 0
        mask[h - edge_y:, :] = 0
        mask[:, :edge_x] = 0
        mask[:, w - edge_x:] = 0
        return mask

    def _make_pose(self, iou: float, cx: float, cy: float, filled_bool: np.ndarray,
                   tmpl_idx: int, area: int) -> ArrowPose:
        est = estimate_heading(filled_bool)
        if est is not None:
            heading, hconf = float(est[0]), float(est[1])
        else:
            # грубая оценка по лучшему шаблону (поворот против часовой стрелки
            # на экране уменьшает угол острия в координатах изображения)
            rot = float(self.template_angles[tmpl_idx]) if self.template_angles else 0.0
            heading = self.base_heading - math.radians(rot)
            hconf = 0.15
        confidence = float(np.clip(iou * max(hconf, 0.0), 0.0, 1.0))
        return ArrowPose(x=float(cx), y=float(cy), heading=heading,
                         confidence=confidence, iou=float(iou), area=float(area))

    def detect(self, frame_bgr: np.ndarray, center: Optional[Tuple[float, float]] = None,
               radius: Optional[float] = None) -> Optional[ArrowPose]:
        """Находит стрелку и оценивает направление её острия.

        center/radius позволяют ограничить поиск окрестностью миникарты.
        """
        if frame_bgr is None:
            return None
        h, w = frame_bgr.shape[:2]
        mask = self._arrow_mask(frame_bgr)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if center is not None:
            cx0, cy0 = float(center[0]), float(center[1])
            rad = float(radius) if radius is not None else 1e9
        else:
            cx0, cy0 = w / 2.0, h / 2.0
            rad = None
        max_dist = max(1.0, float(np.hypot(w / 2.0, h / 2.0)))
        best = None  # (score, iou, cx, cy, filled_bool, template_idx, area)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if not (40 <= area <= 4200 and 6 <= bw <= 95 and 6 <= bh <= 95):
                continue
            aspect = bw / float(bh)
            if aspect < 0.35 or aspect > 2.9:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            if rad is not None:
                dist_px = float(np.hypot(cx - cx0, cy - cy0))
                if dist_px > rad:
                    continue
                dist_term = 0.12 * dist_px / max(1.0, rad)
            else:
                dist_term = 0.12 * float(np.hypot(cx - cx0, cy - cy0)) / max_dist
            x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            comp = (labels[y:y + bh, x:x + bw] == i)
            # заполняем возможные дырки бликами
            comp_u8 = comp.astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(comp_u8)
            cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
            filled_bool = filled > 127
            iou, tmpl_idx = self._shape_match(filled_bool)
            if iou < self.threshold * 0.75:
                continue
            score = iou - dist_term
            if best is None or score > best[0]:
                best = (score, iou, cx, cy, filled_bool, tmpl_idx, area)
        if best is None or best[1] < self.threshold:
            return None
        _, iou, cx, cy, filled_bool, tmpl_idx, area = best
        return self._make_pose(iou, cx, cy, filled_bool, tmpl_idx, area)

    def detect_player(self, frame_bgr: np.ndarray) -> Optional[ArrowPose]:
        """Стрелка игрока на полноэкранной карте.

        На карте одновременно видны десятки мелких иконок, часть из которых по
        форме похожа на стрелку. Настоящая стрелка игрока заметно крупнее
        (площадь ~500-1000 px в 1080p против ~80-250 у иконок), поэтому при
        выборе кандидата учитываем площадь, а также близость к центру экрана
        (карта обычно открывается на игроке).
        """
        if frame_bgr is None:
            return None
        h, w = frame_bgr.shape[:2]
        mask = self._arrow_mask(frame_bgr)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_dist = max(1.0, float(np.hypot(w / 2.0, h / 2.0)))
        best = None  # (score, pose)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if not (180 <= area <= 4200 and 6 <= bw <= 95 and 6 <= bh <= 95):
                continue
            aspect = bw / float(bh)
            if aspect < 0.40 or aspect > 2.5:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            comp = (labels[y:y + bh, x:x + bw] == i)
            comp_u8 = comp.astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(comp_u8)
            cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
            filled_bool = filled > 127
            iou, tmpl_idx = self._shape_match(filled_bool)
            if iou < self.threshold:
                continue
            # площадь: стрелка ~700 px; мелкие иконки получают малый бонус
            size_term = 0.30 * min(float(area) / 700.0, 1.0)
            dist_term = 0.08 * float(np.hypot(cx - w / 2.0, cy - h / 2.0)) / max_dist
            score = iou + size_term - dist_term
            if best is None or score > best[0]:
                pose = self._make_pose(iou, cx, cy, filled_bool, tmpl_idx, area)
                best = (score, pose)
        return best[1] if best is not None else None

    def find_arrow(self, frame_bgr: np.ndarray):
        """Возвращает (x, y) стрелки в координатах кадра или None."""
        pose = self.detect(frame_bgr)
        if pose is None:
            return None
        return pose.x, pose.y
