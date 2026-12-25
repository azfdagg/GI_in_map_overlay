import os

import cv2
import numpy as np

# Голубая стрелка игрока (ярко-бирюзовая заливка). Вода на карте заметно менее
# насыщенная и тёмная, поэтому порог S/V её отсекает; телепорты имеют белый
# ободок, но их кристалл — ромб, а не наконечник стрелки.
ARROW_HSV_LO = np.array([84, 140, 175], dtype=np.uint8)
ARROW_HSV_HI = np.array([110, 255, 255], dtype=np.uint8)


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


class ArrowDetector:
    """Ищет стрелку игрока по форме (инвариантно к повороту и размеру)."""

    def __init__(self, sprite_path: str = "data/icon_arrow.png", threshold: float = 0.55):
        self.threshold = float(threshold)
        self.box = 32
        self.inner = 22
        self.templates = []
        sprite = cv2.imread(sprite_path, cv2.IMREAD_COLOR) if os.path.exists(sprite_path) else None
        if sprite is None:
            return
        hsv = cv2.cvtColor(sprite, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([82, 120, 150]), np.array([112, 255, 255]))
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return
        crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        base = _fit_center(crop, self.box, self.inner)
        center = (self.box / 2.0 - 0.5, self.box / 2.0 - 0.5)
        for angle in range(0, 360, 12):
            mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot = cv2.warpAffine(base, mat, (self.box, self.box), flags=cv2.INTER_NEAREST, borderValue=0)
            self.templates.append((rot > 127).astype(bool))

    def shape_iou(self, comp_mask: np.ndarray) -> float:
        if not self.templates:
            return 0.0
        norm = _fit_center(comp_mask, self.box, self.inner) > 127
        best = 0.0
        for tmpl in self.templates:
            inter = np.logical_and(norm, tmpl).sum()
            union = np.logical_or(norm, tmpl).sum()
            if union > 0:
                best = max(best, float(inter) / float(union))
        return best

    def find_arrow(self, frame_bgr: np.ndarray):
        """Возвращает (x, y) стрелки в координатах кадра или None."""
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, ARROW_HSV_LO, ARROW_HSV_HI)
        # отсекаем самые края кадра (там только HUD)
        edge_x, edge_y = int(w * 0.03), int(h * 0.03)
        mask[:edge_y, :] = 0
        mask[h - edge_y:, :] = 0
        mask[:, :edge_x] = 0
        mask[:, w - edge_x:] = 0

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cx0, cy0 = w / 2.0, h / 2.0
        max_dist = max(1.0, float(np.hypot(cx0, cy0)))
        best = None  # (score, iou, x, y)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if not (40 <= area <= 4200 and 6 <= bw <= 95 and 6 <= bh <= 95):
                continue
            aspect = bw / float(bh)
            if aspect < 0.35 or aspect > 2.9:
                continue
            x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            comp = (labels[y:y + bh, x:x + bw] == i)
            # заполняем возможные дырки бликами
            comp_u8 = comp.astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(comp_u8)
            cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
            iou = self.shape_iou(filled > 127)
            if iou < self.threshold * 0.75:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            dist = float(np.hypot(cx - cx0, cy - cy0)) / max_dist
            score = iou - 0.12 * dist
            if best is None or score > best[0]:
                best = (score, iou, cx, cy)
        if best is None or best[1] < self.threshold:
            return None
        return best[2], best[3]
