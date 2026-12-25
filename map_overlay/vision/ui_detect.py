import os

import cv2
import numpy as np


class UiDetector:
    """Определяет, открыта ли полноэкранная карта, по иконкам интерфейса.

    На открытой карте одновременно видны шестерёнка (левый нижний угол) и
    звезда региона (правый нижний). Совпадение засчитывается только если
    найдены ОБЕ иконки: по отдельности на игровом HUD находятся похожие
    элементы (кнопка чата слева, кнопка взрыва стихии справа и т.п.), из-за
    чего раньше возникали ложные срабатывания «карта открыта» во время бега.
    """

    ICONS = (
        ("gear", "icon_gear.png", 0),      # левый низ
        ("region", "icon_region.png", 1),  # правый низ
    )
    SCALES = (0.80, 0.90, 1.0, 1.10, 1.20)

    def __init__(self, threshold: float = 0.62, data_dir: str = "data"):
        self.threshold = float(threshold)
        self.template_sets = []  # [(name, box_idx, [templates...])]
        for name, fname, box_idx in self.ICONS:
            path = os.path.join(data_dir, fname)
            tmpl = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if tmpl is None:
                continue
            scales = []
            for factor in self.SCALES:
                interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
                scales.append(cv2.resize(tmpl, None, fx=factor, fy=factor, interpolation=interp))
            self.template_sets.append((name, box_idx, scales))
        self.last_score = 0.0
        self.last_scores = {}  # name -> лучший NCC по своей области

    @staticmethod
    def _best_in_roi(roi_gray: np.ndarray, templates) -> float:
        best = -1.0
        rh, rw = roi_gray.shape[:2]
        for tmpl in templates:
            th, tw = tmpl.shape[:2]
            if th > rh or tw > rw:
                continue
            res = cv2.matchTemplate(roi_gray, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            if max_val > best:
                best = float(max_val)
        return best

    def score(self, frame_bgr: np.ndarray) -> float:
        """Оценка «карта открыта»: минимум совпадений по обеим иконкам."""
        self.last_scores = {}
        if frame_bgr is None or len(self.template_sets) < len(self.ICONS):
            self.last_score = 0.0
            return 0.0
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        boxes = [
            (0, max(0, h - 260), min(w, 300), h),          # шестерёнка, левый низ
            (max(0, w - 300), max(0, h - 260), w, h),      # звезда, правый низ
        ]
        best = 1.0
        for name, box_idx, templates in self.template_sets:
            x0, y0, x1, y1 = boxes[box_idx]
            roi = gray[y0:y1, x0:x1]
            if roi.size == 0:
                s = 0.0
            else:
                s = max(0.0, float(self._best_in_roi(roi, templates)))
            self.last_scores[name] = s
            best = min(best, s)
        self.last_score = best
        return best

    def is_full_map_open(self, frame_bgr: np.ndarray) -> bool:
        return self.score(frame_bgr) >= self.threshold
