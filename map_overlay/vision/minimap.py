"""Локальный трекинг по миникарте.

Миникарта в Genshin Impact всегда ориентирована на север: вращается только
стрелка игрока и полупрозрачный конус обзора. Поэтому задача сводится к
масштабируемому шаблонному сопоставлению кольца рельефа вокруг центра
миникарты с эталонной картой в окрестности предсказанной позиции.

Что важно:
  * центр (стрелка + начало конуса) и внешний обод (компас, рамка) исключаются
    кольцевой маской;
  * пиксели UI-иконок (белые/жёлтые/бирюзовые/фиолетовые/красные) исключаются
    из шаблона, чтобы иконки телепортов и квестов не портили корреляцию;
  * сравниваются градиенты яркости (устойчивы к прозрачному конусу и
    освещению) и цветовые каналы Lab a/b; сравнение — взвешенная masked NCC;
  * пик шага уточняется параболой до субпикселя.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class MinimapGeometry:
    cx: float = 162.0
    cy: float = 135.0
    radius: float = 62.0
    ring_inner: float = 0.36
    ring_outer: float = 0.82

    @property
    def r_inner(self) -> float:
        return self.radius * self.ring_inner

    @property
    def r_outer(self) -> float:
        return self.radius * self.ring_outer


@dataclass
class Template:
    k: float
    half: int
    side: int
    feat: np.ndarray      # (3, side, side) float32, zero-mean по маске, вне маски 0
    mask: np.ndarray      # (side, side) bool
    energy: float
    mask_fraction: float


@dataclass
class MatchResult:
    x: float
    y: float
    score: float
    margin: float
    offset: float
    k: float
    energy: float
    metric: float

    def as_dict(self):
        return {"x": self.x, "y": self.y, "score": self.score, "margin": self.margin,
                "offset": self.offset, "k": self.k, "energy": self.energy}


def _features(bgr: np.ndarray) -> np.ndarray:
    """Признаки патча: градиент яркости + цвет Lab a/b. Возвращает (3, H, W) float32."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    lum = lab[:, :, 0]
    blur = cv2.GaussianBlur(lum, (3, 3), 0.8)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy) * 0.125
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    return np.stack([grad, a, b], axis=0).astype(np.float32)


def _ui_icon_mask(bgr: np.ndarray) -> np.ndarray:
    """Маска пикселей, похожих на наложенные UI-иконки (белые, жёлтые, бирюзовые и т.п.).

    Маску имеет смысл строить на полноразмерном патче миникарты (до уменьшения
    под масштаб карты): иначе мелкие иконки в городе размываются и перестают
    отсекаться. После этого маска уменьшается вместе с патчем.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    white = (v >= 220) & (s <= 60)
    yellow = (h >= 14) & (h <= 40) & (s >= 120) & (v >= 150)
    purple = (h >= 123) & (h <= 174) & (s >= 65) & (v >= 115)
    cyan = (h >= 80) & (h <= 110) & (s >= 125) & (v >= 150)
    red = ((h <= 8) | (h >= 172)) & (s >= 120) & (v >= 125)
    mask = (white | yellow | purple | cyan | red).astype(np.uint8)
    if mask.any():
        # Закрашиваем тёмные центры иконок с яркой обводкой и захватываем
        # небольшой ореол вокруг них, чтобы иконки не давали градиентов в NCC.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    return mask.astype(bool)


def _subpixel(values: np.ndarray, idx: int) -> float:
    n = len(values)
    if idx <= 0 or idx >= n - 1:
        return 0.0
    left, center, right = float(values[idx - 1]), float(values[idx]), float(values[idx + 1])
    denom = left - 2.0 * center + right
    if denom >= -1e-9:
        return 0.0
    delta = 0.5 * (left - right) / denom
    return float(np.clip(delta, -0.5, 0.5))


class MinimapLocalizer:
    def __init__(self, map_bgr: np.ndarray, geom: MinimapGeometry,
                 weights: Tuple[float, float, float] = (0.50, 0.25, 0.25)):
        self.map_bgr = map_bgr
        self.geom = geom
        w = np.asarray(weights, dtype=np.float32)
        self.weights = w / max(float(w.sum()), 1e-6)

    # --------------------------------------------------------------- template
    def build_template(self, frame_bgr: np.ndarray, k: float) -> Optional[Template]:
        g = self.geom
        if frame_bgr is None or k <= 0.02:
            return None
        r_out_s = g.r_outer
        side_s = int(math.ceil(r_out_s * 2.0)) + 2
        if side_s < 8 or side_s >= min(frame_bgr.shape[0], frame_bgr.shape[1]):
            return None
        patch = cv2.getRectSubPix(frame_bgr, (side_s, side_s), (g.cx, g.cy))
        half_m = max(6, int(round(r_out_s * k)))
        side_m = 2 * half_m + 1
        patch_m = cv2.resize(patch, (side_m, side_m), interpolation=cv2.INTER_AREA)

        # координаты пикселей шаблона в пикселях эталонной карты относительно центра
        step_m = k * side_s / float(side_m)
        ax = (np.arange(side_m, dtype=np.float32) - half_m) * step_m
        dx2 = ax[None, :] ** 2
        dy2 = ax[:, None] ** 2
        rr = np.sqrt(dx2 + dy2)
        annulus = (rr >= g.r_inner * k) & (rr <= g.r_outer * k)
        n_ann = int(annulus.sum())
        if n_ann < 40:
            return None

        ui_s = _ui_icon_mask(patch)
        ui_m = cv2.resize(ui_s.astype(np.float32), (side_m, side_m), interpolation=cv2.INTER_AREA)
        ui = ui_m > 0.08
        mask = annulus & ~ui
        if int(mask.sum()) < 0.40 * n_ann:
            # в снежных/песчаных областях эвристика на иконки может вырезать
            # слишком много полезного рельефа — тогда используем только кольцо
            mask = annulus
        n_mask = int(mask.sum())
        if n_mask < 40:
            return None

        raw = _features(patch_m)  # (3, S, S)
        feat = np.zeros_like(raw)
        energies = []
        m3 = mask[None, :, :]
        for c in range(3):
            vals = raw[c][mask]
            mean = float(vals.mean())
            centered = (raw[c] - mean) * mask
            feat[c] = centered
            energies.append(float(vals.std()))
        energy = float(np.mean(energies))
        return Template(k=float(k), half=half_m, side=side_m, feat=feat, mask=mask,
                        energy=energy, mask_fraction=n_mask / float(side_m * side_m))

    # ------------------------------------------------------------------ match
    @staticmethod
    def _extract_roi(map_bgr: np.ndarray, x0: int, y0: int, side: int) -> Optional[np.ndarray]:
        h, w = map_bgr.shape[:2]
        x1, y1 = x0 + side, y0 + side
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return None
        roi = map_bgr[cy0:cy1, cx0:cx1]
        if roi.shape[0] == side and roi.shape[1] == side:
            return roi
        top, bottom = max(0, -y0), max(0, y1 - h)
        left, right = max(0, -x0), max(0, x1 - w)
        return cv2.copyMakeBorder(roi, top, bottom, left, right, cv2.BORDER_REPLICATE)

    def _ncc(self, roi_feat: np.ndarray, tpl: Template) -> np.ndarray:
        """Взвешенная masked NCC по всем сдвигам ROI (быстро, через matchTemplate).

        Раньше здесь был ``sliding_window_view`` + ``einsum`` по всем
        пикселям маски: на подземном этаже с большим ``ratio`` (масштаб
        подложки к мировой карте) один вызов занимал ~0.2 с, из-за чего
        подбор масштаба и трекинг «зависали» на десятки секунд. Формула та
        же самая: ковариация и дисперсия окна считаются через свёртку
        OpenCV (``TM_CCORR``) по маске, что в десятки раз быстрее.
        """
        side = tpl.side
        ny = roi_feat.shape[1] - side + 1
        nx = roi_feat.shape[2] - side + 1
        total = np.zeros((ny, nx), dtype=np.float32)
        mask = tpl.mask
        n_mask = float(max(1, int(mask.sum())))
        mask_f = np.ascontiguousarray(mask, dtype=np.float32)
        for c in range(3):
            wgt = float(self.weights[c])
            if wgt <= 0.0:
                continue
            tc = np.ascontiguousarray(tpl.feat[c], dtype=np.float32)
            tn = float(np.sqrt(np.dot(tc.ravel(), tc.ravel()))) + 1e-6
            r = np.ascontiguousarray(roi_feat[c], dtype=np.float32)
            # tc уже центрирован по маске и равен нулю вне маски, поэтому
            # cov = sum((r - mean_r) * tc) = sum(r * tc).
            cov = cv2.matchTemplate(r, tc, cv2.TM_CCORR)
            s1 = cv2.matchTemplate(r, mask_f, cv2.TM_CCORR)
            s2 = cv2.matchTemplate(r * r, mask_f, cv2.TM_CCORR)
            var_w = s2 - (s1 * s1) / n_mask
            # На почти однотонных окнах (фон/край подложки) разность
            # s2 - s1^2/N в float32 даёт шум, который при делении на
            # маленький корень превращается в ложный пик корреляции.
            # Такие окна считаем нулевыми (в старой формуле zero-mean
            # окно тоже давало ровно 0).
            good = var_w > (1e-6 * np.maximum(s2, 0.0) + 1e-9)
            wn = np.sqrt(np.maximum(var_w, 0.0)) + 1e-3
            sc = np.where(good, cov / (wn * tn), 0.0)
            sc = np.clip(sc, -1.0, 1.0).astype(np.float32)
            total += wgt * sc
        return total

    def match(self, pred_x: float, pred_y: float, tpl: Template, search: int) -> Optional[MatchResult]:
        half = tpl.half
        side = tpl.side
        search = max(1, int(search))
        cx, cy = int(round(pred_x)), int(round(pred_y))
        x0 = cx - half - search
        y0 = cy - half - search
        roi_side = side + 2 * search
        roi = self._extract_roi(self.map_bgr, x0, y0, roi_side)
        if roi is None:
            return None
        roi_feat = _features(roi)
        ncc = self._ncc(roi_feat, tpl)
        iy, ix = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
        score = float(ncc[iy, ix])

        suppressed = ncc.copy()
        y0s, y1s = max(0, iy - 2), min(ncc.shape[0], iy + 3)
        x0s, x1s = max(0, ix - 2), min(ncc.shape[1], ix + 3)
        suppressed[y0s:y1s, x0s:x1s] = -1.0
        second = float(suppressed.max()) if suppressed.size else score
        margin = score - second if second > -0.5 else score

        fx = _subpixel(ncc[iy, :], int(ix))
        fy = _subpixel(ncc[:, ix], int(iy))
        mx = x0 + half + int(ix) + fx
        my = y0 + half + int(iy) + fy
        offset = math.hypot(mx - pred_x, my - pred_y)
        metric = score + 0.35 * margin - 0.02 * offset
        return MatchResult(x=float(mx), y=float(my), score=score, margin=float(margin),
                           offset=float(offset), k=tpl.k, energy=tpl.energy, metric=float(metric))

    # ------------------------------------------------------------ scale tuning
    def tune_scale(self, frame_bgr: np.ndarray, pred_x: float, pred_y: float,
                   k_min: float, k_max: float, step: float, min_energy: float,
                   search: int = 3) -> Optional[MatchResult]:
        """Подбирает масштаб миникарты (пикселей карты на пиксель экрана) по известной позиции."""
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
