"""Абсолютная привязка экрана с открытой картой к эталонной карте Тейвата.

Вместо поиска иконок телепортов используется сопоставление SIFT-признаков
самого рисунка карты с RANSAC-оценкой аффинного преобразования. Это работает
при любом зуме и панорамировании: даже если в кадре нет ни одной иконки,
совпадают дороги, берега, рельеф и постройки.

Индекс эталонных признаков строится один раз в фоне и кэшируется на диск.
"""

import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

INDEX_VERSION = 3


def root_sift(des: Optional[np.ndarray]) -> np.ndarray:
    if des is None or len(des) == 0:
        return np.zeros((0, 128), dtype=np.float32)
    des = des.astype(np.float32)
    des /= (np.abs(des).sum(axis=1, keepdims=True) + 1e-7)
    des = np.sqrt(des)
    return des


def ratio_match(q: np.ndarray, r: np.ndarray, ratio: float = 0.8) -> np.ndarray:
    """Взаимно-однозначные пары по ratio test (L2). Возвращает массив (N, 2): [q_idx, r_idx]."""
    if len(q) == 0 or len(r) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    q = np.ascontiguousarray(q, dtype=np.float32)
    r = np.ascontiguousarray(r, dtype=np.float32)
    r_norm2 = np.einsum("ij,ij->i", r, r)
    out_i: List[int] = []
    out_j: List[int] = []
    ratio2 = float(ratio) * float(ratio)
    chunk = 256
    for start in range(0, len(q), chunk):
        qc = q[start:start + chunk]
        q_norm2 = np.einsum("ij,ij->i", qc, qc)
        d2 = q_norm2[:, None] + r_norm2[None, :] - 2.0 * (qc @ r.T)
        np.maximum(d2, 0.0, out=d2)
        idx = np.argpartition(d2, 1, axis=1)[:, :2]
        rows = np.arange(len(qc))
        a = d2[rows, idx[:, 0]]
        b = d2[rows, idx[:, 1]]
        swap = a > b
        near = np.where(swap, b, a)
        far = np.where(swap, a, b)
        ok = near < ratio2 * np.maximum(far, 1e-12)
        good_rows = np.nonzero(ok)[0]
        if len(good_rows) == 0:
            continue
        nearest = np.where(swap[good_rows], idx[good_rows, 1], idx[good_rows, 0])
        out_i.extend((start + good_rows).tolist())
        out_j.extend(nearest.tolist())
    if not out_i:
        return np.zeros((0, 2), dtype=np.int32)
    return np.stack([np.asarray(out_i), np.asarray(out_j)], axis=1).astype(np.int32)


@dataclass
class CalibrationResult:
    m: np.ndarray          # 2x3: нормированный экран -> пиксели эталонной карты
    inv_m: np.ndarray      # 2x3: пиксели карты -> нормированный экран
    scale: float           # пикселей карты на пиксель экрана
    angle_deg: float
    ox: float
    oy: float
    inliers: int
    matches: int
    inlier_ratio: float
    level: float

    def screen_to_map(self, x: float, y: float) -> Tuple[float, float]:
        m = self.m
        return (float(m[0, 0] * x + m[0, 1] * y + m[0, 2]),
                float(m[1, 0] * x + m[1, 1] * y + m[1, 2]))

    def map_to_screen(self, mx: float, my: float) -> Tuple[float, float]:
        m = self.inv_m
        return (float(m[0, 0] * mx + m[0, 1] * my + m[0, 2]),
                float(m[1, 0] * mx + m[1, 1] * my + m[1, 2]))


class FullMapCalibrator:
    """Строит/хранит индекс эталона и решает экран -> карта по кадру с открытой картой."""

    # (масштаб эталонного уровня, максимум признаков)
    LEVELS = ((0.5, 12000), (1.0, 20000))

    def __init__(self, map_bgr: np.ndarray, cache_dir: str = "data/cache",
                 fingerprint: str = "", ratio: float = 0.80, ransac_thr: float = 3.0,
                 min_inliers: int = 10, min_inlier_ratio: float = 0.18,
                 max_rotation_deg: float = 1.2, min_scale: float = 0.08, max_scale: float = 3.0,
                 crop_margins: Tuple[float, float, float, float] = (0.05, 0.07, 0.95, 0.93)):
        self.map_bgr = map_bgr
        self.map_h, self.map_w = map_bgr.shape[:2]
        self.cache_dir = cache_dir
        self.fingerprint = fingerprint
        self.ratio = float(ratio)
        self.ransac_thr = float(ransac_thr)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.max_rotation_deg = float(max_rotation_deg)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.crop_margins = crop_margins

        self.levels: List[Tuple[float, np.ndarray, np.ndarray]] = []
        self._ready = threading.Event()
        self._build_lock = threading.Lock()
        self._build_started = False
        self.build_error: Optional[str] = None
        self.last_stats = {"query_kp": 0, "matches": 0, "inliers": 0, "level": 0.0, "time": 0.0}

        if self._load_cache():
            self._ready.set()
        else:
            self.start_build()

    # ------------------------------------------------------------------ cache
    def _cache_path(self) -> str:
        key = f"v{INDEX_VERSION}:{self.map_w}x{self.map_h}:{self.fingerprint}"
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
        return os.path.join(self.cache_dir, f"fullmap_sift_{digest}.npz")

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def _load_cache(self) -> bool:
        path = self._cache_path()
        if not os.path.exists(path):
            return False
        try:
            data = np.load(path, allow_pickle=False)
            meta = data["meta"]
            if int(meta[0]) != INDEX_VERSION or (int(meta[1]), int(meta[2])) != (self.map_w, self.map_h):
                return False
            lvls = data["levels"]
            levels = []
            for i in range(len(lvls)):
                pts = data[f"pts_{i}"].astype(np.float32)
                des = data[f"des_{i}"].astype(np.float32)
                levels.append((float(lvls[i]), pts, des))
            if not levels:
                return False
            self.levels = levels
            return True
        except Exception as exc:
            print(f"[fullmap] Не удалось загрузить кэш индекса: {exc}")
            return False

    def _save_cache(self, levels):
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            path = self._cache_path()
            arrays = {
                "levels": np.array([lv for lv, _, _ in levels], dtype=np.float32),
                "meta": np.array([INDEX_VERSION, self.map_w, self.map_h], dtype=np.int64),
            }
            for i, (_, pts, des) in enumerate(levels):
                arrays[f"pts_{i}"] = pts.astype(np.float32)
                arrays[f"des_{i}"] = des.astype(np.float32)
            tmp_path = path + ".tmp.npz"
            np.savez_compressed(tmp_path, **arrays)
            os.replace(tmp_path, path)
        except Exception as exc:
            print(f"[fullmap] Не удалось сохранить кэш индекса: {exc}")

    # ------------------------------------------------------------------ build
    def start_build(self):
        with self._build_lock:
            if self._ready.is_set() or self._build_started:
                return
            self._build_started = True
        threading.Thread(target=self._build_worker, name="FullMapIndexBuild", daemon=True).start()

    def _build_worker(self):
        try:
            levels = []
            for lv, nfeat in self.LEVELS:
                t0 = time.time()
                if lv == 1.0:
                    im = self.map_bgr
                else:
                    im = cv2.resize(self.map_bgr,
                                    (int(round(self.map_w * lv)), int(round(self.map_h * lv))),
                                    interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                sift = cv2.SIFT_create(nfeatures=int(nfeat))
                kp, des = sift.detectAndCompute(gray, None)
                if des is None or len(kp) == 0:
                    continue
                pts = np.array([k.pt for k in kp], dtype=np.float32)
                sx = self.map_w / float(gray.shape[1])
                sy = self.map_h / float(gray.shape[0])
                pts[:, 0] = (pts[:, 0] + 0.5) * sx - 0.5
                pts[:, 1] = (pts[:, 1] + 0.5) * sy - 0.5
                des = root_sift(des)
                levels.append((float(lv), pts, des))
                print(f"[fullmap] Эталон {lv:.2f}: {len(kp)} признаков за {time.time() - t0:.1f} с")
            if not levels:
                raise RuntimeError("SIFT не нашёл признаков на эталонной карте")
            self._save_cache(levels)
            self.levels = levels
            self._ready.set()
            print("[fullmap] Индекс эталонной карты готов")
        except Exception as exc:
            self.build_error = str(exc)
            print(f"[fullmap] Ошибка построения индекса: {exc}")

    def ensure_ready(self, wait: bool = False, timeout: float = 120.0) -> bool:
        if not self._ready.is_set():
            self.start_build()
        if wait:
            return self._ready.wait(timeout)
        return self._ready.is_set()

    # ------------------------------------------------------------------ locate
    def _verify(self, src: np.ndarray, dst: np.ndarray, matches: int, level: float,
                frame_w: int, frame_h: int) -> Optional[CalibrationResult]:
        src = np.ascontiguousarray(src, dtype=np.float32)
        dst = np.ascontiguousarray(dst, dtype=np.float32)
        if len(src) < 4:
            return None
        try:
            m, mask = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thr,
                maxIters=4000, confidence=0.999, refineIters=10,
            )
        except cv2.error:
            return None
        if m is None or mask is None:
            return None
        inl = mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < self.min_inliers:
            return None
        inlier_ratio = n_inl / float(max(1, matches))
        if inlier_ratio < self.min_inlier_ratio:
            return None
        m = m.astype(np.float64)
        a, b_off = float(m[0, 0]), float(m[0, 1])
        c, d = float(m[1, 0]), float(m[1, 1])
        scale = math.hypot(a, c)
        if not math.isfinite(scale) or scale <= 0:
            return None
        # матрица должна быть подобием (поворот + масштаб), а не произвольной аффинной
        if abs(b_off + c) > 0.03 * scale + 1e-3 or abs(d - a) > 0.03 * scale + 1e-3:
            return None
        angle = math.degrees(math.atan2(c, a))
        if abs(angle) > self.max_rotation_deg:
            return None
        if not (self.min_scale <= scale <= self.max_scale):
            return None
        ox, oy = float(m[0, 2]), float(m[1, 2])
        # центр экрана должен попадать на карту
        cx = a * frame_w * 0.5 + b_off * frame_h * 0.5 + ox
        cy = c * frame_w * 0.5 + d * frame_h * 0.5 + oy
        if not (0 <= cx < self.map_w and 0 <= cy < self.map_h):
            return None
        # инлайеры должны покрывать заметную часть экрана, а не крошечный пятачок
        good = src[inl]
        span_x = float(good[:, 0].max() - good[:, 0].min())
        span_y = float(good[:, 1].max() - good[:, 1].min())
        if span_x < 0.10 * frame_w or span_y < 0.08 * frame_h:
            return None
        inv_m = cv2.invertAffineTransform(m).astype(np.float64)
        return CalibrationResult(
            m=m, inv_m=inv_m, scale=float(scale), angle_deg=float(angle), ox=ox, oy=oy,
            inliers=n_inl, matches=int(matches), inlier_ratio=float(inlier_ratio), level=float(level),
        )

    def locate(self, frame_bgr: np.ndarray) -> Optional[CalibrationResult]:
        """Находит преобразование экран -> карта по кадру с открытой картой."""
        if not self._ready.is_set() or frame_bgr is None:
            return None
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        l, t, r, b = self.crop_margins
        x0, x1 = int(round(w * l)), int(round(w * r))
        y0, y1 = int(round(h * t)), int(round(h * b))
        if x1 - x0 < 64 or y1 - y0 < 64:
            return None
        gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        # На реальных кадрах открытой карты (тёмный полупрозрачный фон, иконки,
        # русская локализация) базовые 3000 признаков с contrastThreshold=0.03
        # давали 0 совпадений. 5000 признаков с пониженным порогом контраста
        # устойчиво дают 50-100+ инлайеров, а SIFT всё ещё занимает ~0.2 с.
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02, edgeThreshold=12)
        kp, des = sift.detectAndCompute(gray, None)
        if des is None or len(kp) < 8:
            return None
        q = root_sift(des)
        pts_scr = np.empty((len(kp), 2), dtype=np.float32)
        for i, k in enumerate(kp):
            pts_scr[i, 0] = k.pt[0] + x0
            pts_scr[i, 1] = k.pt[1] + y0

        best: Optional[CalibrationResult] = None
        # Сначала детальный уровень 1.0: на крупном плане он даёт больше всего
        # совпадений, а при хорошем результате уровень 0.5 уже не нужен.
        # Уровень 0.5 остаётся запасным для очень мелкого масштаба.
        for lv, rpts, rdes in sorted(self.levels, key=lambda item: -item[0]):
            pairs = ratio_match(q, rdes, self.ratio)
            if len(pairs) < 8:
                continue
            src = pts_scr[pairs[:, 0]]
            dst = rpts[pairs[:, 1]]
            res = self._verify(src, dst, len(pairs), lv, w, h)
            if res is None:
                continue
            if best is None or (res.inliers, res.inlier_ratio) > (best.inliers, best.inlier_ratio):
                best = res
            if res.inliers >= 35 and res.inlier_ratio >= 0.45:
                break
        self.last_stats = {
            "query_kp": len(kp),
            "matches": best.matches if best else 0,
            "inliers": best.inliers if best else 0,
            "level": best.level if best else 0.0,
            "time": time.perf_counter() - t0,
        }
        return best
