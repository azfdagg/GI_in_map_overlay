"""Привязка открытой карты игры к подземным слоям (этажам) HoYoLAB.

Когда в игре открыт подземный слой карты, на экране видна сама подложка
этажа (яркая карта пещеры/этажа), а не наземная карта Тейвата. Поэтому
привязываться нужно не по основной карте, а по **слоям этажей**: для каждого
этажа строится SIFT-индекс его PNG-подложки (по маске непрозрачности), кадр
игры сопоставляется с подложками, RANSAC даёт преобразование
``экран -> пиксели подложки``, а оно пересчитывается в мировые координаты
карты через bbox этажа HoYoLAB (``l_x..r_x``, ``l_y..r_y``).

Чтобы не сопоставлять кадр со всеми 300+ этажами на каждом кадре:
  * сначала проверяются подсказанные этажи (текущий/ручной этаж и этажи его
    группы);
  * затем — этажи, чей bbox попадает в видимую область по наземной привязке
    (если она есть);
  * для глобального поиска без подсказок используется общий грубый
    SIFT-индекс всех этажей (строится в фоне и кэшируется на диск), по
    голосам выбираются кандидаты, которые затем проверяются полностью.

Кандидаты ранжируются по SIFT-инлайерам и цветовой корреляции NCC
отрисованной подложки с кадром — это надёжно различает похожие этажи одной
пещеры. Модуль не зависит от Qt.
"""

import hashlib
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from ..underground import Floor, UndergroundData
from .fullmap import CalibrationResult, ratio_match, root_sift

GLOBAL_INDEX_VERSION = 1
REF_CACHE_VERSION = 1


@dataclass
class FloorCalibration:
    """Результат привязки открытой карты игры к подложке подземного этажа."""

    floor_id: int
    group_id: int
    floor_name: str
    short: str
    cal: CalibrationResult          # экран -> мировые пиксели карты
    local_scale: float              # пикселей подложки на пиксель экрана
    ncc: float
    score: float
    inliers: int
    matches: int
    inlier_ratio: float
    bbox: Tuple[float, float, float, float]   # мировой bbox этажа (x0,y0,x1,y1)
    time: float = 0.0

    def contains_world(self, mx: float, my: float, margin: float = 0.25) -> bool:
        bx0, by0, bx1, by1 = self.bbox
        dx = (bx1 - bx0) * float(margin)
        dy = (by1 - by0) * float(margin)
        return bx0 - dx <= float(mx) <= bx1 + dx and by0 - dy <= float(my) <= by1 + dy


@dataclass
class _FloorRef:
    floor_id: int
    width: int
    height: int
    pts: np.ndarray          # (N, 2) float32 координаты ключевых точек подложки
    des: np.ndarray          # (N, 128) float32 rootSIFT
    sample_xy: np.ndarray    # (M, 2) float32 точки для цветовой проверки
    sample_bgr: np.ndarray   # (M, 3) float32 цвет подложки в этих точках


class FloorMapCalibrator:
    """SIFT-привязка кадра с открытой картой к подложкам подземных этажей."""

    def __init__(self, mapdata, data_dir: str = "data", cache_dir: str = "data/cache",
                 max_side: int = 1200, coarse_side: int = 480,
                 query_features: int = 4000, ratio: float = 0.80,
                 ransac_thr: float = 3.0, min_inliers: int = 12,
                 min_inlier_ratio: float = 0.15, min_ncc: float = 0.22,
                 max_rotation_deg: float = 5.0, min_scale: float = 0.03,
                 max_scale: float = 4.0,
                 crop_margins: Tuple[float, float, float, float] = (0.05, 0.07, 0.95, 0.93)):
        self.mapdata = mapdata
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        self.max_side = int(max_side)
        self.coarse_side = int(coarse_side)
        self.query_features = int(query_features)
        self.ratio = float(ratio)
        self.ransac_thr = float(ransac_thr)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.min_ncc = float(min_ncc)
        self.max_rotation_deg = float(max_rotation_deg)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.crop_margins = crop_margins
        self.ud = UndergroundData(data_dir)

        self._ref_lock = threading.Lock()
        self._refs: "OrderedDict[int, Optional[_FloorRef]]" = OrderedDict()
        self._global_lock = threading.Lock()
        self._global_started = False
        self._global_ready = threading.Event()
        self._global_des: Optional[np.ndarray] = None
        self._global_ids: Optional[np.ndarray] = None
        self._global_flann = None
        self._global_build_lock = threading.Lock()
        self.global_error: Optional[str] = None
        self.last_stats = {
            "floor_id": 0, "candidates": 0, "inliers": 0, "ncc": 0.0,
            "time": 0.0, "global": False,
        }

    # ------------------------------------------------------------- helpers
    def available(self) -> bool:
        return bool(self.ud.floors_by_id)

    def _floor(self, floor_id: Optional[int]) -> Optional[Floor]:
        if not floor_id:
            return None
        return self.ud.floor(int(floor_id))

    @staticmethod
    def _load_floor_image(floor: Floor, max_side: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        path = getattr(floor, "image_path", "")
        if not path or not os.path.isfile(path):
            return None
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] < 3:
            return None
        h, w = im.shape[:2]
        if w < 2 or h < 2:
            return None
        s = min(1.0, float(max_side) / float(max(h, w)))
        if s < 0.999:
            nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        bgr = np.ascontiguousarray(im[:, :, :3])
        if im.shape[2] >= 4:
            alpha = np.ascontiguousarray(im[:, :, 3])
        else:
            alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        return bgr, alpha

    # ---------------------------------------------------------- reference
    def _ref_path(self, floor: Floor) -> str:
        try:
            st = os.stat(floor.image_path)
            sig = f"{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            sig = "missing"
        key = (f"v{REF_CACHE_VERSION}:{floor.id}:{sig}:{self.max_side}")
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"floor_ref_{digest}.npz")

    def _build_ref(self, floor: Floor) -> Optional[_FloorRef]:
        loaded = self._load_floor_image(floor, self.max_side)
        if loaded is None:
            return None
        bgr, alpha = loaded
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = (alpha > 140).astype(np.uint8) * 255
        k = max(3, int(round(min(h, w) * 0.012)) | 1)
        er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.erode(mask, er)
        if int(mask.sum()) < 64:
            mask = (alpha > 140).astype(np.uint8) * 255
        sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02, edgeThreshold=12)
        kp, des = sift.detectAndCompute(gray, mask if int(mask.sum()) >= 64 else None)
        if des is None or len(kp) < 8:
            return None
        pts = np.array([k_.pt for k_ in kp], dtype=np.float32)
        desc = root_sift(des)

        # Точки для цветовой проверки: равномерная сетка внутри непрозрачной
        # части подложки (до ~3000 точек).
        stride = max(1, int(round(math.sqrt(float(w * h) / 3000.0))))
        gx = np.arange(stride // 2, w, stride, dtype=np.int32)
        gy = np.arange(stride // 2, h, stride, dtype=np.int32)
        if len(gx) == 0:
            gx = np.arange(0, w, dtype=np.int32)
        if len(gy) == 0:
            gy = np.arange(0, h, dtype=np.int32)
        mx, my = np.meshgrid(gx, gy)
        sx = mx.ravel()
        sy = my.ravel()
        keep = alpha[sy, sx] > 140
        sx, sy = sx[keep], sy[keep]
        if len(sx) > 4000:
            take = np.linspace(0, len(sx) - 1, 4000).astype(np.int32)
            sx, sy = sx[take], sy[take]
        if len(sx) < 32:
            # Совсем маленькая подложка — берём все непрозрачные пиксели.
            ys, xs = np.nonzero(alpha > 140)
            if len(xs) > 4000:
                take = np.linspace(0, len(xs) - 1, 4000).astype(np.int32)
                xs, ys = xs[take], ys[take]
            sx, sy = xs, ys
        sample_xy = np.stack([sx.astype(np.float32), sy.astype(np.float32)], axis=1)
        sample_bgr = bgr[sy, sx].astype(np.float32)
        return _FloorRef(
            floor_id=int(floor.id), width=int(w), height=int(h),
            pts=pts, des=desc, sample_xy=sample_xy, sample_bgr=sample_bgr,
        )

    def _load_ref_cache(self, floor: Floor):
        path = self._ref_path(floor)
        if not os.path.isfile(path):
            return None
        try:
            data = np.load(path, allow_pickle=False)
            w = int(data["w"][0])
            h = int(data["h"][0])
            if w < 2 or h < 2:
                return None
            return _FloorRef(
                floor_id=int(floor.id), width=w, height=h,
                pts=data["pts"].astype(np.float32),
                des=data["des"].astype(np.float32),
                sample_xy=data["sample_xy"].astype(np.float32),
                sample_bgr=data["sample_bgr"].astype(np.float32),
            )
        except Exception:
            return None

    def _save_ref_cache(self, floor: Floor, ref: _FloorRef):
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            path = self._ref_path(floor)
            tmp = path + ".tmp.npz"
            np.savez_compressed(
                tmp,
                w=np.array([ref.width], dtype=np.int32),
                h=np.array([ref.height], dtype=np.int32),
                pts=ref.pts.astype(np.float32),
                des=ref.des.astype(np.float32),
                sample_xy=ref.sample_xy.astype(np.float32),
                sample_bgr=ref.sample_bgr.astype(np.float32),
            )
            os.replace(tmp, path)
        except Exception:
            pass

    def _ref(self, floor: Floor) -> Optional[_FloorRef]:
        fid = int(floor.id)
        with self._ref_lock:
            if fid in self._refs:
                self._refs.move_to_end(fid)
                return self._refs[fid]
        ref = self._load_ref_cache(floor)
        built = ref is None
        if ref is None:
            ref = self._build_ref(floor)
            if ref is not None:
                self._save_ref_cache(floor, ref)
        with self._ref_lock:
            self._refs[fid] = ref
            while len(self._refs) > 64:
                self._refs.popitem(last=False)
        if built and ref is not None:
            pass
        return ref

    # ------------------------------------------------------- global index
    def _global_cache_path(self) -> str:
        parts = [f"v{GLOBAL_INDEX_VERSION}", str(self.coarse_side)]
        try:
            st = os.stat(self.ud.json_path)
            parts.append(f"{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            parts.append("nojson")
        parts.append(str(len(self.ud.floors_by_id)))
        digest = hashlib.md5(":".join(parts).encode("utf-8")).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"floor_global_sift_{digest}.npz")

    def _load_global_cache(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        path = self._global_cache_path()
        if not os.path.isfile(path):
            return None
        try:
            data = np.load(path, allow_pickle=False)
            if int(data["meta"][0]) != GLOBAL_INDEX_VERSION:
                return None
            des = data["des"].astype(np.float32)
            ids = data["ids"].astype(np.int32)
            if len(des) == 0 or len(ids) != len(des):
                return None
            return des, ids
        except Exception:
            return None

    def _build_global_worker(self):
        try:
            self._global_build_lock.acquire()
            loaded = self._load_global_cache()
            if loaded is None:
                t0 = time.time()
                all_des: List[np.ndarray] = []
                all_ids: List[np.ndarray] = []
                for floor in self.ud.floors_by_id.values():
                    item = self._coarse_descriptors(floor)
                    if item is None:
                        continue
                    des, fid = item
                    all_des.append(des)
                    all_ids.append(np.full(len(des), int(fid), dtype=np.int32))
                if not all_des:
                    raise RuntimeError("SIFT не нашёл признаков на подложках этажей")
                des = np.vstack(all_des).astype(np.float32)
                ids = np.concatenate(all_ids).astype(np.int32)
                try:
                    os.makedirs(self.cache_dir, exist_ok=True)
                    path = self._global_cache_path()
                    tmp = path + ".tmp.npz"
                    np.savez_compressed(
                        tmp,
                        meta=np.array([GLOBAL_INDEX_VERSION, self.coarse_side], dtype=np.int64),
                        des=des, ids=ids,
                    )
                    os.replace(tmp, path)
                except Exception as exc:
                    print(f"[ug-map] Не удалось сохранить кэш индекса этажей: {exc}")
                print(f"[ug-map] Глобальный индекс этажей: {len(ids)} "
                      f"признаков за {time.time() - t0:.1f} с")
                loaded = (des, ids)
            des, ids = loaded
            index = None
            try:
                index = cv2.flann_Index(des, dict(algorithm=1, trees=4))
            except Exception:
                index = None
            with self._global_lock:
                self._global_des = des
                self._global_ids = ids
                self._global_flann = index
            self._global_ready.set()
        except Exception as exc:
            self.global_error = str(exc)
            print(f"[ug-map] Ошибка построения глобального индекса этажей: {exc}")
        finally:
            try:
                self._global_build_lock.release()
            except RuntimeError:
                pass

    def _coarse_descriptors(self, floor: Floor) -> Optional[Tuple[np.ndarray, int]]:
        loaded = self._load_floor_image(floor, self.coarse_side)
        if loaded is None:
            return None
        bgr, alpha = loaded
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = (alpha > 140).astype(np.uint8) * 255
        k = max(3, int(round(min(h, w) * 0.01)) | 1)
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if int(mask.sum()) < 64:
            mask = (alpha > 140).astype(np.uint8) * 255
        sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=0.02, edgeThreshold=12)
        kp, des = sift.detectAndCompute(gray, mask if int(mask.sum()) >= 64 else None)
        if des is None or len(kp) < 8:
            return None
        return root_sift(des), int(floor.id)

    def start_global_build(self):
        with self._global_lock:
            if self._global_started or self._global_ready.is_set():
                return
            self._global_started = True
        threading.Thread(target=self._build_global_worker, name="FloorMapIndexBuild",
                         daemon=True).start()

    def ensure_global_ready(self, wait: bool = False, timeout: float = 120.0) -> bool:
        if not self._global_ready.is_set():
            self.start_global_build()
        if wait:
            return self._global_ready.wait(timeout)
        return self._global_ready.is_set()

    @property
    def global_ready(self) -> bool:
        return self._global_ready.is_set()

    def _global_recall(self, q: np.ndarray, top_n: int = 8) -> List[int]:
        if not self._global_ready.is_set():
            return []
        with self._global_lock:
            index = self._global_flann
            ids = self._global_ids
        if index is None or ids is None or len(ids) == 0:
            return []
        try:
            res = index.knnSearch(q.astype(np.float32), 2, params=dict(checks=32))
            if isinstance(res, tuple):
                nn_idx, nn_dist = res[0], res[1]
            else:
                nn_idx, nn_dist = res, None
        except Exception:
            return []
        votes: Dict[int, int] = {}
        if nn_dist is not None:
            ok = nn_dist[:, 0] < (self.ratio * self.ratio) * np.maximum(nn_dist[:, 1], 1e-9)
        else:
            ok = np.ones(len(nn_idx), dtype=bool)
        for row in np.nonzero(ok)[0]:
            fid = int(ids[int(nn_idx[row, 0])])
            votes[fid] = votes.get(fid, 0) + 1
        if not votes:
            return []
        ranked = sorted(votes.items(), key=lambda item: (-item[1], item[0]))
        return [fid for fid, cnt in ranked[:top_n] if cnt >= 2] or [ranked[0][0]]

    # ----------------------------------------------------------- query
    def _query(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        l, t, r, b = self.crop_margins
        x0, x1 = int(round(w * l)), int(round(w * r))
        y0, y1 = int(round(h * t)), int(round(h * b))
        if x1 - x0 < 64 or y1 - y0 < 64:
            return None
        gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=self.query_features,
                               contrastThreshold=0.02, edgeThreshold=12)
        kp, des = sift.detectAndCompute(gray, None)
        if des is None or len(kp) < 8:
            return None
        pts = np.array([k_.pt for k_ in kp], dtype=np.float32)
        pts[:, 0] += float(x0)
        pts[:, 1] += float(y0)
        return (x0, y0, x1, y1), pts, root_sift(des)

    # ------------------------------------------------------ matching one floor
    def _sample_ncc(self, frame_bgr: np.ndarray, ref: _FloorRef,
                    inv_local: np.ndarray, crop: Tuple[int, int, int, int]) -> float:
        xy = ref.sample_xy
        if len(xy) < 32:
            return -1.0
        inv = np.asarray(inv_local, dtype=np.float32)
        sx = xy[:, 0] * inv[0, 0] + xy[:, 1] * inv[0, 1] + inv[0, 2]
        sy = xy[:, 0] * inv[1, 0] + xy[:, 1] * inv[1, 1] + inv[1, 2]
        x0, y0, x1, y1 = crop
        xi = np.rint(sx).astype(np.int32)
        yi = np.rint(sy).astype(np.int32)
        valid = (xi >= x0) & (xi < x1) & (yi >= y0) & (yi < y1)
        n = int(valid.sum())
        if n < 80:
            return -1.0
        a = ref.sample_bgr[valid]
        b = frame_bgr[yi[valid], xi[valid]].astype(np.float32)
        av = a - a.mean(axis=0, keepdims=True)
        bv = b - b.mean(axis=0, keepdims=True)
        num = np.einsum("ij,ij->j", av, bv)
        den = np.sqrt(np.einsum("ij,ij->j", av, av) * np.einsum("ij,ij->j", bv, bv)) + 1e-5
        vals = num / den
        vals = np.clip(vals, -1.0, 1.0)
        return float(np.mean(vals))

    def _compose_calibration(self, floor: Floor, ref: _FloorRef, m_local: np.ndarray,
                             inliers: int, matches: int, inlier_ratio: float) -> FloorCalibration:
        md = self.mapdata
        ox0, oy0 = md.hoyolab_to_map(float(floor.lx), float(floor.ly))
        ox1, oy1 = md.hoyolab_to_map(float(floor.rx), float(floor.ry))
        bx0, bx1 = sorted((float(ox0), float(ox1)))
        by0, by1 = sorted((float(oy0), float(oy1)))
        gx = (bx1 - bx0) / float(max(1, ref.width))
        gy = (by1 - by0) / float(max(1, ref.height))
        ml = np.asarray(m_local, dtype=np.float64)
        m = np.array([
            [ml[0, 0] * gx, ml[0, 1] * gx, bx0 + ml[0, 2] * gx],
            [ml[1, 0] * gy, ml[1, 1] * gy, by0 + ml[1, 2] * gy],
        ], dtype=np.float64)
        scale = math.hypot(float(m[0, 0]), float(m[1, 0]))
        angle = math.degrees(math.atan2(float(m[1, 0]), float(m[0, 0])))
        inv = cv2.invertAffineTransform(m).astype(np.float64)
        local_scale = math.hypot(float(ml[0, 0]), float(ml[1, 0]))
        cal = CalibrationResult(
            m=m, inv_m=inv, scale=float(scale), angle_deg=float(angle),
            ox=float(m[0, 2]), oy=float(m[1, 2]),
            inliers=int(inliers), matches=int(matches),
            inlier_ratio=float(inlier_ratio), level=1.0,
        )
        return FloorCalibration(
            floor_id=int(floor.id), group_id=int(floor.group_id),
            floor_name=str(floor.name or ""), short=str(floor.short or ""),
            cal=cal, local_scale=float(local_scale), ncc=-1.0, score=-1.0,
            inliers=int(inliers), matches=int(matches),
            inlier_ratio=float(inlier_ratio),
            bbox=(bx0, by0, bx1, by1),
        )

    def _match_floor(self, frame_bgr: np.ndarray, query, floor: Floor,
                     crop: Tuple[int, int, int, int]) -> Optional[FloorCalibration]:
        ref = self._ref(floor)
        if ref is None:
            return None
        _, qpts, qdes = query
        pairs = ratio_match(qdes, ref.des, self.ratio)
        if len(pairs) < 8:
            return None
        src = qpts[pairs[:, 0]]
        dst = ref.pts[pairs[:, 1]]
        try:
            m, mask = cv2.estimateAffinePartial2D(
                np.ascontiguousarray(src, dtype=np.float32),
                np.ascontiguousarray(dst, dtype=np.float32),
                method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thr,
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
        matches = int(len(pairs))
        inlier_ratio = n_inl / float(max(1, matches))
        if inlier_ratio < self.min_inlier_ratio:
            return None
        m = m.astype(np.float64)
        a, b_off = float(m[0, 0]), float(m[0, 1])
        c, d = float(m[1, 0]), float(m[1, 1])
        local_scale = math.hypot(a, c)
        if not math.isfinite(local_scale) or local_scale <= 1e-4:
            return None
        # Преобразование должно быть подобием (карта в игре не растянута).
        if abs(b_off + c) > 0.03 * local_scale + 1e-3 or abs(d - a) > 0.03 * local_scale + 1e-3:
            return None
        angle = math.degrees(math.atan2(c, a))
        if abs(angle) > self.max_rotation_deg:
            return None
        # Инлайеры должны покрывать заметную часть кадра/подложки.
        good = src[inl]
        span_x = float(good[:, 0].max() - good[:, 0].min())
        span_y = float(good[:, 1].max() - good[:, 1].min())
        fh, fw = frame_bgr.shape[:2]
        if span_x < max(16.0, 0.035 * fw) or span_y < max(12.0, 0.03 * fh):
            return None

        floor_cal = self._compose_calibration(floor, ref, m, n_inl, matches, inlier_ratio)
        if not (self.min_scale <= floor_cal.cal.scale <= self.max_scale):
            return None
        inv_local = cv2.invertAffineTransform(m)
        ncc = self._sample_ncc(frame_bgr, ref, inv_local, crop)
        floor_cal.ncc = float(ncc)
        # Итоговый скор: цветовая корреляция + сила SIFT-совпадений.
        floor_cal.score = (float(ncc) + 0.20 * float(inlier_ratio)
                           + 0.15 * min(1.0, n_inl / 80.0))
        return floor_cal

    def _accepted(self, cal: Optional[FloorCalibration]) -> bool:
        return (cal is not None and cal.inliers >= self.min_inliers
                and cal.inlier_ratio >= self.min_inlier_ratio
                and cal.ncc >= self.min_ncc)

    def _hint_candidates(self, cal_hint, frame_w: int, frame_h: int) -> List[Floor]:
        """Этажи, чей мировой bbox пересекает видимую область кадра."""
        try:
            corners = ((0.0, 0.0), (float(frame_w), 0.0),
                       (float(frame_w), float(frame_h)), (0.0, float(frame_h)))
            world = [cal_hint.screen_to_map(x, y) for x, y in corners]
            xs = [p[0] for p in world]
            ys = [p[1] for p in world]
            if not all(math.isfinite(v) for v in xs + ys):
                return []
            vx0, vx1 = min(xs), max(xs)
            vy0, vy1 = min(ys), max(ys)
            vw = max(1.0, vx1 - vx0)
            vh = max(1.0, vy1 - vy0)
            vx0 -= vw * 0.10
            vx1 += vw * 0.10
            vy0 -= vh * 0.10
            vy1 += vh * 0.10
            scale = max(1e-4, float(cal_hint.scale))
        except Exception:
            return []
        out: List[Floor] = []
        md = self.mapdata
        for floor in self.ud.floors_by_id.values():
            try:
                ox0, oy0 = md.hoyolab_to_map(float(floor.lx), float(floor.ly))
                ox1, oy1 = md.hoyolab_to_map(float(floor.rx), float(floor.ry))
            except Exception:
                continue
            bx0, bx1 = sorted((float(ox0), float(ox1)))
            by0, by1 = sorted((float(oy0), float(oy1)))
            if bx1 < vx0 or bx0 > vx1 or by1 < vy0 or by0 > vy1:
                continue
            # Отсекаем этажи, которые на этом масштабе были бы крошечными
            # или гигантскими (значит, привязка-подсказка не про этот кадр).
            sw = (bx1 - bx0) / scale
            sh = (by1 - by0) / scale
            if sw < 24.0 or sh < 24.0 or sw > frame_w * 6.0 or sh > frame_h * 6.0:
                continue
            out.append(floor)
        return out

    # ------------------------------------------------------------- public
    def locate(self, frame_bgr: np.ndarray, cal_hint=None,
               preferred_floor_ids: Iterable[int] = (),
               allow_global: bool = True,
               wait_global: bool = False,
               global_timeout: float = 0.5) -> Optional[FloorCalibration]:
        """Найти подземный этаж, видимый на кадре с открытой картой игры.

        ``cal_hint`` — привязка по основной карте (если удалась), используется
        только чтобы сузить список этажей-кандидатов. ``preferred_floor_ids`` —
        этажи, которые проверяются первыми (текущий/ручной этаж и его группа).
        """
        if frame_bgr is None or frame_bgr.ndim != 3 or not self.available():
            return None
        t0 = time.perf_counter()
        query = self._query(frame_bgr)
        if query is None:
            return None
        crop = query[0]
        fh, fw = frame_bgr.shape[:2]
        tested = set()
        best: Optional[FloorCalibration] = None
        n_tested = 0

        def consider(floor: Optional[Floor]) -> Optional[FloorCalibration]:
            nonlocal best, n_tested
            if floor is None or int(floor.id) in tested:
                return None
            tested.add(int(floor.id))
            n_tested += 1
            cand = self._match_floor(frame_bgr, query, floor, crop)
            if cand is not None and self._accepted(cand):
                if best is None or cand.score > best.score:
                    best = cand
            return cand

        # 1. Подсказанные этажи (текущий/ручной + его группа).
        preferred: List[Floor] = []
        seen_f = set()
        for fid in preferred_floor_ids:
            try:
                floor = self._floor(int(fid))
            except (TypeError, ValueError):
                continue
            if floor is not None and int(floor.id) not in seen_f:
                preferred.append(floor)
                seen_f.add(int(floor.id))
            # Этажи той же пещеры/группы — частая причина ошибки «соседний этаж».
            if floor is not None:
                grp = self.ud.group(floor.group_id)
                if grp is not None:
                    for f2 in grp.floors:
                        if int(f2.id) not in seen_f:
                            preferred.append(f2)
                            seen_f.add(int(f2.id))
        for floor in preferred:
            consider(floor)
        strong = (best is not None and best.ncc >= 0.55
                  and best.inliers >= 25 and best.inlier_ratio >= 0.30)

        # 2. Этажи в видимой области по наземной привязке.
        if cal_hint is not None and not strong:
            for floor in self._hint_candidates(cal_hint, fw, fh):
                consider(floor)
            strong = (best is not None and best.ncc >= 0.55
                      and best.inliers >= 25 and best.inlier_ratio >= 0.30)

        # 3. Глобальный грубый индекс всех этажей (голосование по дескрипторам).
        if allow_global and not strong:
            if not self._global_ready.is_set():
                self.start_global_build()
                if wait_global:
                    self._global_ready.wait(max(0.0, float(global_timeout)))
            if self._global_ready.is_set():
                for fid in self._global_recall(query[2]):
                    consider(self._floor(fid))

        elapsed = time.perf_counter() - t0
        if best is not None:
            best.time = elapsed
        self.last_stats = {
            "floor_id": int(best.floor_id) if best is not None else 0,
            "candidates": int(n_tested),
            "inliers": int(best.inliers) if best is not None else 0,
            "ncc": float(best.ncc) if best is not None else 0.0,
            "time": float(elapsed),
            "global": bool(self._global_ready.is_set()),
        }
        return best
