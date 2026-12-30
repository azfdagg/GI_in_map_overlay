"""Фоновая служба трекинга: захват окна -> детект карты -> привязка -> миникарта."""

import queue
import threading
import time
import traceback
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np

from .capture import GameWindowFinder, ScreenGrabber
from .filter import PlayerFilter
from .mapdata import MapData
from .vision.arrow import ArrowDetector
from .vision.fullmap import FullMapCalibrator
from .vision.minimap import MatchResult, MinimapGeometry, MinimapLocalizer
from .vision.ui_detect import UiDetector
from .vision.underground_match import UndergroundMatcher


@dataclass
class TrackerSnapshot:
    status: str = "no_window"
    # no_window | no_position | calibrating | map_open | tracking | uncertain | lost | error
    detail: str = ""
    notice: str = ""
    map_x: float = 0.0
    map_y: float = 0.0
    k: float = 0.33
    confidence: float = 0.0
    has_position: bool = False
    map_open: bool = False
    game_title: str = ""
    game_exe: str = ""
    using_fallback: bool = False
    window_found: bool = False
    inliers: int = 0
    fps: float = 0.0
    updated_at: float = 0.0
    # Распознанная подземная карта (0 — наземная/не распознана)
    underground_floor_id: int = 0
    underground_group_id: int = 0
    underground_name: str = ""
    underground_score: float = 0.0
    # Клиентский прямоугольник окна игры (для оверлея мини-карты)
    window_left: int = 0
    window_top: int = 0
    window_width: int = 0
    window_height: int = 0
    window_hwnd: int = 0


class TrackingService:
    def __init__(self, settings: dict, mapdata: MapData,
                 calibrator: Optional[FullMapCalibrator] = None,
                 minimap: Optional[MinimapLocalizer] = None,
                 arrows: Optional[ArrowDetector] = None,
                 ui: Optional[UiDetector] = None,
                 underground_matcher: Optional[UndergroundMatcher] = None):
        self.settings = settings
        self.mapdata = mapdata
        tcfg = settings["tracking"]
        ccfg = settings["calibration"]
        lcfg = settings["layout"]
        capcfg = settings["capture"]

        self.tracking_cfg = tcfg
        self.cal_cfg = ccfg
        self.hz = max(1.0, float(tcfg["hz"]))
        self.k_min = float(tcfg["minimap_k_min"])
        self.k_max = float(tcfg["minimap_k_max"])
        self.k_step = float(tcfg["minimap_k_step"])
        self.k = float(np.clip(tcfg["minimap_k_default"], self.k_min, self.k_max))
        self.search_radius = int(tcfg["search_radius"])
        self.search_loose = int(tcfg["search_radius_loose"])
        self.ncc_accept = float(tcfg["ncc_accept"])
        self.tune_min_score = float(tcfg.get("tune_min_score", 0.28))
        self.min_energy = float(tcfg["min_template_energy"])
        self.kalman_r = float(tcfg["kalman_r"])
        self.chi2_gate = float(tcfg["kalman_gate_chi2"])
        self.miss_uncertain = int(tcfg["miss_uncertain"])
        self.miss_lost = int(tcfg["miss_lost"])
        self.retune_after = int(tcfg.get("retune_after_misses", 2))
        self.retune_cooldown = float(tcfg.get("retune_cooldown", 0.6))
        self.retune_low_score = float(tcfg.get("retune_low_score", 0.52))
        self.map_threshold = float(ccfg["map_open_threshold"])
        self.map_stable_delay = float(ccfg["map_stable_delay"])
        self.retry_interval = float(ccfg["retry_interval"])
        self.refresh_interval = float(ccfg["refresh_interval"])

        self.calibrator = calibrator or FullMapCalibrator(
            mapdata.map_bgr, cache_dir="data/cache", fingerprint=mapdata.fingerprint(),
            ratio=float(ccfg["ratio_test"]), ransac_thr=float(ccfg["ransac_threshold_px"]),
        )
        geom = MinimapGeometry(
            cx=float(lcfg["minimap_center"][0]), cy=float(lcfg["minimap_center"][1]),
            radius=float(lcfg["minimap_radius"]), ring_inner=float(lcfg["ring_inner"]),
            ring_outer=float(lcfg["ring_outer"]),
        )
        self.geom = geom
        self.minimap = minimap or MinimapLocalizer(
            mapdata.map_bgr, geom, weights=tuple(tcfg.get("channel_weights", (0.5, 0.25, 0.25)))
        )
        self.arrows = arrows or ArrowDetector()
        self.ui = ui or UiDetector(threshold=self.map_threshold)
        self.underground_matcher = underground_matcher
        if self.underground_matcher is None:
            try:
                self.underground_matcher = UndergroundMatcher(
                    mapdata, data_dir=getattr(mapdata, "data_dir", "data")
                )
            except Exception as exc:
                print(f"[service] Подземные карты недоступны: {exc}")
                self.underground_matcher = None

        self.window = GameWindowFinder(capcfg["game_exes"])
        self.grabber = ScreenGrabber(
            target_height=int(lcfg["target_height"]),
            fallback_to_monitor=bool(capcfg["fallback_to_monitor"]),
        )
        self.filter = PlayerFilter(
            q=float(tcfg["kalman_q"]), r=float(tcfg["kalman_r"]),
            max_speed=float(tcfg["max_speed_mps"]) * mapdata.px_per_meter,
        )

        # --- состояние (меняется только из рабочего потока) -------------------
        self.has_pos = False
        self.map_x = 0.0
        self.map_y = 0.0
        self._good_x = 0.0
        self._good_y = 0.0
        self._conf = 0.0
        self._misses = 0
        self._last_track_t = 0.0
        self._force_calib = False
        self._was_map_open = False
        self._ui_open_streak = 0
        self._map_open_since = 0.0
        self._map_open_frames = 0
        self._last_calib_attempt = -1e9
        self._calib_ok_this_open = False
        self._map_detail = ""
        self._last_inliers = 0
        self._k_tune_pending = False
        self._k_tune_started = 0.0
        self._k_tune_deadline = 0.0
        self._last_retune_t = -1e9
        self._notice = ""
        self._notice_until = 0.0
        self._last_window_found = False
        self._paused = False
        self._win_fields = {"window_left": 0, "window_top": 0,
                            "window_width": 0, "window_height": 0, "window_hwnd": 0}
        self._ug_floor_id = 0
        self._ug_group_id = 0
        self._ug_name = ""
        self._ug_score = 0.0

        self.commands: "queue.Queue[tuple]" = queue.Queue()
        self._lock = threading.Lock()
        self._snap = TrackerSnapshot()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._fps = 0.0
        self._fps_frames = 0
        self._fps_t0 = time.perf_counter()

    # ------------------------------------------------------------ public API
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="TrackingService", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread = None

    def get_snapshot(self) -> TrackerSnapshot:
        with self._lock:
            return replace(self._snap)

    def request_calibrate(self):
        self.commands.put(("calibrate", None))

    def set_position(self, mx: float, my: float):
        self.commands.put(("set_position", (float(mx), float(my))))

    def reset(self):
        self.commands.put(("reset", None))

    def set_paused(self, paused: bool):
        """Приостановить захват, пока поверх игры открыто наше окно карты."""
        self.commands.put(("pause", bool(paused)))

    def grab_frame(self):
        """Разовый снимок текущего кадра (для диагностики и проверки лута)."""
        # отдельный finder: не трогаем состояние рабочего потока
        finder = GameWindowFinder(self.settings["capture"]["game_exes"])
        geom = finder.current(rescan_interval=0.2)
        grabber = ScreenGrabber(target_height=int(self.settings["layout"]["target_height"]),
                                fallback_to_monitor=True)
        try:
            return grabber.grab_normalized(geom)
        finally:
            grabber.close()

    # ------------------------------------------------------------ publishing
    def _set_snapshot(self, **fields):
        with self._lock:
            for key, value in fields.items():
                if hasattr(self._snap, key):
                    setattr(self._snap, key, value)
            self._snap.updated_at = time.time()

    def _set_notice(self, text: str, seconds: float = 3.0):
        self._notice = text
        self._notice_until = time.monotonic() + seconds

    def _notice_now(self, now: float) -> str:
        return self._notice if now < self._notice_until else ""

    def _publish(self, now: float, **fields):
        fields["notice"] = self._notice_now(now)
        fields["using_fallback"] = bool(self.grabber.using_fallback)
        fields.setdefault("window_found", self._last_window_found)
        for key, value in self._win_fields.items():
            fields.setdefault(key, value)
        fields.setdefault("underground_floor_id", int(self._ug_floor_id))
        fields.setdefault("underground_group_id", int(self._ug_group_id))
        fields.setdefault("underground_name", self._ug_name)
        fields.setdefault("underground_score", float(self._ug_score))
        fields["fps"] = round(self._fps, 1)
        self._set_snapshot(**fields)

    # ------------------------------------------------------------ worker loop
    def _run(self):
        period = 1.0 / self.hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self._tick()
            except Exception as exc:
                traceback.print_exc()
                self._set_snapshot(status="error", detail=f"Внутренняя ошибка: {exc}")
                self._stop.wait(0.5)
            self._fps_frames += 1
            elapsed = time.perf_counter() - self._fps_t0
            if elapsed >= 1.0:
                self._fps = self._fps_frames / elapsed
                self._fps_frames = 0
                self._fps_t0 = time.perf_counter()
            wait = period - (time.perf_counter() - t0)
            if wait > 0:
                self._stop.wait(wait)

    def _handle_commands(self, now: float):
        while True:
            try:
                cmd, arg = self.commands.get_nowait()
            except queue.Empty:
                break
            if cmd == "calibrate":
                self._force_calib = True
            elif cmd == "set_position":
                mx, my = self.mapdata.clamp(*arg)
                self.filter.reset(mx, my)
                self.filter.set_heading(None, 0.0)
                self.has_pos = True
                self.map_x, self.map_y = mx, my
                self._good_x, self._good_y = mx, my
                self._misses = 0
                self._conf = 0.0
                self._last_track_t = 0.0
                self._k_tune_pending = True
                self._k_tune_started = now - 1.0
                self._k_tune_deadline = now + 10.0
                self._set_notice("Позиция задана вручную — настраиваю масштаб миникарты…", 4.0)
            elif cmd == "reset":
                self.has_pos = False
                self._misses = 0
                self._conf = 0.0
                self._k_tune_pending = False
                self._ug_floor_id = 0
                self._ug_group_id = 0
                self._ug_name = ""
                self._ug_score = 0.0
                self.filter.set_heading(None, 0.0)
            elif cmd == "pause":
                self._paused = bool(arg)
                self._last_track_t = 0.0

    def _tick(self):
        now = time.monotonic()
        self._handle_commands(now)
        if self._paused:
            return

        geom = self.window.current()
        self._last_window_found = geom is not None
        if geom is None and not self.settings["capture"].get("fallback_to_monitor", True):
            self.grabber.using_fallback = False
            self._publish(now, status="no_window", map_open=False, detail="",
                          game_title="", game_exe="")
            return
        frame = self.grabber.grab_normalized(geom)
        if frame is None:
            self._publish(now, status="no_window", map_open=False,
                          detail="Не удалось получить кадр окна игры", game_title="", game_exe="")
            return
        game_title = geom.title if geom is not None else ""
        game_exe = geom.exe if geom is not None else ""
        game_fields = {"game_title": game_title, "game_exe": game_exe}
        if geom is not None:
            self._win_fields = {
                "window_left": int(geom.left), "window_top": int(geom.top),
                "window_width": int(geom.width), "window_height": int(geom.height),
                "window_hwnd": int(getattr(geom, "hwnd", 0) or 0),
            }
        else:
            self._win_fields = {"window_left": 0, "window_top": 0,
                                "window_width": 0, "window_height": 0, "window_hwnd": 0}

        ui_open = bool(self.ui.is_full_map_open(frame))
        if ui_open:
            self._ui_open_streak += 1
        else:
            self._ui_open_streak = 0
        # Входим в режим открытой карты только после двух кадров подряд
        # (одиночные ложные срабатывания не сбивают трекинг по миникарте);
        # выходим сразу по первому кадру без признаков открытой карты.
        map_open = ui_open and (self._was_map_open or self._ui_open_streak >= 2)
        if map_open:
            if not self._was_map_open:
                self._was_map_open = True
                self._map_open_since = now
                self._map_open_frames = 0
                self._map_detail = ""
            self._map_open_frames += 1
            self._k_tune_pending = False
            forced = self._force_calib
            self._force_calib = False
            can_try = (self._map_open_frames >= 2 and now - self._map_open_since >= self.map_stable_delay) or forced
            interval = self.refresh_interval if self._calib_ok_this_open else self.retry_interval
            if can_try and now - self._last_calib_attempt >= (0.05 if forced else interval):
                self._last_calib_attempt = now
                self._calibrate(frame, now, game_fields)
            self._publish_map_state(now, game_fields)
            return

        # ---------------- карта закрыта: обычный трекинг ----------------------
        if self._was_map_open:
            self._was_map_open = False
            self._calib_ok_this_open = False
            self._k_tune_pending = bool(self.has_pos)
            self._k_tune_started = now
            self._k_tune_deadline = now + 8.0
            self._last_track_t = 0.0
        if self._force_calib:
            self._force_calib = False
            self._set_notice("Откройте карту в игре (M), затем нажмите F8", 3.0)

        if not self.has_pos:
            self._publish(now, status="no_position", map_open=False, confidence=0.0,
                          detail="", has_position=False, **game_fields)
            return

        if self._k_tune_pending:
            if now - self._k_tune_started >= 0.20:
                self._last_retune_t = now
                res = self.minimap.tune_scale(
                    frame, self.map_x, self.map_y, self.k_min, self.k_max,
                    self.k_step, self.min_energy, search=3,
                )
                if res is not None and res.score >= self.tune_min_score:
                    self.k = float(np.clip(res.k, self.k_min, self.k_max))
                    self._k_tune_pending = False
                    self.filter.reset(self.map_x, self.map_y)
                    self._apply_measurement(res, first=True)
                    self._set_notice(f"Масштаб миникарты: {self.k:.2f} (совпадение {res.score:.2f})", 3.0)
                    self._last_track_t = now
                    self._publish(now, status="tracking", map_open=False, has_position=True,
                                  map_x=self.map_x, map_y=self.map_y, k=self.k,
                                  confidence=self._conf, detail="", **game_fields)
                    return
                if now > self._k_tune_deadline:
                    self._k_tune_pending = False
                    self._set_notice("Не удалось определить масштаб миникарты — использую прежний", 4.0)
                else:
                    self._publish(now, status="tracking", map_open=False, has_position=True,
                                  map_x=self.map_x, map_y=self.map_y, k=self.k, confidence=0.0,
                                  detail="Настраиваю масштаб миникарты…", **game_fields)
                    return

        self._track_step(frame, now, game_fields)

    # ------------------------------------------------------------ calibration
    def _calibrate(self, frame, now: float, game_fields: dict):
        self._map_detail = "Привязка по открытой карте…"
        self._publish_map_state(now, game_fields, force_status="calibrating")
        if not self.calibrator.ensure_ready(wait=False):
            self._map_detail = "Готовлю индекс эталонной карты…"
            return
        res = self.calibrator.locate(frame)
        if res is None:
            # Подземный слой затемняет наземную карту на фоне — пробуем ещё раз
            # по осветлённому кадру (преобразование то же самое, координаты те же).
            try:
                bright = cv2.convertScaleAbs(frame, alpha=1.15, beta=35)
                res = self.calibrator.locate(bright)
            except Exception:
                res = None
        if res is None:
            self._calib_ok_this_open = False
            stats = self.calibrator.last_stats
            self._map_detail = (
                f"Не удалось привязать карту (признаков: {stats.get('query_kp', 0)}, "
                f"совпадений: {stats.get('matches', 0)}) — попробую ещё раз"
            )
            return

        h, w = frame.shape[:2]
        # Игра часто открывает карту не строго на игроке (после панорамирования
        # или выбора другого этажа), поэтому позицию берём по стрелке игрока.
        # Если стрелка не найдена — только тогда используем центр экрана.
        pose = None
        try:
            pose = self.arrows.detect_player(frame)
        except Exception:
            pose = None
        pos_src = "центр экрана (карта открыта на игроке)"
        arrow_heading = None
        if pose is not None:
            ax, ay = res.screen_to_map(pose.x, pose.y)
            ax, ay = self.mapdata.clamp(ax, ay)
            if self.mapdata.in_bounds(ax, ay, margin=2.0):
                mx, my = ax, ay
                pos_src = f"стрелка игрока ({pose.x:.0f},{pose.y:.0f})"
                arrow_heading = pose
            else:
                mx, my = res.screen_to_map(w / 2.0, h / 2.0)
        else:
            mx, my = res.screen_to_map(w / 2.0, h / 2.0)
        mx, my = self.mapdata.clamp(mx, my)

        # Распознаём активный подземный этаж по подложкам HoYoLAB, используя
        # привязку по видимой (затемнённой) наземной карте.
        self._ug_floor_id = 0
        self._ug_group_id = 0
        self._ug_name = ""
        self._ug_score = 0.0
        if self.underground_matcher is not None and self.underground_matcher.available():
            try:
                ug = self.underground_matcher.match(frame, res)
            except Exception as exc:
                print(f"[ug] Ошибка распознавания подземной карты: {exc}")
                ug = None
            if ug is not None:
                floor = self.underground_matcher.floor(ug.floor_id)
                self._ug_floor_id = int(ug.floor_id)
                self._ug_group_id = int(ug.group_id)
                self._ug_name = floor.name if floor is not None else ""
                self._ug_score = float(ug.score)

        self.filter.reset(mx, my)
        if arrow_heading is not None:
            self.filter.set_heading(arrow_heading.heading, arrow_heading.confidence)
        else:
            self.filter.set_heading(None, 0.0)
        self.has_pos = True
        self.map_x, self.map_y = mx, my
        self._good_x, self._good_y = mx, my
        self._misses = 0
        self._conf = 1.0
        self._last_track_t = 0.0
        self._calib_ok_this_open = True
        self._k_tune_pending = False
        self._last_retune_t = -1e9
        self._last_inliers = int(res.inliers)
        self._map_detail = ""
        ug_note = ""
        if self._ug_floor_id:
            ug_title = self._ug_name or f"этаж {self._ug_floor_id}"
            if len(ug_title) > 42:
                ug_title = ug_title[:41] + "…"
            ug_note = f" · подземная карта: {ug_title}"
        self._set_notice(
            f"Привязано по карте: {res.inliers} совпадений, масштаб {res.scale:.2f} "
            f"({pos_src}){ug_note}", 4.0
        )
        print(f"[calib] ok: inliers={res.inliers} matches={res.matches} "
              f"ratio={res.inlier_ratio:.2f} scale={res.scale:.3f} angle={res.angle_deg:.2f} "
              f"level={res.level} pos={mx:.1f},{my:.1f} ({pos_src}) "
              f"ug={self._ug_floor_id}/{self._ug_name!r} ({self._ug_score:.2f}) "
              f"time={self.calibrator.last_stats.get('time', 0):.2f}s")

    def _publish_map_state(self, now: float, game_fields: dict, force_status: Optional[str] = None):
        if force_status is not None:
            status = force_status
        else:
            status = "map_open"
        if self._calib_ok_this_open:
            detail = f"Карта привязана ({self._last_inliers} совпадений). Закройте карту, чтобы продолжить трекинг."
        else:
            detail = self._map_detail or "Ищу привязку по карте…"
        self._publish(
            now, status=status, map_open=True, has_position=self.has_pos,
            map_x=self.map_x, map_y=self.map_y, k=self.k,
            confidence=1.0 if self._calib_ok_this_open else 0.0,
            inliers=self._last_inliers, detail=detail, **game_fields,
        )

    # ---------------------------------------------------------------- tracking
    def _apply_measurement(self, res: MatchResult, first: bool = False):
        if first:
            self.filter.reset(res.x, res.y)
        self.map_x, self.map_y = float(self.filter.x[0]), float(self.filter.x[1])
        self._good_x, self._good_y = float(self.filter.x[0]), float(self.filter.x[1])
        self._misses = 0
        self._conf = float(np.clip(res.score, 0.0, 1.0))

    def _detect_heading(self, frame):
        """Направление стрелки игрока на миникарте (или None)."""
        pose = self.arrows.detect(
            frame,
            center=(self.geom.cx, self.geom.cy),
            radius=self.geom.radius * 0.45,
        )
        if pose is not None and pose.iou >= self.arrows.threshold:
            self.filter.set_heading(pose.heading, pose.confidence)
        else:
            self.filter.set_heading(None, 0.0)

    def _retune_match(self, frame, now: float, sx: float, sy: float) -> Optional[MatchResult]:
        """Полный перебор масштабов вокруг заданной позиции (с кулдауном)."""
        self._last_retune_t = now
        sx, sy = self.mapdata.clamp(float(sx), float(sy))
        res = self.minimap.tune_scale(
            frame, sx, sy, self.k_min, self.k_max,
            self.k_step, self.min_energy, search=self.search_radius,
        )
        if res is None or res.score < self.ncc_accept:
            return None
        return res

    def _apply_retune(self, res: MatchResult, now: float, game_fields: dict):
        self.k = float(np.clip(res.k, self.k_min, self.k_max))
        vx, vy = self.filter.velocity
        self.filter.reset(res.x, res.y, vx, vy)
        self._apply_measurement(res)
        self._last_track_t = now
        self._set_notice(f"Масштаб миникарты: {self.k:.2f} (совпадение {res.score:.2f})", 3.0)
        self._publish(now, status="tracking", map_open=False, has_position=True,
                      map_x=self.map_x, map_y=self.map_y, k=self.k,
                      confidence=self._conf, detail="", **game_fields)

    def _track_step(self, frame, now: float, game_fields: dict):
        dt = now - self._last_track_t if self._last_track_t > 0 else 1.0 / self.hz
        self._last_track_t = now
        self._detect_heading(frame)
        pred = self.filter.predict(dt)
        search = self.search_radius if self._misses == 0 else self.search_loose

        best: Optional[MatchResult] = None
        for kk in (self.k * 0.95, self.k, self.k * 1.05):
            if not (self.k_min <= kk <= self.k_max):
                continue
            tpl = self.minimap.build_template(frame, kk)
            if tpl is None or tpl.energy < self.min_energy:
                continue
            m = self.minimap.match(pred[0], pred[1], tpl, search)
            if m is not None and (best is None or m.metric > best.metric):
                best = m

        accepted = False
        if best is not None and best.score >= self.ncc_accept:
            # Слабое совпадение может быть ложным локальным масштабом (например,
            # k=0.17 в городе вместо 0.14). Если есть время на проверку, ищем
            # глобально и принимаем другой масштаб только при явном выигрыше.
            if (best.score < self.retune_low_score
                    and now - self._last_retune_t >= self.retune_cooldown):
                tuned = self._retune_match(frame, now, pred[0], pred[1])
                if tuned is not None and tuned.score >= best.score + 0.08:
                    self._apply_retune(tuned, now, game_fields)
                    return
            # чем ниже уверенность совпадения, тем больше шума допускаем измерению
            r_px = np.sqrt(self.kalman_r) * (1.0 + 2.5 * (1.0 - float(np.clip(best.score, 0.0, 1.0))))
            _, _, d2 = self.filter.innovation(best.x, best.y, r_px)
            if d2 <= self.chi2_gate:
                self.filter.update(best.x, best.y, r_px)
                self._apply_measurement(best)
                if abs(best.k - self.k) < 0.04:
                    self.k = float(np.clip(0.8 * self.k + 0.2 * best.k, self.k_min, self.k_max))
                accepted = True

        if accepted:
            self._publish(now, status="tracking", map_open=False, has_position=True,
                          map_x=self.map_x, map_y=self.map_y, k=self.k,
                          confidence=self._conf, detail="", **game_fields)
            return

        # Серия промахов может означать смену масштаба миникарты (игрок вошёл в
        # город/вышел из него). Периодически пробуем заново подобрать масштаб.
        if (self._misses + 1 >= self.retune_after
                and now - self._last_retune_t >= self.retune_cooldown):
            tuned = self._retune_match(frame, now, pred[0], pred[1])
            if tuned is not None:
                self._apply_retune(tuned, now, game_fields)
                return

        self._misses += 1
        self._conf = max(0.0, self._conf * 0.6)
        if self._misses >= self.miss_lost:
            self._misses = self.miss_lost
            self.filter.x[2:] *= 0.5
            self.map_x, self.map_y = self._good_x, self._good_y
            self._publish(now, status="lost", map_open=False, has_position=True,
                          map_x=self.map_x, map_y=self.map_y, k=self.k, confidence=0.0,
                          detail="", **game_fields)
        elif self._misses >= self.miss_uncertain:
            self.map_x, self.map_y = float(pred[0]), float(pred[1])
            self._publish(now, status="uncertain", map_open=False, has_position=True,
                          map_x=self.map_x, map_y=self.map_y, k=self.k,
                          confidence=self._conf, detail="", **game_fields)
        else:
            self.map_x, self.map_y = float(pred[0]), float(pred[1])
            self._publish(now, status="tracking", map_open=False, has_position=True,
                          map_x=self.map_x, map_y=self.map_y, k=self.k,
                          confidence=self._conf, detail="", **game_fields)
