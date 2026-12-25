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


class TrackingService:
    def __init__(self, settings: dict, mapdata: MapData,
                 calibrator: Optional[FullMapCalibrator] = None,
                 minimap: Optional[MinimapLocalizer] = None,
                 arrows: Optional[ArrowDetector] = None,
                 ui: Optional[UiDetector] = None):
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
        self._notice = ""
        self._notice_until = 0.0
        self._last_window_found = False
        self._paused = False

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
            self._calib_ok_this_open = False
            stats = self.calibrator.last_stats
            self._map_detail = (
                f"Не удалось привязать карту (признаков: {stats.get('query_kp', 0)}, "
                f"совпадений: {stats.get('matches', 0)}) — попробую ещё раз"
            )
            return

        h, w = frame.shape[:2]
        # При открытии карты (M) игра центрирует её на игроке, поэтому центр
        # экрана — самая точная и устойчивая точка привязки. Стрелка в открытой
        # карте мелкая и имеет смещённый центр тяжести, а её поиск по цвету даёт
        # ложные срабатывания на воде/иконках, поэтому для позиции не используется.
        mx, my = res.screen_to_map(w / 2.0, h / 2.0)
        mx, my = self.mapdata.clamp(mx, my)
        pos_src = "центр экрана (карта открыта на игроке)"

        self.filter.reset(mx, my)
        self.has_pos = True
        self.map_x, self.map_y = mx, my
        self._good_x, self._good_y = mx, my
        self._misses = 0
        self._conf = 1.0
        self._last_track_t = 0.0
        self._calib_ok_this_open = True
        self._k_tune_pending = False
        self._last_inliers = int(res.inliers)
        self._map_detail = ""
        self._set_notice(
            f"Привязано по карте: {res.inliers} совпадений, масштаб {res.scale:.2f} ({pos_src})", 4.0
        )
        print(f"[calib] ok: inliers={res.inliers} matches={res.matches} "
              f"ratio={res.inlier_ratio:.2f} scale={res.scale:.3f} angle={res.angle_deg:.2f} "
              f"level={res.level} pos={mx:.1f},{my:.1f} ({pos_src}) time={self.calibrator.last_stats.get('time', 0):.2f}s")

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

    def _track_step(self, frame, now: float, game_fields: dict):
        dt = now - self._last_track_t if self._last_track_t > 0 else 1.0 / self.hz
        self._last_track_t = now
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
