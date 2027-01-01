"""Дополнительные тесты: стрелка, UI-детектор, хранилище, интеграция сервиса.

Запуск:  .venv\\Scripts\\python.exe tests\\test_extras.py
"""

import contextlib
import copy
import io
import json
import math
import os
import sqlite3
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from map_overlay.config import DEFAULT_SETTINGS  # noqa: E402
from map_overlay.filter import PlayerFilter  # noqa: E402
from map_overlay.mapdata import MapData  # noqa: E402
from map_overlay.service import TrackingService  # noqa: E402
from map_overlay.storage import Storage  # noqa: E402
from map_overlay.vision.arrow import ArrowDetector  # noqa: E402
from map_overlay.vision.fullmap import FullMapCalibrator  # noqa: E402
from map_overlay.vision.ui_detect import UiDetector  # noqa: E402
from tests.test_core import (  # noqa: E402
    GEOM, H, W, paste_arrow, render_fullmap, render_minimap_frame,
)


def test_arrow():
    print("\n=== Стрелка игрока ===")
    det = ArrowDetector("data/icon_arrow.png")
    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)
    ok = 0
    total = 0
    rng = np.random.default_rng(3)
    for i, (cx, cy, angle) in enumerate([(620, 410, 35), (300, 800, 160), (840, 270, 250),
                                         (500, 500, 355), (760, 700, 95)]):
        frame = np.full((H, W, 3), (105, 118, 86), np.uint8)
        # немного «рельефа»: пятна другого цвета
        for _ in range(40):
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            cv2.circle(frame, (x, y), int(rng.integers(8, 40)), (60 + i * 5, 90, 40), -1)
        paste_arrow(frame, sprite, cx, cy, scale=1.0, angle=angle)
        found = det.find_arrow(frame)
        good = found is not None and math.hypot(found[0] - cx, found[1] - cy) <= 6.0
        err = "нет" if found is None else f"{math.hypot(found[0] - cx, found[1] - cy):.1f}px @ ({found[0]:.0f},{found[1]:.0f})"
        print(f"  [{i}] angle={angle:3d} -> {err} {'OK' if good else 'FAIL'}")
        ok += int(good)
        total += 1
    empty = np.full((H, W, 3), (100, 112, 90), np.uint8)
    cv2.circle(empty, (960, 540), 30, (60, 200, 240), -1)  # похожий на голубой круг (не стрелка)
    false_pos = det.find_arrow(empty)
    good = false_pos is None
    print(f"  ложное срабатывание на круг: {'нет (OK)' if good else str(false_pos)}")
    ok += int(good)
    total += 1

    # направление острия стрелки (heading в координатах кадра/карты)
    base_deg = math.degrees(det.base_heading)
    heading_errs = []
    for i, desired in enumerate((0, 35, 90, 160, 250, 355)):
        frame = np.full((H, W, 3), (105, 118, 86), np.uint8)
        # cv2 поворачивает спрайт против часовой стрелки на экране => heading
        # в координатах изображения (y вниз) уменьшается на угол поворота.
        paste_arrow(frame, sprite, 700, 500, scale=1.0, angle=base_deg - desired)
        pose = det.detect(frame)
        if pose is None:
            err = 180.0
            extra = "не найдена"
        else:
            d = (math.degrees(pose.heading) - desired + 180.0) % 360.0 - 180.0
            err = abs(d)
            extra = f"heading={math.degrees(pose.heading):.1f}° conf={pose.confidence:.2f}"
        good = err <= 12.0
        heading_errs.append(err)
        print(f"  направление {desired:3d}° -> ошибка {err:4.1f}° ({extra}) {'OK' if good else 'FAIL'}")
        ok += int(good)
        total += 1

    # фильтр: направление стрелки доворачивает скорость и не двигает стоящего
    flt = PlayerFilter(q=5.0, r=0.55, max_speed=60.0)
    flt.reset(100.0, 100.0)
    flt.set_heading(0.0, 1.0)
    flt.x[2], flt.x[3] = 8.0, 6.0
    for _ in range(10):
        flt.predict(1.0 / 6.0)
    vx, vy = flt.velocity
    ang = abs(math.atan2(vy, vx))
    good = ang < 0.20 and flt.position[0] > 108.0
    print(f"  доворот скорости к стрелке: угол={math.degrees(ang):.1f}° v=({vx:.1f},{vy:.1f}) "
          f"{'OK' if good else 'FAIL'}")
    ok += int(good)
    total += 1

    flt_stop = PlayerFilter()
    flt_stop.reset(50.0, 60.0)
    flt_stop.set_heading(1.2, 1.0)
    for _ in range(15):
        flt_stop.predict(1.0 / 6.0)
    still = math.hypot(flt_stop.x[0] - 50.0, flt_stop.x[1] - 60.0)
    good = still < 1e-6
    print(f"  стоящая точка не движется по стрелке: смещение={still:.2e} {'OK' if good else 'FAIL'}")
    ok += int(good)
    total += 1

    print(f"  Итого стрелка: {ok}/{total}")
    return ok, total


def test_ui(mapdata):
    print("\n=== Детектор открытой карты (UI) ===")
    det = UiDetector(threshold=0.62)
    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)
    gear = cv2.imread("data/icon_gear.png", cv2.IMREAD_GRAYSCALE)
    region = cv2.imread("data/icon_region.png", cv2.IMREAD_GRAYSCALE)

    def paste_icon(frame, icon, pos, scale=1.0):
        out = frame.copy()
        x, y = pos
        im = cv2.resize(icon, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        if x + im.shape[1] <= out.shape[1] and y + im.shape[0] <= out.shape[0]:
            out[y:y + im.shape[0], x:x + im.shape[1]] = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        return out

    def with_icons(frame, scale=1.0, gpos=(20, 955), rpos=(1830, 940)):
        return paste_icon(paste_icon(frame, gear, gpos, scale), region, rpos, scale)

    ok = 0
    total = 0
    play = render_minimap_frame(mapdata.map_bgr, 1680, 1290, 0.33, arrow_sprite=sprite)
    region_only = paste_icon(play, region, (1670, 965), 0.9)
    for name, frame, expect in [
        ("обычный кадр без UI", play, False),
        ("открытая карта 0.22 + UI 1.0", with_icons(render_fullmap(mapdata.map_bgr, (2600, 2800), 0.22)), True),
        ("открытая карта 0.55 + UI 0.8", with_icons(render_fullmap(mapdata.map_bgr, (1480, 1240), 0.55), 0.8), True),
        ("открытая карта 1.10 + UI 1.2", with_icons(render_fullmap(mapdata.map_bgr, (2560, 2520), 1.10), 1.2), True),
        ("закрытая карта + ложные UI (0.8)", with_icons(play, 0.8, gpos=(1500, 400), rpos=(900, 300)), False),
        ("закрытая карта + только иконка региона", region_only, False),
    ]:
        score = det.score(frame)
        is_open = det.is_full_map_open(frame)
        details = ",".join(f"{k}={v:.3f}" for k, v in sorted(det.last_scores.items()))
        good = is_open == expect
        ok += int(good)
        total += 1
        print(f"  {name:38s} score={score:.3f} ({details}) open={is_open} ожидалось={expect} {'OK' if good else 'FAIL'}")

    score_region = det.score(region_only)
    score_min = min(det.last_scores.values()) if det.last_scores else -1.0
    good = (set(det.last_scores) == {"gear", "region"}
            and abs(score_region - score_min) < 1e-6
            and det.last_scores.get("region", 0.0) > 0.8
            and score_region < det.threshold)
    ok += int(good)
    total += 1
    print(f"  {'score = min(шестерёнка, регион)':38s} {score_region:.3f} (region={det.last_scores.get('region', 0):.3f}, "
          f"gear={det.last_scores.get('gear', 0):.3f}) {'OK' if good else 'FAIL'}")

    for name, path in (
        ("реальный игровой кадр 085636", os.path.join("data", "debug", "diag_20261225_085636", "frame.png")),
        ("реальный игровой кадр 085812", os.path.join("data", "debug", "diag_20261225_085812", "frame.png")),
    ):
        if not os.path.exists(path):
            print(f"  {name:38s} файл не найден — проверка пропущена")
            continue
        frame = cv2.imread(path)
        score = det.score(frame)
        is_open = det.is_full_map_open(frame)
        good = frame is not None and not is_open
        ok += int(good)
        total += 1
        details = ",".join(f"{k}={v:.3f}" for k, v in sorted(det.last_scores.items()))
        print(f"  {name:38s} score={score:.3f} ({details}) open={is_open} ожидалось=False {'OK' if good else 'FAIL'}")
    print(f"  Итого UI: {ok}/{total}")
    return ok, total


def test_storage():
    print("\n=== Хранилище (SQLite, legacy-метки, настройки, прогресс) ===")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = os.path.join(tmp, "progress.db")
        # совместимость: создаём старую таблицу collected и запись в ней
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE collected (point_id INTEGER PRIMARY KEY, collected_at REAL NOT NULL, "
                     "respawn_hours INTEGER NOT NULL)")
        conn.execute("INSERT INTO collected VALUES (77777, ?, 0)", (time.time(),))
        conn.commit()
        conn.close()

        st = Storage(db_path)
        st2 = Storage(os.path.join(tmp, "other.db"))
        checks = []
        try:
            def add(name, cond):
                checks.append((name, bool(cond)))

            add("старый прогресс сохранён", 77777 in st.get_active_collected_ids())

            st.mark_collected(1, "Драгоценный сундук", "Сундуки")
            st.mark_collected(2, "Руда", "Ресурсы")
            active = st.get_active_collected_ids()
            add("сбор отмечен", {1, 2, 77777} <= active)
            # «ресурс» должен истечь через 48 часов
            st.conn.execute("UPDATE collected SET collected_at = ? WHERE point_id = 2",
                            (time.time() - 49 * 3600,))
            st.conn.commit()
            active = st.get_active_collected_ids()
            add("временный сбор истекает", 2 not in active and 1 in active)
            st.remove_collected(77777)
            add("удаление сбора", 77777 not in st.get_active_collected_ids())

            mid = st.add_mark(1200.5, 2300.25, "Сундук у водопада", "Забраться по скале",
                              "Сундуки", "#ffb340")
            mid2 = st.add_mark(1300.0, 2310.0, "Квест", "", "Квесты", "#4db8ff")
            marks = st.list_marks()
            add("метки добавлены", len(marks) == 2 and marks[0].title == "Сундук у водопада")
            st.update_mark(mid, x=1250.0, y=2350.5, title="Новое имя", visible=False, layer="Сундуки2")
            m = st.get_mark(mid)
            add("метка обновлена", m is not None and abs(m.x - 1250.0) < 1e-6
                and abs(m.y - 2350.5) < 1e-6 and m.title == "Новое имя"
                and m.visible is False and m.layer == "Сундуки2")
            # неизвестные поля игнорируются, пустые обновления не падают
            st.update_mark(mid, bad_field=123)
            st.update_mark(999999, title="нет такой")
            add("неизвестные поля игнорируются", st.get_mark(mid).title == "Новое имя")

            exp_path = os.path.join(tmp, "marks_export.json")
            n_exp = st.export_marks(exp_path)
            n_imp = st2.import_marks(exp_path)
            add("экспорт/импорт меток", n_exp == 2 and n_imp == 2 and len(st2.list_marks()) == 2
                and st2.list_marks()[0].note == "Забраться по скале")
            # импорт файла-списка (упрощённый формат)
            simple = os.path.join(tmp, "simple.json")
            with open(simple, "w", encoding="utf-8") as f:
                f.write('[{"x": 10, "y": 20, "title": "Точка"}]')
            n_imp2 = st2.import_marks(simple)
            add("импорт простого списка", n_imp2 == 1 and len(st2.list_marks()) == 3)

            st.delete_mark(mid)
            add("удаление метки", st.get_mark(mid) is None and len(st.list_marks()) == 1
                and st.get_mark(mid2) is not None)

            default = object()
            add("настройки: значение по умолчанию", st.get_setting("nope", default) is default)
            st.set_setting("hidden_layers", ["Квесты", "Сундуки"])
            add("настройки: JSON-чтение/запись", st.get_setting("hidden_layers") == ["Квесты", "Сундуки"])
        finally:
            st.close()
            st2.close()
    for name, good in checks:
        print(f"  {name:36s} {'OK' if good else 'FAIL'}")
    ok = sum(1 for _, good in checks if good)
    total = len(checks)
    print(f"  Итого хранилище: {ok}/{total}")
    return ok, total


class FakeWindow:
    def current(self, rescan_interval: float = 1.0):
        return None


class FakeGrabber:
    def __init__(self):
        self.frame = None
        self.using_fallback = True

    def grab_normalized(self, geom):
        return self.frame

    def close(self):
        pass


class FakeUi:
    def __init__(self):
        self.map_open = False

    def is_full_map_open(self, frame):
        return self.map_open

    def score(self, frame):
        return 1.0 if self.map_open else 0.0


def test_service(mapdata, calibrator):
    print("\n=== Интеграция TrackingService (открытая карта -> миникарта -> потеря -> телепорт) ===")
    checks = []

    def check(name, cond, extra=""):
        checks.append((name, bool(cond), extra))
        print(f"  {name:44s} {'OK' if cond else 'FAIL'} {extra}")

    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings["calibration"]["map_stable_delay"] = 0.0
    settings["calibration"]["refresh_interval"] = 0.0
    settings["calibration"]["retry_interval"] = 0.0
    svc = TrackingService(settings, mapdata, calibrator=calibrator)
    svc.window = FakeWindow()
    svc.grabber = FakeGrabber()
    svc.ui = FakeUi()
    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)

    def tick(frame, map_open):
        svc.grabber.frame = frame
        svc.ui.map_open = map_open
        svc._tick()
        return svc.get_snapshot()

    # 1) открытая карта: центр (3574.75, 3051.25) — Ли Юэ на актуальной карте
    # (origin 16583/9531), зум 0.36
    mx, my = 3574.75, 3051.25
    full1 = render_fullmap(mapdata.map_bgr, (mx, my), 0.36)
    # вход в режим открытой карты — после двух кадров подряд (антидребезг)
    s = tick(full1, True)
    s = tick(full1, True)
    check("карта открыта, привязка ещё не готова", s.status == "map_open" and not s.confidence >= 0.99)
    t0 = time.perf_counter()
    s = tick(full1, True)
    err_cal = math.hypot(s.map_x - mx, s.map_y - my) * 3.4 if s.has_position else 1e9
    check("калибровка по открытой карте", s.status == "map_open" and s.has_position and err_cal < 10.0
          and s.inliers > 0, f"err={err_cal:.1f}м inl={s.inliers} t={time.perf_counter() - t0:.2f}с")

    # 2) карта закрыта: подбор масштаба k=0.36 и захват позиции
    k_true = 0.36
    x, y = mx, my
    frame = render_minimap_frame(mapdata.map_bgr, x, y, k_true, cone_angle=40.0, arrow_sprite=sprite)
    s = tick(frame, False)
    time.sleep(0.22)
    frame = render_minimap_frame(mapdata.map_bgr, x, y, k_true, cone_angle=40.0, arrow_sprite=sprite)
    s = tick(frame, False)
    check("масштаб после закрытия карты берётся из привязки открытой карты",
          s.status == "tracking" and abs(s.k - k_true) <= 0.02
          and not svc._k_tune_pending,
          f"k={s.k:.2f} status={s.status} notice={s.notice!r}")
    err0 = math.hypot(s.map_x - x, s.map_y - y) * 3.4
    check("позиция после тюна", err0 < 8.0, f"err={err0:.1f}м")

    # 2б) одиночное ложное «карта открыта» не сбивает трекинг по миникарте
    s = tick(frame, True)
    good_glitch = (s.status == "tracking" and not s.map_open and not svc._was_map_open)
    s = tick(frame, False)
    check("одиночный ложный кадр «карта открыта» игнорируется",
          good_glitch and s.status == "tracking", f"status={s.status} map_open={s.map_open}")

    # 3) движение 8 м/с с поворотами, 15 кадров
    errs = []
    speed_px = 8.0 / mapdata.meters_per_px
    heading = 0.7
    t_prev = time.monotonic()
    steps = 15
    for i in range(steps):
        time.sleep(0.17)
        now = time.monotonic()
        dt = now - t_prev
        t_prev = now
        if i in (5, 10):
            heading += 1.4
        x += speed_px * dt * math.cos(heading)
        y += speed_px * dt * math.sin(heading)
        # стрелка направлена по ходу движения
        paste_deg = math.degrees(svc.arrows.base_heading - heading)
        fr = render_minimap_frame(mapdata.map_bgr, x, y, k_true,
                                  cone_angle=(i * 37.0) % 360.0, arrow_sprite=sprite,
                                  ui_icons=(i % 2 == 0), arrow_paste_angle=paste_deg)
        s = tick(fr, False)
        errs.append(math.hypot(s.map_x - x, s.map_y - y) * 3.4)
    check("трекинг движения без потерь", s.status == "tracking" and max(errs) < 10.0,
          f"err_mean={np.mean(errs):.1f}м err_max={max(errs):.1f}м status={s.status} conf={s.confidence:.2f}")
    head = svc.filter.heading
    head_err = 180.0 if head is None else abs(
        (math.degrees(head) - math.degrees(heading) + 180.0) % 360.0 - 180.0)
    vx, vy = svc.filter.velocity
    vel_err = 180.0 if math.hypot(vx, vy) < 1e-6 else abs(
        (math.degrees(math.atan2(vy, vx)) - math.degrees(heading) + 180.0) % 360.0 - 180.0)
    check("направление стрелки учтено в трекинге",
          head is not None and head_err < 20.0 and vel_err < 25.0,
          f"heading_err={head_err:.1f}° vel_err={vel_err:.1f}°")
    good_x, good_y = s.map_x, s.map_y

    # 4) карта закрыта, но рельеф не совпадает (однотонные кадры) -> uncertain -> lost
    dark = np.full((H, W, 3), (25, 25, 25), np.uint8)
    statuses = []
    for _ in range(12):
        time.sleep(0.08)
        s = tick(dark, False)
        statuses.append(s.status)
    check("переход uncertain -> lost", "uncertain" in statuses and s.status == "lost"
          and s.has_position and abs(s.map_x - good_x) < 1e-6 and abs(s.map_y - good_y) < 1e-6,
          f"statuses={statuses}")
    # 5) «телепорт»: открываем карту в другой точке -> повторная привязка
    tx, ty = 3574.75, 3051.25
    full2 = render_fullmap(mapdata.map_bgr, (tx, ty), 0.55)
    for _ in range(3):
        s = tick(full2, True)
    err_tp = math.hypot(s.map_x - tx, s.map_y - ty) * 3.4 if s.has_position else 1e9
    check("телепорт: повторная привязка по карте", s.status == "map_open" and s.has_position and err_tp < 10.0,
          f"err={err_tp:.1f}м inl={s.inliers}")
    check("уведомление о привязке", "Привязано" in s.notice, repr(s.notice))
    # 6) закрываем карту -> снова трекинг с новым k
    x, y = tx, ty
    k2 = 0.44
    fr = render_minimap_frame(mapdata.map_bgr, x, y, k2, cone_angle=120.0, arrow_sprite=sprite)
    s = tick(fr, False)
    time.sleep(0.22)
    fr = render_minimap_frame(mapdata.map_bgr, x, y, k2, cone_angle=120.0, arrow_sprite=sprite)
    s = tick(fr, False)
    err2 = math.hypot(s.map_x - x, s.map_y - y) * 3.4
    check("повторный автоподбор масштаба (k=0.44)", s.status == "tracking" and abs(s.k - k2) <= 0.02 and err2 < 8.0,
          f"k={s.k:.2f} err={err2:.1f}м notice={s.notice!r}")

    # 7) ручная установка позиции командой (без открытой карты)
    px_manual, py_manual = 2694.75, 1821.25  # Мондштадт на новой карте
    time.sleep(0.15)
    svc.set_position(px_manual, py_manual)
    time.sleep(0.05)
    fr = render_minimap_frame(mapdata.map_bgr, px_manual, py_manual, 0.30, cone_angle=10.0, arrow_sprite=sprite)
    s = tick(fr, False)
    err3 = math.hypot(s.map_x - px_manual, s.map_y - py_manual) * 3.4
    check("ручная установка позиции + тюн", s.status == "tracking" and s.has_position and err3 < 8.0
          and abs(s.k - 0.30) <= 0.02, f"k={s.k:.2f} err={err3:.1f}м")

    # 8) пауза (открыто наше окно карты) — состояние не меняется
    svc.set_paused(True)
    svc._tick()
    before = svc.get_snapshot()
    for _ in range(5):
        tick(dark, False)
    after = svc.get_snapshot()
    check("пауза сохраняет состояние", after.status == before.status and after.updated_at == before.updated_at,
          f"status={after.status}")

    passed = sum(1 for _, g, _ in checks if g)
    print(f"  Итого сервис: {passed}/{len(checks)}")
    return passed, len(checks)


def test_real_frame(calibrator):
    """Регрессия на реальном кадре открытой карты 1920x1080 (Mondstadt, ru-локализация)."""
    print("\n=== Реальный кадр открытой карты (1920x1080) ===")
    path = os.path.join("data", "debug", "diag_20261224_162308", "frame.png")
    if not os.path.exists(path):
        print("  диагностический кадр не найден — проверка пропущена")
        return 0, 0
    frame = cv2.imread(path, cv2.IMREAD_COLOR)
    t0 = time.perf_counter()
    res = calibrator.locate(frame) if frame is not None else None
    dt = time.perf_counter() - t0
    if res is None:
        print("  FAIL: привязка не найдена")
        return 0, 1
    h, w = frame.shape[:2]
    mx, my = res.screen_to_map(w / 2.0, h / 2.0)
    # эталон (новая карта 5404x4752, origin 16583/9531): центр экрана ->
    # канон. (4228.35, 2443.85), что соответствует world (330.4, 244.4),
    # масштаб 0.259, угол ~0
    err = math.hypot(mx - 4228.35, my - 2443.85)
    good = (res.inliers >= 35 and abs(res.scale - 0.259) <= 0.012
            and abs(res.angle_deg) <= 1.0 and err <= 2.0)
    print(f"  inliers={res.inliers}/{res.matches} scale={res.scale:.3f} angle={res.angle_deg:.2f}° "
          f"pos=({mx:.1f},{my:.1f}) err={err:.2f}px t={dt:.2f}s {'OK' if good else 'FAIL'}")
    print(f"  Итого реальный кадр: {int(good)}/1")
    return int(good), 1


_QT_APP = None


def _get_qt_app():
    """Единый offscreen-QApplication для UI-тестов (без реального окна)."""
    global _QT_APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    if _QT_APP is None:
        _QT_APP = QApplication.instance() or QApplication([])
    return _QT_APP


def _flush_events(qt_app, seconds: float = 0.05):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        qt_app.processEvents()
        time.sleep(0.005)
    qt_app.processEvents()


def _result(checks, title):
    for name, good, extra in checks:
        suffix = f"  [{extra}]" if extra and not good else ""
        print(f"  {name:58s} {'OK' if good else 'FAIL'}{suffix}")
    passed = sum(1 for _, good, _ in checks if good)
    print(f"  Итого {title}: {passed}/{len(checks)}")
    return passed, len(checks)


def test_dataset_integrity(mapdata):
    print("\n=== Целостность данных HoYoLAB и эталонной карты ===")
    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))

    with open(os.path.join("data", "full_db.json"), "r", encoding="utf-8") as f:
        raw = json.load(f)
    cats = raw["categories"]
    points = raw["points"]
    add("категории не пустые и с именами",
        bool(cats) and all(str(v.get("name", "")).strip() for v in cats.values()))
    missing = sorted({str(int(p["label_id"])) for p in points if str(int(p["label_id"])) not in cats})
    add("все точки ссылаются на существующие категории", not missing, f"нет категорий: {missing[:5]}")
    add("категория 878 (пустое имя в API) не потеряна и получила имя",
        "878" in cats and bool(str(cats["878"].get("name", "")).strip()))
    add("точка 106752 из категории 878 на месте",
        any(int(p["id"]) == 106752 and int(p["label_id"]) == 878 for p in points))
    xs = np.array([float(p["x"]) for p in points], dtype=np.float64)
    ys = np.array([float(p["y"]) for p in points], dtype=np.float64)
    mx, my = mapdata.hoyolab_to_map(xs, ys)
    inside = bool(np.all((mx >= 0) & (mx <= mapdata.map_w) & (my >= 0) & (my <= mapdata.map_h)))
    add("все точки укладываются в эталонную карту", inside,
        f"x {mx.min():.1f}..{mx.max():.1f}, y {my.min():.1f}..{my.max():.1f}")
    add("карта 5404x4752, origin (16583, 9531), scale 0.25",
        (mapdata.map_w, mapdata.map_h) == (5404, 4752)
        and (mapdata.meta.origin_x, mapdata.meta.origin_y) == (16583, 9531)
        and abs(mapdata.meta.scale - 0.25) < 1e-9)
    exp_w = int(round(mapdata.meta.total_w * mapdata.meta.scale))
    exp_h = int(round(mapdata.meta.total_h * mapdata.meta.scale))
    add("размеры из map_meta совпадают с изображением карты",
        (mapdata.map_w, mapdata.map_h) == (exp_w, exp_h), f"{exp_w}x{exp_h}")
    icons_ok = sum(1 for v in cats.values()
                   if v.get("icon") and os.path.isfile(os.path.join("data", str(v["icon"]))))
    add("иконки категорий скачаны в data/icons и прописаны в full_db.json",
        icons_ok >= 700, f"иконок={icons_ok} из {len(cats)}")
    import setup_data
    add("setup_data считает иконки категорий готовыми",
        setup_data._icons_ok(setup_data.DB_PATH, setup_data.DATA_DIR))
    print(f"  В базе: {len(points)} точек, {len(cats)} категорий, {icons_ok} иконок")
    return _result(checks, "данные")


def test_hotkeys():
    print("\n=== Глобальные горячие клавиши (hotkeys.py) ===")
    import ctypes
    import ctypes.wintypes as wt
    from map_overlay.hotkeys import WM_HOTKEY, GlobalHotkeys, parse_hotkey

    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))

    s = parse_hotkey("f9", "map_window")
    add("f9 -> F9, без модификаторов, RegisterHotKey",
        s is not None and s.vk == 0x78 and not s.mods and s.register and s.token == "map_window")
    s = parse_hotkey("Ctrl+Shift+M")
    add("Ctrl+Shift+M -> сочетание с модификаторами",
        s is not None and s.vk == ord("M") and s.mods == frozenset({"ctrl", "shift"}) and s.register)
    s = parse_hotkey("page up")
    add("page up -> PageUp, RegisterHotKey", s is not None and s.vk == 0x21 and s.register and not s.mods)
    s = parse_hotkey("esc")
    add("esc -> только pynput (не перехватывает у игры)",
        s is not None and s.vk == 0x1B and not s.register)
    s1, s2 = parse_hotkey("f"), parse_hotkey("а")
    add("f и русская а -> одна клавиша F (pynput)",
        s1 is not None and s2 is not None and s1.vk == s2.vk == ord("F")
        and s1.key == s2.key == "f" and not s1.register and not s2.register)
    s = parse_hotkey("shift+а")
    add("shift+а -> Shift+F, RegisterHotKey",
        s is not None and s.key == "f" and s.mods == frozenset({"shift"}) and s.register)
    bad = [parse_hotkey(x) for x in ("", "ctrl+", "a+b", "foo", "f25")]
    add("некорректные строки -> None", all(x is None for x in bad))

    class FakeKey:
        def __init__(self, ch=None, vk=None, name=None):
            self.char, self.vk, self.name = ch, vk, name

    emitted, logs = [], []
    hk = GlobalHotkeys({"loot": "f", "escape": "esc",
                        "map_window": "ctrl+alt+shift+f12"}, emitted.append, logs.append)
    hk.start()
    try:
        registered = "map_window" in hk._registered
        if sys.platform == "win32" and registered and hk._reg_tid:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.PostThreadMessageW.argtypes = [wt.DWORD, ctypes.c_uint, wt.WPARAM, wt.LPARAM]
            user32.PostThreadMessageW.restype = wt.BOOL
            ok_post = bool(user32.PostThreadMessageW(hk._reg_tid, WM_HOTKEY, 0xB000, 0))
            deadline = time.monotonic() + 1.5
            while "map_window" not in emitted and time.monotonic() < deadline:
                time.sleep(0.01)
            add("RegisterHotKey: WM_HOTKEY доставляет токен map_window",
                ok_post and "map_window" in emitted)
            before = len(emitted)
            hk._emit("map_window")
            add("повторный WM_HOTKEY в течение 0.2 с подавляется", len(emitted) == before)
            time.sleep(0.25)
            hk._emit("map_window")
            add("после паузы 0.25 с hotkey срабатывает снова", len(emitted) == before + 1)
        else:
            print("  RegisterHotKey недоступен/комбинация занята — проверка доставки пропущена")
            add("RegisterHotKey: проверка доставки (пропуск при занятой комбинации)", True)

        hk._pynput_event(FakeKey(ch="f", vk=70), True)
        add("pynput: одиночная f -> loot", emitted.count("loot") == 1)
        hk._pynput_event(FakeKey(ch="F", vk=70), True)
        add("pynput: повторное нажатие сразу подавляется (дедупликация)",
            emitted.count("loot") == 1)
        hk._pynput_event(FakeKey(name="shift"), True)
        hk._pynput_event(FakeKey(ch="F", vk=70), True)
        hk._pynput_event(FakeKey(name="shift"), False)
        add("pynput: Shift+F не срабатывает как одиночная loot", emitted.count("loot") == 1)
        time.sleep(0.25)
        hk._pynput_event(FakeKey(ch="а", vk=70), True)
        add("pynput: русская раскладка «а» -> F (loot)", emitted.count("loot") == 2)
        hk._pynput_event(FakeKey(name="esc"), True)
        add("pynput: Esc -> escape", "escape" in emitted)
        add("в логах отражены зарегистрированные механизмы",
            any("RegisterHotKey" in x for x in logs) or any("pynput" in x for x in logs))
    finally:
        hk.stop()
    add("stop() останавливает поток и снимает слушатель",
        hk._reg_thread is None and hk._reg_tid is None and hk._listener is None)
    return _result(checks, "хоткеи")


def test_clean_data():
    print("\n=== Очистка скачанных данных (clean_data.py) ===")
    import clean_data

    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))

    def write(path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    old_root, old_data = clean_data.ROOT, clean_data.DATA_DIR
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        data_dir = os.path.join(tmp, "data")
        os.makedirs(os.path.join(data_dir, "cache"))
        os.makedirs(os.path.join(data_dir, "underground"))
        os.makedirs(os.path.join(data_dir, "icons"))
        os.makedirs(os.path.join(data_dir, "debug", "diag_1"))
        os.makedirs(os.path.join(data_dir, "upload.tmpdir"))
        for name in ("full_db.json", "teyvat_map.jpg", "map_meta.json", "underground.json"):
            write(os.path.join(data_dir, name), "downloaded")
        write(os.path.join(data_dir, "underground", "123.png"), "png")
        write(os.path.join(data_dir, "icons", "3.png"), "png")
        write(os.path.join(data_dir, "cache", "fullmap_sift_1.npz"), "cache")
        write(os.path.join(data_dir, "debug", "diag_1", "frame.png"), "debug")
        write(os.path.join(data_dir, "full_db.json.tmp"), "tmp")
        write(os.path.join(data_dir, "teyvat_map.jpg.tmp.jpg"), "tmp")
        write(os.path.join(data_dir, "upload.tmpdir", "tile.webp"), "tmp")
        user_files = ("progress.db", "progress.db-wal", "progress.db-shm", "progress.json",
                      "settings.json", "filters.json", "icon_arrow.png")
        for name in user_files:
            write(os.path.join(data_dir, name), "user")
        try:
            clean_data.ROOT, clean_data.DATA_DIR = tmp, data_dir
            targets = clean_data.collect_targets(include_debug=False)
            rels = {os.path.relpath(p, data_dir).replace("\\", "/") for p, _d, _s in targets}
            expected = {"full_db.json", "teyvat_map.jpg", "map_meta.json",
                        "underground.json", "underground", "icons", "cache",
                        "full_db.json.tmp", "teyvat_map.jpg.tmp.jpg", "upload.tmpdir"}
            add("в очистку попадают только скачанные данные, кэш и *.tmp*", rels == expected,
                f"{sorted(rels)}")

            with contextlib.redirect_stdout(io.StringIO()):
                rc = clean_data.main(["--yes"])
            add("main(--yes) завершается успешно и переходит в корень проекта",
                rc == 0 and os.path.abspath(os.getcwd()) == os.path.abspath(tmp),
                f"rc={rc}, cwd={os.getcwd()}")
            os.chdir(old_cwd)
            add("скачанные данные и кэш удалены",
                not os.path.exists(os.path.join(data_dir, "cache"))
                and not os.path.exists(os.path.join(data_dir, "full_db.json"))
                and not os.path.exists(os.path.join(data_dir, "map_meta.json"))
                and not os.path.exists(os.path.join(data_dir, "teyvat_map.jpg"))
                and not os.path.exists(os.path.join(data_dir, "underground.json"))
                and not os.path.exists(os.path.join(data_dir, "underground"))
                and not os.path.exists(os.path.join(data_dir, "icons")))
            add("временные файлы и папки удалены",
                not os.path.exists(os.path.join(data_dir, "full_db.json.tmp"))
                and not os.path.exists(os.path.join(data_dir, "teyvat_map.jpg.tmp.jpg"))
                and not os.path.exists(os.path.join(data_dir, "upload.tmpdir")))
            add("пользовательские данные не тронуты",
                all(os.path.isfile(os.path.join(data_dir, n)) for n in user_files))
            add("data/debug без --debug сохранён",
                os.path.isfile(os.path.join(data_dir, "debug", "diag_1", "frame.png")))

            targets_dbg = clean_data.collect_targets(include_debug=True)
            rels_dbg = {os.path.relpath(p, data_dir).replace("\\", "/") for p, _d, _s in targets_dbg}
            add("--debug добавляет только data/debug", rels_dbg == {"debug"}, f"{sorted(rels_dbg)}")
            clean_data.remove_targets(targets_dbg)
            add("data/debug удалён по --debug",
                not os.path.exists(os.path.join(data_dir, "debug")))
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = clean_data.main(["--yes"])
            os.chdir(old_cwd)
            add("повторный запуск без скачанных файлов — не ошибка", rc2 == 0)
        finally:
            clean_data.ROOT, clean_data.DATA_DIR = old_root, old_data
            os.chdir(old_cwd)
    return _result(checks, "clean_data")


def test_ui_categories(mapdata):
    print("\n=== Категории HoYoLAB в UI (панель, вкладка карты, filters.json) ===")
    qt_app = _get_qt_app()
    old_cwd = os.getcwd()
    import app as app_module
    os.chdir(old_cwd)
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QComboBox, QPushButton
    from map_overlay.ui.category_panel import CategoryFilterPanel
    from map_overlay.ui.dialogs import FilterDialog
    from map_overlay.ui.map_window import MapWindow

    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))

    cats = {
        "1": {"name": "Драгоценный сундук", "group": "Сундуки"},
        "2": {"name": "Обычный сундук", "group": "Сундуки"},
        "3": {"name": "Анемокул", "group": "Окулы"},
        "4": {"name": "Фея", "group": "Феи"},
    }

    # --- панель категорий (общая для вкладки карты и FilterDialog) ---
    panel = CategoryFilterPanel(cats, {1, 3})
    emitted = []
    panel.selection_changed.connect(lambda s: emitted.append(set(s)))
    groups = dict(panel._group_items)
    add("группы: частично / полностью / пусто",
        groups["Сундуки"].checkState(0) == Qt.CheckState.PartiallyChecked
        and groups["Окулы"].checkState(0) == Qt.CheckState.Checked
        and groups["Феи"].checkState(0) == Qt.CheckState.Unchecked)
    add("счётчик выбранных категорий", "2 из 4" in panel.count_lbl.text())

    panel.items_map[2].setCheckState(0, Qt.CheckState.Checked)
    _flush_events(qt_app)
    add("галочка категории -> selection_changed({1,2,3})", bool(emitted) and emitted[-1] == {1, 2, 3})
    add("группа стала отмеченной", groups["Сундуки"].checkState(0) == Qt.CheckState.Checked)

    panel.btn_clear.click()
    add("«Снять все» -> пустой выбор", emitted[-1] == set())
    panel.btn_all.click()
    add("«Отметить все» -> все категории", emitted[-1] == {1, 2, 3, 4})

    preset_combos = [w for w in panel.findChildren(QComboBox)
                     if any("готовый набор" in w.itemText(i).lower()
                            for i in range(w.count()))]
    preset_btns = [w for w in panel.findChildren(QPushButton)
                   if w.text().strip() == "Применить"]
    add("в панели категорий убраны пресеты («Готовый набор»)",
        not hasattr(panel, "preset_combo") and not hasattr(panel, "btn_preset")
        and not hasattr(panel, "apply_preset")
        and not preset_combos and not preset_btns)

    panel.search_box.setText("сундук")
    _flush_events(qt_app, 0.02)
    hidden = {name: item.isHidden() for name, item in groups.items()}
    add("поиск скрывает несовпадающие группы",
        not hidden["Сундуки"] and hidden["Окулы"] and hidden["Феи"])
    panel.search_box.setText("")
    _flush_events(qt_app, 0.02)
    add("очистка поиска показывает все группы", not any(item.isHidden() for item in groups.values()))

    before = list(emitted)
    panel.set_selected_types({1, 2})
    add("set_selected_types(emit=False) не шлёт сигнал и обновляет дерево",
        emitted == before and panel.get_selected_types() == {1, 2}
        and groups["Сундуки"].checkState(0) == Qt.CheckState.Checked
        and groups["Окулы"].checkState(0) == Qt.CheckState.Unchecked)

    dlg = FilterDialog(cats, {2, 4})
    add("FilterDialog использует ту же панель категорий + слой целей",
        isinstance(dlg.panel, CategoryFilterPanel) and dlg.get_selected_types() == {2, 4}
        and dlg.get_selected_layer() == "all")
    dlg.panel.set_layer("underground")
    add("FilterDialog возвращает выбранный слой целей",
        dlg.get_selected_layer() == "underground")
    dlg.deleteLater()
    panel.deleteLater()

    # --- окно карты с заглушкой контроллера ---
    class StubService:
        def __init__(self):
            self.paused = None

        def get_snapshot(self):
            return SimpleNamespace(has_position=False, map_x=0.0, map_y=0.0,
                                   status="no_window", detail="", notice="", fps=0.0,
                                   k=0.33, confidence=0.0, using_fallback=False,
                                   window_found=False)

        def set_paused(self, value):
            self.paused = bool(value)

    class StubStorage:
        def __init__(self):
            self.data = {}

        def get_setting(self, key, default=None):
            return self.data.get(key, default)

        def set_setting(self, key, value):
            self.data[key] = value

        def list_marks(self):
            return []

        def get_mark(self, mark_id):
            return None

    class StubPoints:
        def __init__(self):
            self.categories = cats
            self.ids = np.array([101, 102, 103, 104], dtype=np.int64)
            self.label_ids = np.array([1, 2, 3, 4], dtype=np.int64)
            self.px = np.array([2690.0, 2700.0, 2800.0, 2900.0], dtype=np.float32)
            self.py = np.array([1800.0, 1810.0, 1850.0, 1900.0], dtype=np.float32)
            self.names = [cats[str(i)]["name"] for i in (1, 2, 3, 4)]
            self.groups = [cats[str(i)]["group"] for i in (1, 2, 3, 4)]
            self.group_index = np.array([0, 0, 1, 2], dtype=np.int16)
            self.shape_index = np.array([0, 1, 2, 3], dtype=np.int16)

    class StubController:
        def __init__(self):
            self.mapdata = mapdata
            self.storage = StubStorage()
            self.service = StubService()
            self.points_db = StubPoints()
            self.active_types = {1, 3}
            self.target_layer = "all"
            self.group_colors = [(255, 196, 61), (86, 204, 242), (126, 231, 135)]
            self.map_win = None
            self.type_calls = []
            self.layer_calls = []
            self.rebuild_filtered()

        def rebuild_filtered(self):
            self.filtered_idx = np.nonzero(np.isin(
                self.points_db.label_ids,
                np.fromiter(sorted(self.active_types), dtype=np.int64)))[0]

        def set_active_types(self, types, source="ui"):
            new = {int(x) for x in types}
            if new == self.active_types:
                return False
            self.active_types = new
            self.type_calls.append((source, set(new)))
            self.rebuild_filtered()
            if self.map_win is not None:
                self.map_win.on_active_types_changed()
            return True

        def set_target_layer(self, layer, source="ui"):
            self.target_layer = layer
            self.layer_calls.append((source, layer))
            if self.map_win is not None:
                self.map_win.on_target_layer_changed()
            return True

        def undo_last_collect(self):
            pass

    ctrl = StubController()
    win = MapWindow(ctrl)
    ctrl.map_win = win
    try:
        add("окно карты закреплено поверх остальных (WindowStaysOnTopHint)",
            bool(win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))
        add("вкладки: HoYoLAB-метки первой, «Поиск» второй, «Пещеры» третьей",
            win.tabs.count() == 3 and win.tabs.tabText(0) == "Точки HoYoLAB (2)"
            and win.tabs.tabText(1) == "Поиск"
            and win.tabs.tabText(2).startswith("Пещеры"))
        panel2 = win.category_panel
        panel2.items_map[2].setCheckState(0, Qt.CheckState.Checked)
        _flush_events(qt_app)
        add("галочка во вкладке -> active_types, filtered_idx, заголовок вкладки",
            ctrl.active_types == {1, 2, 3} and ctrl.filtered_idx.tolist() == [0, 1, 2]
            and win.tabs.tabText(0) == "Точки HoYoLAB (3)")
        ctrl.set_active_types({4}, source="dialog")
        add("изменение из диалога синхронизирует дерево и карту",
            panel2.get_selected_types() == {4} and win.tabs.tabText(0) == "Точки HoYoLAB (1)"
            and ctrl.filtered_idx.tolist() == [3])
        win.show_on_categories()
        _flush_events(qt_app, 0.05)
        pix = win.canvas.grab()
        add("show_on_categories(): окно видно, вкладка категорий, холст рисуется",
            win.isVisible() and win.tabs.currentIndex() == 0 and not pix.isNull())
        win.chk_points.setChecked(False)
        add("чекбокс скрывает точки на холсте", win.canvas.show_hoyolab is False)
        win.chk_points.setChecked(True)
        win.chk_hidden.setChecked(True)
        add("переключатель «Скрытые метки» включает показ скрытых и сохраняется",
            win.canvas.show_hidden is True
            and ctrl.storage.data.get("show_hidden") is True)
        win.chk_hidden.setChecked(False)
        add("выключение «Скрытых меток» скрывает собранные метки",
            win.canvas.show_hidden is False
            and ctrl.storage.data.get("show_hidden") is False)
        add("отметка точек на F9 (собранные) есть, legacy «мои метки» остались без UI",
            hasattr(win, "btn_mark_point")
            and callable(getattr(app_module.OverlayApp, "mark_point_collected", None))
            and callable(getattr(app_module.OverlayApp, "toggle_point_collected", None))
            and not hasattr(win, "marks_list") and not hasattr(win, "btn_add_mark")
            and not hasattr(app_module.OverlayApp, "add_mark_at"))
        panel2.set_layer("surface", emit=True)
        _flush_events(qt_app)
        add("слой целей на вкладке -> контроллер (target_layer)",
            ctrl.target_layer == "surface" and ctrl.layer_calls[-1][1] == "surface")
        ctrl.target_layer = "all"
        win.on_target_layer_changed()
        _flush_events(qt_app)
        add("синхронизация слоя из контроллера обновляет панель",
            panel2.get_selected_layer() == "all")
        win.hide()
        add("скрытие окна возобновляет трекер", ctrl.service.paused is False)
    finally:
        win.hide()
        win.deleteLater()
        _flush_events(qt_app, 0.02)

    # --- сохранение выбора: OverlayApp.set_active_types / filters.json ---
    class FakeCanvas:
        def __init__(self):
            self.updates = 0

        def update(self):
            self.updates += 1

    class FakeMapWin:
        def __init__(self):
            self.updates = 0
            self.canvas = FakeCanvas()

        def on_active_types_changed(self):
            self.updates += 1

    class Harness:
        _set_app_notice = app_module.OverlayApp._set_app_notice
        _app_notice_now = app_module.OverlayApp._app_notice_now
        _save_filters = app_module.OverlayApp._save_filters
        _load_filters = app_module.OverlayApp._load_filters
        rebuild_filtered = app_module.OverlayApp.rebuild_filtered
        restore_collected = app_module.OverlayApp.restore_collected

        def __init__(self, active, collected=()):
            self.active_types = set(active)
            self.collected = set(collected)
            self.last_collected_id = None
            self.points_db = SimpleNamespace(
                label_ids=np.array([17, 17, 18, 18, 29], dtype=np.int64),
                ids=np.array([1, 2, 3, 4, 5], dtype=np.int64),
                names=["Сундук 1", "Сундук 2", "Сундук 3", "Сундук 4", "Сундук 5"],
                groups=["Сокровища"] * 5,
                index_by_id={1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
            )
            self.storage = SimpleNamespace(
                get_active_collected_ids=lambda: set(self.collected),
                remove_collected=lambda pid: self.collected.discard(int(pid)),
            )
            self.map_win = FakeMapWin()
            self.hud = object()
            self.service = SimpleNamespace(get_snapshot=lambda: None)
            self.hud_updates = 0
            self._app_notice = ""
            self._app_notice_until = 0.0

        def _update_hud(self, snap, refresh_targets=False):
            self.hud_updates += 1

    old_filters = app_module.FILTERS_FILE
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        filters_path = os.path.join(tmp, "filters.json")
        app_module.FILTERS_FILE = filters_path
        try:
            h = Harness({17, 18}, collected={2})
            h.rebuild_filtered()
            add("rebuild_filtered исключает собранные точки",
                h.filtered_idx.tolist() == [0, 2, 3], f"{h.filtered_idx.tolist()}")
            h.last_collected_id = 2
            restored = app_module.OverlayApp.restore_collected(h, 2)
            add("restore_collected снимает сбор и возвращает метку на карту",
                restored and 2 not in h.collected
                and h.filtered_idx.tolist() == [0, 1, 2, 3]
                and h.last_collected_id is None
                and h.map_win.canvas.updates == 1 and "возвращена" in h._app_notice,
                f"notice={h._app_notice!r}")
            h.collected.add(2)
            h.rebuild_filtered()
            add("restore_collected(неизвестный id) не падает",
                app_module.OverlayApp.restore_collected(h, "abc") is False
                and h.filtered_idx.tolist() == [0, 2, 3])
            changed = app_module.OverlayApp.set_active_types(h, [17])
            with open(filters_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            add("set_active_types: active_types, filtered_idx, filters.json, HUD и карта",
                bool(changed) and h.active_types == {17} and h.filtered_idx.tolist() == [0]
                and saved == [17] and h.map_win.updates == 1 and h.hud_updates == 1)
            add("загрузка filters.json возвращает выбранные категории",
                app_module.OverlayApp._load_filters(h) == {17})
            again = app_module.OverlayApp.set_active_types(h, {17})
            add("повторный вызов с тем же набором — без изменений",
                again is False and h.map_win.updates == 1 and h.hud_updates == 1)
            changed2 = app_module.OverlayApp.set_active_types(h, [])
            add("пустой выбор допустим (точек на карте 0)",
                bool(changed2) and h.active_types == set() and len(h.filtered_idx) == 0
                and h.map_win.updates == 2)

            # --- отметка точки на полной карте F9 (собранные) ---
            h2 = Harness({17, 18})
            marked_calls = []
            h2.storage = SimpleNamespace(
                get_active_collected_ids=lambda: set(h2.collected),
                mark_collected=lambda pid, name, group: (
                    marked_calls.append((int(pid), name, group)),
                    h2.collected.add(int(pid)),
                ),
                remove_collected=lambda pid: h2.collected.discard(int(pid)),
            )
            h2._after_collect_changed = lambda: None
            h2.rebuild_filtered()
            ok_mark = app_module.OverlayApp.mark_point_collected(h2, 0)
            add("F9: отметка точки собранной убирает её с карты и сохраняет сбор",
                bool(ok_mark) and 1 in h2.collected and marked_calls
                and marked_calls[0][0] == 1
                and h2.last_collected_id == 1
                and 0 not in set(h2.filtered_idx.tolist())
                and "отмечена собранной" in h2._app_notice,
                f"idx={h2.filtered_idx.tolist()}")
            ok_unmark = app_module.OverlayApp.toggle_point_collected(h2, 0)
            add("F9: повторное действие возвращает отмеченную точку на карту",
                bool(ok_unmark) and 1 not in h2.collected
                and 0 in set(h2.filtered_idx.tolist()))
        finally:
            app_module.FILTERS_FILE = old_filters
    return _result(checks, "UI категорий")


def test_underground(mapdata):
    print("\n=== Подземные карты HoYoLAB, переключатель и слой целей ===")
    qt_app = _get_qt_app()
    import app as app_module
    import setup_data
    from PyQt6.QtCore import QPoint, QPointF, Qt
    from PyQt6.QtTest import QTest
    from map_overlay.points import GROUP_PALETTE, PointDatabase
    from map_overlay.ui.map_window import MapWindow
    from map_overlay.underground import UndergroundData

    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))
        print(f"  {name:62s} {'OK' if good else 'FAIL'} {extra}")

    ud = UndergroundData("data")
    add("группы и этажи подземных карт загружены",
        len(ud.groups) >= 150 and len(ud.floors_by_id) >= 250,
        f"групп={len(ud.groups)} этажей={len(ud.floors_by_id)}")
    add("у всех этажей есть bbox и скачанные подложки",
        len(ud.groups_with_images()) == len(ud.groups)
        and all(f.rx > f.lx and f.ry > f.ly and os.path.isfile(f.image_path)
                for f in ud.floors_by_id.values()))
    add("setup_data считает подземные данные готовыми",
        setup_data._underground_ok(setup_data.UNDERGROUND_PATH, setup_data.UNDERGROUND_DIR))

    pd = PointDatabase(mapdata, "data")
    ug = np.asarray(pd.underground, dtype=bool)
    chest = pd.label_ids == 17
    add("точки разделены на надземные и подземные",
        int(ug.sum()) > 5000 and int((chest & ug).sum()) > 0
        and int((chest & ~ug).sum()) > 0,
        f"подземных={int(ug.sum())}, сундуков подз./наз.="
        f"{int((chest & ug).sum())}/{int((chest & ~ug).sum())}")
    add("подземные точки привязаны к этажу/группе",
        all(int(pd.floor_id[i]) in ud.floors_by_id and int(pd.group_id[i]) in ud.groups_by_id
            for i in np.nonzero(ug)[0][:500]))
    add("группы входов/ТП связаны с поверхностными точками",
        any(pd.groups_for_index(int(i)) for i in np.nonzero(pd.label_ids == 3)[0]))
    icon_count = len(getattr(pd, "label_icons", {}) or {})
    icon3 = pd.icon_for_label(3)
    add("PointDatabase привязал иконки категорий к точкам",
        icon_count >= 700 and bool(icon3) and os.path.isfile(icon3),
        f"иконок={icon_count}")

    # --- фильтр слоя целей в OverlayApp (сундуки: надземные / подземные) ---
    class Store:
        def __init__(self):
            self.data = {}

        def get_active_collected_ids(self):
            return set()

        def get_setting(self, key, default=None):
            return self.data.get(key, default)

        def set_setting(self, key, value):
            self.data[key] = value

    class LayerHarness:
        TARGET_LAYERS = app_module.OverlayApp.TARGET_LAYERS
        _load_target_layer = app_module.OverlayApp._load_target_layer
        rebuild_filtered = app_module.OverlayApp.rebuild_filtered
        set_target_layer = app_module.OverlayApp.set_target_layer

        def __init__(self):
            self.storage = Store()
            self.points_db = pd
            self.active_types = {17}
            self.target_layer = self._load_target_layer()
            self.service = SimpleNamespace(get_snapshot=lambda: None)
            self.hud = object()
            self.hud_updates = 0
            self.map_updates = 0
            self.notice = ""
            self.map_win = SimpleNamespace(
                on_target_layer_changed=lambda: setattr(self, "map_updates", self.map_updates + 1)
            )
            self.rebuild_filtered()

        def _set_app_notice(self, text, seconds=3.0):
            self.notice = text
            return text

        def _update_hud(self, snap, refresh_targets=False):
            self.hud_updates += 1

    lh = LayerHarness()
    all_idx = lh.filtered_idx.copy()
    ok_all = len(all_idx) > 0 and ug[all_idx].any() and (~ug[all_idx]).any()
    changed = lh.set_target_layer("surface", source="dialog")
    surf_idx = lh.filtered_idx.copy()
    add("слой «только надземные» оставляет лишь наземные сундуки",
        ok_all and changed and len(surf_idx) > 0 and not ug[surf_idx].any()
        and lh.storage.get_setting("target_layer") == "surface"
        and lh.map_updates == 1 and lh.hud_updates == 1 and "Слой целей" in lh.notice,
        f"всего={len(all_idx)} наземных={len(surf_idx)}")
    lh.set_target_layer("underground", source="dialog")
    ug_idx = lh.filtered_idx.copy()
    add("слой «только подземные» оставляет подземные, сумма совпадает",
        len(ug_idx) > 0 and bool(ug[ug_idx].all())
        and len(surf_idx) + len(ug_idx) == len(all_idx)
        and lh._load_target_layer() == "underground",
        f"подземных={len(ug_idx)}")

    # --- UI карты: кнопка-переключатель, панель, этажи, входы ---
    class Svc:
        def __init__(self):
            self.paused = None

        def get_snapshot(self):
            return SimpleNamespace(has_position=False, map_x=0.0, map_y=0.0,
                                   status="no_window", detail="", notice="", fps=0.0,
                                   k=0.33, confidence=0.0, using_fallback=False,
                                   window_found=False)

        def set_paused(self, value):
            self.paused = bool(value)

    class Ctl:
        def __init__(self):
            self.mapdata = mapdata
            self.points_db = pd
            self.service = Svc()
            self.storage = Store()
            self.active_types = {17, 44, 45, 46}
            self.target_layer = "all"
            self.collected_ids = set()
            self.group_colors = GROUP_PALETTE
            self.map_win = None
            self.hud = None
            self.filtered_idx = np.nonzero(np.isin(
                pd.label_ids, np.fromiter(self.active_types, dtype=np.int64)))[0]

        def restore_collected(self, point_id):
            pid = int(point_id)
            self.collected_ids.discard(pid)
            idx = np.nonzero(np.isin(
                pd.label_ids, np.fromiter(self.active_types, dtype=np.int64)))[0]
            if self.collected_ids:
                idx = idx[~np.isin(pd.ids[idx], np.fromiter(
                    self.collected_ids, dtype=np.int64))]
            if self.target_layer == "surface":
                idx = idx[~ug[idx]]
            elif self.target_layer == "underground":
                idx = idx[ug[idx]]
            self.filtered_idx = idx
            return True

        def set_player_position_from_map(self, mx, my):
            pass

        def undo_last_collect(self):
            pass

        def set_active_types(self, types):
            self.active_types = set(types)

        def set_target_layer(self, layer, source="ui"):
            self.target_layer = layer
            idx = np.nonzero(np.isin(
                pd.label_ids, np.fromiter(self.active_types, dtype=np.int64)))[0]
            if layer == "surface":
                idx = idx[~ug[idx]]
            elif layer == "underground":
                idx = idx[ug[idx]]
            self.filtered_idx = idx
            return True

        def hide_map_window(self):
            self.map_win.hide()

        def on_map_window_shown(self):
            pass

        def on_map_window_hidden(self):
            pass

    ctrl = Ctl()
    win = MapWindow(ctrl)
    ctrl.map_win = win
    win.resize(1320, 820)
    win.show()
    _flush_events(qt_app, 0.05)
    try:
        canvas = win.canvas
        bar = canvas.underground_bar
        add("переключатель подземных карт доступен и заполнен локациями",
            bar.btn_toggle.isEnabled() and bar.list_groups.count() == len(ud.groups),
            f"локаций={bar.list_groups.count()}")
        bar.search_edit.setText("заброшенная железнодорожная")
        _flush_events(qt_app, 0.02)
        visible_rows = [r for r in range(bar.list_groups.count())
                        if not bar.list_groups.item(r).isHidden()]
        add("список подземных локаций фильтруется поиском",
            0 < len(visible_rows) < len(ud.groups),
            f"найдено={len(visible_rows)}")
        bar.search_edit.setText("")
        _flush_events(qt_app, 0.02)
        add("иконки показываются в дереве категорий и в поиске",
            not win.category_panel.items_map[17].icon(0).isNull()
            and not win.category_panel.items_map[3].icon(0).isNull()
            and canvas._icon_for_label(17) is not None)

        sa, sb = canvas.visible_point_layers()
        add("на наземной карте видны выбранные цели всех уровней, базовые — только наземные",
            len(sa) > 0 and bool(ug[sa].any()) and bool((~ug[sa]).any())
            and not ug[sb].any(),
            f"цели={len(sa)} базовые={len(sb)}")
        ctrl.set_target_layer("underground")
        su, _ = canvas.visible_point_layers()
        ctrl.set_target_layer("surface")
        ss, _ = canvas.visible_point_layers()
        ctrl.set_target_layer("all")
        sa_back, _ = canvas.visible_point_layers()
        add("«слой целей» фильтрует подземные/наземные значки на карте",
            len(su) > 0 and bool(ug[su].all())
            and len(ss) > 0 and not ug[ss].any()
            and len(sa_back) == len(sa),
            f"подземных={len(su)} наземных={len(ss)}")

        # группа/этаж с выбранными целями (сундуками)
        best = None
        for g in ud.groups:
            for f in g.floors:
                cnt = sum(1 for pid in f.point_ids
                          if pid in pd.index_by_id
                          and int(pd.label_ids[pd.index_by_id[pid]]) in ctrl.active_types)
                if cnt and (best is None or cnt > best[0]):
                    best = (cnt, g, f)
        ok = False
        if best is not None:
            _, g, f = best
            ok = canvas.set_underground_group(g.id, f.id)
            _flush_events(qt_app, 0.03)
        add("включение подземной карты: группа, этаж, кнопка-переключатель и полоска этажей",
            ok and canvas.underground_enabled and canvas.active_group_id == g.id
            and canvas.active_floor_id == f.id and bar.btn_toggle.isChecked()
            and not bar.panel.isVisible() and bar.strip.isVisible()
            and f.id in bar._floor_buttons,
            f"группа={g.id if best else None} этаж={f.id if best else None}")
        pm = canvas._overlay_pixmap(canvas._active_floor())
        add("подложка этажа загружается как QPixmap",
            pm is not None and not pm.isNull() and pm.width() > 0 and pm.height() > 0,
            f"{None if pm is None else (pm.width(), pm.height())}")

        fa, fb = canvas.visible_point_layers()
        floor_ids = set(f.point_ids)
        ent_ids = set(f.entrance_ids)
        add("на этаже видны выбранные цели именно этого этажа",
            len(fa) > 0 and all(int(pd.ids[i]) in floor_ids and ug[i] for i in fa),
            f"целей={len(fa)} базовых={len(fb)}")
        add("базовые значки и входы этажа не дублируют цели",
            all(int(pd.ids[i]) in (floor_ids | ent_ids) for i in fb)
            and not set(fa.tolist()) & set(fb.tolist()))
        pix = canvas.grab()
        add("холст подземного этажа рисуется", not pix.isNull()
            and pix.width() == canvas.width() and pix.height() == canvas.height())

        multi = next((g for g in ud.groups if len(g.floors) >= 2
                      and any(pid in pd.index_by_id for f2 in g.floors for pid in f2.point_ids)),
                     None)
        if multi is not None:
            f0, f1 = multi.floors[0], multi.floors[1]
            okg = canvas.set_underground_group(multi.id, f0.id)
            okf = canvas.set_active_floor(f1.id)
            _flush_events(qt_app, 0.02)
            bg = canvas.background_floors(canvas._active_floor())
            add("переключение этажей внутри подземной локации",
                okg and okf and canvas.active_floor_id == f1.id
                and bar._floor_buttons[f1.id].isChecked()
                and abs(canvas.center.x() - mapdata.hoyolab_to_map(
                    (f1.lx + f1.rx) * 0.5, (f1.ly + f1.ry) * 0.5)[0]) < 2.0
                and len(bg) >= 1 and bg[0].id != f1.id)
        else:
            add("есть группа с несколькими этажами", False)

        ug_chest = next(i for i in np.nonzero(ug & (pd.label_ids == 17))[0]
                        if int(pd.floor_id[i]) in ud.floors_by_id)
        canvas.set_underground_enabled(False)
        opened = canvas.open_underground_for_point(int(ug_chest))
        _flush_events(qt_app, 0.02)
        add("переход к подземной цели из поиска открывает её этаж",
            opened and canvas.underground_enabled
            and canvas.active_floor_id == int(pd.floor_id[ug_chest])
            and int(pd.floor_id[ug_chest]) in bar._floor_buttons
            and bar._floor_buttons[int(pd.floor_id[ug_chest])].isChecked())

        canvas.set_underground_enabled(False)
        tp_idx = next(int(i) for i in np.nonzero(pd.label_ids == 3)[0]
                      if pd.groups_for_index(int(i)))
        canvas.set_mode("normal")
        canvas.set_context_point(tp_idx, auto_open=False)
        _flush_events(qt_app, 0.02)
        btn = canvas.btn_underground_ctx
        ctx_gid = canvas._context_group_id
        add("у выбранной точки ТП есть кнопка перехода к подземной карте",
            btn.isVisible() and ctx_gid in pd.groups_for_index(tp_idx)
            and "Подземная карта" in btn.text())
        canvas.set_mode("pick")
        hidden_pick = not btn.isVisible()
        canvas.set_mode("normal")
        shown_normal = btn.isVisible()
        add("в режиме «Указать мою позицию» кнопка не перекрывает подсказку",
            hidden_pick and shown_normal)
        btn.click()
        _flush_events(qt_app, 0.03)
        add("кнопка у ТП открывает связанную подземную локацию",
            canvas.underground_enabled and canvas.active_group_id == ctx_gid
            and not btn.isVisible() and bar.btn_toggle.isChecked())

        # Официальное поведение: выбор входа/подземной метки сам открывает слой.
        canvas.set_underground_enabled(False)
        canvas.set_context_point(tp_idx)
        _flush_events(qt_app, 0.03)
        add("выбор входа автоматически открывает подземную локацию",
            canvas.underground_enabled and canvas.active_group_id == ctx_gid
            and not btn.isVisible())
        canvas.set_underground_enabled(False)
        canvas.set_context_point(int(ug_chest))
        _flush_events(qt_app, 0.03)
        add("выбор подземной метки автоматически открывает её этаж",
            canvas.underground_enabled
            and canvas.active_floor_id == int(pd.floor_id[ug_chest]))

        # Переключатель режима «обычная / многоуровневая».
        canvas.set_underground_enabled(False)
        canvas.set_multi_level(False)
        _flush_events(qt_app, 0.02)
        bar.btn_toggle.click()
        _flush_events(qt_app, 0.03)
        add("режим «Многоуровневая карта» включает слой и сохраняется",
            canvas.multi_level_mode and canvas.underground_enabled
            and bar.chk_multi.isChecked()
            and ctrl.storage.get_setting("multi_level") is True)
        sl0, sb0 = canvas.visible_point_layers()
        add("в многоуровневом режиме подземные цели видны на обзоре",
            canvas.active_floor_id is None and len(sl0) > 0 and bool(ug[sl0].any()))
        bar.btn_toggle.click()
        _flush_events(qt_app, 0.03)
        add("выключение переключателя возвращает обычную наземную карту",
            not canvas.underground_enabled and not canvas.multi_level_mode
            and not bar.btn_toggle.isChecked() and not bar.panel.isVisible()
            and not bar.strip.isVisible()
            and bar.chk_multi.isChecked() is False
            and ctrl.storage.get_setting("multi_level") is False)
        sa2, sb2 = canvas.visible_point_layers()
        add("выход из многоуровневого режима кнопкой слоёв не убирает значки других уровней",
            bool(ug[sa2].any()) and bool((~ug[sa2]).any()) and not ug[sb2].any(),
            f"цели={len(sa2)}")

        # --- «Скрытые метки»: полупрозрачный показ и возврат метки кликом -------
        surface_chest = next(int(i) for i in np.nonzero(~ug & (pd.label_ids == 17))[0])
        hidden_pid = int(pd.ids[surface_chest])
        ctrl.collected_ids.add(hidden_pid)
        ctrl.filtered_idx = ctrl.filtered_idx[ctrl.filtered_idx != surface_chest]
        canvas.set_underground_enabled(False)
        win.chk_hidden.setChecked(True)
        _flush_events(qt_app, 0.02)
        hid_idx = canvas.hidden_point_indices()
        act_idx, base_idx = canvas.visible_point_layers()
        add("«Скрытые метки» показывают собранную точку отдельным слоем",
            canvas.show_hidden and surface_chest in set(hid_idx.tolist())
            and surface_chest not in set(act_idx.tolist())
            and surface_chest not in set(base_idx.tolist()))
        canvas.center_on(float(pd.px[surface_chest]), float(pd.py[surface_chest]),
                         scale=1.0)
        _flush_events(qt_app, 0.02)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         pos=QPoint(canvas.width() // 2, canvas.height() // 2))
        _flush_events(qt_app, 0.02)
        add("клик по скрытой метке снимает отметку сбора и возвращает метку",
            hidden_pid not in ctrl.collected_ids
            and surface_chest in set(ctrl.filtered_idx.tolist())
            and not canvas._is_collected(surface_chest))
        win.chk_hidden.setChecked(False)
        _flush_events(qt_app, 0.02)

        # --- слой «Только подземные»: все пещеры + кнопка «Войти в эту пещеру» ---
        add("вкладка «Пещеры» содержит ВСЕ подземные локации с кнопкой входа",
            win.cave_list.count() == len(ud.groups)
            and len(win._cave_buttons) == len(ud.groups)
            and all(b.text() == "Войти в эту пещеру"
                    for b in win._cave_buttons.values()))
        canvas.set_underground_enabled(False)
        win.category_panel.set_layer("underground", emit=True)
        win.on_target_layer_changed()
        _flush_events(qt_app, 0.02)
        add("панель категорий переключает слой целей на подземный и открывает «Пещеры»",
            ctrl.target_layer == "underground"
            and len(ctrl.filtered_idx) > 0 and bool(ug[ctrl.filtered_idx].all())
            and win.category_panel.get_selected_layer() == "underground"
            and win.tabs.currentWidget() is win.tab_caves)
        markers = canvas.cave_markers()
        gid0, title0, mx0, my0 = markers[0]
        canvas.center_on(mx0, my0, scale=0.8)
        _flush_events(qt_app, 0.02)
        center_pt = QPoint(canvas.width() // 2, canvas.height() // 2)
        add("на карте в слое «Только подземные» показаны все пещеры (маркеры)",
            len(markers) == len(ud.groups)
            and canvas.cave_at(canvas.map_to_screen(mx0, my0)) == gid0)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=center_pt)
        _flush_events(qt_app, 0.02)
        btn = canvas.btn_underground_ctx
        add("клик по пещере показывает кнопку «Войти в эту пещеру»",
            canvas._selected_cave_gid == gid0 and btn.isVisible()
            and btn.text().startswith("Войти в эту пещеру"))
        btn.click()
        _flush_events(qt_app, 0.03)
        add("кнопка «Войти в эту пещеру» открывает подземную карту пещеры",
            canvas.underground_enabled and canvas.active_group_id == gid0
            and canvas.active_floor_id in ud.group(gid0).floor_ids)
        canvas.set_underground_enabled(False)
        win.cave_search_edit.setText("заброшенная железнодорожная")
        _flush_events(qt_app, 0.02)
        visible_caves = sum(1 for r in range(win.cave_list.count())
                            if not win.cave_list.item(r).isHidden())
        add("поиск по вкладке «Пещеры» фильтрует список",
            0 < visible_caves < len(ud.groups),
            f"найдено={visible_caves}")
        win.cave_search_edit.setText("")
        _flush_events(qt_app, 0.02)
        win.category_panel.set_layer("surface", emit=True)
        win.on_target_layer_changed()
        _flush_events(qt_app, 0.02)
        add("панель категорий переключает слой целей на надземный",
            ctrl.target_layer == "surface"
            and len(ctrl.filtered_idx) > 0 and not ug[ctrl.filtered_idx].any()
            and win.tabs.currentWidget() is win.tab_points)
    finally:
        win.hide()
        win.deleteLater()
        _flush_events(qt_app, 0.02)
    return _result(checks, "подземные карты")


def test_targets_and_shapes(mapdata):
    print("\n=== Ближайшие цели (запасная точка типа), фигуры маркеров, радар ===")
    qt_app = _get_qt_app()
    import app as app_module
    from PyQt6.QtGui import QColor, QImage, QPainter
    from map_overlay.points import PointDatabase
    from map_overlay.shapes import SHAPE_GLYPHS, SHAPE_NAMES, shape_glyph
    from map_overlay.ui.markers import draw_marker, shape_path
    from map_overlay.ui.radar import RadarWidget

    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))

    # --- 1) фигуры категорий в PointDatabase -------------------------------
    pd = PointDatabase(mapdata, "data")
    lbl = pd.label_ids
    idx29 = np.nonzero(lbl == 29)[0]
    idx30 = np.nonzero(lbl == 30)[0]
    idx413 = np.nonzero(lbl == 413)[0]
    s29 = int(pd.shape_index[idx29[0]]) if len(idx29) else -1
    s30 = int(pd.shape_index[idx30[0]]) if len(idx30) else -2
    s413 = int(pd.shape_index[idx413[0]]) if len(idx413) else -3
    add("у категорий 29 / 30 / 413 разные фигуры",
        len(idx29) and len(idx30) and len(idx413) and len({s29, s30, s413}) == 3,
        f"{s29}/{s30}/{s413}")
    same = (all(int(pd.shape_index[i]) == s29 for i in idx29)
            and all(int(pd.shape_index[i]) == s30 for i in idx30)
            and all(int(pd.shape_index[i]) == s413 for i in idx413))
    add("все точки одной категории имеют одну фигуру", same)
    add("палитра фигур: все глифы уникальны и используются",
        len(set(SHAPE_GLYPHS)) == len(SHAPE_GLYPHS) == len(SHAPE_NAMES) >= 8
        and len(set(int(x) for x in pd.shape_index)) == len(SHAPE_GLYPHS))

    img = QImage(200, 100, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    for i in range(len(SHAPE_GLYPHS)):
        draw_marker(painter, i, 12 + i * 15, 25, 7, QColor(255, 180, 60),
                    outline=QColor(0, 0, 0), filled=True)
        draw_marker(painter, i, 12 + i * 15, 70, 7, QColor(120, 220, 255), filled=False)
    painter.end()
    qi = img.convertToFormat(QImage.Format.Format_ARGB32)
    ptr = qi.constBits()
    ptr.setsize(qi.sizeInBytes())
    arr = np.frombuffer(ptr, np.uint8).reshape(qi.height(), qi.bytesPerLine() // 4, 4)
    drawn = int((arr[..., 3] > 40).sum())
    add("все фигуры строятся и рисуются (заливка и контур)",
        all(not shape_path(i, 0, 0, 10).isEmpty() for i in range(len(SHAPE_GLYPHS))) and drawn > 100,
        f"пикселей={drawn}")

    # --- 2) запасная ближайшая точка для типа без целей в радиусе 250 м -------
    mpp = mapdata.meters_per_px

    class StubPoints:
        label_ids = np.array([29, 29, 30, 30, 413, 413, 44, 44, 45, 45], dtype=np.int64)
        ids = np.arange(1, 11, dtype=np.int64)
        names = [
            "Валяшка A", "Валяшка B", "Перец рядом", "Перец далёкий",
            "Падисара 350", "Падисара 600", "Сундук 180", "Сундук 200",
            "Фея 500", "Фея 520",
        ]
        groups = ["Местная диковинка"] * 6 + ["Сокровища"] * 2 + ["Феи"] * 2
        group_index = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int16)
        shape_index = np.array([s29, s29, s30, s30, s413, s413, 0, 0, 2, 2], dtype=np.int16)

    offsets = [(40, 0), (-80, 0), (0, 120), (0, 400), (350, 0),
               (600, 0), (0, -180), (0, -200), (0, 500), (10, 520)]
    base_x, base_y = 1000.0, 1000.0
    sp = StubPoints()
    sp.px = np.array([base_x + dx / mpp for dx, _ in offsets], dtype=np.float32)
    sp.py = np.array([base_y + dy / mpp for _, dy in offsets], dtype=np.float32)

    class RadarStub:
        def __init__(self):
            self.scene = None

        def update_scene(self, snap, pts):
            self.scene = list(pts)

    class HudStub:
        def __init__(self):
            self.targets = None
            self.radar = RadarStub()

        def set_targets(self, html):
            self.targets = html

    class Harness:
        _refresh_targets = app_module.OverlayApp._refresh_targets

        def __init__(self, points, filtered):
            self.points_db = points
            self.filtered_idx = np.asarray(filtered, dtype=np.int64)
            self.mapdata = SimpleNamespace(meters_per_px=mpp)
            self.group_colors = [(255, 196, 61), (86, 204, 242), (126, 231, 135)]
            self.hud = HudStub()

    h = Harness(sp, np.arange(10))
    snap = SimpleNamespace(has_position=True, status="tracking", map_x=base_x, map_y=base_y)
    app_module.OverlayApp._refresh_targets(h, snap)
    text = h.hud.targets or ""
    radar = h.hud.radar.scene or []
    near_names = ("Валяшка A", "Валяшка B", "Перец рядом", "Сундук 180", "Сундук 200")
    add("в радиусе 250 м показаны все 5 ближайших целей",
        "5 в радиусе 250 м" in text and all(n in text for n in near_names))
    add("тип без целей в радиусе: одна его ближайшая точка (Падисара 350)",
        "Падисара 350" in text and "Нет в радиусе 250 м" in text
        and text.count("Падисара 350") == 1 and "Падисара 600" not in text)
    add("у типа с ближайшей целью запасная дальняя не показывается",
        "Перец далёкий" not in text and "Фея 500" in text and "Фея 520" not in text)
    glyphs_ok = all(shape_glyph(s) in text for s in (s29, s30, s413, 0, 2))
    add("в списке HUD у целей разные фигуры-глифы", glyphs_ok)
    far_east = [r for r in radar if len(r) >= 4 and r[0] > 300 and abs(r[1]) < 1]
    far_north = [r for r in radar if len(r) >= 4 and r[1] > 400 and abs(r[0]) < 20]
    add("радар получает фигуры и дальние запасные точки",
        len(radar) == 5 and len(far_east) == 1 and far_east[0][3] == s413
        and len(far_north) == 1 and far_north[0][3] == 2,
        f"radar={len(radar)} far_east={far_east} far_north={far_north}")

    # все цели дальше 250 м: по одной ближайшей на каждый из 5 типов
    # (игрок в 1000 м восточнее: у 413 ближайшей становится «Падисара 600»)
    snap_far = SimpleNamespace(has_position=True, status="tracking",
                               map_x=base_x + 1000.0 / mpp, map_y=base_y)
    app_module.OverlayApp._refresh_targets(h, snap_far)
    text2 = h.hud.targets or ""
    radar2 = h.hud.radar.scene or []
    expected_far = ("Валяшка A", "Перец рядом", "Падисара 600", "Сундук 180", "Фея 500")
    unexpected_far = ("Валяшка B", "Перец далёкий", "Падисара 350", "Сундук 200", "Фея 520")
    add("вне радиуса 250 м: по одной ближайшей точке каждого типа",
        "В радиусе 250 м целей нет." in text2
        and all(n in text2 for n in expected_far)
        and all(n not in text2 for n in unexpected_far)
        and len(radar2) == 5,
        f"radar={len(radar2)}")

    # выбрана только одна категория (Валяшка): дальние цели только по ней,
    # хотя в базе и в StubPoints есть точки других типов
    h_one = Harness(sp, np.nonzero(sp.label_ids == 29)[0])
    app_module.OverlayApp._refresh_targets(h_one, snap_far)
    text_one = h_one.hud.targets or ""
    radar_one = h_one.hud.radar.scene or []
    add("дальние цели только по выбранной категории (одна Валяшка)",
        "Валяшка A" in text_one
        and all(n not in text_one for n in ("Валяшка B", "Перец", "Падисара", "Сундук", "Фея"))
        and len(radar_one) == 1 and radar_one[0][3] == s29,
        f"radar={len(radar_one)}")
    add("в дальнем блоке HUD подписано «по одной на выбранный тип»",
        "Ближайшие точки выбранных типов" in text_one and "по одной на тип" in text_one)

    # пресет «Телепорты» не должен выбирать все категории группы «Телепорт»
    from map_overlay.points import PRESETS
    kws = [k.lower() for k in PRESETS["Телепорты"]]
    preset_tp = {int(cid) for cid, info in pd.categories.items()
                 if any(kw in f"{info.get('name', '')} {info.get('group', '')}".lower()
                        for kw in kws)}
    add("пресет «Телепорты»: только точки телепортации и статуи",
        2 in preset_tp and 3 in preset_tp and 154 not in preset_tp
        and all(("телепорт" in pd.categories[str(c)].get("name", "").lower()
                 or "статуя" in pd.categories[str(c)].get("name", "").lower())
                for c in preset_tp)
        and len(preset_tp) <= 8,
        f"категорий={len(preset_tp)}")

    h_empty = Harness(sp, np.zeros(0, dtype=np.int64))
    app_module.OverlayApp._refresh_targets(h_empty, snap)
    add("пустой фильтр: сообщение и пустой радар",
        "Нет отслеживаемых целей" in (h_empty.hud.targets or "")
        and (h_empty.hud.radar.scene or []) == [])

    # --- 3) отрисовка радара: фигура ближней цели и контур дальней у края ---
    fake_md = SimpleNamespace(
        map_bgr=np.full((400, 400, 3), 20, np.uint8),
        px_per_meter=mapdata.px_per_meter,
    )
    rw = RadarWidget(fake_md)
    rw.resize(288, 146)
    snap_r = SimpleNamespace(has_position=True, status="tracking", map_x=200.0, map_y=200.0)
    rw.update_scene(snap_r, [
        (0.0, -60.0, (0, 255, 0), 5),   # ближняя цель: зелёная звезда сверху
        (350.0, 0.0, (255, 0, 0), 2),   # дальняя: красный ромб, прижат к правому краю
    ])
    _flush_events(qt_app, 0.02)
    pm = rw.grab()
    gi = pm.toImage().convertToFormat(QImage.Format.Format_ARGB32)
    ptr = gi.constBits()
    ptr.setsize(gi.sizeInBytes())
    arr = np.frombuffer(ptr, np.uint8).reshape(gi.height(), gi.bytesPerLine() // 4, 4)
    red = (arr[..., 2] > 180) & (arr[..., 1] < 90) & (arr[..., 0] < 90) & (arr[..., 3] > 80)
    green = (arr[..., 1] > 180) & (arr[..., 2] < 90) & (arr[..., 0] < 90) & (arr[..., 3] > 80)
    ry, rx = np.nonzero(red)
    gy, gx = np.nonzero(green)
    w_r, h_r = gi.width(), gi.height()
    near_ok = (len(gx) > 0 and abs(float(gx.mean()) - w_r / 2.0) < 6.0
               and gy.mean() < h_r / 2.0 - 10.0)
    far_ok = (len(rx) > 0 and rx.mean() > w_r - 18.0 and abs(float(ry.mean()) - h_r / 2.0) < 8.0
              and not bool(red[int(round(h_r / 2.0)), int(round(w_r - 8.0))]))
    add("радар рисует фигуру ближней цели в нужном месте",
        near_ok, f"green=({gx.mean() if len(gx) else -1:.1f},{gy.mean() if len(gy) else -1:.1f})")
    add("дальняя цель прижата к краю радара и нарисована контуром",
        far_ok, f"red=({rx.mean() if len(rx) else -1:.1f},{ry.mean() if len(ry) else -1:.1f}) n={len(rx)}")
    rw.deleteLater()
    return _result(checks, "цели и фигуры")


def test_city_scale(mapdata):
    print("\n=== Городской масштаб миникарты и автоматический пересчёт ===")
    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))
        print(f"  {name:56s} {'OK' if good else 'FAIL'} {extra}")

    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)

    # синтетика: k резко уменьшился (вход в город), сервис должен сам перетюнить
    svc = TrackingService(copy.deepcopy(DEFAULT_SETTINGS), mapdata)
    svc.window = FakeWindow()
    svc.grabber = FakeGrabber()
    svc.ui = FakeUi()
    x, y = 2694.75, 1821.25  # Мондштадт
    svc.has_pos = True
    svc.map_x, svc.map_y = x, y
    svc._good_x, svc._good_y = x, y
    svc.filter.reset(x, y)
    svc.k = 0.33
    svc._last_track_t = 0.0
    svc.grabber.frame = render_minimap_frame(
        mapdata.map_bgr, x, y, 0.135, cone_angle=40.0, arrow_sprite=sprite, ui_icons=True
    )
    svc.ui.map_open = False
    for _ in range(3):
        svc._tick()
    s = svc.get_snapshot()
    err = math.hypot(s.map_x - x, s.map_y - y) * mapdata.meters_per_px
    good = (s.status == "tracking" and abs(s.k - 0.135) <= 0.025
            and err < 8.0 and "Масштаб" in s.notice)
    add("синтетика: k=0.33 -> 0.135 без открытия карты", good,
        f"k={s.k:.2f} status={s.status} err={err:.1f}м notice={s.notice!r}")

    # реальные дампы из городов (Ли Юэ и Мондштадт): k≈0.135, много иконок
    for name in ("diag_20261226_145318", "diag_20261226_145357"):
        fpath = os.path.join("data", "debug", name, "frame.png")
        rpath = os.path.join("data", "debug", name, "report.json")
        if not (os.path.exists(fpath) and os.path.exists(rpath)):
            print(f"  {name}: дамп не найден — проверка пропущена")
            continue
        with open(rpath, "r", encoding="utf-8") as f:
            snap = json.load(f)["snapshot"]
        px, py = float(snap["map_x"]), float(snap["map_y"])
        frame = cv2.imread(fpath, cv2.IMREAD_COLOR)
        svc = TrackingService(copy.deepcopy(DEFAULT_SETTINGS), mapdata)
        svc.window = FakeWindow()
        svc.grabber = FakeGrabber()
        svc.ui = FakeUi()
        svc.has_pos = True
        svc.map_x, svc.map_y = px, py
        svc._good_x, svc._good_y = px, py
        svc.filter.reset(px, py)
        svc.k = 0.18  # прежняя нижняя граница, на которой трекинг застревал
        svc._last_track_t = 0.0
        svc.grabber.frame = frame
        svc.ui.map_open = False
        for _ in range(3):
            svc._tick()
        s = svc.get_snapshot()
        pos_err = math.hypot(s.map_x - px, s.map_y - py)
        good = (s.status == "tracking" and 0.11 <= s.k <= 0.16
                and s.confidence >= 0.40 and pos_err <= 8.0
                and svc.filter.heading is not None)
        hd = math.degrees(svc.filter.heading) if svc.filter.heading is not None else 999.0
        add(f"реальный дамп {name}: масштаб города и иконки", good,
            f"k={s.k:.2f} status={s.status} conf={s.confidence:.2f} "
            f"pos_err={pos_err:.1f}px heading={hd:.0f}°")

    return _result(checks, "городской масштаб")


def test_icons_and_minimap(mapdata, calibrator):
    print("\n=== Значки слоёв, определение подземного режима, оверлей мини-карты ===")
    from types import SimpleNamespace

    from PyQt6.QtCore import Qt
    from map_overlay.ui.badges import level_badge_pixmap
    from map_overlay.ui.minimap_overlay import MinimapOverlay
    from map_overlay.vision.icon_state import UndergroundIconDetector

    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))

    # --- определение подземного слоя по игровым значкам ----------------------
    det = UndergroundIconDetector()
    blank = np.full((1080, 1920, 3), 60, dtype=np.uint8)
    add("обычный кадр без значков слоёв — не подземный",
        not det.detect(blank).underground)
    blue_path = os.path.join("data", "ui", "map_icons", "UI_MarkPoint_Sign_Inside02.png")
    dark_path = os.path.join("data", "ui", "map_icons", "UI_MarkPoint_Sign_Inside.png")
    blue_im = cv2.imread(blue_path, cv2.IMREAD_UNCHANGED)
    dark_im = cv2.imread(dark_path, cv2.IMREAD_UNCHANGED)
    add("PNG-значки слоёв из ресурсов игры загружаются",
        blue_im is not None and dark_im is not None
        and level_badge_pixmap(True) is not None
        and level_badge_pixmap(False) is not None
        and not level_badge_pixmap(True).isNull()
        and not level_badge_pixmap(False).isNull())

    def paste_badge(frame, im, cx, cy, size=20):
        if im is None:
            return
        im2 = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        a = im2[:, :, 3:4].astype(np.float32) / 255.0
        x0, y0 = int(cx - size // 2), int(cy - size // 2)
        roi = frame[y0:y0 + size, x0:x0 + size].astype(np.float32)
        frame[y0:y0 + size, x0:x0 + size] = (
            im2[:, :, :3].astype(np.float32) * a + roi * (1.0 - a)
        ).astype(np.uint8)

    frame_blue = blank.copy()
    paste_badge(frame_blue, blue_im, 600, 500)
    st_blue = det.detect(frame_blue)
    add("синий кружок слоёв у телепорта — подземный слой",
        st_blue.underground and st_blue.blue_badges >= 1,
        f"badges={st_blue.blue_badges} toggle={st_blue.toggle_active}")
    frame_dark = blank.copy()
    paste_badge(frame_dark, dark_im, 600, 500)
    add("тёмный кружок слоёв (другой уровень) не включает подземный режим",
        not det.detect(frame_dark).underground)
    frame_toggle = blank.copy()
    frame_toggle[480:620, 1830:1870] = (184, 154, 23)
    st_toggle = det.detect(frame_toggle)
    add("синяя кнопка слоёв у правого края — подземный слой",
        st_toggle.underground and st_toggle.toggle_active)

    # --- правая панель этажей: шаблоны + активная синяя кнопка --------------
    def paste_level_icon(frame, fname, cx, cy):
        path = os.path.join("data", "ui", "map_icons", fname)
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None or im.shape[2] < 4:
            return False
        th, tw = im.shape[:2]
        x0, y0 = int(cx - tw // 2), int(cy - th // 2)
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        roi = frame[y0:y0 + th, x0:x0 + tw].astype(np.float32)
        frame[y0:y0 + th, x0:x0 + tw] = (
            im[:, :, :3].astype(np.float32) * a + roi * (1.0 - a)
        ).astype(np.uint8)
        return True

    panel_frame = np.full((1080, 1920, 3), 60, dtype=np.uint8)
    ok_panel_icons = paste_level_icon(panel_frame, "UI_MapLevel_Region.png", 1842, 407)
    for py_ in (481, 542, 604):
        ok_panel_icons = paste_level_icon(
            panel_frame, "UI_MapLevel_Layers.png", 1842, py_) and ok_panel_icons
    ok_panel_icons = paste_level_icon(
        panel_frame, "UI_MapLevel_Active.png", 1842, 667) and ok_panel_icons
    st_panel = det.detect(panel_frame)
    from map_overlay.vision.icon_state import floor_for_panel_level
    add("правая панель этажей: шаблоны кнопок и активный (синий) этаж 4 из 4",
        ok_panel_icons and st_panel.levels_panel and st_panel.active_level == 4
        and st_panel.level_count == 4 and st_panel.underground
        and floor_for_panel_level(
            [SimpleNamespace(id=41), SimpleNamespace(id=107),
             SimpleNamespace(id=108), SimpleNamespace(id=109)], 4) == 109
        and floor_for_panel_level([SimpleNamespace(id=41)], 2) is None,
        f"panel={st_panel.levels_panel} active={st_panel.active_level}/"
        f"{st_panel.level_count}")
    panel_surface = np.full((1080, 1920, 3), 60, dtype=np.uint8)
    paste_level_icon(panel_surface, "UI_MapLevel_Region.png", 1842, 407)
    paste_level_icon(panel_surface, "UI_MapLevel_Layers.png", 1842, 481)
    paste_level_icon(panel_surface, "UI_MapLevel_Layers.png", 1842, 542)
    st_surface_panel = det.detect(panel_surface)
    add("панель без активной синей кнопки этажа — не подземный слой",
        st_surface_panel.levels_panel and st_surface_panel.active_level == 0
        and not st_surface_panel.underground,
        f"active={st_surface_panel.active_level}")

    # --- сервис: стрелка + значок -> underground_icon в снимке --------------
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings["calibration"]["map_stable_delay"] = 0.0
    settings["calibration"]["refresh_interval"] = 0.0
    settings["calibration"]["retry_interval"] = 0.0
    svc = TrackingService(settings, mapdata, calibrator=calibrator)
    svc.window = FakeWindow()
    svc.grabber = FakeGrabber()
    svc.ui = FakeUi()
    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)
    frame = render_fullmap(mapdata.map_bgr, (3574.75, 3051.25), 0.36)
    paste_arrow(frame, sprite, frame.shape[1] * 0.42, frame.shape[0] * 0.56,
                scale=1.0, angle=35.0)
    paste_badge(frame, blue_im, frame.shape[1] * 0.65, frame.shape[0] * 0.68, size=20)
    svc.grabber.frame = frame
    svc.ui.map_open = True
    for _ in range(4):
        svc._tick()
    s = svc.get_snapshot()
    add("сервис распознаёт подземный слой по значку и берёт позицию по стрелке",
        s.underground_icon and "стрелка игрока" in s.notice,
        f"ug_icon={s.underground_icon} notice={s.notice[:70]!r}")

    # --- подземный трекинг в игре: FloorMinimap + переключатели ---------------
    from map_overlay.underground import UndergroundData
    from map_overlay.vision.minimap import MinimapGeometry
    from map_overlay.vision.underground_localizer import FloorMinimap

    ud = UndergroundData("data")
    floor46 = ud.floor(46)
    geom_small = MinimapGeometry(cx=66.0, cy=66.0, radius=55.0)
    fm = FloorMinimap(mapdata, floor46, geom_small)
    lw, lh = fm.local_w, fm.local_h
    k_true = 0.25
    sw = 133
    lcx, lcy = lw * 0.5, lh * 0.5
    patch_w, patch_h = sw * k_true * fm.ratio_x, sw * k_true * fm.ratio_y
    x0, y0 = lcx - patch_w / 2.0, lcy - patch_h / 2.0
    mat = np.float32([[sw / patch_w, 0, -x0 * sw / patch_w],
                      [0, sw / patch_h, -y0 * sw / patch_h]])
    floor_frame = cv2.warpAffine(fm.map_bgr, mat, (sw, sw),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(22, 24, 28))
    tpl = fm.build_template(floor_frame, k_true)
    true_x, true_y = fm.local_to_world(lcx, lcy)
    mres = fm.match(true_x + 8.0, true_y - 6.0, tpl, 30)
    add("FloorMinimap локализует миникарту по подложке подземного этажа",
        tpl is not None and tpl.energy > 1.0 and mres is not None
        and abs(mres.x - true_x) < 1.0 and abs(mres.y - true_y) < 1.0
        and abs(mres.k - k_true) < 0.02 and mres.score > 0.8,
        f"err=({(mres.x - true_x) if mres else 0:.2f},"
        f"{(mres.y - true_y) if mres else 0:.2f}) score="
        f"{mres.score if mres else 0:.2f}")
    tuned = fm.tune_scale(floor_frame, true_x, true_y, 0.15, 0.35, 0.02, 0.5, search=8)
    add("подбор масштаба по подложке подземного этажа находит нужный k",
        tuned is not None and abs(tuned.k - k_true) < 0.03 and tuned.score > 0.75,
        f"k={tuned.k if tuned else 0:.2f} score={tuned.score if tuned else 0:.2f}")
    # Подбор из устаревшей позиции (смещение ~14 мировых px): метрика должна
    # считаться в мировых пикселях, иначе штраф за локальное смещение (×ratio)
    # выбирает неверный масштаб и трекинг «зависает».
    tuned_off = fm.tune_scale(floor_frame, true_x + 11.0, true_y - 9.0,
                              0.15, 0.35, 0.02, 0.5, search=16)
    off_err = (math.hypot(tuned_off.x - true_x, tuned_off.y - true_y)
               if tuned_off is not None else 1e9)
    add("подбор масштаба из смещённого предсказания находит верный масштаб и позицию",
        tuned_off is not None and abs(tuned_off.k - k_true) < 0.04
        and off_err < 2.5 and tuned_off.score > 0.6,
        f"k={tuned_off.k if tuned_off else 0:.2f} err={off_err:.2f} "
        f"score={tuned_off.score if tuned_off else 0:.2f}")

    # при закрытии карты, где был значок подземного слоя, сервис остаётся в пещере
    svc.ui.map_open = False
    svc.grabber.frame = np.full_like(frame, 60)
    svc._tick()
    s2 = svc.get_snapshot()
    add("после выхода с карты с подземным значком сервис остаётся в подземном режиме",
        s2.in_underground and s2.underground_tracking,
        f"in_ug={s2.in_underground} floor={s2.underground_floor_id}")
    svc.set_underground_floor(46)
    svc._tick()
    add("ручной выбор этажа включает подземный трекинг по его подложке",
        svc.get_snapshot().in_underground
        and svc._tracking_minimap().__class__ is FloorMinimap
        and svc._tracking_minimap().floor.id == 46)
    svc.set_underground_tracking(False)
    svc._tick()
    s3 = svc.get_snapshot()
    add("выключение отслеживания подземных карт возвращает наземный трекинг",
        not s3.underground_tracking and not s3.in_underground
        and svc._tracking_minimap().__class__ is not FloorMinimap)

    # --- HUD: кнопки «Экономный режим» и «Подземные карты в игре» -------------
    from map_overlay.ui.hud import HudWindow
    qt_app = _get_qt_app()

    # --- кнопки этажей и «↩» не должны накладываться -------------------------
    from PyQt6.QtWidgets import QWidget
    from map_overlay.ui.underground_bar import UndergroundBar
    host = QWidget()
    host.resize(1400, 800)
    hbar = UndergroundBar(host)
    hbar.resize(1400, 800)
    hbar.place(1400, 800)
    hbar.set_groups([(1, "Тестовая пещера")])
    hfloors = [(101, "1", "a"), (102, "B2", "b"),
               (103, "B3", "c"), (104, "B4", "d")]
    hbar.set_group(1, hfloors, 101)
    hbar.set_enabled_state(True)

    def _bar_buttons_ok(bar_obj):
        btns = list(bar_obj._floor_buttons.values()) + [bar_obj.btn_surface_compact]
        rects = [b.geometry() for b in btns]
        ys = [r.y() for r in rects]
        no_overlap = all(
            not rects[i].intersects(rects[j])
            for i in range(len(rects)) for j in range(i + 1, len(rects))
        )
        strip_g = bar_obj.strip.geometry()
        return (len(set(ys)) == len(ys) and no_overlap
                and strip_g.width() > 0 and strip_g.height() >= 40
                and all(r.width() > 0 and r.height() > 0 for r in rects))

    ok_bar_first = _bar_buttons_ok(hbar)
    hbar.set_group(1, hfloors, 104)
    _flush_events(qt_app, 0.02)
    ok_bar_regroup = _bar_buttons_ok(hbar)
    add("кнопки этажей и «↩» не накладываются при смене этажа (в т.ч. скрытом родителе)",
        ok_bar_first and ok_bar_regroup,
        f"strip={hbar.strip.geometry().width()}x{hbar.strip.geometry().height()}")
    host.deleteLater()
    _flush_events(qt_app, 0.02)

    class HudAppStub:
        def __init__(self):
            self.mapdata = SimpleNamespace(
                map_bgr=np.full((64, 64, 3), 30, np.uint8),
                px_per_meter=1.0,
            )
            self.settings = {"hotkeys": {}}
            self.economy_mode = False
            self.ug_tracking_enabled = True
            self.calls = []
            self.hud = None

        def toggle_map_window(self):
            pass

        def open_filters(self):
            pass

        def undo_last_collect(self):
            pass

        def save_diagnostics(self):
            pass

        def quit_app(self):
            pass

        def set_economy_mode(self, enabled):
            self.economy_mode = bool(enabled)
            self.calls.append(("economy", bool(enabled)))
            if self.hud is not None:
                self.hud.set_economy_mode(bool(enabled))
            return True

        def set_underground_tracking(self, enabled):
            self.ug_tracking_enabled = bool(enabled)
            self.calls.append(("ug_tracking", bool(enabled)))
            if self.hud is not None:
                self.hud.sync_mode_buttons()
            return True

    happ = HudAppStub()
    hud = HudWindow(happ)
    happ.hud = hud
    try:
        add("HUD: есть кнопки переключения «экономный/обычный» и «подземные карты»",
            hasattr(hud, "btn_economy") and hasattr(hud, "btn_ug_track")
            and hud.btn_economy.isCheckable() and hud.btn_ug_track.isCheckable()
            and hud.btn_economy.text() == "Экономный режим: выкл"
            and hud.btn_ug_track.text() == "Подземные карты в игре: вкл")
        hud.btn_economy.click()
        _flush_events(qt_app, 0.02)
        add("HUD: «экономный режим» скрывает радар и подсказки, уменьшает ширину",
            happ.economy_mode and hud.economy_mode and hud.radar_card.isHidden()
            and hud.keys_lbl.isHidden() and hud.width() == HudWindow.WIDTH_ECONOMY)
        hud.btn_economy.click()
        _flush_events(qt_app, 0.02)
        add("HUD: выключение экономного режима возвращает радар и обычный вид",
            not happ.economy_mode and not hud.radar_card.isHidden()
            and not hud.keys_lbl.isHidden() and hud.width() == HudWindow.WIDTH)
        hud.btn_ug_track.click()
        _flush_events(qt_app, 0.02)
        add("HUD: кнопка отключает/включает отслеживание подземных карт в игре",
            happ.ug_tracking_enabled is False
            and hud.btn_ug_track.text() == "Подземные карты в игре: выкл"
            and ("ug_tracking", False) in happ.calls)
        hud.btn_ug_track.click()
        _flush_events(qt_app, 0.02)
        add("HUD: повторное нажатие снова включает подземные карты",
            happ.ug_tracking_enabled is True
            and hud.btn_ug_track.text() == "Подземные карты в игре: вкл")
    finally:
        hud.hide()
        hud.deleteLater()
        _flush_events(qt_app, 0.02)

    # --- прозрачный click-through оверлей мини-карты -------------------------
    from map_overlay.points import PointDatabase
    pdb = PointDatabase(mapdata, "data")
    ug_idx = np.nonzero(getattr(pdb, "underground", np.zeros(len(pdb.ids), dtype=bool)))[0]
    tp_take = np.nonzero(pdb.label_ids == 3)[0]
    take = np.concatenate([ug_idx[:3], tp_take[:2]]) if len(tp_take) else ug_idx[:5]
    ctrl = SimpleNamespace(
        points_db=pdb,
        filtered_idx=np.asarray(take, dtype=np.int64),
        group_colors=[(255, 196, 61)],
        settings={"layout": {"target_height": 1080, "minimap_center": [167.0, 126.0],
                             "minimap_radius": 96.0}},
    )
    ov = MinimapOverlay(ctrl)
    snap = SimpleNamespace(
        window_left=10, window_top=20, window_width=400, window_height=300,
        has_position=True, map_open=False, status="tracking", confidence=0.85,
        map_x=float(pdb.px[take[0]]), map_y=float(pdb.py[take[0]]),
        k=0.25, underground_floor_id=int(pdb.floor_id[take[0]]) if pdb.floor_id[take[0]] else 0,
        in_underground=True, underground_name="Горная пещера: Уровень 4",
    )
    ok_sync = ov.sync_window(snap)
    g = ov.geometry()
    add("оверлей мини-карты позиционируется по клиентской области игры",
        ok_sync and (g.x(), g.y(), g.width(), g.height()) == (10, 20, 400, 300),
        f"{g.x()},{g.y()} {g.width()}x{g.height()}")
    add("оверлей мини-карты прозрачен для мыши и не забирает фокус",
        ov.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        and bool(ov.windowFlags() & Qt.WindowType.WindowTransparentForInput)
        and bool(ov.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus))
    add("оверлей мини-карты скрыт при открытой карте и без позиции",
        ov.should_show(snap)
        and not ov.should_show(SimpleNamespace(**{**snap.__dict__, "map_open": True}))
        and not ov.should_show(SimpleNamespace(**{**snap.__dict__, "has_position": False})))
    dx, dy = ov.project_marker(25.0, -50.0, 0.25, 1.0)
    add("проекция мировой метки на мини-карту масштабируется по k",
        abs(dx - 100.0) < 1e-6 and abs(dy + 200.0) < 1e-6, f"{dx:.1f},{dy:.1f}")
    ov.set_snapshot(snap)
    pix = ov.grab()
    add("оверлей мини-карты рисует метки без ошибок",
        not pix.isNull() and pix.width() == 400 and pix.height() == 300)
    badge_ok = ov.floor_badge_info(snap)
    badge_weak = ov.floor_badge_info(SimpleNamespace(**{**snap.__dict__, "status": "uncertain"}))
    badge_lost = ov.floor_badge_info(SimpleNamespace(**{**snap.__dict__, "status": "lost"}))
    badge_surface = ov.floor_badge_info(SimpleNamespace(
        **{**snap.__dict__, "in_underground": False, "underground_floor_id": 0}))
    add("оверлей мини-карты показывает текущий этаж и индикатор синхронизации",
        badge_ok is not None and "Уровень 4" in badge_ok["text"]
        and badge_ok["sync"] == "ok" and badge_weak["sync"] == "weak"
        and badge_lost["sync"] == "lost" and badge_surface is None,
        f"badge={badge_ok}")
    ov.deleteLater()
    return _result(checks, "значки и оверлей мини-карты")


def test_floor_map_calibration(mapdata, calibrator):
    print("\n=== Прямая привязка открытой карты по подложке этажа (SIFT) ===")
    from map_overlay.underground import UndergroundData
    from map_overlay.vision.underground_fullmap import FloorMapCalibrator
    from map_overlay.vision.underground_localizer import FloorMinimap

    checks = []

    def add(name, good, extra=""):
        checks.append((name, bool(good), extra))
        print(f"  {name:58s} {'OK' if good else 'FAIL'} {extra}")

    ud = UndergroundData("data")
    floor = ud.floor(108)
    im = cv2.imread(floor.image_path, cv2.IMREAD_UNCHANGED)
    h, w = im.shape[:2]
    s = 1.4
    nw, nh = int(round(w * s)), int(round(h * s))
    bgr = cv2.resize(im[:, :, :3], (nw, nh), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(im[:, :, 3], (nw, nh), interpolation=cv2.INTER_LINEAR)
    off = (400, 120)
    frame = np.full((720, 1280, 3), (42, 48, 52), np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(120):
        cv2.circle(frame, (int(rng.integers(0, 1280)), int(rng.integers(0, 720))),
                   int(rng.integers(5, 30)), (30, 36, 40), -1)
    roi = frame[off[1]:off[1] + nh, off[0]:off[0] + nw].astype(np.float32)
    a = alpha[:, :, None].astype(np.float32) / 255.0
    frame[off[1]:off[1] + nh, off[0]:off[0] + nw] = (
        bgr.astype(np.float32) * a + roi * (1.0 - a)
    ).astype(np.uint8)
    lx, ly = 118.0, 165.0
    sx, sy = lx * s + off[0], ly * s + off[1]
    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)
    paste_arrow(frame, sprite, sx, sy, scale=1.0, angle=20.0)

    gx = (mapdata.hoyolab_to_map(floor.rx, floor.ry)[0]
          - mapdata.hoyolab_to_map(floor.lx, floor.ly)[0]) / float(w)
    gy = (mapdata.hoyolab_to_map(floor.rx, floor.ry)[1]
          - mapdata.hoyolab_to_map(floor.lx, floor.ly)[1]) / float(h)
    bx0, by0 = mapdata.hoyolab_to_map(floor.lx, floor.ly)
    exp_x, exp_y = bx0 + lx * gx, by0 + ly * gy

    fc = FloorMapCalibrator(mapdata, data_dir="data", cache_dir="data/cache")
    # Подсказка — «чужой» этаж той же пещеры (109): должен выбраться именно 108.
    res = fc.locate(frame, preferred_floor_ids=[109], allow_global=False)
    add("SIFT по подложке этажа находит активный слой среди соседних этажей",
        res is not None and res.floor_id == 108 and res.ncc >= 0.5
        and res.inliers >= 20 and fc.last_stats.get("candidates", 0) >= 2,
        f"floor={None if res is None else res.floor_id} "
        f"inl={0 if res is None else res.inliers} "
        f"ncc={0.0 if res is None else res.ncc:.2f} "
        f"cand={fc.last_stats.get('candidates')}")
    err = 999.0
    if res is not None:
        ax, ay = res.cal.screen_to_map(sx, sy)
        err = math.hypot(ax - exp_x, ay - exp_y)
    add("калибровка этажа переводит экран в мировые координаты через bbox этажа",
        res is not None and err <= 2.0, f"err={err:.2f}px")

    # --- сервис: привязка открытой подземной карты без наземного SIFT ---------
    class FailCalibrator:
        last_stats = {"time": 0.0}

        def ensure_ready(self, wait=False, timeout=0.0):
            return True

        def locate(self, frame_bgr):
            raise AssertionError("В подземном режиме нельзя привязываться по наземной карте")

    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings["calibration"]["map_stable_delay"] = 0.0
    settings["calibration"]["refresh_interval"] = 0.0
    settings["calibration"]["retry_interval"] = 0.0
    svc = TrackingService(settings, mapdata, calibrator=FailCalibrator())
    svc.window = FakeWindow()
    svc.grabber = FakeGrabber()
    svc.ui = FakeUi()
    svc.grabber.frame = frame
    svc.ui.map_open = True
    svc.set_underground_floor(108)
    for _ in range(4):
        svc._tick()
    s = svc.get_snapshot()
    pos_err = math.hypot(s.map_x - exp_x, s.map_y - exp_y)
    add("открытая карта этажа привязывается по слою (не по наземной карте)",
        s.status == "map_open" and s.has_position and s.underground_floor_id == 108
        and s.in_underground and "этажу" in s.notice and pos_err <= 2.0,
        f"status={s.status} floor={s.underground_floor_id} err={pos_err:.2f}px "
        f"notice={s.notice[:48]!r}")
    exp_k = float(np.clip(res.cal.scale, svc.k_min, svc.k_max)) if res is not None else 0.0
    add("масштаб миникарты k берётся из преобразования открытой карты этажа",
        res is not None and abs(svc.k - exp_k) < 1e-3 and abs(s.k - exp_k) < 1e-3
        and not svc._k_tune_pending,
        f"k={svc.k:.3f} cal={exp_k:.3f}")
    svc.ui.map_open = False
    svc.grabber.frame = np.full_like(frame, 60)
    svc._tick()
    s2 = svc.get_snapshot()
    loc = svc._tracking_minimap()
    add("после закрытия карты трекинг миникарты идёт по подложке этого этажа",
        s2.in_underground and s2.underground_floor_id == 108
        and loc.__class__ is FloorMinimap and loc.floor.id == 108
        and not svc._k_tune_pending and abs(svc.k - exp_k) < 1e-3)
    svc.set_underground_tracking(False)
    svc._tick()
    add("выключение подземного трекинга возвращает наземную миникарту",
        svc._tracking_minimap().__class__ is not FloorMinimap)
    return _result(checks, "привязка по этажу")


def main():
    mapdata = MapData("data")
    ok1, n1 = test_arrow()
    ok2, n2 = test_ui(mapdata)
    ok3, n3 = test_storage()
    calibrator = FullMapCalibrator(mapdata.map_bgr, cache_dir="data/cache", fingerprint=mapdata.fingerprint())
    assert calibrator.ensure_ready(wait=True, timeout=180), f"индекс не готов: {calibrator.build_error}"
    ok4, n4 = test_service(mapdata, calibrator)
    ok5, n5 = test_real_frame(calibrator)
    ok6, n6 = test_dataset_integrity(mapdata)
    ok7, n7 = test_hotkeys()
    ok8, n8 = test_clean_data()
    ok9, n9 = test_ui_categories(mapdata)
    ok10, n10 = test_targets_and_shapes(mapdata)
    ok11, n11 = test_city_scale(mapdata)
    ok12, n12 = test_underground(mapdata)
    ok13, n13 = test_icons_and_minimap(mapdata, calibrator)
    ok14, n14 = test_floor_map_calibration(mapdata, calibrator)
    parts = (ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8, ok9, ok10, ok11, ok12, ok13, ok14)
    counts = (n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14)
    total_ok, total = sum(parts), sum(counts)
    print(f"\nИТОГ: {total_ok}/{total}")
    return 0 if total_ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
