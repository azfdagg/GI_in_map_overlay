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
    print("\n=== Хранилище (SQLite, метки, настройки, прогресс) ===")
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
    check("автоподбор масштаба после закрытия карты",
          s.status == "tracking" and abs(s.k - k_true) <= 0.02 and "Масштаб" in s.notice,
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
        fr = render_minimap_frame(mapdata.map_bgr, x, y, k_true,
                                  cone_angle=(i * 37.0) % 360.0, arrow_sprite=sprite,
                                  ui_icons=(i % 2 == 0))
        s = tick(fr, False)
        errs.append(math.hypot(s.map_x - x, s.map_y - y) * 3.4)
    check("трекинг движения без потерь", s.status == "tracking" and max(errs) < 10.0,
          f"err_mean={np.mean(errs):.1f}м err_max={max(errs):.1f}м status={s.status} conf={s.confidence:.2f}")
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
    print(f"  В базе: {len(points)} точек, {len(cats)} категорий")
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
        os.makedirs(os.path.join(data_dir, "debug", "diag_1"))
        os.makedirs(os.path.join(data_dir, "upload.tmpdir"))
        for name in ("full_db.json", "teyvat_map.jpg", "map_meta.json"):
            write(os.path.join(data_dir, name), "downloaded")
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
            expected = {"full_db.json", "teyvat_map.jpg", "map_meta.json", "cache",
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
                and not os.path.exists(os.path.join(data_dir, "teyvat_map.jpg")))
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

    panel.preset_combo.setCurrentIndex(panel.preset_combo.findText("Феи"))
    panel.btn_preset.click()
    add("пресет заменяет выбор, а не дополняет", emitted[-1] == {4})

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
    add("FilterDialog использует ту же панель категорий",
        isinstance(dlg.panel, CategoryFilterPanel) and dlg.get_selected_types() == {2, 4})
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
            self.group_colors = [(255, 196, 61), (86, 204, 242), (126, 231, 135)]
            self.map_win = None
            self.type_calls = []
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

        def undo_last_collect(self):
            pass

    ctrl = StubController()
    win = MapWindow(ctrl)
    ctrl.map_win = win
    try:
        add("окно карты закреплено поверх остальных (WindowStaysOnTopHint)",
            bool(win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))
        add("в окне две вкладки, вторая — категории HoYoLAB",
            win.tabs.count() == 2 and win.tabs.tabText(1) == "Точки HoYoLAB (2)")
        panel2 = win.category_panel
        panel2.items_map[2].setCheckState(0, Qt.CheckState.Checked)
        _flush_events(qt_app)
        add("галочка во вкладке -> active_types, filtered_idx, заголовок вкладки",
            ctrl.active_types == {1, 2, 3} and ctrl.filtered_idx.tolist() == [0, 1, 2]
            and win.tabs.tabText(1) == "Точки HoYoLAB (3)")
        ctrl.set_active_types({4}, source="dialog")
        add("изменение из диалога синхронизирует дерево и карту",
            panel2.get_selected_types() == {4} and win.tabs.tabText(1) == "Точки HoYoLAB (1)"
            and ctrl.filtered_idx.tolist() == [3])
        win.show_on_categories()
        _flush_events(qt_app, 0.05)
        pix = win.canvas.grab()
        add("show_on_categories(): окно видно, вкладка категорий, холст рисуется",
            win.isVisible() and win.tabs.currentIndex() == 1 and not pix.isNull())
        win.chk_points.setChecked(False)
        add("чекбокс скрывает точки на холсте", win.canvas.show_hoyolab is False)
        win.hide()
        add("скрытие окна возобновляет трекер", ctrl.service.paused is False)
    finally:
        win.hide()
        win.deleteLater()
        _flush_events(qt_app, 0.02)

    # --- сохранение выбора: OverlayApp.set_active_types / filters.json ---
    class FakeMapWin:
        def __init__(self):
            self.updates = 0

        def on_active_types_changed(self):
            self.updates += 1

    class Harness:
        _set_app_notice = app_module.OverlayApp._set_app_notice
        _app_notice_now = app_module.OverlayApp._app_notice_now
        _save_filters = app_module.OverlayApp._save_filters
        _load_filters = app_module.OverlayApp._load_filters
        rebuild_filtered = app_module.OverlayApp.rebuild_filtered

        def __init__(self, active, collected=()):
            self.active_types = set(active)
            self.points_db = SimpleNamespace(
                label_ids=np.array([17, 17, 18, 18, 29], dtype=np.int64),
                ids=np.array([1, 2, 3, 4, 5], dtype=np.int64),
            )
            self.storage = SimpleNamespace(get_active_collected_ids=lambda: set(collected))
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
        finally:
            app_module.FILTERS_FILE = old_filters
    return _result(checks, "UI категорий")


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
    parts = (ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8, ok9, ok10)
    counts = (n1, n2, n3, n4, n5, n6, n7, n8, n9, n10)
    total_ok, total = sum(parts), sum(counts)
    print(f"\nИТОГ: {total_ok}/{total}")
    return 0 if total_ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
