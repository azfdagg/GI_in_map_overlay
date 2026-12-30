"""Синтетические тесты ядра без запущенной игры.

Проверяют геометрию и математику:
  * привязку «открытой карты» (SIFT + RANSAC) на кадрах, отрендеренных из эталона
    с произвольным центром и зумом;
  * поиск стрелки игрока;
  * подбор масштаба миникарты и трекинг по траектории с шумом, конусом обзора
    и стрелкой поверх рельефа.

Запуск:  .venv\\Scripts\\python.exe tests\\test_core.py
"""

import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from map_overlay.filter import PlayerFilter  # noqa: E402
from map_overlay.mapdata import MapData  # noqa: E402
from map_overlay.vision.arrow import ArrowDetector  # noqa: E402
from map_overlay.vision.fullmap import FullMapCalibrator  # noqa: E402
from map_overlay.vision.minimap import MinimapGeometry, MinimapLocalizer  # noqa: E402

W, H = 1920, 1080
# Та же геометрия миникарты, что и в DEFAULT_SETTINGS (config.py): реальный кадр 1920x1080.
GEOM = MinimapGeometry(cx=167.0, cy=126.0, radius=96.0, ring_inner=0.28, ring_outer=0.90)


def render_fullmap(map_bgr, center_map, scale, frame_w=W, frame_h=H):
    """Кадр «открытой карты»: центр карты center_map в центре экрана, scale = map px на screen px."""
    m = np.array([[1.0 / scale, 0.0, frame_w / 2.0 - center_map[0] / scale],
                  [0.0, 1.0 / scale, frame_h / 2.0 - center_map[1] / scale]], dtype=np.float64)
    return cv2.warpAffine(map_bgr, m, (frame_w, frame_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def paste_arrow(frame, arrow_sprite, cx, cy, scale=1.0, angle=35.0):
    sprite = arrow_sprite
    hsv = cv2.cvtColor(sprite, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, np.array([82, 120, 150]), np.array([112, 255, 255]))
    ys, xs = np.where(cyan > 0)
    crop = sprite[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mask = cyan[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ch, cw = crop.shape[:2]
    nh, nw = max(4, int(ch * scale)), max(4, int(cw * scale))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    # рисуем в квадрат 120x120 с запасом для поворота
    canvas = np.zeros((120, 120, 3), np.uint8)
    mcanvas = np.zeros((120, 120), np.uint8)
    y0, x0 = (120 - nh) // 2, (120 - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = crop
    mcanvas[y0:y0 + nh, x0:x0 + nw] = mask
    m = cv2.getRotationMatrix2D((60, 60), angle, 1.0)
    canvas = cv2.warpAffine(canvas, m, (120, 120), flags=cv2.INTER_LINEAR)
    mcanvas = cv2.warpAffine(mcanvas, m, (120, 120), flags=cv2.INTER_NEAREST)
    # белая обводка
    outline = cv2.dilate(mcanvas, np.ones((3, 3), np.uint8), iterations=1) > 0
    y0, x0 = int(round(cy)) - 60, int(round(cx)) - 60
    roi = frame[y0:y0 + 120, x0:x0 + 120]
    roi[outline] = (245, 245, 245)
    roi[mcanvas > 0] = canvas[mcanvas > 0]
    # возвращаем фактический центр (после поворота стрелка смещена — это неважно для теста формы)


def render_minimap_frame(map_bgr, px, py, k, cone_angle=40.0, cone_half_deg=38.0,
                         arrow_sprite=None, arrow_angle=None, ui_icons=False,
                         arrow_paste_angle=None):
    """Синтетический кадр 1920x1080, где в области миникарты показана карта вокруг (px, py).

    arrow_paste_angle — угол поворота спрайта для cv2.getRotationMatrix2D
    (если задан, используется вместо старой формулы от arrow_angle).
    """
    frame = np.full((H, W, 3), (96, 110, 78), np.uint8)  # условный «фон игры»
    g = GEOM
    R = g.radius
    side = int(math.ceil(R * 2)) + 2
    c = (side - 1) / 2.0
    # экранная точка патча (u, v) соответствует точке карты (px + (u-c)*k, py + (v-c)*k)
    mat = np.array([[1.0 / k, 0.0, c - px / k],
                    [0.0, 1.0 / k, c - py / k]], dtype=np.float64)
    screen = cv2.warpAffine(map_bgr, mat, (side, side), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
    rr = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    circle = rr <= R
    x0 = int(round(g.cx)) - side // 2
    y0 = int(round(g.cy)) - side // 2
    roi = frame[y0:y0 + side, x0:x0 + side]
    roi[circle] = screen[circle]

    # полупрозрачный белый конус обзора (от внутренней части до края)
    if cone_angle is not None:
        ang = math.radians(cone_angle)
        half = math.radians(cone_half_deg)
        cone = np.zeros((side, side), np.uint8)
        pts = []
        r0 = R * 0.10
        for a in (ang - half, ang + half):
            pts.append([c + r0 * math.cos(a), c + r0 * math.sin(a)])
        for t in np.linspace(ang + half, ang - half, 24):
            pts.append([c + R * 0.97 * math.cos(t), c + R * 0.97 * math.sin(t)])
        cv2.fillPoly(cone, [np.array(pts, np.int32)], 1)
        cone = (cone > 0) & circle
        roi[cone] = (0.80 * roi[cone].astype(np.float32) + 0.20 * 255.0).astype(np.uint8)

    # стрелка игрока в центре
    if arrow_sprite is not None:
        if arrow_paste_angle is not None:
            paste_arrow(frame, arrow_sprite, g.cx, g.cy, scale=0.85, angle=arrow_paste_angle)
        else:
            if arrow_angle is None:
                arrow_angle = cone_angle if cone_angle is not None else 0.0
            paste_arrow(frame, arrow_sprite, g.cx, g.cy, scale=0.85, angle=-arrow_angle + 20.0)

    # пара синтетических UI-иконок на миникарте
    if ui_icons:
        cv2.circle(frame, (int(g.cx - R * 0.45), int(g.cy - R * 0.35)), 7, (250, 250, 250), -1)
        cv2.circle(frame, (int(g.cx + R * 0.40), int(g.cy + R * 0.42)), 6, (40, 230, 245), -1)
    return frame


def test_fullmap(mapdata, calibrator, arrow_detector):
    rng = np.random.default_rng(7)
    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)
    cases = [
        (2600, 2800, 0.22, None),
        (1500, 1900, 0.36, False),
        (3100, 2500, 0.55, True),
        (2300, 3100, 1.10, True),
        (4100, 3300, 1.8, False),
    ]
    print("\n=== Привязка по открытой карте (синтетика) ===")
    ok = 0
    for i, (mx, my, scale, with_arrow) in enumerate(cases):
        frame = render_fullmap(mapdata.map_bgr, (mx, my), scale)
        # немного «UI-шума»: тёмные плашки по краям, как элементы интерфейса карты
        cv2.rectangle(frame, (0, 0), (W, 60), (28, 34, 44), -1)
        cv2.rectangle(frame, (W - 90, 80), (W, 360), (28, 34, 44), -1)
        arrow_xy = None
        if with_arrow is not None:
            arrow_xy = (W / 2 + rng.integers(-260, 260), H / 2 + rng.integers(-160, 160))
            paste_arrow(frame, sprite, arrow_xy[0], arrow_xy[1], scale=1.0, angle=i * 53.0)
        t0 = time.perf_counter()
        res = calibrator.locate(frame)
        dt = time.perf_counter() - t0
        if res is None:
            print(f"  [{i}] FAIL: не найдено (scale={scale}) за {dt:.2f}s")
            continue
        ex, ey = res.screen_to_map(W / 2, H / 2)
        err = math.hypot(ex - mx, ey - my) * 3.4
        found_arrow = arrow_detector.find_arrow(frame) if with_arrow is not None else None
        arrow_ok = ""
        if with_arrow is True:
            if found_arrow is None:
                arrow_ok = "СТРЕЛКА НЕ НАЙДЕНА"
            else:
                ferr = math.hypot(found_arrow[0] - arrow_xy[0], found_arrow[1] - arrow_xy[1]) * (1 / scale) * 3.4
                arrow_ok = f"стрелка: ошибка {ferr:.1f} м"
                if ferr > 40:
                    arrow_ok += " (плохо)"
        elif with_arrow is False:
            arrow_ok = f"стрелка (ожидалась ложная): {'найдена' if found_arrow else 'нет'}"
        good = (err < 10.0 and res.scale > 0 and abs(res.scale - scale) / scale < 0.01
                and (with_arrow is not True or (found_arrow is not None
                     and math.hypot(found_arrow[0] - arrow_xy[0], found_arrow[1] - arrow_xy[1]) * (1 / scale) * 3.4 < 40)))
        ok += int(bool(good))
        print(f"  [{i}] scale={scale:.2f} -> найдено scale={res.scale:.3f} inl={res.inliers}/{res.matches} "
              f"lvl={res.level} angle={res.angle_deg:.2f}° err_center={err:.2f} м {arrow_ok} "
              f"t={dt:.2f}s {'OK' if good else 'FAIL'}")
    return ok, len(cases)


def test_minimap(mapdata, sprite, regions, ks=(0.25, 0.33, 0.42)):
    print("\n=== Миникарта: подбор масштаба и трекинг (синтетика) ===")
    loc = MinimapLocalizer(mapdata.map_bgr, GEOM, weights=(0.50, 0.25, 0.25))
    min_energy = 2.6
    total_ok = 0
    total = 0
    for region_name, (sx, sy, has_details) in regions.items():
        for k in ks:
            true_x, true_y = float(sx), float(sy)
            # 1) автотюн масштаба по кадру при известной позиции (с небольшим сдвигом позиции)
            frame = render_minimap_frame(mapdata.map_bgr, true_x, true_y, k, cone_angle=40.0, arrow_sprite=sprite)
            pred = (true_x + 0.7, true_y - 0.5)
            res = loc.tune_scale(frame, pred[0], pred[1], 0.16, 0.60, 0.02, min_energy, search=3)
            if not has_details:
                # открытая вода: однотонный шаблон не должен давать ложную привязку
                ok = res is None
                total_ok += int(ok)
                total += 1
                print(f"  {region_name:10s} k={k:.2f}: вода -> tune={'отклонён (ок)' if res is None else f'ЛОЖНО {res.k:.2f} score={res.score:.2f}'}")
                continue
            if res is None:
                print(f"  {region_name} k={k:.2f}: tune FAIL (нет шаблона)")
                total += 1
                continue
            # 2) траектория: движение 8 м/с по направлению + смена направления, 12 секунд на 6 Гц
            flt = PlayerFilter(q=5.0, r=0.55, max_speed=8.5)
            flt.reset(res.x, res.y)
            dt = 1.0 / 6.0
            speed_px = 8.0 / mapdata.meters_per_px  # map px / s
            angle = 0.5
            errs, steps, accepted, misses = [], 0, 0, 0
            cur_true = [true_x, true_y]
            cur_est = [res.x, res.y]
            for step in range(72):
                # меняем направление каждые 3 секунды
                if step > 0 and step % 18 == 0:
                    angle += 1.3
                cur_true[0] += speed_px * dt * math.cos(angle)
                cur_true[1] += speed_px * dt * math.sin(angle)
                cone_angle = (step * 17) % 360
                fr = render_minimap_frame(mapdata.map_bgr, cur_true[0], cur_true[1], k, cone_angle=cone_angle,
                                          arrow_sprite=sprite, ui_icons=(step % 3 == 0))
                pred_xy = flt.predict(dt)
                search = 6 if misses == 0 else 12
                best = None
                for kk in (k * 0.95, k, k * 1.05):
                    tpl = loc.build_template(fr, kk)
                    if tpl is None or tpl.energy < min_energy:
                        continue
                    m = loc.match(pred_xy[0], pred_xy[1], tpl, search)
                    if m is not None and (best is None or m.metric > best.metric):
                        best = m
                if best is not None and best.score >= 0.40:
                    r_px = math.sqrt(0.55) * (1.0 + 2.5 * (1.0 - min(max(best.score, 0.0), 1.0)))
                    _, _, d2 = flt.innovation(best.x, best.y, r_px)
                    if d2 <= 13.8:
                        flt.update(best.x, best.y, r_px)
                        misses = 0
                        accepted += 1
                    else:
                        misses += 1
                else:
                    misses += 1
                est = flt.position
                errs.append(math.hypot(est[0] - cur_true[0], est[1] - cur_true[1]) * mapdata.meters_per_px)
                # шум между соседними оценками (дрожание), в метрах
                if steps > 0:
                    steps += 0
                steps += 1
            errs = np.array(errs)
            # дрожание: среднее изменение оценки за шаг относительно истинного движения
            ok = (abs(res.k - k) < 0.025 and res.score > 0.45 and errs.mean() < 6.0 and errs.max() < 15.0 and misses == 0)
            total_ok += int(ok)
            total += 1
            print(f"  {region_name:10s} k_true={k:.2f} -> k_tune={res.k:.2f} score={res.score:.2f} "
                  f"off={res.offset:.2f}px | track: err_mean={errs.mean():.1f}м err_max={errs.max():.1f}м "
                  f"acc={accepted}/72 miss_end={misses} {'OK' if ok else 'FAIL'}")
    print(f"  Итого миникарта: {total_ok}/{total}")
    return total_ok, total


def main():
    mapdata = MapData("data")
    print(f"Карта {mapdata.map_w}x{mapdata.map_h}, {mapdata.meters_per_px:.2f} м/px")
    t0 = time.time()
    calibrator = FullMapCalibrator(mapdata.map_bgr, cache_dir="data/cache", fingerprint=mapdata.fingerprint())
    print("Жду индекс эталона (первый запуск ~10-15 с, потом из кэша)...")
    assert calibrator.ensure_ready(wait=True, timeout=180), f"индекс не построен: {calibrator.build_error}"
    print(f"Индекс готов за {time.time() - t0:.1f} с")
    arrow_detector = ArrowDetector("data/icon_arrow.png")
    sprite = cv2.imread("data/icon_arrow.png", cv2.IMREAD_COLOR)

    ok1, n1 = test_fullmap(mapdata, calibrator, arrow_detector)
    # выбираем интересные участки: леса/горы/город/вода
    # участки с разным рельефом; последний флаг — есть ли на карте детали рельефа
    # Координаты — в пикселях актуальной эталонной карты 5404x4752
    # (origin 16583/9531; прежние пиксели старой карты + (1014.75, 531.25)).
    regions = {
        "Мондштадт": (2694.75, 1821.25, True),
        "Ли Юэ": (3574.75, 3051.25, True),
        "Сумеру": (3334.75, 2831.25, True),
        "Драконий хр.": (4174.75, 2651.25, True),
        "Пустыня": (2734.75, 3331.25, True),
        "Остров": (5039.75, 3606.25, True),
        "Вода": (4614.75, 3571.25, False),
        "Море": (4334.75, 3351.25, False),
    }
    ok2, n2 = test_minimap(mapdata, sprite, regions)
    print(f"\nИТОГ: fullmap {ok1}/{n1}, minimap {ok2}/{n2}")
    return 0 if (ok1 == n1 and ok2 == n2) else 1


if __name__ == "__main__":
    sys.exit(main())
