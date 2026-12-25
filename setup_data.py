"""Загрузка данных карты с актуальных эндпоинтов интерактивной карты HoYoLAB.

Актуальные эндпоинты (используются сайтом
https://act.hoyolab.com/ys/app/interactive-map/index.html?lang=ru-ru#/map/2):
  * база категорий и точек:
      https://sg-public-api-static.hoyolab.com/common/map_user/ys_obc
        /v2/map/label/tree?map_id=2&app_sn=ys_obc&lang=ru-ru
        /v3/map/point/list?map_id=2&app_sn=ys_obc&lang=ru-ru
  * описание карты v3 (/v3/map/info): detail_v2 с map_version, origin, total_size,
    padding, original_map_size, min_zoom/max_zoom;
  * тайлы карты (zoom = -2 -> масштаб 0.25):
      https://act-webstatic.hoyoverse.com/map_manage/map/{map_id}/{map_version}/
        {x}_{y}_{N|P}{abs(zoom)}.{webp|png}
    (отдельного сегмента /{zoom}/ в пути нет: zoom закодирован в суффиксе
    N2/P2 имени файла; N — отрицательный zoom, P — неотрицательный; сайт берёт
    webp, если браузер его поддерживает, иначе png).

Скрипт создаёт/обновляет три файла:
  * data/full_db.json    — категории и координаты точек (x_pos/y_pos -> x/y);
  * data/teyvat_map.jpg  — эталонная карта (видимая область карты без полей padding);
  * data/map_meta.json   — origin/scale/размеры для перевода координат HoYoLAB в пиксели.

Индекс SIFT-признаков эталона для привязки открытой карты строится автоматически
при первом запуске приложения и кэшируется в data/cache/ (для новой карты — новый кэш).

Запуск:
    .venv\\Scripts\\python.exe setup_data.py          # докачать отсутствующее/повреждённое
    .venv\\Scripts\\python.exe setup_data.py --force  # перекачать точки и карту заново

Полностью удалить скачанные/временные файлы перед обновлением помогает clean_data.py.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import cv2
import requests
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
DB_PATH = os.path.join(DATA_DIR, "full_db.json")
MAP_PATH = os.path.join(DATA_DIR, "teyvat_map.jpg")
META_PATH = os.path.join(DATA_DIR, "map_meta.json")

# Текущий API интерактивной карты (старые пути hoyolab.com/label/tree и т.п. больше не работают).
API_BASE = "https://sg-public-api-static.hoyolab.com/common/map_user/ys_obc"
TILE_BASE = "https://act-webstatic.hoyoverse.com/map_manage/map/"
SITE_ORIGIN = "https://act.hoyolab.com"
REFERER = f"{SITE_ORIGIN}/ys/app/interactive-map/index.html?lang=ru-ru"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Origin": SITE_ORIGIN,
    "Referer": REFERER,
}
MAP_ID, APP_SN, LANG = 2, "ys_obc", "ru-ru"
# Масштаб эталонной карты: 1 пиксель карты = 4 официальных пикселя HoYoLAB (zoom -2).
MAP_SCALE = 0.25
TILE_SIZE = 256
TILE_WORKERS = 16
TILE_RETRIES = 3


def _clean_number(value: float):
    """Целые числа пишем как int, чтобы map_meta.json оставался читаемым."""
    if abs(value - round(value)) < 1e-6:
        return int(round(value))
    return round(float(value), 6)


def _get_json(url: str, params: dict, timeout: float = 30.0, retries: int = 3) -> dict:
    last_exc = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise RuntimeError(f"Неожиданный ответ сервера: {url}")
            if data.get("retcode", 0) != 0:
                raise RuntimeError(
                    f"Сервер вернул ошибку {data.get('retcode')}: {data.get('message')} ({url})"
                )
            return data
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Не удалось получить {url}: {last_exc}")


def _collect_categories(node: dict, group: str, out: dict):
    cid = str(node.get("id", "")).strip()
    if cid and cid != "0":
        name = (node.get("name") or "").strip()
        # У новых меток HoYoLAB иногда пустое имя до перевода — не теряем категорию и её точки.
        out[cid] = {"name": name or f"Категория {cid}", "group": group}
    for child in node.get("children") or []:
        if isinstance(child, dict):
            _collect_categories(child, group, out)


def download_database(db_path: str = DB_PATH):
    print("[setup 1/2] Скачиваю базу категорий и меток HoYoLAB...")
    params = {"map_id": MAP_ID, "app_sn": APP_SN, "lang": LANG}
    tree_resp = _get_json(f"{API_BASE}/v2/map/label/tree", params, timeout=60)
    categories = {}
    for group in tree_resp.get("data", {}).get("tree", []) or []:
        gname = (group.get("name") or "Прочее").strip() or "Прочее"
        for child in group.get("children") or []:
            if isinstance(child, dict):
                _collect_categories(child, gname, categories)
    if not categories:
        raise RuntimeError("HoYoLAB не вернул список категорий")

    pts_resp = _get_json(f"{API_BASE}/v3/map/point/list", params, timeout=120)
    raw_points = pts_resp.get("data", {}).get("point_list", []) or []
    points = []
    unknown_labels = {}
    bad_coords = 0
    for p in raw_points:
        label = str(p.get("label_id", ""))
        cat = categories.get(label)
        if cat is None:
            unknown_labels[label] = unknown_labels.get(label, 0) + 1
            continue
        try:
            x, y = float(p["x_pos"]), float(p["y_pos"])
        except (KeyError, TypeError, ValueError):
            bad_coords += 1
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            bad_coords += 1
            continue
        points.append({
            "id": int(p["id"]),
            "label_id": int(label),
            "name": cat["name"],
            "group": cat["group"],
            "x": x,
            "y": y,
        })
    if not points:
        raise RuntimeError("HoYoLAB не вернул точки карты")
    if unknown_labels:
        total_unknown = sum(unknown_labels.values())
        print(f"[setup] Внимание: пропущено {total_unknown} точек с неизвестными категориями "
              f"(label_id: {', '.join(sorted(unknown_labels))})")
    if bad_coords:
        print(f"[setup] Внимание: пропущено {bad_coords} точек с некорректными координатами")

    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    tmp_path = db_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump({"categories": categories, "points": points}, f, ensure_ascii=False)
    os.replace(tmp_path, db_path)
    print(f"[setup] База сохранена: {len(points)} точек, {len(categories)} категорий")


def _parse_detail_v2(info: dict) -> dict:
    detail_v2 = info.get("detail_v2")
    if isinstance(detail_v2, str):
        detail_v2 = json.loads(detail_v2)
    if not isinstance(detail_v2, dict):
        raise RuntimeError("В ответе /v3/map/info нет detail_v2 — формат API изменился")
    for key in ("map_version", "origin", "total_size", "padding"):
        if key not in detail_v2:
            raise RuntimeError(f"В detail_v2 нет поля {key!r} — формат API изменился")
    return detail_v2


def _tile_suffix(zoom: int) -> str:
    # Как на сайте: отрицательные zoom кодируются буквой N, неотрицательные — P.
    return ("N" + str(abs(zoom))) if zoom < 0 else ("P" + str(zoom))


def _fetch_tile(args):
    map_id, map_version, zoom, tx, ty = args
    suffix = _tile_suffix(zoom)
    for ext in ("webp", "png"):
        # В пути нет отдельного сегмента zoom: он закодирован в суффиксе N2/P2 имени файла.
        url = f"{TILE_BASE}{map_id}/{map_version}/{tx}_{ty}_{suffix}.{ext}"
        for attempt in range(TILE_RETRIES):
            try:
                resp = requests.get(url, headers=HEADERS, timeout=20)
                if resp.status_code == 404:
                    break
                resp.raise_for_status()
                if not resp.headers.get("content-type", "").startswith("image"):
                    break
                img = Image.open(BytesIO(resp.content)).convert("RGB")
                if img.size != (TILE_SIZE, TILE_SIZE):
                    img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
                return tx, ty, img, resp.content[:0]
            except Exception:
                if attempt + 1 < TILE_RETRIES:
                    time.sleep(0.3 * (attempt + 1))
    return tx, ty, None, None


def download_map(map_path: str = MAP_PATH, meta_path: str = META_PATH):
    print("[setup 2/2] Скачиваю и склеиваю эталонную карту Тейвата...")
    params = {"map_id": MAP_ID, "app_sn": APP_SN, "lang": LANG}
    info_resp = _get_json(f"{API_BASE}/v3/map/info", params, timeout=30)
    info = info_resp.get("data", {}).get("info", {}) or {}
    detail = _parse_detail_v2(info)
    map_version = str(detail["map_version"])
    origin_x, origin_y = (int(v) for v in detail["origin"])
    total_w, total_h = (int(v) for v in detail["total_size"])
    pad_x, pad_y = (int(v) for v in detail["padding"])

    zoom = int(round(math.log2(MAP_SCALE)))
    if abs(2.0 ** zoom - MAP_SCALE) > 1e-9:
        raise RuntimeError(f"MAP_SCALE={MAP_SCALE} должен быть степенью двойки")
    # Сколько пикселей мира HoYoLAB (при zoom=0) покрывает один тайл на выбранном zoom.
    span = TILE_SIZE / (2.0 ** zoom)

    # Видимая (рабочая) область карты без тёмных полей padding.
    x0, y0 = float(pad_x), float(pad_y)
    x1, y1 = float(total_w - pad_x), float(total_h - pad_y)
    if x1 <= x0 or y1 <= y0:
        raise RuntimeError("Некорректные padding/total_size в detail_v2")
    out_w = int(round((x1 - x0) * MAP_SCALE))
    out_h = int(round((y1 - y0) * MAP_SCALE))

    tx0 = int(math.floor(x0 / span))
    tx1 = int(math.floor((x1 - 1e-6) / span))
    ty0 = int(math.floor(y0 / span))
    ty1 = int(math.floor((y1 - 1e-6) / span))
    tasks = [
        (MAP_ID, map_version, zoom, tx, ty)
        for ty in range(ty0, ty1 + 1)
        for tx in range(tx0, tx1 + 1)
    ]
    print(f"[setup] Карта {total_w}x{total_h}, версия {map_version}, тайлов: {len(tasks)}")

    canvas = Image.new(
        "RGB", ((tx1 - tx0 + 1) * TILE_SIZE, (ty1 - ty0 + 1) * TILE_SIZE), (18, 22, 30)
    )
    missing = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=TILE_WORKERS) as pool:
        for tx, ty, img, _ in pool.map(_fetch_tile, tasks):
            if img is None:
                missing += 1
                continue
            canvas.paste(img, ((tx - tx0) * TILE_SIZE, (ty - ty0) * TILE_SIZE))
    if missing == len(tasks):
        raise RuntimeError("Не удалось загрузить ни одного тайла карты")
    if missing:
        print(f"[setup] Внимание: не загружено тайлов: {missing} из {len(tasks)} "
              f"(на их месте останется тёмный фон)")

    # Пиксель склеенного холста = (world + origin) * MAP_SCALE - tx0 * 256.
    # Обрезаем холст до рабочей области; начало координат обрезанной карты:
    crop_left = int(math.floor(x0 * MAP_SCALE - tx0 * TILE_SIZE + 1e-9))
    crop_top = int(math.floor(y0 * MAP_SCALE - ty0 * TILE_SIZE + 1e-9))
    crop_box = (crop_left, crop_top, crop_left + out_w, crop_top + out_h)
    cropped = canvas.crop(crop_box)

    # map_px = (world + origin) * MAP_SCALE - (tx0*256 + crop_left)
    #        = (world + origin_new) * MAP_SCALE
    origin_new_x = origin_x - (tx0 * TILE_SIZE + crop_left) / MAP_SCALE
    origin_new_y = origin_y - (ty0 * TILE_SIZE + crop_top) / MAP_SCALE
    meta = {
        "origin_x": _clean_number(origin_new_x),
        "origin_y": _clean_number(origin_new_y),
        "scale": MAP_SCALE,
        "total_w": _clean_number(out_w / MAP_SCALE),
        "total_h": _clean_number(out_h / MAP_SCALE),
    }

    os.makedirs(os.path.dirname(map_path) or ".", exist_ok=True)
    tmp_map = map_path + ".tmp.jpg"
    cropped.save(tmp_map, quality=92)
    os.replace(tmp_map, map_path)
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp_meta, meta_path)
    print(f"[setup] Карта сохранена: {cropped.size[0]}x{cropped.size[1]} "
          f"(за {time.time() - t0:.1f} с), origin=({meta['origin_x']}, {meta['origin_y']}), "
          f"scale={meta['scale']}")


def _db_ok(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return bool(data.get("categories")) and bool(data.get("points"))
    except Exception:
        return False


def _map_ok(map_path: str, meta_path: str) -> bool:
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        expected = (int(round(meta["total_w"] * meta["scale"])),
                    int(round(meta["total_h"] * meta["scale"])))
        for key in ("origin_x", "origin_y", "scale"):
            meta[key]
        img = cv2.imread(map_path, cv2.IMREAD_COLOR)
        return img is not None and (img.shape[1], img.shape[0]) == expected
    except Exception:
        return False


def ensure_data(force: bool = False):
    """Проверяет наличие данных и докачивает недостающее. Бросает RuntimeError при сбое сети."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if force or not _db_ok(DB_PATH):
        if os.path.exists(DB_PATH) and not force:
            print("[setup] data/full_db.json повреждён — скачиваю заново")
        download_database(DB_PATH)
        if not _db_ok(DB_PATH):
            raise RuntimeError("После загрузки база точек не прошла проверку")
    if force or not _map_ok(MAP_PATH, META_PATH):
        if (os.path.exists(MAP_PATH) or os.path.exists(META_PATH)) and not force:
            print("[setup] Карта или map_meta.json отсутствуют/повреждены — скачиваю заново")
        download_map(MAP_PATH, META_PATH)
        if not _map_ok(MAP_PATH, META_PATH):
            raise RuntimeError("После загрузки карта не прошла проверку размеров")


if __name__ == "__main__":
    os.chdir(ROOT)
    try:
        ensure_data(force="--force" in sys.argv[1:])
    except Exception as exc:
        print(f"[setup] Ошибка загрузки данных: {exc}")
        sys.exit(1)
    print("[setup] Готово. Индекс SIFT-признаков карты будет построен при первом запуске app.py.")
