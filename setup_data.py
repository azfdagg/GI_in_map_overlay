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
    webp, если браузер его поддерживает, иначе png);
  * подземные карты — группы этажей v2 (/v2/map/point_group): у каждого этажа
    есть bbox в мировых координатах HoYoLAB и PNG-подложка с прозрачностью;
  * иконки категорий — поле ``icon`` в /v2/map/label/tree (PNG/JPG с прозрачностью).

Скрипт создаёт/обновляет файлы:
  * data/full_db.json         — категории (включая icon_url и путь к иконке icon),
                                координаты точек (x_pos/y_pos -> x/y);
  * data/icons/*              — скачанные иконки категорий HoYoLAB;
  * data/teyvat_map.jpg       — эталонная карта (видимая область без полей padding);
  * data/map_meta.json        — origin/scale/размеры перевода координат HoYoLAB;
  * data/underground.json     — группы/этажи подземных карт и списки их точек;
  * data/underground/*.png    — подложки подземных этажей.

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
ICONS_DIR = os.path.join(DATA_DIR, "icons")
MAP_PATH = os.path.join(DATA_DIR, "teyvat_map.jpg")
META_PATH = os.path.join(DATA_DIR, "map_meta.json")
UNDERGROUND_PATH = os.path.join(DATA_DIR, "underground.json")
UNDERGROUND_DIR = os.path.join(DATA_DIR, "underground")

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
        out[cid] = {
            "name": name or f"Категория {cid}",
            "group": group,
            "icon_url": str(node.get("icon") or "").strip(),
        }
    for child in node.get("children") or []:
        if isinstance(child, dict):
            _collect_categories(child, group, out)


def _fetch_icon(args):
    """Скачать одну иконку категории. Возвращает (файл, расширение, ok)."""
    cid, url, dest_dir = args
    if not url:
        return cid, "", False
    for attempt in range(TILE_RETRIES):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
            if not ctype.startswith("image"):
                raise RuntimeError("ответ не является изображением")
            if "jpeg" in ctype or "jpg" in ctype:
                ext = ".jpg"
            elif "webp" in ctype:
                ext = ".webp"
            else:
                ext = ".png"
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, f"{cid}{ext}")
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(resp.content)
            os.replace(tmp, dest)
            return cid, ext, True
        except Exception:
            if attempt + 1 < TILE_RETRIES:
                time.sleep(0.25 * (attempt + 1))
    return cid, "", False


def download_icons(categories: dict, data_dir: str = DATA_DIR, force: bool = False) -> int:
    """Скачать иконки категорий в data_dir/icons и прописать путь в categories[cid]['icon']."""
    icons_dir = os.path.join(data_dir, "icons")
    tasks = []
    for cid, info in categories.items():
        if not isinstance(info, dict):
            continue
        url = str(info.get("icon_url") or "").strip()
        rel = str(info.get("icon") or "").strip()
        if rel:
            old_path = os.path.join(data_dir, rel)
            if not force and os.path.isfile(old_path) and os.path.getsize(old_path) > 0:
                continue
        if not url:
            continue
        tasks.append((str(cid), url, icons_dir))
    if tasks:
        os.makedirs(icons_dir, exist_ok=True)
        done = 0
        with ThreadPoolExecutor(max_workers=TILE_WORKERS) as pool:
            for cid, ext, ok in pool.map(_fetch_icon, tasks):
                if ok:
                    categories[cid]["icon"] = f"icons/{cid}{ext}"
                    done += 1
        # Удаляем устаревшие иконки с другим расширением (например, .png -> .jpg).
        for cid, _url, _dir in tasks:
            cur = str(categories.get(cid, {}).get("icon") or "")
            base = os.path.splitext(os.path.basename(cur))[0] if cur else str(cid)
            if not base:
                continue
            cur_path = os.path.abspath(os.path.join(data_dir, cur)) if cur else ""
            for other in (".png", ".jpg", ".webp"):
                path = os.path.abspath(os.path.join(icons_dir, base + other))
                if path != cur_path and os.path.isfile(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
        return done
    # Даже если качать нечего, заполняем ссылки для уже существующих файлов.
    for cid, info in categories.items():
        if not isinstance(info, dict):
            continue
        if info.get("icon"):
            continue
        for ext in (".png", ".jpg", ".webp"):
            path = os.path.join(icons_dir, f"{cid}{ext}")
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                info["icon"] = f"icons/{cid}{ext}"
                break
    return 0


def _fetch_categories_tree() -> dict:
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
    return categories


def update_database_icons(db_path: str = DB_PATH, force: bool = False) -> int:
    """Докачать иконки для уже сохранённой базы, не перекачивая все точки."""
    print("[setup] Докачиваю иконки категорий HoYoLAB...")
    with open(db_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    categories = raw.get("categories") or {}
    try:
        tree_cats = _fetch_categories_tree()
    except Exception:
        # Нет сети/API: используем сохранённые icon_url (если есть).
        tree_cats = {}
    for cid, info in categories.items():
        if not isinstance(info, dict):
            continue
        tree_info = tree_cats.get(str(cid))
        if tree_info and tree_info.get("icon_url"):
            info["icon_url"] = tree_info["icon_url"]
        elif "icon_url" not in info:
            info["icon_url"] = ""
    data_dir = os.path.dirname(db_path) or "."
    done = download_icons(categories, data_dir, force=force)
    tmp = db_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    os.replace(tmp, db_path)
    have = sum(1 for info in categories.values()
               if isinstance(info, dict) and info.get("icon")
               and os.path.isfile(os.path.join(data_dir, str(info["icon"]))))
    print(f"[setup] Иконки категорий: скачано/обновлено {done}, всего доступно {have} "
          f"из {len(categories)}")
    return have


def download_database(db_path: str = DB_PATH, force: bool = False):
    print("[setup 1/2] Скачиваю базу категорий и меток HoYoLAB...")
    params = {"map_id": MAP_ID, "app_sn": APP_SN, "lang": LANG}
    categories = _fetch_categories_tree()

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

    data_dir = os.path.dirname(db_path) or "."
    try:
        icons_done = download_icons(categories, data_dir, force=force)
        print(f"[setup] Иконки категорий: загружено {icons_done}")
    except Exception as exc:
        print(f"[setup] Предупреждение: иконки категорий не загружены: {exc}")

    os.makedirs(data_dir, exist_ok=True)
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


def _to_int_list(values) -> list:
    out = []
    for v in values or []:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


def _underground_image_task(args):
    url, dest = args
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    for attempt in range(TILE_RETRIES):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            if not resp.headers.get("content-type", "").startswith("image"):
                raise RuntimeError("ответ не является изображением")
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(resp.content)
            os.replace(tmp, dest)
            return dest, True
        except Exception:
            if attempt + 1 < TILE_RETRIES:
                time.sleep(0.3 * (attempt + 1))
    return dest, False


def download_underground(json_path: str = UNDERGROUND_PATH,
                         images_dir: str = UNDERGROUND_DIR, force: bool = False):
    """Скачать подземные этажи HoYoLAB (point_group) и их подложки."""
    print("[setup 3/3] Скачиваю подземные карты HoYoLAB...")
    params = {"map_id": MAP_ID, "app_sn": APP_SN, "lang": LANG}
    resp = _get_json(f"{API_BASE}/v2/map/point_group", params, timeout=90)
    raw_groups = (resp.get("data") or {}).get("list") or []
    if not raw_groups:
        raise RuntimeError("HoYoLAB не вернул группы подземных карт")
    groups = []
    downloads = {}
    for g in raw_groups:
        if not isinstance(g, dict):
            continue
        try:
            gid = int(g.get("id"))
        except (TypeError, ValueError):
            continue
        floors = []
        for f in g.get("floors") or []:
            if not isinstance(f, dict):
                continue
            try:
                fid = int(f.get("id"))
            except (TypeError, ValueError):
                continue
            if fid <= 0:
                continue
            ov = f.get("overlay") or {}
            url = str(ov.get("url") or "").strip()
            if not url:
                continue
            try:
                lx, ly = float(ov["l_x"]), float(ov["l_y"])
                rx, ry = float(ov["r_x"]), float(ov["r_y"])
            except (KeyError, TypeError, ValueError):
                continue
            if rx <= lx or ry <= ly:
                continue
            fname = f"{fid}.png"
            downloads[fid] = (url, os.path.join(images_dir, fname))
            floors.append({
                "id": fid,
                "name": str(f.get("floor_name") or ""),
                "short": str(f.get("floor_name_short") or ""),
                "l_x": _clean_number(lx),
                "l_y": _clean_number(ly),
                "r_x": _clean_number(rx),
                "r_y": _clean_number(ry),
                "file": fname,
                "point_ids": _to_int_list(f.get("point_ids")),
                "entrance_ids": _to_int_list(f.get("entrance_ids")),
            })
        if not floors:
            continue
        try:
            default_idx = int(g.get("default_floor_index") or 0)
        except (TypeError, ValueError):
            default_idx = 0
        groups.append({
            "id": gid,
            "name": str(g.get("g_floor_name") or g.get("name") or ""),
            "entrance_x": _clean_number(float(g.get("underground_entrance_x_pos") or 0.0)),
            "entrance_y": _clean_number(float(g.get("underground_entrance_y_pos") or 0.0)),
            "default_floor_index": default_idx,
            "floors": floors,
        })
    if not groups:
        raise RuntimeError("В ответе point_group нет корректных подземных этажей")

    os.makedirs(images_dir, exist_ok=True)
    tasks = []
    for _fid, (url, dest) in downloads.items():
        if not force and os.path.isfile(dest) and os.path.getsize(dest) > 100:
            continue
        tasks.append((url, dest))
    failed = 0
    if tasks:
        with ThreadPoolExecutor(max_workers=TILE_WORKERS) as pool:
            for _dest, ok in pool.map(_underground_image_task, tasks):
                if not ok:
                    failed += 1
    if failed:
        print(f"[setup] Внимание: не загружено подложек подземных карт: {failed} из {len(tasks)}")
    if failed == len(tasks) and tasks:
        raise RuntimeError("Не удалось загрузить ни одной подложки подземных карт")

    payload = {
        "version": 1,
        "source_map_id": MAP_ID,
        "groups": groups,
    }
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    tmp_json = json_path + ".tmp"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp_json, json_path)
    floor_total = sum(len(g["floors"]) for g in groups)
    print(f"[setup] Подземные карты сохранены: {len(groups)} групп, {floor_total} этажей, "
          f"скачано подложек: {len(tasks) - failed}")


def _underground_ok(json_path: str, images_dir: str) -> bool:
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        groups = data.get("groups") or []
        if not groups:
            return False
        count = 0
        for g in groups:
            for floor in g.get("floors") or []:
                fname = os.path.basename(str(floor.get("file") or ""))
                if not fname:
                    return False
                path = os.path.join(images_dir, fname)
                if not os.path.isfile(path) or os.path.getsize(path) <= 100:
                    return False
                count += 1
        return count > 0
    except Exception:
        return False


def _db_ok(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return bool(data.get("categories")) and bool(data.get("points"))
    except Exception:
        return False


def _icons_ok(path: str, data_dir: str = DATA_DIR) -> bool:
    """Проверить, что иконки категорий скачаны и прописаны в full_db.json."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cats = data.get("categories") or {}
        expected = 0
        have = 0
        for info in cats.values():
            if not isinstance(info, dict):
                continue
            if not info.get("icon_url") and not info.get("icon"):
                continue
            expected += 1
            rel = str(info.get("icon") or "")
            if not rel:
                continue
            icon_path = os.path.join(data_dir, rel)
            if os.path.isfile(icon_path) and os.path.getsize(icon_path) > 0:
                have += 1
        if expected == 0 or have == 0:
            return False
        return have >= max(1, int(expected * 0.9))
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
        download_database(DB_PATH, force=force)
        if not _db_ok(DB_PATH):
            raise RuntimeError("После загрузки база точек не прошла проверку")
    # Иконки категорий не критичны для запуска: при сбое сети просто предупреждаем.
    if force or not _icons_ok(DB_PATH, DATA_DIR):
        try:
            update_database_icons(DB_PATH, force=force)
        except Exception as exc:
            print(f"[setup] Предупреждение: иконки категорий не загружены: {exc}")
        if not _icons_ok(DB_PATH, DATA_DIR):
            print("[setup] Внимание: иконки категорий недоступны "
                  "(точки будут показаны геометрическими фигурами)")
    if force or not _map_ok(MAP_PATH, META_PATH):
        if (os.path.exists(MAP_PATH) or os.path.exists(META_PATH)) and not force:
            print("[setup] Карта или map_meta.json отсутствуют/повреждены — скачиваю заново")
        download_map(MAP_PATH, META_PATH)
        if not _map_ok(MAP_PATH, META_PATH):
            raise RuntimeError("После загрузки карта не прошла проверку размеров")
    # Подземные карты не критичны для запуска: при сбое сети просто предупреждаем.
    if force or not _underground_ok(UNDERGROUND_PATH, UNDERGROUND_DIR):
        if os.path.exists(UNDERGROUND_PATH) and not force:
            print("[setup] data/underground.json отсутствует/повреждён — скачиваю заново")
        try:
            download_underground(UNDERGROUND_PATH, UNDERGROUND_DIR, force=force)
        except Exception as exc:
            print(f"[setup] Предупреждение: подземные карты не загружены: {exc}")
        if not _underground_ok(UNDERGROUND_PATH, UNDERGROUND_DIR):
            print("[setup] Внимание: подземные карты недоступны "
                  "(наземная карта и точки работают как обычно)")


if __name__ == "__main__":
    os.chdir(ROOT)
    try:
        ensure_data(force="--force" in sys.argv[1:])
    except Exception as exc:
        print(f"[setup] Ошибка загрузки данных: {exc}")
        sys.exit(1)
    print("[setup] Готово. Индекс SIFT-признаков карты будет построен при первом запуске app.py.")
