"""Очистка скачанных и временных файлов карты перед обновлением.

Удаляет только то, что можно заново получить/построить:
  * data/full_db.json, data/teyvat_map.jpg, data/map_meta.json,
    data/underground.json, data/underground/, data/icons/ — скачанные данные HoYoLAB;
  * data/cache/ — кэш SIFT-индекса эталонной карты (пересоздаётся при запуске);
  * data/*.tmp* — недокачанные временные файлы;
  * data/debug/ — диагностические дампы (только с флагом --debug).

НЕ трогает пользовательское: data/progress.db (+ -wal/-shm), data/settings.json,
data/filters.json, data/progress.json, иконки data/icon_*.png и код.

После очистки данные перекачаются автоматически при следующем запуске app.py
или командой setup_data.py. Можно совместить:
    .venv\\Scripts\\python.exe clean_data.py --yes --redownload

Флаги:
    --yes          не спрашивать подтверждение
    --debug        также удалить data/debug/
    --redownload   сразу после очистки перекачать точки и карту (setup_data.ensure_data(force=True))
"""
import argparse
import glob
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")

DOWNLOADED_FILES = ("full_db.json", "teyvat_map.jpg", "map_meta.json", "underground.json")
CACHE_DIR = "cache"
UNDERGROUND_DIR = "underground"
ICONS_DIR = "icons"
DEBUG_DIR = "debug"


def _dir_size(path: str) -> int:
    total = 0
    for base, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return total


def _human_size(num: int) -> str:
    if num < 1024:
        return f"{num} Б"
    if num < 1024 * 1024:
        return f"{num / 1024:.1f} КБ"
    return f"{num / (1024 * 1024):.1f} МБ"


def collect_targets(include_debug: bool = False):
    """Возвращает список (путь, описание, размер) для удаления."""
    targets = []
    for name in DOWNLOADED_FILES:
        path = os.path.join(DATA_DIR, name)
        if os.path.isfile(path):
            targets.append((path, "скачанные данные карты", os.path.getsize(path)))
    for sub, desc in ((CACHE_DIR, "кэш SIFT-индекса"),
                      (UNDERGROUND_DIR, "подложки подземных карт"),
                      (ICONS_DIR, "иконки категорий HoYoLAB"),
                      (DEBUG_DIR, "диагностические дампы")):
        if sub == DEBUG_DIR and not include_debug:
            continue
        path = os.path.join(DATA_DIR, sub)
        if os.path.isdir(path):
            targets.append((path, desc, _dir_size(path)))
    if os.path.isdir(DATA_DIR):
        for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.tmp*"))):
            if os.path.isdir(path):
                targets.append((path, "временная папка загрузки", _dir_size(path)))
            elif os.path.isfile(path):
                targets.append((path, "временный файл загрузки", os.path.getsize(path)))
    return targets


def remove_targets(targets):
    for path, _desc, _size in targets:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.isfile(path):
            try:
                os.remove(path)
            except OSError as exc:
                print(f"[clean] Не удалось удалить {path}: {exc}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Удалить скачанные/временные файлы карты (точки, карта, кэш) перед обновлением."
    )
    parser.add_argument("--yes", "-y", action="store_true", help="не спрашивать подтверждение")
    parser.add_argument("--debug", action="store_true", help="удалить также data/debug/")
    parser.add_argument("--redownload", action="store_true",
                        help="сразу перекачать точки и карту после очистки")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    targets = collect_targets(include_debug=args.debug)
    if not targets:
        print("[clean] Скачанных и временных файлов карты не найдено — очищать нечего.")
    else:
        print("[clean] Будет удалено:")
        total = 0
        for path, desc, size in targets:
            total += size
            rel = os.path.relpath(path, ROOT)
            print(f"  - {rel}  ({desc}, {_human_size(size)})")
        print(f"[clean] Итого: {_human_size(total)}. Пользовательские данные "
              f"(progress.db, settings.json, filters.json) не затрагиваются.")
        if not args.yes:
            try:
                answer = input("[clean] Удалить перечисленное? [y/N]: ").strip().lower()
            except EOFError:
                answer = ""
            if answer not in ("y", "yes", "д", "да"):
                print("[clean] Отменено.")
                return 1
        remove_targets(targets)
        print("[clean] Готово: скачанные/временные файлы карты удалены.")
        print("[clean] Точки и карта перекачаются при следующем запуске app.py "
              "или командой: .venv\\Scripts\\python.exe setup_data.py")

    if args.redownload:
        from setup_data import ensure_data
        print("[clean] Перекачиваю точки и карту заново...")
        try:
            ensure_data(force=True)
        except Exception as exc:
            print(f"[clean] Ошибка загрузки данных: {exc}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
