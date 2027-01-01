"""Genshin Smart Overlay: точка входа.

Запуск (из папки проекта):  .venv\\Scripts\\python.exe app.py   или   start.bat

Горячие клавиши:
  F7  — показать/скрыть интерактивное меню HUD (клики по оверлею)
  F8  — принудительная привязка по открытой карте мира
  F9  — окно интерактивной карты и точек HoYoLAB
  F6  — диагностический дамп (кадр + отчёт) в data/debug/
  F/А — отметить ближайшую цель как собранную (по изменению области лута)
  Esc — закрыть окно карты / отменить режим на карте
"""

import html
import json
import math
import os
import queue
import sys
import time
import traceback
from dataclasses import asdict

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from PyQt6.QtCore import QObject, QPointF, Qt, QTimer  # noqa: E402
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon  # noqa: E402

from map_overlay.capture import (  # noqa: E402
    GameWindowFinder, enable_dpi_awareness, foreground_hwnd,
)
from map_overlay.config import DEFAULT_SETTINGS, load_settings  # noqa: E402
from map_overlay.hotkeys import GlobalHotkeys  # noqa: E402
from map_overlay.mapdata import MapData  # noqa: E402
from map_overlay.points import DEFAULT_TYPES, GROUP_PALETTE, PointDatabase  # noqa: E402
from map_overlay.service import TrackingService  # noqa: E402
from map_overlay.shapes import SHAPE_COUNT, shape_glyph  # noqa: E402
from map_overlay.storage import Storage  # noqa: E402
from map_overlay.ui.dialogs import FilterDialog  # noqa: E402
from map_overlay.ui.hud import HudWindow  # noqa: E402
from map_overlay.ui.map_window import MapWindow  # noqa: E402
from map_overlay.ui.minimap_overlay import MinimapOverlay  # noqa: E402
from map_overlay.ui.theme import COLORS  # noqa: E402
from setup_data import ensure_data  # noqa: E402

FILTERS_FILE = os.path.join("data", "filters.json")
DEBUG_DIR = os.path.join("data", "debug")

STATUS_VISUALS = {
    # status: (цвет точки, заголовок)
    "no_window": (COLORS["muted"], "Окно игры не найдено"),
    "no_position": (COLORS["yellow"], "Нужна привязка"),
    "calibrating": (COLORS["accent"], "Привязываю карту…"),
    "map_open": (COLORS["purple"], "Карта мира открыта"),
    "tracking": (COLORS["green"], "Трекинг"),
    "uncertain": (COLORS["yellow"], "Нет совпадения"),
    "lost": (COLORS["red"], "Позиция потеряна"),
    "error": (COLORS["red"], "Ошибка трекинга"),
}

LOOT_DIFF_THRESHOLD = 4.5
LOOT_CHECK_DELAY_MS = 280
NEARBY_RADIUS_M = 250.0
RADAR_RADIUS_M = 120.0
COLLECT_RADIUS_M = 22.0
MAX_NEAR_TARGETS = 7      # сколько ближайших точек в радиусе показывать в HUD
MAX_FAR_TARGETS = 10      # сколько «дальних» типов показывать (по одной ближайшей точке)


def _hex_color(rgb) -> str:
    r, g, b = [int(x) for x in rgb[:3]]
    return f"#{r & 0xff:02x}{g & 0xff:02x}{b & 0xff:02x}"


def _point_shape(points_db, point_idx: int) -> int:
    shapes = getattr(points_db, "shape_index", None)
    if shapes is None:
        return 0
    try:
        return int(shapes[point_idx]) % SHAPE_COUNT
    except (IndexError, TypeError, ValueError):
        return 0


def _ensure_stdio():
    """У pythonw.exe/stdout=None: перенаправляем вывод в data/app.log, чтобы print не падал."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    try:
        log_dir = os.path.join(ROOT, "data")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "app.log")
        try:
            if os.path.exists(log_path) and os.path.getsize(log_path) > 2_000_000:
                old = log_path + ".old"
                if os.path.exists(old):
                    os.remove(old)
                os.replace(log_path, old)
        except OSError:
            pass
        stream = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
        return stream
    except Exception:
        return None


def make_app_icon(size: int = 64) -> QIcon:
    """Иконка приложения для окна карты и системного трея (без внешних файлов)."""
    pm = QPixmap(int(size), int(size))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        s = float(size)
        p.setPen(QPen(QColor("#4db8ff"), 3.0))
        p.setBrush(QColor("#0d1117"))
        p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.42, s * 0.42)
        path = QPainterPath()
        path.moveTo(s * 0.50, s * 0.18)
        path.lineTo(s * 0.69, s * 0.68)
        path.lineTo(s * 0.50, s * 0.57)
        path.lineTo(s * 0.31, s * 0.68)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffc43d"))
        p.drawPath(path)
        p.setBrush(QColor("#4db8ff"))
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.055, s * 0.055)
    finally:
        p.end()
    return QIcon(pm)


class OverlayApp(QObject):
    def __init__(self, qt_app: QApplication):
        super().__init__()
        self.qt_app = qt_app
        self.settings = load_settings()
        self.mapdata = MapData("data")
        self.points_db = PointDatabase(self.mapdata, "data")
        self.group_colors = [tuple(c) for c in GROUP_PALETTE]
        self.storage = Storage(os.path.join("data", "progress.db"))

        self.active_types = self._load_filters()
        self.target_layer = self._load_target_layer()
        self.economy_mode = self._load_bool_setting("economy_mode", False)
        self.ug_tracking_enabled = self._load_bool_setting("ug_tracking", True)
        self.filtered_idx = np.zeros(0, dtype=np.int64)
        self.collected_ids = set()
        self.rebuild_filtered()

        self.last_collected_id = None
        self.last_loot_check = 0.0
        self.last_collect_time = 0.0
        self._app_notice = ""
        self._app_notice_until = 0.0
        self._tick_count = 0

        self.service = TrackingService(self.settings, self.mapdata)
        self._cleaned = False

        self.icon = make_app_icon()
        self.qt_app.setWindowIcon(self.icon)
        self.hud = HudWindow(self)
        self.hud.setWindowIcon(self.icon)
        self.map_win = MapWindow(self)
        self.map_win.setWindowIcon(self.icon)
        # Прозрачный click-through оверлей меток поверх игровой мини-карты.
        self.minimap_overlay = MinimapOverlay(self)

        self.tray = None
        self.tray_menu = None
        self.tray_toggle_action = None
        self._setup_tray()

        # Главное окно приложения — полная карта; HUD-оверлей показывается вместе
        # с ней (и скрывается, когда карта закрыта/свёрнута в трей).
        self.map_win.show_window()
        self.hud.show()

        self._update_hud(self.service.get_snapshot(), refresh_targets=True)

        self._hotkeys: "queue.SimpleQueue[str]" = queue.SimpleQueue()
        self.hotkeys_manager = None
        self.listener = None
        self._start_hotkeys()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.timer.start(50)  # 20 Гц: HUD и обработка горячих клавиш
        self.qt_app.aboutToQuit.connect(self._cleanup)
        self.service.start()
        if not self.ug_tracking_enabled:
            self.service.set_underground_tracking(False)
        self.hud.set_economy_mode(self.economy_mode)

    # ------------------------------------------------------------------- tray
    def _setup_tray(self):
        self.tray = None
        self.tray_menu = None
        self.tray_toggle_action = None
        try:
            if not QSystemTrayIcon.isSystemTrayAvailable():
                return
            tray = QSystemTrayIcon(self.icon, self)
            tray.setToolTip("Genshin Smart Overlay")
            menu = QMenu()
            self.tray_toggle_action = menu.addAction("Открыть карту и оверлей")
            self.tray_toggle_action.triggered.connect(self.toggle_map_window)
            menu.addSeparator()
            act_quit = menu.addAction("Выход")
            act_quit.triggered.connect(self.quit_app)
            tray.setContextMenu(menu)
            tray.activated.connect(self._on_tray_activated)
            tray.show()
            self.tray = tray
            self.tray_menu = menu
            self._sync_tray_actions()
        except Exception:
            traceback.print_exc()
            self.tray = None

    def _on_tray_activated(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self.toggle_map_window()

    def _sync_tray_actions(self):
        map_win = getattr(self, "map_win", None)
        visible = bool(map_win is not None and map_win.isVisible())
        action = getattr(self, "tray_toggle_action", None)
        if action is not None:
            action.setText("Скрыть карту и оверлей" if visible else "Открыть карту и оверлей")
        tray = getattr(self, "tray", None)
        if tray is not None:
            tray.setToolTip("Genshin Smart Overlay — карта и оверлей открыты" if visible
                            else "Genshin Smart Overlay — свёрнуто в трей")

    def on_map_window_shown(self):
        """Карта показана."""
        hud = getattr(self, "hud", None)
        if hud is not None and not hud.isVisible():
            hud.show()
        self._sync_tray_actions()

    def on_map_window_hidden(self):
        """Карта закрыта/скрыта — оверлей HUD продолжает работать."""
        self._sync_tray_actions()


    # ------------------------------------------------------------- filters
    def _load_filters(self):
        if os.path.exists(FILTERS_FILE):
            try:
                with open(FILTERS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return {int(x) for x in data}
            except Exception as exc:
                print(f"[app] Не удалось прочитать {FILTERS_FILE}: {exc}")
        return set(DEFAULT_TYPES)

    def _save_filters(self):
        try:
            os.makedirs(os.path.dirname(FILTERS_FILE) or ".", exist_ok=True)
            with open(FILTERS_FILE, "w", encoding="utf-8") as f:
                json.dump(sorted(self.active_types), f)
        except Exception as exc:
            print(f"[app] Не удалось сохранить {FILTERS_FILE}: {exc}")

    TARGET_LAYERS = ("all", "surface", "underground")

    def _load_bool_setting(self, key: str, default: bool = False) -> bool:
        try:
            val = self.storage.get_setting(key, default)
        except Exception:
            return bool(default)
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "on", "да", "вкл")
        return bool(default)

    def _save_bool_setting(self, key: str, value: bool):
        try:
            self.storage.set_setting(key, bool(value))
        except Exception:
            pass

    def set_economy_mode(self, enabled: bool, source: str = "ui") -> bool:
        """Переключатель «экономный режим» (компактный HUD) / обычный."""
        enabled = bool(enabled)
        if enabled == getattr(self, "economy_mode", False):
            return False
        self.economy_mode = enabled
        self._save_bool_setting("economy_mode", enabled)
        hud = getattr(self, "hud", None)
        if hud is not None and hasattr(hud, "set_economy_mode"):
            hud.set_economy_mode(enabled)
        self._set_app_notice(
            "Экономный режим: включён (компактный HUD)" if enabled
            else "Экономный режим: выключен (обычный интерфейс)", 2.5)
        return True

    def toggle_economy_mode(self) -> bool:
        return self.set_economy_mode(not getattr(self, "economy_mode", False))

    def set_underground_tracking(self, enabled: bool, source: str = "ui") -> bool:
        """Вкл/выкл отслеживание подземных карт уровней в игре."""
        enabled = bool(enabled)
        if enabled == getattr(self, "ug_tracking_enabled", True):
            return False
        self.ug_tracking_enabled = enabled
        self._save_bool_setting("ug_tracking", enabled)
        svc = getattr(self, "service", None)
        if svc is not None and hasattr(svc, "set_underground_tracking"):
            svc.set_underground_tracking(enabled)
        self._set_app_notice(
            "Отслеживание подземных карт уровней включено" if enabled
            else "Отслеживание подземных карт уровней выключено", 2.5)
        hud = getattr(self, "hud", None)
        if hud is not None and hasattr(hud, "sync_mode_buttons"):
            hud.sync_mode_buttons()
        return True

    def set_tracking_underground_floor(self, floor_id: int):
        """Выбрать этаж для трекинга в игре (0 — авторежим)."""
        svc = getattr(self, "service", None)
        if svc is not None and hasattr(svc, "set_underground_floor"):
            svc.set_underground_floor(int(floor_id or 0))
        if floor_id:
            self._set_app_notice(
                f"Трекинг в игре переключён на выбранный подземный этаж (id {int(floor_id)})", 3.0)
        else:
            self._set_app_notice("Трекинг в игре: авторежим по карте", 2.5)

    def mark_point_collected(self, point_idx: int, source: str = "map") -> bool:
        """Отметить точку HoYoLAB на полной карте (F9) как собранную."""
        pd = self.points_db
        try:
            i = int(point_idx)
            pid = int(pd.ids[i])
        except (TypeError, ValueError, IndexError):
            return False
        try:
            self.storage.mark_collected(pid, pd.names[i], pd.groups[i])
        except Exception as exc:
            print(f"[map] Не удалось отметить точку id={pid}: {exc}")
            return False
        self.last_collected_id = pid
        self.last_collect_time = time.time()
        self.rebuild_filtered()
        name = pd.names[i]
        self._set_app_notice(f"Точка отмечена собранной: {name}", 3.0)
        print(f"[map] Отмечена собранная точка {name} id={pid}")
        self._after_collect_changed()
        return True

    def toggle_point_collected(self, point_idx: int) -> bool:
        """Отметить точку собранной или вернуть её на карту (если уже собрана)."""
        pd = self.points_db
        try:
            i = int(point_idx)
            pid = int(pd.ids[i])
        except (TypeError, ValueError, IndexError):
            return False
        try:
            collected = int(pid) in {int(x) for x in (self.collected_ids or ())}
        except Exception:
            collected = False
        if collected:
            return bool(self.restore_collected(pid))
        return bool(self.mark_point_collected(i))

    def _after_collect_changed(self):
        map_win = getattr(self, "map_win", None)
        if map_win is not None:
            canvas = getattr(map_win, "canvas", None)
            if canvas is not None:
                canvas.update()
            if hasattr(map_win, "on_collected_changed"):
                map_win.on_collected_changed()
        hud = getattr(self, "hud", None)
        if hud is not None and hasattr(self, "service"):
            try:
                self._update_hud(self.service.get_snapshot(), refresh_targets=True)
            except Exception:
                pass

    def _load_target_layer(self) -> str:
        try:
            val = self.storage.get_setting("target_layer", "all")
        except Exception:
            return "all"
        return val if val in self.TARGET_LAYERS else "all"

    def set_target_layer(self, layer: str, source: str = "ui") -> bool:
        """Сменить слой отслеживаемых целей: все / надземные / подземные."""
        layer = layer if layer in self.TARGET_LAYERS else "all"
        if layer == getattr(self, "target_layer", "all"):
            return False
        self.target_layer = layer
        try:
            self.storage.set_setting("target_layer", layer)
        except Exception:
            pass
        self.rebuild_filtered()
        map_win = getattr(self, "map_win", None)
        if map_win is not None and hasattr(map_win, "on_target_layer_changed"):
            map_win.on_target_layer_changed()
        title = {"all": "все слои", "surface": "только надземные",
                 "underground": "только подземные"}.get(layer, layer)
        self._set_app_notice(
            f"Слой целей: {title} (точек на карте: {len(self.filtered_idx)})", 2.5
        )
        if hasattr(self, "hud"):
            self._update_hud(self.service.get_snapshot(), refresh_targets=True)
        return True

    def set_active_types(self, types, source: str = "ui") -> bool:
        """Обновить активные категории, сохранить filters.json и пересобрать точки."""
        try:
            new_types = {int(x) for x in (types or [])}
        except (TypeError, ValueError):
            return False
        if new_types == self.active_types:
            return False
        self.active_types = new_types
        self._save_filters()
        self.rebuild_filtered()
        map_win = getattr(self, "map_win", None)
        if map_win is not None:
            map_win.on_active_types_changed()
        self._set_app_notice(
            f"Отслеживается категорий: {len(self.active_types)} "
            f"(точек на карте: {len(self.filtered_idx)})", 2.5,
        )
        if hasattr(self, "hud"):
            self._update_hud(self.service.get_snapshot(), refresh_targets=True)
        return True

    def rebuild_filtered(self):
        self.collected_ids = self.storage.get_active_collected_ids()
        pd = self.points_db
        if not self.active_types:
            self.filtered_idx = np.zeros(0, dtype=np.int64)
            return
        keep = np.isin(pd.label_ids, np.fromiter(self.active_types, dtype=np.int64))
        idx = np.nonzero(keep)[0]
        if self.collected_ids and len(idx) > 0:
            collected = np.fromiter(self.collected_ids, dtype=np.int64)
            idx = idx[~np.isin(pd.ids[idx], collected)]
        # Группировка целей по слоям (в т.ч. сундуков): надземные / подземные.
        layer = getattr(self, "target_layer", "all")
        ug = getattr(pd, "underground", None)
        if layer in ("surface", "underground") and ug is not None and len(idx) > 0:
            ug_arr = np.asarray(ug, dtype=bool)
            if layer == "underground":
                idx = idx[ug_arr[idx]]
            else:
                idx = idx[~ug_arr[idx]]
        self.filtered_idx = idx.astype(np.int64)

    # ------------------------------------------------------------- hotkeys
    HOTKEY_TOKENS = ("edit_hud", "calibrate", "map_window", "diagnostics", "loot")

    def _start_hotkeys(self):
        defaults = DEFAULT_SETTINGS.get("hotkeys", {})
        user = self.settings.get("hotkeys") or {}
        if not isinstance(user, dict):
            user = {}
        bindings = {}
        for token in self.HOTKEY_TOKENS:
            raw = user.get(token, defaults.get(token, ""))
            if raw is not None:
                bindings[token] = str(raw)
        # Esc закрывает окно карты; это наблюдение через pynput, игру не перехватывает.
        bindings["escape"] = "esc"
        try:
            self.hotkeys_manager = GlobalHotkeys(bindings, self._hotkeys.put)
            self.hotkeys_manager.start()
        except Exception as exc:
            print(f"[app] Не удалось запустить горячие клавиши: {exc}")
            self.hotkeys_manager = None

    def _handle_hotkeys(self):
        for _ in range(30):
            try:
                token = self._hotkeys.get_nowait()
            except queue.Empty:
                break
            try:
                if token == "edit_hud":
                    self.hud.toggle_interactive()
                elif token == "calibrate":
                    self.service.request_calibrate()
                elif token == "map_window":
                    self.toggle_map_window()
                elif token == "diagnostics":
                    self.save_diagnostics()
                elif token == "loot":
                    self._check_loot()
                elif token == "escape":
                    if self.map_win.isVisible():
                        if self.map_win.canvas.mode != "normal":
                            self.map_win.canvas.set_mode("normal")
                        else:
                            self.hide_map_window()
            except Exception:
                traceback.print_exc()

    # --------------------------------------------------------------- notices
    def _set_app_notice(self, text: str, seconds: float = 3.0):
        self._app_notice = text
        self._app_notice_until = time.monotonic() + seconds

    def _app_notice_now(self) -> str:
        return self._app_notice if time.monotonic() < self._app_notice_until else ""

    # ------------------------------------------------------------- main tick
    def on_tick(self):
        self._handle_hotkeys()
        self._tick_count += 1
        snap = self.service.get_snapshot()
        refresh_targets = (self._tick_count % 3 == 0) or not snap.has_position
        self._update_hud(snap, refresh_targets=refresh_targets)
        self._update_minimap_overlay(snap)
        if self.map_win.isVisible() and self._tick_count % 4 == 0:
            self.map_win.canvas.update()

    def _update_minimap_overlay(self, snap):
        """Показать/скрыть и обновить оверлей меток поверх миникарты игры."""
        overlay = getattr(self, "minimap_overlay", None)
        if overlay is None:
            return
        try:
            show = overlay.should_show(snap)
            if show:
                # Оверлей нужен только когда игра на переднем плане; если
                # активно наше окно (F9/фильтры), прячем, чтобы не рисовать
                # метки поверх интерфейса приложения.
                fg = foreground_hwnd()
                game_hwnd = int(getattr(snap, "window_hwnd", 0) or 0)
                if self.qt_app.activeWindow() is not None:
                    show = False
                elif fg and game_hwnd and fg != game_hwnd:
                    show = False
            if not show:
                if overlay.isVisible():
                    overlay.hide()
                return
            if not overlay.sync_window(snap):
                if overlay.isVisible():
                    overlay.hide()
                return
            overlay.set_snapshot(snap)
            if not overlay.isVisible():
                overlay.show()
            else:
                overlay.raise_()
        except Exception:
            traceback.print_exc()

    # ------------------------------------------------------------------ HUD
    def _update_hud(self, snap, refresh_targets: bool):
        color, title = STATUS_VISUALS.get(snap.status, (COLORS["muted"], snap.status))
        detail = snap.detail or ""
        notice = snap.notice or ""
        app_notice = self._app_notice_now()

        if snap.status == "tracking":
            sub = f"X {snap.map_x:.0f} · Y {snap.map_y:.0f} · масштаб {snap.k:.2f}"
            if snap.confidence > 0:
                sub += f" · совпадение {int(round(snap.confidence * 100))}%"
            extra = [x for x in (detail, notice, app_notice) if x]
        elif snap.status == "map_open":
            if snap.confidence >= 0.99:
                title = "Карта привязана"
            sub = detail or "Ищу привязку по карте…"
            extra = [x for x in (notice, app_notice) if x]
        elif snap.status == "calibrating":
            sub = detail or "Сопоставляю карту с эталоном…"
            extra = [x for x in (notice, app_notice) if x]
        elif snap.status == "no_position":
            sub = ("Откройте карту мира в игре (клавиша M) — привяжусь автоматически.\n"
                   "Либо нажмите «Указать мою позицию» в окне карты (F9).")
            extra = [x for x in (notice, app_notice) if x]
        elif snap.status == "no_window":
            sub = ("Запустите Genshin Impact в оконном или безрамочном режиме. "
                   "Снимается только клиентская область окна процесса GenshinImpact.exe.")
            if detail:
                sub += f"\n{detail}"
            extra = [x for x in (notice, app_notice) if x]
        elif snap.status == "uncertain":
            sub = "Рельеф под миникартой плохо совпал (иконки, вода, тень?). Жду следующий кадр…"
            extra = [x for x in (notice, app_notice) if x]
        elif snap.status == "lost":
            sub = ("Подтвердите позицию: откройте карту мира (M) для повторной привязки "
                   "или задайте позицию вручную в окне карты (F9).")
            extra = [x for x in (notice, app_notice) if x]
        elif snap.status == "error":
            sub = detail or "Смотрите консоль."
            extra = [x for x in (notice, app_notice) if x]
        else:
            sub = detail
            extra = [x for x in (notice, app_notice) if x]

        if getattr(snap, "in_underground", False):
            ug_name = getattr(snap, "underground_name", "") or (
                f"этаж {int(getattr(snap, 'underground_floor_id', 0) or 0)}"
            )
            extra.append(f"Подземный трекинг: {ug_name}")
        if snap.status not in ("no_window",) and snap.using_fallback and not snap.window_found:
            extra.append("⚠ Окно GenshinImpact.exe не найдено — снимаю экран целиком (fallback).")
        if extra:
            sub = f"{sub}\n" + "\n".join(extra) if sub else "\n".join(extra)

        self.hud.set_status(color, title, sub, snap.fps)
        if refresh_targets:
            self._refresh_targets(snap)

    def _refresh_targets(self, snap):
        pd = self.points_db
        idx = self.filtered_idx
        if (not snap.has_position or snap.status in ("no_position", "no_window", "error")
                or idx is None or len(idx) == 0):
            if idx is None or len(idx) == 0:
                text = "Нет отслеживаемых целей — выберите категории в фильтре."
            else:
                text = "Ожидание привязки к карте…"
            self.hud.set_targets(text)
            self.hud.radar.update_scene(snap, [])
            return

        px = pd.px[idx]
        py = pd.py[idx]
        dx_m = (px - snap.map_x) * self.mapdata.meters_per_px
        dy_m = (py - snap.map_y) * self.mapdata.meters_per_px
        d2 = dx_m * dx_m + dy_m * dy_m
        r2 = NEARBY_RADIUS_M * NEARBY_RADIUS_M
        near_mask = d2 <= r2
        near_order = np.nonzero(near_mask)[0]
        near_order = near_order[np.argsort(d2[near_order])]

        # Если у какого-то выбранного типа нет точек в радиусе 250 м, добавляем
        # ровно одну его ближайшую точку (даже если она дальше 250 м).
        far_order = np.zeros(0, dtype=np.int64)
        label_ids_all = getattr(pd, "label_ids", None)
        if label_ids_all is not None:
            labels = np.asarray(label_ids_all)[idx]
            near_labels = set(int(x) for x in np.unique(labels[near_mask]))
            present = [int(x) for x in np.unique(labels)]
            missing = [x for x in present if x not in near_labels]
            if missing:
                missing_arr = np.asarray(missing, dtype=labels.dtype)
                miss_local = np.nonzero(np.isin(labels, missing_arr))[0]
                order = miss_local[np.argsort(d2[miss_local])]
                picked = set()
                picked_local = []
                for j in order:
                    lab = int(labels[j])
                    if lab in picked:
                        continue
                    picked.add(lab)
                    picked_local.append(int(j))
                    if len(picked) == len(missing):
                        break
                far_order = np.asarray(picked_local, dtype=np.int64)

        econ = bool(getattr(self, "economy_mode", False))
        shown_near = near_order[:(2 if econ else MAX_NEAR_TARGETS)]
        shown_far = far_order[:(2 if econ else MAX_FAR_TARGETS)]
        near_count = int(len(near_order))

        def point_line(j: int) -> str:
            i = int(idx[j])
            dist = math.sqrt(float(d2[j]))
            dx, dy = float(dx_m[j]), float(dy_m[j])
            rgb = self.group_colors[int(pd.group_index[i]) % len(self.group_colors)]
            sh = _point_shape(pd, i)
            name = html.escape(pd.names[i])
            if len(name) > 46:
                name = name[:45] + "…"
            floor_tag = ""
            if hasattr(pd, "is_underground") and pd.is_underground(i):
                lbl = html.escape(str(pd.floor_label(i)))[:18]
                floor_tag = f" <span style='color:#8b98a9'>[{lbl}]</span>"
            return (
                f"<span style='color:{_hex_color(rgb)}'>{shape_glyph(sh)}</span> "
                f"{_dir_arrow(dx, dy)} <b>{int(round(dist))} м</b> — {name}{floor_tag}"
            )

        # Точки для радара: всё в радиусе 250 м, попадающее в его поле, плюс
        # дальние запасные точки (радар прижмёт их к краю и нарисует контуром).
        radar_pts = []
        for j in near_order:
            i = int(idx[j])
            dist = math.sqrt(float(d2[j]))
            dx, dy = float(dx_m[j]), float(dy_m[j])
            if dist <= RADAR_RADIUS_M and abs(dx) <= RADAR_RADIUS_M and abs(dy) <= RADAR_RADIUS_M:
                rgb = self.group_colors[int(pd.group_index[i]) % len(self.group_colors)]
                radar_pts.append((dx, dy, rgb, _point_shape(pd, i)))
        for j in shown_far:
            i = int(idx[j])
            rgb = self.group_colors[int(pd.group_index[i]) % len(self.group_colors)]
            radar_pts.append((float(dx_m[j]), float(dy_m[j]), rgb, _point_shape(pd, i)))

        lines = []
        if near_count > 0:
            lines.append(
                f"<b>Ближайшие цели:</b> <span style='color:#8b98a9'>"
                f"({near_count} в радиусе {int(NEARBY_RADIUS_M)} м)</span>"
            )
            for j in shown_near:
                lines.append(point_line(int(j)))
            if near_count > len(shown_near):
                lines.append(
                    f"<span style='color:#8b98a9'>…и ещё {near_count - len(shown_near)} "
                    f"в радиусе {int(NEARBY_RADIUS_M)} м</span>"
                )
        else:
            lines.append(f"<b>В радиусе {int(NEARBY_RADIUS_M)} м целей нет.</b>")
        if len(far_order) > 0:
            if near_count > 0:
                lines.append(
                    f"<b>Нет в радиусе {int(NEARBY_RADIUS_M)} м</b> "
                    f"<span style='color:#8b98a9'>(по одной ближайшей на выбранный тип)</span>"
                )
            else:
                lines.append(
                    "<span style='color:#8b98a9'>Ближайшие точки выбранных типов "
                    "(по одной на тип):</span>"
                )
            for j in shown_far:
                lines.append(point_line(int(j)))
            if len(far_order) > len(shown_far):
                lines.append(
                    f"<span style='color:#8b98a9'>…и ещё типов: {len(far_order) - len(shown_far)} "
                    f"(сузьте фильтр)</span>"
                )
        self.hud.set_targets("<br>".join(lines))
        self.hud.radar.update_scene(snap, radar_pts)

    # ------------------------------------------------------------ loot (F/А)
    def _loot_box(self):
        frame = self.service.grab_frame()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        box = self.settings["layout"].get("loot_box", [1190, 430, 1480, 660])
        x0, y0, x1, y1 = [int(v) for v in box]
        x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
        y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        crop = frame[y0:y1, x0:x1]
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _check_loot(self):
        now = time.time()
        if now - self.last_loot_check < 0.4 or now - self.last_collect_time < 3.0:
            return
        self.last_loot_check = now
        before = self._loot_box()
        if before is None:
            self._set_app_notice("Проверка лута: не удалось получить кадр окна игры", 3.0)
            return
        QTimer.singleShot(LOOT_CHECK_DELAY_MS, lambda: self._check_loot_after(before))

    def _check_loot_after(self, before: np.ndarray):
        after = self._loot_box()
        if after is None or after.shape != before.shape:
            return
        diff = float(np.mean(np.abs(before - after)))
        if diff > LOOT_DIFF_THRESHOLD:
            self._mark_nearest_collected()
        else:
            self._set_app_notice(f"Изменений в области лута нет (Δ={diff:.1f}) — сбор не отмечен", 2.5)

    def _mark_nearest_collected(self):
        snap = self.service.get_snapshot()
        pd = self.points_db
        idx = self.filtered_idx
        if not snap.has_position or idx is None or len(idx) == 0:
            self._set_app_notice("Нет позиции или целей — сбор не отмечен", 3.0)
            return
        dx = (pd.px[idx] - snap.map_x) * self.mapdata.meters_per_px
        dy = (pd.py[idx] - snap.map_y) * self.mapdata.meters_per_px
        d = np.hypot(dx, dy)
        j = int(np.argmin(d))
        dist = float(d[j])
        if dist > COLLECT_RADIUS_M:
            self._set_app_notice(
                f"Ближайшая цель в {dist:.0f} м (дальше {int(COLLECT_RADIUS_M)} м) — сбор не отмечен", 3.0
            )
            return
        i = int(idx[j])
        self.storage.mark_collected(int(pd.ids[i]), pd.names[i], pd.groups[i])
        self.last_collected_id = int(pd.ids[i])
        self.last_collect_time = time.time()
        self.rebuild_filtered()
        self._set_app_notice(f"Сбор отмечен: {pd.names[i]} ({dist:.0f} м). Отменить — «Отменить сбор».", 4.0)
        print(f"[loot] Собран {pd.names[i]} ({pd.groups[i]}) id={pd.ids[i]} на расстоянии {dist:.1f} м")

    def undo_last_collect(self):
        if self.last_collected_id is None:
            self._set_app_notice("Отменять нечего: в этой сессии сбор ещё не отмечался", 2.5)
            return
        self.storage.remove_collected(self.last_collected_id)
        print(f"[loot] Сбор отменён: id={self.last_collected_id}")
        self.last_collected_id = None
        self.rebuild_filtered()
        self._set_app_notice("Последний сбор отменён", 2.5)
        self.map_win.canvas.update()

    def restore_collected(self, point_id: int) -> bool:
        """Снять отметку сбора с метки (вернуть её на карту).

        Используется переключателем «Скрытые метки»: клик по полупрозрачной
        собранной метке или ПКМ → «Вернуть метку».
        """
        try:
            pid = int(point_id)
        except (TypeError, ValueError):
            return False
        pd = self.points_db
        idx = None
        index_by_id = getattr(pd, "index_by_id", None)
        if isinstance(index_by_id, dict):
            idx = index_by_id.get(pid)
        try:
            self.storage.remove_collected(pid)
        except Exception as exc:
            print(f"[loot] Не удалось вернуть метку id={pid}: {exc}")
            return False
        if getattr(self, "last_collected_id", None) == pid:
            self.last_collected_id = None
        self.rebuild_filtered()
        name = pd.names[idx] if idx is not None and hasattr(pd, "names") else f"id={pid}"
        print(f"[loot] Метка возвращена (сбор отменён): {name} id={pid}")
        self._set_app_notice(f"Метка возвращена на карту: {name}", 3.0)
        after = getattr(self, "_after_collect_changed", None)
        if callable(after):
            try:
                after()
            except Exception:
                pass
        else:
            map_win = getattr(self, "map_win", None)
            if map_win is not None and getattr(map_win, "canvas", None) is not None:
                map_win.canvas.update()
            hud = getattr(self, "hud", None)
            if hud is not None and hasattr(hud, "set_targets") and hasattr(self, "service"):
                try:
                    self._update_hud(self.service.get_snapshot(), refresh_targets=True)
                except Exception:
                    pass
        return True

    # -------------------------------------------------------------- filters
    def open_filters(self):
        parent = self.map_win if self.map_win.isVisible() else self.hud
        dlg = FilterDialog(self.points_db.categories, self.active_types, parent,
                           layer=getattr(self, "target_layer", "all"),
                           data_dir=getattr(self.points_db, "data_dir", "data"))
        if dlg.exec():
            self.set_active_types(dlg.get_selected_types(), source="dialog")
            self.set_target_layer(dlg.get_selected_layer(), source="dialog")

    # ------------------------------------------------------------------ map
    def show_map_window(self):
        """Показать главное окно карты."""
        self.map_win.show_window()
        hud = getattr(self, "hud", None)
        if hud is not None and not hud.isVisible():
            hud.show()
        self._sync_tray_actions()

    def hide_map_window(self):
        """Скрыть карту в трей; оверлей HUD остаётся на экране."""
        if self.map_win.isVisible():
            self.map_win.hide()
        self._sync_tray_actions()

    def toggle_map_window(self):
        if self.map_win.isVisible():
            self.hide_map_window()
        else:
            self.show_map_window()

    def set_player_position_from_map(self, mx: float, my: float):
        self.service.set_position(float(mx), float(my))
        self._set_app_notice(
            f"Позиция задана: X {mx:.0f}, Y {my:.0f}. Настраиваю масштаб миникарты по кадру игры…", 4.0
        )

    # ----------------------------------------------------------- diagnostics
    def save_diagnostics(self):
        try:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            folder = os.path.join(DEBUG_DIR, f"diag_{stamp}")
            os.makedirs(folder, exist_ok=True)
            snap = self.service.get_snapshot()
            frame = self.service.grab_frame()
            report = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "snapshot": asdict(snap),
                "settings": self.settings,
                "active_types": sorted(self.active_types),
                "target_layer": getattr(self, "target_layer", "all"),
                "service": {
                    "has_pos": self.service.has_pos,
                    "map_x": self.service.map_x,
                    "map_y": self.service.map_y,
                    "k": self.service.k,
                    "misses": self.service._misses,
                    "paused": self.service._paused,
                    "was_map_open": self.service._was_map_open,
                    "calib_ok_this_open": self.service._calib_ok_this_open,
                    "map_detail": self.service._map_detail,
                    "map_open_frames": self.service._map_open_frames,
                    "k_tune_pending": self.service._k_tune_pending,
                    "last_inliers": self.service._last_inliers,
                    "index_ready": bool(self.service.calibrator.ready),
                    "build_error": self.service.calibrator.build_error,
                    "calibrator_last_stats": dict(self.service.calibrator.last_stats or {}),
                },
                "map_win_visible": bool(self.map_win.isVisible()),
                "hud_interactive": bool(self.hud.interactive_mode),
            }

            # окно игры (отдельный finder, без вмешательства в рабочий поток)
            try:
                finder = GameWindowFinder(self.settings["capture"]["game_exes"])
                geom = finder.current(rescan_interval=0.0)
                report["window"] = asdict(geom) if geom is not None else None
            except Exception as exc:
                report["window"] = {"error": str(exc)}

            if frame is not None:
                h, w = frame.shape[:2]
                report["frame_size"] = [w, h]
                cv2.imwrite(os.path.join(folder, "frame.png"), frame)

                g = self.service.geom
                half = int(round(g.radius * 1.45))
                cx, cy = int(round(g.cx)), int(round(g.cy))
                x0, x1 = max(0, cx - half), min(w, cx + half)
                y0, y1 = max(0, cy - half), min(h, cy + half)
                if x1 > x0 and y1 > y0:
                    crop = frame[y0:y1, x0:x1]
                    zoom = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                    cv2.imwrite(os.path.join(folder, "minimap_zoom.png"), zoom)

                try:
                    ui = self.service.ui
                    report["ui_score"] = float(ui.score(frame))
                    report["ui_threshold"] = float(self.service.map_threshold)
                    if getattr(ui, "last_scores", None):
                        report["ui_scores"] = {str(k): float(v) for k, v in ui.last_scores.items()}
                except Exception as exc:
                    report["ui_score_error"] = str(exc)

                try:
                    if self.service.calibrator.ready:
                        res = self.service.calibrator.locate(frame)
                        report["fullmap_attempt"] = None if res is None else {
                            "scale": res.scale, "angle_deg": res.angle_deg,
                            "inliers": res.inliers, "matches": res.matches,
                            "inlier_ratio": res.inlier_ratio, "level": res.level,
                        }
                        report["fullmap_last_stats"] = dict(self.service.calibrator.last_stats or {})
                except Exception as exc:
                    report["fullmap_attempt_error"] = str(exc)

                try:
                    tpl = self.service.minimap.build_template(frame, self.service.k)
                    report["minimap_template_energy"] = None if tpl is None else float(tpl.energy)
                except Exception as exc:
                    report["minimap_template_error"] = str(exc)
            else:
                report["frame"] = None

            with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            self._set_app_notice(f"Диагностика сохранена: {folder}", 5.0)
            print(f"[diag] Сохранено: {folder}")
        except Exception as exc:
            traceback.print_exc()
            self._set_app_notice(f"Ошибка диагностики: {exc}", 5.0)

    # ------------------------------------------------------------------ quit
    def quit_app(self):
        self._cleanup()
        self.qt_app.quit()

    def _cleanup(self):
        if getattr(self, "_cleaned", False):
            return
        self._cleaned = True
        try:
            if self.timer.isActive():
                self.timer.stop()
        except Exception:
            pass
        try:
            if self.hotkeys_manager is not None:
                self.hotkeys_manager.stop()
                self.hotkeys_manager = None
        except Exception:
            pass
        try:
            if self.listener is not None:
                self.listener.stop()
        except Exception:
            pass
        try:
            tray = getattr(self, "tray", None)
            if tray is not None:
                tray.hide()
        except Exception:
            pass
        try:
            overlay = getattr(self, "minimap_overlay", None)
            if overlay is not None:
                overlay.hide()
        except Exception:
            pass
        try:
            hud = getattr(self, "hud", None)
            if hud is not None:
                hud.hide()
        except Exception:
            pass
        try:
            map_win = getattr(self, "map_win", None)
            if map_win is not None:
                map_win.hide()
        except Exception:
            pass
        try:
            self.service.stop()
            self.service.grabber.close()
        except Exception:
            pass
        try:
            self.storage.close()
        except Exception:
            pass


def _dir_arrow(dx: float, dy: float) -> str:
    angle = math.degrees(math.atan2(-dy, dx))  # экранная ось Y вниз, север = вверх
    dirs = ["→", "↗", "↑", "↖", "←", "↙", "↓", "↘"]
    idx = int(round(angle / 45.0)) % 8
    return dirs[idx]


def main() -> int:
    _ensure_stdio()
    enable_dpi_awareness()
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Genshin Smart Overlay")
    app.setWindowIcon(make_app_icon())
    try:
        ensure_data()
    except Exception as exc:
        traceback.print_exc()
        QMessageBox.critical(
            None, "Genshin Smart Overlay",
            "Не удалось подготовить данные карты (data/full_db.json, teyvat_map.jpg):\n"
            f"{exc}\n\nПроверьте интернет-соединение или запустите:\n"
            r".venv\Scripts\python.exe setup_data.py",
        )
        return 1
    controller = OverlayApp(app)
    app._controller = controller  # держим ссылку на время работы
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
