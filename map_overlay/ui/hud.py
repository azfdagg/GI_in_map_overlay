import ctypes

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .radar import RadarWidget
from .theme import HUD_QSS

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

_user32 = ctypes.windll.user32
if ctypes.sizeof(ctypes.c_void_p) == 8:
    _get_long = _user32.GetWindowLongPtrW
    _set_long = _user32.SetWindowLongPtrW
    _get_long.restype = ctypes.c_longlong
    _set_long.restype = ctypes.c_longlong
    _get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong]
else:
    _get_long = _user32.GetWindowLongW
    _set_long = _user32.SetWindowLongW
    _get_long.restype = ctypes.c_long
    _set_long.restype = ctypes.c_long
    _get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
_user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_uint]


class HudWindow(QWidget):
    """Компактная панель поверх игры: статус, радар, ближайшие цели, меню, подсказки."""

    WIDTH = 316

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.interactive_mode = False
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedWidth(self.WIDTH)
        self.setStyleSheet(HUD_QSS)

        # Содержимое живёт в дочернем root-виджете. У самого HUD нет layout'а:
        # Qt не пересчитывает высоту верхнего окна по устаревшему sizeHint (из-за
        # word-wrap меток Windows/Qt расходились в высоте и сыпали
        # QWindowsWindow::setGeometry). Высоту считаем сами через heightForWidth.
        self.root = QWidget(self)
        self.root.setObjectName("hudRoot")
        root = QVBoxLayout(self.root)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # --- статус -----------------------------------------------------------
        status_card = QFrame()
        status_card.setObjectName("card")
        sl = QVBoxLayout(status_card)
        sl.setContentsMargins(10, 8, 10, 8)
        sl.setSpacing(3)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.dot_lbl = QLabel("●")
        self.dot_lbl.setStyleSheet("color: #ffd166; font-size: 15px; background: transparent;")
        head.addWidget(self.dot_lbl)
        self.title_lbl = QLabel("Запуск…")
        self.title_lbl.setStyleSheet("color: #ffffff; font-size: 13px; font-weight: bold; background: transparent;")
        head.addWidget(self.title_lbl, 1)
        self.fps_lbl = QLabel("")
        self.fps_lbl.setStyleSheet("color: #6f7d8f; font-size: 10px; background: transparent;")
        head.addWidget(self.fps_lbl)
        sl.addLayout(head)
        self.sub_lbl = QLabel("")
        self.sub_lbl.setWordWrap(True)
        self.sub_lbl.setStyleSheet("color: #a8b6c8; font-size: 11px; background: transparent;")
        sl.addWidget(self.sub_lbl)
        root.addWidget(status_card)

        # --- радар ------------------------------------------------------------
        radar_card = QFrame()
        radar_card.setObjectName("card")
        rl = QVBoxLayout(radar_card)
        rl.setContentsMargins(8, 8, 8, 8)
        self.radar = RadarWidget(app.mapdata)
        rl.addWidget(self.radar)
        root.addWidget(radar_card)

        # --- ближайшие цели ---------------------------------------------------
        list_card = QFrame()
        list_card.setObjectName("card")
        ll = QVBoxLayout(list_card)
        ll.setContentsMargins(10, 8, 10, 8)
        self.list_lbl = QLabel("Ожидание привязки…")
        self.list_lbl.setWordWrap(True)
        self.list_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.list_lbl.setStyleSheet("color: #e6edf3; font-size: 12px; background: transparent;")
        ll.addWidget(self.list_lbl)
        root.addWidget(list_card)

        # --- подсказка по горячим клавишам (всегда в окне, не в консоли) -------
        hk = app.settings.get("hotkeys", {}) if isinstance(app.settings, dict) else {}
        key_map = str(hk.get("map_window", "f9")).upper()
        key_diag = str(hk.get("diagnostics", "f6")).upper()
        key_hud = str(hk.get("edit_hud", "f7")).upper()
        key_cal = str(hk.get("calibrate", "f8")).upper()
        key_loot = str(hk.get("loot", "f")).upper()

        self.keys_lbl = QLabel(
            f"{key_hud} — меню  ·  {key_map} — карта  ·  {key_cal} — привязка  ·  "
            f"{key_diag} — диагностика  ·  {key_loot} — сбор  ·  Esc — закрыть"
        )
        self.keys_lbl.setWordWrap(True)
        self.keys_lbl.setStyleSheet("color: #6f7d8f; font-size: 10px; background: transparent;")
        self.keys_lbl.setToolTip("Горячие клавиши настраиваются в data/settings.json → hotkeys")
        root.addWidget(self.keys_lbl)

        # --- меню (только в интерактивном режиме) ------------------------------
        self.panel = QFrame()
        self.panel.setObjectName("panel")
        pl = QVBoxLayout(self.panel)
        pl.setContentsMargins(8, 8, 8, 8)
        pl.setSpacing(6)

        self.btn_map = QPushButton(f"Карта и метки  ·  {key_map}")
        self.btn_map.setObjectName("primary")
        self.btn_map.clicked.connect(app.toggle_map_window)
        pl.addWidget(self.btn_map)

        self.btn_filters = QPushButton("Отслеживаемые цели (фильтр)")
        self.btn_filters.clicked.connect(app.open_filters)
        pl.addWidget(self.btn_filters)

        self.btn_undo = QPushButton("Отменить последний сбор")
        self.btn_undo.clicked.connect(app.undo_last_collect)
        pl.addWidget(self.btn_undo)

        self.btn_diag = QPushButton(f"Диагностика  ·  {key_diag}")
        self.btn_diag.clicked.connect(app.save_diagnostics)
        pl.addWidget(self.btn_diag)

        self.btn_quit = QPushButton("Выход")
        self.btn_quit.setObjectName("danger")
        self.btn_quit.clicked.connect(app.quit_app)
        pl.addWidget(self.btn_quit)

        self.hint_lbl = QLabel(f"{key_hud} — скрыть меню и вернуть «сквозной» режим")
        self.hint_lbl.setWordWrap(True)
        self.hint_lbl.setStyleSheet("color: #6f7d8f; font-size: 10px; background: transparent;")
        pl.addWidget(self.hint_lbl)

        self.panel.hide()
        root.addWidget(self.panel)
        root.addStretch(1)

        self.move(14, 300)
        self._fit_height()
        self.set_click_through(True)

    # ---------------------------------------------------------------- geometry
    def event(self, event):
        # QLabel с word-wrap присылает LayoutRequest после смены текста; к этому
        # моменту layout уже знает свежую heightForWidth — подгоняем высоту окна.
        if event.type() == QEvent.Type.LayoutRequest:
            self._fit_height()
        return super().event(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_height()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        root = getattr(self, "root", None)
        if root is not None:
            root.setGeometry(self.rect())

    def _fit_height(self):
        """Подогнать высоту окна HUD под содержимое с учётом heightForWidth."""
        root = getattr(self, "root", None)
        layered = root.layout() if root is not None else None
        if layered is None:
            return
        layered.activate()
        w = int(self.WIDTH)
        h = layered.totalHeightForWidth(w)
        if h is None or h < 0:
            h = layered.sizeHint().height()
        h = max(int(h), int(layered.minimumSize().height()), 1)
        if self.width() != w or self.height() != h:
            self.resize(w, h)
        if root.geometry() != self.rect():
            root.setGeometry(self.rect())

    # ------------------------------------------------------------------ status
    def set_status(self, color_hex: str, title: str, subtitle: str, fps: float = 0.0):
        self.dot_lbl.setStyleSheet(f"color: {color_hex}; font-size: 15px; background: transparent;")
        self.title_lbl.setText(title)
        self.sub_lbl.setText(subtitle)
        self.sub_lbl.setVisible(bool(subtitle))
        self.fps_lbl.setText(f"{fps:.0f} к/с" if fps > 0 else "")
        self._fit_height()

    def set_targets(self, html: str):
        self.list_lbl.setText(html)
        self._fit_height()

    # ------------------------------------------------------------ click-through
    def _apply_style(self):
        hwnd = int(self.winId())
        style = int(_get_long(hwnd, GWL_EXSTYLE))
        if self.interactive_mode:
            style &= ~(WS_EX_TRANSPARENT | WS_EX_NOACTIVATE)
        else:
            style |= WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
        style |= WS_EX_LAYERED
        _set_long(hwnd, GWL_EXSTYLE, style)
        _user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED)

    def set_click_through(self, enable: bool):
        self.interactive_mode = not enable
        self.panel.setVisible(not enable)
        self._apply_style()
        self._fit_height()
        if not enable:
            self.raise_()
            self.activateWindow()

    def toggle_interactive(self):
        self.set_click_through(self.interactive_mode)  # инвертирует режим
