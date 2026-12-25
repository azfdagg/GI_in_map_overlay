"""Глобальные горячие клавиши оверлея.

Два независимых механизма:

* ``RegisterHotKey`` (Windows) — основные клавиши и любые сочетания с модификаторами
  (F6–F9, Ctrl+…). Срабатывают, даже когда фокус у игры, в том числе если окно
  игры перекрывает оверлей.
* ``pynput`` (low-level hook) — ненавязчивое наблюдение за одиночными буквами
  (например, ``F``/``А`` для отметки сбора) и резерв, если ``RegisterHotKey``
  не зарегистрировал клавишу. Такие клавиши НЕ перехватываются у игры.

Строки горячих клавиш в ``data/settings.json`` → ``hotkeys``:
``"f9"``, ``"ctrl+shift+m"``, ``"alt+f1"``, ``"pageup"``, ``"f"`` и т.п.
Раскладка русских букв учитывается (``"а"`` = клавиша ``F``).
"""

import ctypes
import ctypes.wintypes as wt
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Optional, Set, Tuple

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
SW_SHOW = 5

# Русская раскладка ЙЦУКЕН → физическая английская клавиша.
RU_LAYOUT = {
    "й": "q", "ц": "w", "у": "e", "к": "r", "е": "t", "н": "y", "г": "u",
    "ш": "i", "щ": "o", "з": "p", "х": "[", "ъ": "]",
    "ф": "a", "ы": "s", "в": "d", "а": "f", "п": "g", "р": "h", "о": "j",
    "л": "k", "д": "l", "ж": ";", "э": "'",
    "я": "z", "ч": "x", "с": "c", "м": "v", "и": "b", "т": "n", "ь": "m",
    "б": ",", "ю": ".", "ё": "`",
}

VK_NAMES = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D,
    "pause": 0x13, "capslock": 0x14, "esc": 0x1B, "escape": 0x1B,
    "space": 0x20, "spacebar": 0x20,
    "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22,
    "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "insert": 0x2D, "ins": 0x2D, "delete": 0x2E, "del": 0x2E,
    "printscreen": 0x2C,
    "`": 0xC0, "~": 0xC0, "-": 0xBD, "_": 0xBD, "=": 0xBB, "+": 0xBB,
    "[": 0xDB, "{": 0xDB, "]": 0xDD, "}": 0xDD, "\\": 0xDC, "|": 0xDC,
    ";": 0xBA, ":": 0xBA, "'": 0xDE, "\"": 0xDE,
    ",": 0xBC, "<": 0xBC, ".": 0xBE, ">": 0xBE, "/": 0xBF, "?": 0xBF,
}
VK_NAMES.update({f"f{i}": 0x6F + i for i in range(1, 25)})  # F1=0x70 … F24=0x87

MOD_NAMES = {
    "ctrl": "ctrl", "control": "ctrl",
    "alt": "alt",
    "shift": "shift",
    "win": "win", "super": "win", "windows": "win",
}
_MOD_FLAGS = {"ctrl": MOD_CONTROL, "alt": MOD_ALT, "shift": MOD_SHIFT, "win": MOD_WIN}

# Клавиши, которые не стоит перехватывать глобально у игры без модификаторов.
_PYNPUT_ONLY_KEYS = {"esc", "escape", "tab", "space", "spacebar",
                     "backspace", "enter", "return"}

_PYNPUT_NAMES = {
    "esc": "esc", "escape": "esc", "tab": "tab", "space": "space",
    "spacebar": "space", "backspace": "backspace", "enter": "enter",
    "return": "enter", "delete": "delete", "del": "delete",
    "insert": "insert", "ins": "insert", "home": "home", "end": "end",
    "pageup": "page_up", "pgup": "page_up", "pagedown": "page_down",
    "pgdn": "page_down", "up": "up", "down": "down", "left": "left",
    "right": "right", "pause": "pause", "capslock": "caps_lock",
    "printscreen": "print_screen",
}
_PYNPUT_MODS = {
    "ctrl": "ctrl", "ctrl_l": "ctrl", "ctrl_r": "ctrl",
    "alt": "alt", "alt_l": "alt", "alt_r": "alt", "alt_gr": "alt",
    "shift": "shift", "shift_l": "shift", "shift_r": "shift",
    "cmd": "win", "cmd_l": "win", "cmd_r": "win",
}


def _normalize_key(part: str) -> str:
    p = part.strip().lower()
    if len(p) == 1 and p in RU_LAYOUT:
        return RU_LAYOUT[p]
    return p


def _normalize_char(ch: Optional[str]) -> Optional[str]:
    if not ch or len(ch) != 1:
        return None
    low = ch.lower()
    return RU_LAYOUT.get(low, low)


def _vk_for(key: str) -> Optional[int]:
    if key in VK_NAMES:
        return VK_NAMES[key]
    if len(key) == 1:
        c = key.upper()
        if ("A" <= c <= "Z") or ("0" <= c <= "9"):
            return ord(c)
    return None


@dataclass(frozen=True)
class HotkeySpec:
    token: str
    raw: str
    mods: FrozenSet[str]
    key: str
    vk: int
    register: bool

    @property
    def mod_flags(self) -> int:
        flags = 0
        for name in self.mods:
            flags |= _MOD_FLAGS[name]
        return flags


def parse_hotkey(spec: str, token: str = "") -> Optional[HotkeySpec]:
    """Разобрать строку вроде ``"ctrl+shift+m"`` или ``"F9"`` в HotkeySpec."""
    if spec is None:
        return None
    text = str(spec).strip()
    if not text:
        return None
    mods: Set[str] = set()
    key_part: Optional[str] = None
    for raw_part in text.split("+"):
        part = raw_part.strip()
        if not part:
            continue
        low = part.lower()
        if low in MOD_NAMES:
            mods.add(MOD_NAMES[low])
        elif key_part is None:
            key_part = part
        else:
            return None  # две обычные клавиши в одной комбинации
    if key_part is None:
        return None
    # Поддержка «page up» / «page down» с пробелом.
    key = _normalize_key(key_part.replace(" ", ""))
    vk = _vk_for(key)
    if vk is None:
        return None
    is_named = key in VK_NAMES
    register = bool(mods) or (is_named and key not in _PYNPUT_ONLY_KEYS)
    return HotkeySpec(token=token, raw=text, mods=frozenset(mods), key=key,
                      vk=vk, register=register)


class GlobalHotkeys:
    """Менеджер глобальных горячих клавиш: RegisterHotKey + pynput.

    ``on_token(token)`` вызывается из фонового потока — обычно это ``queue.put``.
    """

    def __init__(self, bindings: Dict[str, str], on_token: Callable[[str], None],
                 log: Callable[[str], None] = print):
        self.on_token = on_token
        self.log = log
        self.specs: Dict[str, HotkeySpec] = {}
        for token, raw in (bindings or {}).items():
            if raw is None:
                continue
            spec = parse_hotkey(str(raw), token)
            if spec is None:
                self.log(f"[hotkeys] Не распознана комбинация для «{token}»: {raw!r}")
                continue
            self.specs[token] = spec
        self._registered: Set[str] = set()
        self._last_emit: Dict[str, float] = {}
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._reg_thread: Optional[threading.Thread] = None
        self._reg_tid: Optional[int] = None
        self._listener = None
        self._pressed_mods: Set[str] = set()
        self._pynput_active: Dict[str, HotkeySpec] = {}

    # ------------------------------------------------------------- lifecycle
    def start(self):
        to_register = {t: s for t, s in self.specs.items() if s.register}
        if to_register:
            if sys.platform == "win32":
                self._reg_thread = threading.Thread(
                    target=self._register_loop, args=(to_register,),
                    name="OverlayRegisterHotKey", daemon=True,
                )
                self._reg_thread.start()
                self._ready.wait(2.0)
            else:
                self.log("[hotkeys] RegisterHotKey доступен только в Windows — используется pynput")
        self._start_pynput()
        return self

    def stop(self):
        self._stop.set()
        if self._reg_tid is not None and sys.platform == "win32":
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.PostThreadMessageW.argtypes = [wt.DWORD, ctypes.c_uint, wt.WPARAM, wt.LPARAM]
                user32.PostThreadMessageW.restype = wt.BOOL
                user32.PostThreadMessageW(self._reg_tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._reg_thread is not None:
            self._reg_thread.join(timeout=1.0)
            self._reg_thread = None
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    # ------------------------------------------------------------- emitting
    def _emit(self, token: str):
        now = time.monotonic()
        if now - self._last_emit.get(token, 0.0) < 0.20:
            return
        self._last_emit[token] = now
        try:
            self.on_token(token)
        except Exception as exc:
            self.log(f"[hotkeys] Ошибка обработчика {token!r}: {exc}")

    # -------------------------------------------------------- RegisterHotKey
    def _register_loop(self, to_register: Dict[str, HotkeySpec]):
        registered: list[Tuple[int, str]] = []
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.RegisterHotKey.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_uint, ctypes.c_uint]
            user32.RegisterHotKey.restype = wt.BOOL
            user32.UnregisterHotKey.argtypes = [wt.HWND, ctypes.c_int]
            user32.UnregisterHotKey.restype = wt.BOOL
            user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND,
                                           ctypes.c_uint, ctypes.c_uint]
            user32.GetMessageW.restype = ctypes.c_int
            user32.PeekMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND,
                                            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
            user32.PeekMessageW.restype = wt.BOOL
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentThreadId.argtypes = []
            kernel32.GetCurrentThreadId.restype = wt.DWORD

            self._reg_tid = int(kernel32.GetCurrentThreadId())
            # Создаём очередь сообщений потока до регистрации hotkey.
            msg = wt.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

            first_id = 0xB000
            for idx, (token, spec) in enumerate(to_register.items()):
                hotkey_id = first_id + idx
                flags = spec.mod_flags | MOD_NOREPEAT
                if user32.RegisterHotKey(None, hotkey_id, flags, spec.vk):
                    registered.append((hotkey_id, token))
                    self._registered.add(token)
                else:
                    err = ctypes.get_last_error()
                    self.log(f"[hotkeys] RegisterHotKey не сработал для {token}={spec.raw!r} "
                             f"(код {err}) — остаётся pynput")

            if registered:
                self.log("[hotkeys] Глобальные клавиши (RegisterHotKey): " + ", ".join(
                    f"{token}={self.specs[token].raw}" for _, token in registered))
            self._ready.set()

            if not registered:
                return
            while not self._stop.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret == 0 or ret == -1:
                    break
                if msg.message == WM_HOTKEY:
                    hotkey_id = int(msg.wParam)
                    for rid, token in registered:
                        if rid == hotkey_id:
                            self._emit(token)
                            break
        except Exception as exc:
            self.log(f"[hotkeys] Ошибка RegisterHotKey: {exc}")
        finally:
            self._ready.set()
            if registered:
                try:
                    user32 = ctypes.WinDLL("user32", use_last_error=True)
                    user32.UnregisterHotKey.argtypes = [wt.HWND, ctypes.c_int]
                    for hotkey_id, _token in registered:
                        user32.UnregisterHotKey(None, hotkey_id)
                except Exception:
                    pass
            self._reg_tid = None

    # ---------------------------------------------------------------- pynput
    def _start_pynput(self):
        if not self.specs:
            return
        try:
            from pynput import keyboard
        except Exception as exc:
            self.log(f"[hotkeys] pynput недоступен — наблюдаемые клавиши отключены: {exc}")
            return
        self._pynput_active = {t: s for t, s in self.specs.items() if t not in self._registered}
        if self._pynput_active:
            self.log("[hotkeys] Наблюдение через pynput: " + ", ".join(
                f"{token}={spec.raw}" for token, spec in self._pynput_active.items()))

        def on_press(key):
            try:
                self._pynput_event(key, True)
            except Exception:
                pass

        def on_release(key):
            try:
                self._pynput_event(key, False)
            except Exception:
                pass

        try:
            listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            listener.daemon = True
            listener.start()
            self._listener = listener
        except Exception as exc:
            self.log(f"[hotkeys] Не удалось запустить pynput-слушатель: {exc}")

    def _pynput_event(self, key, pressed: bool):
        name = str(getattr(key, "name", "") or "").lower()
        mod = _PYNPUT_MODS.get(name)
        if mod is not None:
            if pressed:
                self._pressed_mods.add(mod)
            else:
                self._pressed_mods.discard(mod)
            return
        if not pressed or not self._pynput_active:
            return
        vk = getattr(key, "vk", None)
        ascii_ch = _normalize_char(getattr(key, "char", None))
        mods = frozenset(self._pressed_mods)
        for token, spec in self._pynput_active.items():
            if spec.mods == mods and self._matches(spec, name, vk, ascii_ch):
                self._emit(token)
                return

    @staticmethod
    def _matches(spec: HotkeySpec, name: str, vk, ascii_ch: Optional[str]) -> bool:
        if spec.key.startswith("f") and spec.key[1:].isdigit():
            if name == spec.key:
                return True
        elif spec.key in _PYNPUT_NAMES:
            if name == _PYNPUT_NAMES[spec.key]:
                return True
        elif len(spec.key) == 1:
            if ascii_ch == spec.key:
                return True
            if ascii_ch is None and vk is not None:
                try:
                    return int(vk) == spec.vk
                except (TypeError, ValueError):
                    return False
        if vk is not None and not (len(spec.key) == 1 and ascii_ch is not None):
            try:
                return int(vk) == spec.vk
            except (TypeError, ValueError):
                return False
        return False
