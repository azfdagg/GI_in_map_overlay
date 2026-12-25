"""Захват только клиентской области окна Genshin Impact.

Оверлей не читает память игры и не внедряется в процесс — он находит окно
процесса ``GenshinImpact.exe`` (или ``YuanShen.exe``) и снимает с экрана только
его клиентскую область. Кадр приводится к нормированному виду: высота 1080,
ширина зависит от соотношения сторон. Все UI-координаты считаются в этой
нормированной системе, поэтому 1920x1080, 2560x1440 и 3840x2160 работают
одинаково.
"""

import ctypes
import ctypes.wintypes as wt
import os
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import mss
import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
DWMWA_CLOAKED = 14

WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsWindowVisible.restype = wt.BOOL
user32.IsIconic.argtypes = [wt.HWND]
user32.IsIconic.restype = wt.BOOL
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetWindowThreadProcessId.restype = wt.DWORD
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetClientRect.restype = wt.BOOL
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.ClientToScreen.restype = wt.BOOL
user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetClassNameW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetForegroundWindow.restype = wt.HWND
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.QueryFullProcessImageNameW.argtypes = [
    wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)
]
kernel32.QueryFullProcessImageNameW.restype = wt.BOOL


def enable_dpi_awareness():
    """Чтобы Win32-координаты окна и mss совпадали при масштабировании 125/150%."""
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        pass


def foreground_hwnd() -> int:
    try:
        return int(user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def _process_exe(pid: int) -> str:
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
    finally:
        kernel32.CloseHandle(handle)
    return ""


def _class_name(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    n = user32.GetClassNameW(hwnd, buf, 256)
    return buf.value[:n] if n else ""


def _window_title(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    n = user32.GetWindowTextW(hwnd, buf, 256)
    return buf.value[:n] if n else ""


def _is_cloaked(hwnd) -> bool:
    try:
        cloaked = ctypes.c_int(0)
        res = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wt.HWND(hwnd), DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        return res == 0 and cloaked.value != 0
    except Exception:
        return False


@dataclass
class WindowGeometry:
    hwnd: int
    pid: int
    exe: str
    class_name: str
    title: str
    left: int
    top: int
    width: int
    height: int

    @property
    def rect(self) -> dict:
        return {"left": int(self.left), "top": int(self.top),
                "width": int(self.width), "height": int(self.height)}


def _client_geometry(hwnd, pid: int, exe: str) -> Optional[WindowGeometry]:
    if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd) or _is_cloaked(hwnd):
        return None
    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 160 or h < 120:
        return None
    pt = wt.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return WindowGeometry(
        hwnd=int(hwnd), pid=int(pid), exe=exe, class_name=_class_name(hwnd),
        title=_window_title(hwnd), left=int(pt.x), top=int(pt.y), width=int(w), height=int(h),
    )


class GameWindowFinder:
    """Находит top-level окно процесса игры и отслеживает его клиентский прямоугольник."""

    def __init__(self, exe_names: List[str]):
        self.exe_names = {e.lower() for e in exe_names}
        self._last_scan = 0.0
        self._cached: Optional[WindowGeometry] = None

    def _scan(self) -> Optional[WindowGeometry]:
        candidates: List[tuple] = []

        def callback(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            pid = wt.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if not pid.value:
                return True
            exe = _process_exe(pid.value)
            if exe.lower() not in self.exe_names:
                return True
            geom = _client_geometry(hwnd, pid.value, exe)
            if geom is None:
                return True
            is_unity = _class_name(hwnd).lower() == "unitywndclass"
            area = geom.width * geom.height
            candidates.append((1 if is_unity else 0, area, geom))
            return True

        try:
            user32.EnumWindows(WNDENUMPROC(callback), 0)
        except Exception as exc:
            print(f"[capture] EnumWindows: {exc}")
        if not candidates:
            return None
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        return candidates[0][2]

    def current(self, rescan_interval: float = 1.0) -> Optional[WindowGeometry]:
        now = time.monotonic()
        if self._cached is not None:
            geom = _client_geometry(self._cached.hwnd, self._cached.pid, self._cached.exe)
            if geom is not None and now - self._last_scan < rescan_interval * 4:
                self._cached = geom
                return geom
        if now - self._last_scan < rescan_interval:
            return None
        self._last_scan = now
        self._cached = self._scan()
        return self._cached


class ScreenGrabber:
    """Захват кадров через mss с нормированием размера под 1080p-координаты."""

    def __init__(self, target_height: int = 1080, fallback_to_monitor: bool = True):
        self.target_height = int(target_height)
        self.fallback_to_monitor = bool(fallback_to_monitor)
        self._sct = None
        self.using_fallback = False

    def _sct_obj(self):
        if self._sct is None:
            self._sct = mss.mss()
        return self._sct

    def _region_for(self, geom: Optional[WindowGeometry]) -> Optional[dict]:
        if geom is not None:
            self.using_fallback = False
            return geom.rect
        if not self.fallback_to_monitor:
            return None
        try:
            mon = self._sct_obj().monitors[1]
        except Exception:
            return None
        self.using_fallback = True
        return {"left": int(mon["left"]), "top": int(mon["top"]),
                "width": int(mon["width"]), "height": int(mon["height"])}

    def grab(self, geom: Optional[WindowGeometry]) -> Optional[np.ndarray]:
        """Снимок клиентской области окна (или монитора в fallback-режиме) в BGR."""
        region = self._region_for(geom)
        if region is None or region["width"] < 8 or region["height"] < 8:
            return None
        try:
            shot = self._sct_obj().grab(region)
        except Exception:
            return None
        arr = np.asarray(shot)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        return np.ascontiguousarray(arr[:, :, :3])

    def normalize(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        th = self.target_height
        tw = max(1, int(round(w * th / float(h))))
        if w == tw and h == th:
            return bgr
        interp = cv2.INTER_AREA if h > th else cv2.INTER_LINEAR
        return cv2.resize(bgr, (tw, th), interpolation=interp)

    def grab_normalized(self, geom: Optional[WindowGeometry]) -> Optional[np.ndarray]:
        bgr = self.grab(geom)
        if bgr is None:
            return None
        return self.normalize(bgr)

    def close(self):
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
