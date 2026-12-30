"""Фильтр позиции игрока: сглаживание, предсказание, отбраковка выбросов."""

import math
from typing import Optional

import numpy as np


def _wrap_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


class PlayerFilter:
    """Фильтр Калмана с моделью «постоянная скорость» в координатах эталонной карты.

    Состояние: [x, y, vx, vy] (пиксели карты, пиксели карты в секунду).
    При наличии направления стрелки игрока вектор скорости мягко доворачивается
    к нему — траектория точки становится прямее и меньше дрожит от шума матчинга.
    """

    def __init__(self, q: float = 5.0, r: float = 0.55, max_speed: float = 8.0):
        self.q = float(q)          # СКО шума ускорения, px/с^2
        self.r = float(r)          # дисперсия шума измерения, px^2
        self.max_speed = float(max_speed)
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 9.0, 9.0])
        self.heading: Optional[float] = None
        self.heading_confidence = 0.0
        self._F = np.eye(4, dtype=np.float64)
        self._H = np.zeros((2, 4), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0

    @property
    def position(self):
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self):
        return float(self.x[2]), float(self.x[3])

    def set_heading(self, heading: Optional[float], confidence: float = 0.0):
        """Задаёт направление стрелки (рад, соглашение координат карты/кадра)."""
        if heading is None or confidence <= 0.0:
            self.heading = None
            self.heading_confidence = 0.0
            return
        conf = float(np.clip(confidence, 0.0, 1.0))
        h = _wrap_angle(heading)
        if self.heading is None:
            self.heading = h
        else:
            # сглаживание по кратчайшей дуге, чтобы шум оценки угла не дёргал курс
            delta = _wrap_angle(h - self.heading)
            alpha = float(np.clip(0.65 * conf, 0.0, 1.0))
            self.heading = _wrap_angle(self.heading + alpha * delta)
        self.heading_confidence = conf

    def _apply_heading(self, dt: float):
        if self.heading is None or self.heading_confidence <= 0.0:
            return
        vx, vy = float(self.x[2]), float(self.x[3])
        speed = math.hypot(vx, vy)
        if speed < 0.05:
            return
        ux, uy = math.cos(self.heading), math.sin(self.heading)
        align = (vx * ux + vy * uy) / speed
        # Если измеренное движение направлено против стрелки (например, игрок
        # пятится/стрелка временно неверно распознана), не навязываем курс.
        if align <= 0.0:
            return
        # Чем ближе текущее движение к направлению стрелки, тем сильнее
        # подавляем боковую составляющую скорости.
        base_w = 0.35 * self.heading_confidence * float(np.clip(dt * 6.0, 0.25, 1.5))
        w = float(np.clip(base_w * (align ** 2), 0.0, 0.45))
        if w <= 0.0:
            return
        nvx = (1.0 - w) * vx + w * speed * ux
        nvy = (1.0 - w) * vy + w * speed * uy
        nv_speed = math.hypot(nvx, nvy)
        if nv_speed <= 1e-9:
            return
        # Сохраняем модуль скорости, меняя только направление.
        scale = speed / nv_speed
        self.x[2] = nvx * scale
        self.x[3] = nvy * scale

    def reset(self, px: float, py: float, vx: float = 0.0, vy: float = 0.0):
        self.x[:] = [float(px), float(py), float(vx), float(vy)]
        self.P = np.diag([9.0, 9.0, 4.0, 4.0])

    def predict(self, dt: float):
        dt = float(np.clip(dt, 0.01, 1.0))
        self._apply_heading(dt)
        F = self._F
        F[0, 2] = dt
        F[1, 3] = dt
        self.x = F @ self.x
        # лёгкое затухание скорости: при потере сигнала позиция не «уезжает»
        self.x[2] *= 0.985
        self.x[3] *= 0.985
        speed = math.hypot(self.x[2], self.x[3])
        if speed > self.max_speed and speed > 0:
            k = self.max_speed / speed
            self.x[2] *= k
            self.x[3] *= k
        q2 = self.q * self.q
        q1 = np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                       [dt ** 3 / 2.0, dt ** 2]], dtype=np.float64) * q2
        Q = np.zeros((4, 4), dtype=np.float64)
        Q[np.ix_([0, 2], [0, 2])] = q1
        Q[np.ix_([1, 3], [1, 3])] = q1
        self.P = F @ self.P @ F.T + Q
        return self.position

    def innovation(self, zx: float, zy: float, r_px: float):
        y = np.array([zx - self.x[0], zy - self.x[1]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (r_px * r_px)
        S = self.P[:2, :2] + R
        d2 = float(y @ np.linalg.solve(S, y))
        return y, S, d2

    def update(self, zx: float, zy: float, r_px: float):
        R = np.eye(2, dtype=np.float64) * (r_px * r_px)
        y = np.array([zx - self.x[0], zy - self.x[1]], dtype=np.float64)
        S = self.P[:2, :2] + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(4, dtype=np.float64) - K @ self._H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return self.position
