"""Фильтр позиции игрока: сглаживание, предсказание, отбраковка выбросов."""

import math

import numpy as np


class PlayerFilter:
    """Фильтр Калмана с моделью «постоянная скорость» в координатах эталонной карты.

    Состояние: [x, y, vx, vy] (пиксели карты, пиксели карты в секунду).
    """

    def __init__(self, q: float = 5.0, r: float = 0.55, max_speed: float = 8.0):
        self.q = float(q)          # СКО шума ускорения, px/с^2
        self.r = float(r)          # дисперсия шума измерения, px^2
        self.max_speed = float(max_speed)
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 9.0, 9.0])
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

    def reset(self, px: float, py: float):
        self.x[:] = [float(px), float(py), 0.0, 0.0]
        self.P = np.diag([9.0, 9.0, 4.0, 4.0])

    def predict(self, dt: float):
        dt = float(np.clip(dt, 0.01, 1.0))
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
