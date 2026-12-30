import copy
import json
import os

DATA_DIR = "data"
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")

DEFAULT_SETTINGS = {
    "layout": {
        "target_height": 1080,
        # Реальная геометрия миникарты Genshin в нормированных 1080p-координатах
        # (измерено по кадру игры 1920x1080: центр — стрелка/начало конуса, N сверху).
        "minimap_center": [167.0, 126.0],
        "minimap_radius": 96.0,
        "ring_inner": 0.28,
        "ring_outer": 0.90,
        "loot_box": [1190, 430, 1480, 660],
    },
    "tracking": {
        "hz": 6.0,
        "minimap_k_default": 0.33,
        # В городах миникарта приближается: реальный масштаб около 0.13–0.15,
        # поэтому нижняя граница должна его покрывать.
        "minimap_k_min": 0.10,
        "minimap_k_max": 0.58,
        "minimap_k_step": 0.02,
        "search_radius": 6,
        "search_radius_loose": 16,
        "ncc_accept": 0.40,
        "tune_min_score": 0.28,
        "min_template_energy": 2.6,
        "kalman_q": 5.0,
        "kalman_r": 0.55,
        "kalman_gate_chi2": 13.8,
        "max_speed_mps": 28.0,
        "miss_uncertain": 3,
        "miss_lost": 10,
        # при серии промахов (например, вход в город и смена масштаба миникарты)
        # пробуем заново подобрать масштаб, не дожидаясь открытия карты
        "retune_after_misses": 2,
        "retune_cooldown": 0.6,
        "retune_low_score": 0.52,
        "channel_weights": [0.50, 0.25, 0.25],
    },
    "calibration": {
        "map_open_threshold": 0.62,
        "map_stable_delay": 0.35,
        "retry_interval": 0.8,
        "refresh_interval": 1.6,
        "ransac_threshold_px": 3.0,
        "ratio_test": 0.80,
    },
    "capture": {
        "game_exes": ["genshinimpact.exe", "yuanshen.exe"],
        "fallback_to_monitor": True,
    },
    "hotkeys": {
        "edit_hud": "f7",
        "calibrate": "f8",
        "map_window": "f9",
        "diagnostics": "f6",
        "loot": "f",
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_settings(path: str = SETTINGS_PATH) -> dict:
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            settings = _merge(settings, loaded)
        except Exception as exc:  # повреждённый файл настроек не должен ронять приложение
            print(f"[settings] Не удалось прочитать {path}: {exc}")
    return settings
