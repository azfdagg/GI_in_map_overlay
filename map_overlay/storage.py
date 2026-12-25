import json
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import List, Optional

# Ключевые слова, которые считаются «постоянным» прогрессом (не респавнятся).
PERMANENT_KEYWORDS = (
    "сундук", "окул", "фея", "испытан", "загад", "усыпальниц",
    "печал", "агат", "ключ", "механизм", "chest", "oculus", "seelie",
)


@dataclass
class Mark:
    id: int
    x: float
    y: float
    title: str
    note: str = ""
    layer: str = "Метки"
    color: str = "#ffb340"
    visible: bool = True
    created_at: float = 0.0
    updated_at: float = 0.0


class Storage:
    """Локальная база: прогресс сбора, пользовательские метки, настройки."""

    def __init__(self, db_path: str = "data/progress.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        c = self.conn
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS collected (
                point_id INTEGER PRIMARY KEY,
                collected_at REAL NOT NULL,
                respawn_hours INTEGER NOT NULL
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS marks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                x REAL NOT NULL,
                y REAL NOT NULL,
                title TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                layer TEXT NOT NULL DEFAULT 'Метки',
                color TEXT NOT NULL DEFAULT '#ffb340',
                visible INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        c.commit()

    # ------------------------------------------------------------------ collected
    def _respawn_hours(self, name: str, group: str) -> int:
        text = f"{name} {group}".lower()
        for kw in PERMANENT_KEYWORDS:
            if kw in text:
                return 0  # навсегда
        return 48  # диковинки/ресурсы/враги — через 48 часов

    def mark_collected(self, point_id: int, name: str, group: str):
        hours = self._respawn_hours(name, group)
        self.conn.execute(
            "INSERT OR REPLACE INTO collected (point_id, collected_at, respawn_hours) VALUES (?, ?, ?)",
            (int(point_id), time.time(), int(hours)),
        )
        self.conn.commit()

    def remove_collected(self, point_id: int):
        self.conn.execute("DELETE FROM collected WHERE point_id = ?", (int(point_id),))
        self.conn.commit()

    def get_active_collected_ids(self) -> set:
        now = time.time()
        self.conn.execute(
            "DELETE FROM collected WHERE respawn_hours > 0 AND (? - collected_at) >= (respawn_hours * 3600)",
            (now,),
        )
        self.conn.commit()
        cur = self.conn.execute("SELECT point_id FROM collected")
        return {int(row[0]) for row in cur.fetchall()}

    # ---------------------------------------------------------------------- marks
    def _row_to_mark(self, row) -> Mark:
        return Mark(
            id=int(row["id"]),
            x=float(row["x"]),
            y=float(row["y"]),
            title=row["title"],
            note=row["note"] or "",
            layer=row["layer"] or "Метки",
            color=row["color"] or "#ffb340",
            visible=bool(row["visible"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def list_marks(self) -> List[Mark]:
        cur = self.conn.execute("SELECT * FROM marks ORDER BY id")
        return [self._row_to_mark(r) for r in cur.fetchall()]

    def get_mark(self, mark_id: int) -> Optional[Mark]:
        cur = self.conn.execute("SELECT * FROM marks WHERE id = ?", (int(mark_id),))
        row = cur.fetchone()
        return self._row_to_mark(row) if row else None

    def add_mark(self, x: float, y: float, title: str, note: str = "", layer: str = "Метки",
                 color: str = "#ffb340", visible: bool = True) -> int:
        now = time.time()
        cur = self.conn.execute(
            "INSERT INTO marks (x, y, title, note, layer, color, visible, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (float(x), float(y), title, note, layer, color, int(visible), now, now),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_mark(self, mark_id: int, **fields):
        allowed = {"x", "y", "title", "note", "layer", "color", "visible"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        if "visible" in updates:
            updates["visible"] = int(bool(updates["visible"]))
        updates["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values())
        vals.append(int(mark_id))
        self.conn.execute(f"UPDATE marks SET {cols} WHERE id = ?", vals)
        self.conn.commit()

    def delete_mark(self, mark_id: int):
        self.conn.execute("DELETE FROM marks WHERE id = ?", (int(mark_id),))
        self.conn.commit()

    def export_marks(self, path: str) -> int:
        marks = self.list_marks()
        data = {
            "version": 1,
            "exported_at": time.time(),
            "marks": [
                {"x": m.x, "y": m.y, "title": m.title, "note": m.note, "layer": m.layer,
                 "color": m.color, "visible": m.visible}
                for m in marks
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return len(marks)

    def import_marks(self, path: str) -> int:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else data.get("marks", [])
        count = 0
        for m in items:
            try:
                self.add_mark(
                    float(m["x"]), float(m["y"]), str(m.get("title", "Метка")),
                    str(m.get("note", "")), str(m.get("layer", "Метки")),
                    str(m.get("color", "#ffb340")), bool(m.get("visible", True)),
                )
                count += 1
            except Exception as exc:
                print(f"[storage] Пропущена метка при импорте: {exc}")
        return count

    # ------------------------------------------------------------------- settings
    def get_setting(self, key: str, default=None):
        cur = self.conn.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = cur.fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return default

    def set_setting(self, key: str, value):
        self.conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        self.conn.commit()

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass
