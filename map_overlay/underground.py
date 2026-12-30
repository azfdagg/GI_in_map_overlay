"""Подземные карты HoYoLAB (слои/этажи из /v2/map/point_group).

Интерактивная карта HoYoLAB хранит подземные локации как группы этажей
(``point_group``). У каждого этажа есть PNG-подложка с прозрачностью и
прямоугольник привязки в мировых координатах HoYoLAB (``l_x..r_x``,
``l_y..r_y``), а также списки точек, лежащих на этом этаже, и входов
(пещеры, подземные точки телепортации).

Модуль не зависит от Qt: он только читает ``data/underground.json`` и
предоставляет данные для ``PointDatabase`` и окна карты. Если файла нет
(например, данные ещё не скачаны), создаётся пустой объект — приложение
продолжает работать без подземных слоёв.
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


_FLOOR_SUFFIX_RE = re.compile(r"_[BL]\d+\s*$")


def clean_floor_name(name: str) -> str:
    """Убрать технический суффикс этажа (``_B1``/``_L2``) из названия локации."""
    return _FLOOR_SUFFIX_RE.sub("", str(name or "")).strip()


@dataclass
class Floor:
    id: int
    name: str
    short: str
    group_id: int
    lx: float
    ly: float
    rx: float
    ry: float
    file: str
    image_path: str
    point_ids: Tuple[int, ...] = ()
    entrance_ids: Tuple[int, ...] = ()

    @property
    def label(self) -> str:
        return self.short or self.name or f"Этаж {self.id}"


@dataclass
class UndergroundGroup:
    id: int
    name: str
    entrance_x: float
    entrance_y: float
    default_floor_index: int
    floors: List[Floor] = field(default_factory=list)

    @property
    def floor_ids(self) -> List[int]:
        return [f.id for f in self.floors]

    @property
    def title(self) -> str:
        """Человекочитаемое название локации (для списка и подсказок)."""
        clean = clean_floor_name(self.name)
        if clean and clean.lower() not in ("тейват", "teyvat"):
            return clean
        if self.floors:
            first = clean_floor_name(self.floors[0].name)
            if first:
                return first
        return f"Подземелье {self.id}"

    def default_floor(self) -> Optional[Floor]:
        if not self.floors:
            return None
        idx = int(self.default_floor_index)
        if idx < 0 or idx >= len(self.floors):
            idx = 0
        return self.floors[idx]


class UndergroundData:
    """Загруженные группы/этажи подземных карт и связи с точками."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.json_path = os.path.join(data_dir, "underground.json")
        self.image_dir = os.path.join(data_dir, "underground")
        self.groups: List[UndergroundGroup] = []
        self.groups_by_id: Dict[int, UndergroundGroup] = {}
        self.floors_by_id: Dict[int, Floor] = {}
        self.point_to_floor: Dict[int, Floor] = {}
        self.point_groups: Dict[int, List[int]] = {}
        self._load()

    # ---------------------------------------------------------------- load
    def _load(self):
        if not os.path.isfile(self.json_path):
            return
        try:
            with open(self.json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            print(f"[underground] Не удалось прочитать {self.json_path}: {exc}")
            return
        for g in raw.get("groups") or []:
            if not isinstance(g, dict):
                continue
            try:
                gid = int(g["id"])
            except (KeyError, TypeError, ValueError):
                continue
            group = UndergroundGroup(
                id=gid,
                name=str(g.get("name") or ""),
                entrance_x=float(g.get("entrance_x") or 0.0),
                entrance_y=float(g.get("entrance_y") or 0.0),
                default_floor_index=int(g.get("default_floor_index") or 0),
            )
            for f in g.get("floors") or []:
                if not isinstance(f, dict):
                    continue
                try:
                    fid = int(f["id"])
                    lx, ly = float(f["l_x"]), float(f["l_y"])
                    rx, ry = float(f["r_x"]), float(f["r_y"])
                    fname = str(f.get("file") or f"{fid}.png")
                except (KeyError, TypeError, ValueError):
                    continue
                if rx <= lx or ry <= ly:
                    continue
                img_path = os.path.join(self.image_dir, os.path.basename(fname))
                floor = Floor(
                    id=fid,
                    name=str(f.get("name") or ""),
                    short=str(f.get("short") or ""),
                    group_id=gid,
                    lx=lx,
                    ly=ly,
                    rx=rx,
                    ry=ry,
                    file=os.path.basename(fname),
                    image_path=img_path,
                    point_ids=tuple(int(x) for x in (f.get("point_ids") or [])),
                    entrance_ids=tuple(int(x) for x in (f.get("entrance_ids") or [])),
                )
                group.floors.append(floor)
            if not group.floors:
                continue
            self.groups.append(group)
            self.groups_by_id[gid] = group
            for floor in group.floors:
                self.floors_by_id[floor.id] = floor
                for pid in floor.point_ids:
                    if pid not in self.point_to_floor:
                        self.point_to_floor[pid] = floor
                for eid in floor.entrance_ids:
                    self.add_point_group(eid, gid)

    # ------------------------------------------------------------- queries
    def add_point_group(self, point_id: int, group_id: int):
        """Связать поверхностную точку (вход/ТП) с подземной группой."""
        lst = self.point_groups.setdefault(int(point_id), [])
        if group_id not in lst:
            lst.append(int(group_id))

    def groups_for_point(self, point_id: int) -> List[int]:
        return list(self.point_groups.get(int(point_id), ()))

    def floor_for_point(self, point_id: int) -> Optional[Floor]:
        return self.point_to_floor.get(int(point_id))

    def group(self, group_id: Optional[int]) -> Optional[UndergroundGroup]:
        if group_id is None:
            return None
        return self.groups_by_id.get(int(group_id))

    def floor(self, floor_id: Optional[int]) -> Optional[Floor]:
        if floor_id is None:
            return None
        return self.floors_by_id.get(int(floor_id))

    def floor_in_group(self, group_id: int, floor_id: int) -> Optional[Floor]:
        group = self.group(group_id)
        if group is None:
            return None
        for floor in group.floors:
            if floor.id == int(floor_id):
                return floor
        return None

    def has_groups(self) -> bool:
        return bool(self.groups)

    def floor_point_ids(self, floor_id: int) -> Tuple[int, ...]:
        floor = self.floor(floor_id)
        return floor.point_ids if floor is not None else ()

    def groups_with_images(self) -> List[UndergroundGroup]:
        return [g for g in self.groups if any(
            os.path.isfile(f.image_path) for f in g.floors
        )]
