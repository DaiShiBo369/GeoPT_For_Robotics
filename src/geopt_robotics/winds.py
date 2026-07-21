from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Wind:
    split: str
    speed: float
    yaw_deg: float

    @property
    def case_id(self) -> str:
        yaw = f"m{abs(self.yaw_deg):g}" if self.yaw_deg < 0 else f"p{self.yaw_deg:g}"
        return f"u{self.speed:g}_yaw_{yaw}".replace(".", "p")

    @property
    def vector(self) -> tuple[float, float, float]:
        """Velocity for wind arriving from the robot's +x-forward direction."""
        yaw = math.radians(self.yaw_deg)
        return -self.speed * math.cos(yaw), -self.speed * math.sin(yaw), 0.0


def configured_winds(config: dict) -> list[Wind]:
    result = []
    for split in ("train", "validation", "test"):
        result.extend(Wind(split, float(speed), float(yaw)) for speed, yaw in config["winds"][split])
    ids = [wind.case_id for wind in result]
    if len(ids) != len(set(ids)):
        raise ValueError("Wind configuration produces duplicate case ids")
    return result


def select_winds(winds: Iterable[Wind], split: str | None = None) -> list[Wind]:
    return [wind for wind in winds if split is None or wind.split == split]
