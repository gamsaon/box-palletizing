"""Offline orientation and bounding-box extent of a rolled prism, in millimetres.

The reference plane is zero. No tool, robot or camera pose is produced.
"""
import math
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation


class TurnTiming(NamedTuple):
    roll: int
    yaw: int
    early_yaw: bool = False

    def progress(self, t):
        return t**self.roll, 1 - (1-t)**self.yaw if self.early_yaw else t**self.yaw


YAW_FIRST = TurnTiming(2, 2, early_yaw=True)


def hull_half_height(rotation, g):
    """Vertical half-extent of the enclosing box in its current orientation."""
    return abs(rotation[2, :]) @ np.array([g.width_mm, g.length_mm, g.height_mm]) / 2


def stand_path(g, sign, yaw_start, yaw_end, timing=YAW_FIRST):
    """Sample the original orientation schedule including both endpoints.

    Rotate the object's original Y axis up or down through a quarter turn.
    Raising the centre by the vertical half-extent keeps the lowest corner
    on a fixed reference plane throughout the roll. Angles are in radians.
    """
    if not g.side_hex or type(sign) is not int or sign not in (-1, 1):
        raise ValueError('누운 육각기둥과 회전 방향을 확인하세요.')
    if not all(math.isfinite(x) for x in (yaw_start, yaw_end)):
        raise ValueError('회전각을 확인하세요.')
    delta = math.atan2(math.sin(yaw_end - yaw_start), math.cos(yaw_end - yaw_start))
    for t in np.linspace(0., 1., 31):
        roll_t, yaw_t = timing.progress(t)
        yaw = Rotation.from_euler('z', yaw_start + yaw_t * delta)
        roll = Rotation.from_euler('x', sign * roll_t * math.pi / 2)
        orientation = (yaw * roll).as_matrix()
        yield orientation, hull_half_height(orientation, g)
