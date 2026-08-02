from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from .config import MAX_YAW_RATE_DEG, STRAFE_DEADZONE

N_ACT: int = 3
ACT_YAW: int = 0     # continuous turn: [-1,1] -> [-MAX_YAW_RATE, +MAX_YAW_RATE] deg
ACT_STRAFE: int = 1  # [-1,1]: < -dz => move-left, > dz => move-right, else neither
ACT_JUMP: int = 2    # [-1,1]: > 0 => jump held this tick


@dataclass
class GameInput:
    yaw_delta_deg: float
    move_left: bool
    move_right: bool
    jump: bool


def decode_action(action: np.ndarray) -> GameInput:
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    yaw_delta = float(np.clip(a[ACT_YAW], -1.0, 1.0)) * MAX_YAW_RATE_DEG

    strafe = float(a[ACT_STRAFE])
    move_left = strafe < -STRAFE_DEADZONE
    move_right = strafe > STRAFE_DEADZONE

    jump = float(a[ACT_JUMP]) > 0.0

    return GameInput(
        yaw_delta_deg=yaw_delta,
        move_left=move_left,
        move_right=move_right,
        jump=jump,
    )


def encode_action(
    yaw_delta_deg: float,
    in_moveleft: bool,
    in_moveright: bool,
    in_jump: bool,
) -> np.ndarray:
    yaw = float(np.clip(yaw_delta_deg / MAX_YAW_RATE_DEG, -1.0, 1.0))

    if in_moveright:
        strafe = 1.0
    elif in_moveleft:
        strafe = -1.0
    else:
        strafe = 0.0

    jump = 1.0 if in_jump else -1.0

    return np.array([yaw, strafe, jump], dtype=np.float32)


ACTION_SPACE: spaces.Box = spaces.Box(
    low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
    high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
    dtype=np.float32,
)


def shortest_angle_delta(a_deg: float, b_deg: float) -> float:
    # range is [-180, 180): the antipodal case (b-a == 180 mod 360) resolves
    # to -180.0, never +180.0, since Python's % is always non-negative here.
    return (b_deg - a_deg + 180.0) % 360.0 - 180.0
