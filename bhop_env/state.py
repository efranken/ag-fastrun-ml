from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from .config import SPEED_REF, VZ_REF, TRACK_START, TRACK_FINISH, LATERAL_REF

N_OBS: int = 9


@dataclass
class PlayerState:
    pos_x: float
    pos_y: float
    pos_z: float
    vel_x: float
    vel_y: float
    vel_z: float
    yaw_deg: float      # view yaw, degrees
    pitch_deg: float    # view pitch, degrees
    on_ground: bool


def _progress_along_track(pos: np.ndarray) -> float:
    axis = TRACK_FINISH - TRACK_START
    length_sq = float(np.dot(axis, axis))
    if length_sq <= 1e-9:
        return 0.0
    t = float(np.dot(pos - TRACK_START, axis)) / length_sq
    return float(np.clip(t, 0.0, 1.0))


def _lateral_offset(pos: np.ndarray) -> float:
    # 2D cross product of axis and (pos-START) equals |axis| * signed
    # perpendicular distance, so dividing by |axis| gives it directly.
    ax = TRACK_FINISH[0] - TRACK_START[0]
    ay = TRACK_FINISH[1] - TRACK_START[1]
    axis_len = math.hypot(ax, ay)
    if axis_len <= 1e-9:
        return 0.0
    px = pos[0] - TRACK_START[0]
    py = pos[1] - TRACK_START[1]
    return (ax * py - ay * px) / axis_len


def encode_observation(s: PlayerState) -> np.ndarray:
    horiz_speed = math.hypot(s.vel_x, s.vel_y)

    # angle of velocity in world space, and view yaw, both radians
    vel_yaw = math.atan2(s.vel_y, s.vel_x)
    view_yaw = math.radians(s.yaw_deg)
    theta = vel_yaw - view_yaw  # relative angle; sin/cos below make it wrap-safe

    pos = np.array([s.pos_x, s.pos_y, s.pos_z])
    obs = np.array([
        horiz_speed / SPEED_REF,
        math.sin(theta),
        math.cos(theta),
        s.vel_z / VZ_REF,
        1.0 if s.on_ground else 0.0,
        math.sin(view_yaw),
        math.cos(view_yaw),
        _progress_along_track(pos),
        _lateral_offset(pos) / LATERAL_REF,
    ], dtype=np.float32)
    return obs


OBSERVATION_SPACE: spaces.Box = spaces.Box(
    low=np.array([0.0, -1.0, -1.0, -5.0, 0.0, -1.0, -1.0, 0.0, -5.0], dtype=np.float32),
    high=np.array([3.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 5.0], dtype=np.float32),
    dtype=np.float32,
)


def horizontal_speed(s: PlayerState) -> float:
    return math.hypot(s.vel_x, s.vel_y)


def progress(s: PlayerState) -> float:
    return _progress_along_track(np.array([s.pos_x, s.pos_y, s.pos_z]))
