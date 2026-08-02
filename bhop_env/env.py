from __future__ import annotations

import math
import random
import time
from typing import Optional

import numpy as np
import gymnasium as gym

from .state import (
    OBSERVATION_SPACE, encode_observation, horizontal_speed, progress,
)
from .actions import ACTION_SPACE, GameInput, decode_action, shortest_angle_delta
from .memory import MemoryReader, InputInjector
from .config import (
    ENABLE_STYLE_SHAPING,
    W_SPEED, W_PROGRESS, TIME_PENALTY, FINISH_BONUS, FALL_PENALTY,
    MAX_EPISODE_TICKS, PROCESS_NAME, TRACK_START,
    RESPAWN_YAW_DEG, RESPAWN_STRAFE, RESPAWN_BOUNDS_RADIUS, RESPAWN_TIMEOUT_S,
    RESPAWN_YAW_JITTER_DEG, RESPAWN_JITTER_PERIOD_TICKS, RESPAWN_JUMP_PERIOD_TICKS,
    FALL_SNAP_DISTANCE, EPISODE_START_YAW_DEG,
    STRAFE_MIN_DWELL_TICKS, YAW_MIN_DWELL_TICKS,
    STALL_TIMEOUT_TICKS, STALL_PROGRESS_EPSILON, STALL_PENALTY,
    HARD_OUT_OF_BOUNDS_Z, OUT_OF_BOUNDS_PENALTY,
    BACKWARD_FACING_PENALTY, BACKWARD_FACING_MIN_SPEED,
)


class BhopEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, process_name: str = PROCESS_NAME, reader: Optional[object] = None):
        super().__init__()
        self.observation_space = OBSERVATION_SPACE
        self.action_space = ACTION_SPACE

        # Allow injecting a FakeReader for offline testing of env logic.
        self.reader = reader if reader is not None else MemoryReader(process_name)
        self.injector = None
        if isinstance(self.reader, MemoryReader):
            self.injector = InputInjector(self.reader)

        self._prev_speed = 0.0
        self._prev_progress = 0.0
        self._prev_pos: Optional[tuple] = None
        self._strafe_dir: Optional[str] = None
        self._strafe_dir_ticks = 0
        self._yaw_dir: Optional[int] = None
        self._yaw_dir_ticks = 0
        self._best_progress = 0.0
        self._ticks_since_progress = 0
        self._ticks = 0

    # -- helpers -------------------------------------------------------------

    def _wait_for_next_tick(self, last_tick: int, timeout_s: float = 1.0) -> None:
        if not hasattr(self.reader, "read_tick"):
            time.sleep(1.0 / 100.0)
            return
        deadline = time.time() + timeout_s
        while self.reader.read_tick() == last_tick:
            if time.time() > deadline:
                return  # give up rather than hang; step will just be noisier
            time.sleep(0.0002)

    def _get_state(self):
        return self.reader.read()

    def _within_spawn_bounds(self, s) -> bool:
        dx = s.pos_x - TRACK_START[0]
        dy = s.pos_y - TRACK_START[1]
        return (dx * dx + dy * dy) <= RESPAWN_BOUNDS_RADIUS ** 2

    def _respawn(self) -> None:
        move_left = RESPAWN_STRAFE == "left"
        move_right = RESPAWN_STRAFE == "right"

        deadline = time.time() + RESPAWN_TIMEOUT_S
        tick_count = 0
        target_yaw = RESPAWN_YAW_DEG
        while time.time() < deadline:
            s = self._get_state()
            if self._within_spawn_bounds(s):
                break
            if tick_count % RESPAWN_JITTER_PERIOD_TICKS == 0:
                target_yaw = RESPAWN_YAW_DEG + random.uniform(
                    -RESPAWN_YAW_JITTER_DEG, RESPAWN_YAW_JITTER_DEG
                )
            yaw_delta = shortest_angle_delta(s.yaw_deg, target_yaw)
            jump = (tick_count % RESPAWN_JUMP_PERIOD_TICKS == 0)
            cmd = GameInput(yaw_delta, move_left, move_right, jump)

            last_tick = self.reader.read_tick() if hasattr(self.reader, "read_tick") else 0
            self.injector.apply(cmd, current_yaw_deg=s.yaw_deg)
            self._wait_for_next_tick(last_tick)
            tick_count += 1
        else:
            print("WARN: _respawn() timed out waiting to land back at spawn — "
                  "check RESPAWN_* config and WRITE_OFFSETS.")

        self.injector.release_all()

    def _face_direction(self, target_yaw_deg: float, max_ticks: int = 60,
                         tolerance_deg: float = 5.0) -> None:
        for _ in range(max_ticks):
            s = self._get_state()
            delta = shortest_angle_delta(s.yaw_deg, target_yaw_deg)
            if abs(delta) <= tolerance_deg:
                break
            last_tick = self.reader.read_tick() if hasattr(self.reader, "read_tick") else 0
            self.injector.apply(GameInput(delta, False, False, False), current_yaw_deg=s.yaw_deg)
            self._wait_for_next_tick(last_tick)
        self.injector.release_all()

    # -- gym API -------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.injector is not None:
            self._respawn()
            self._face_direction(EPISODE_START_YAW_DEG)

        s = self._get_state()
        self._prev_speed = horizontal_speed(s)
        self._prev_progress = progress(s)
        self._prev_pos = (s.pos_x, s.pos_y, s.pos_z)
        self._strafe_dir = None
        self._strafe_dir_ticks = 0
        self._yaw_dir = None
        self._yaw_dir_ticks = 0
        self._best_progress = self._prev_progress
        self._ticks_since_progress = 0
        self._ticks = 0
        return encode_observation(s), {}

    def step(self, action: np.ndarray):
        cmd = decode_action(action)

        # Human-repeatability guard (always on, not gated by ENABLE_STYLE_SHAPING
        # - this is a capability limit, not a stylistic preference): block a
        # strafe-direction flip if the current direction hasn't been held for
        # STRAFE_MIN_DWELL_TICKS yet. Neutral ticks (deadzone) neither advance
        # nor reset the dwell counter - only an actual flip attempt is checked
        # against it.
        strafe_dir = "left" if cmd.move_left else ("right" if cmd.move_right else None)
        if (strafe_dir is not None and self._strafe_dir is not None
                and strafe_dir != self._strafe_dir and self._strafe_dir_ticks < STRAFE_MIN_DWELL_TICKS):
            cmd.move_left = False
            cmd.move_right = False
        elif strafe_dir is not None:
            if strafe_dir != self._strafe_dir:
                self._strafe_dir = strafe_dir
                self._strafe_dir_ticks = 0
            else:
                self._strafe_dir_ticks += 1

        # Same idea for the continuous view-turn axis: btn_turnleft/btn_turnright
        # are discrete keypresses under the hood (see viewangle.md), so a
        # direction reversal is subject to the same dwell requirement.
        if cmd.yaw_delta_deg != 0.0:
            yaw_dir = 1 if cmd.yaw_delta_deg > 0 else -1
            if (self._yaw_dir is not None and yaw_dir != self._yaw_dir
                    and self._yaw_dir_ticks < YAW_MIN_DWELL_TICKS):
                cmd.yaw_delta_deg = 0.0
            else:
                if yaw_dir != self._yaw_dir:
                    self._yaw_dir = yaw_dir
                    self._yaw_dir_ticks = 0
                else:
                    self._yaw_dir_ticks += 1

        if self.injector is not None:
            s_now = self._get_state()
            self.injector.apply(cmd, current_yaw_deg=s_now.yaw_deg)
            last_tick = self.reader.read_tick() if hasattr(self.reader, "read_tick") else 0
            self._wait_for_next_tick(last_tick)

        s = self._get_state()
        obs = encode_observation(s)

        speed = horizontal_speed(s)
        prog = progress(s)

        out_of_bounds = s.pos_z < HARD_OUT_OF_BOUNDS_Z

        fell = False
        if not out_of_bounds and self._prev_pos is not None:
            dx = s.pos_x - self._prev_pos[0]
            dy = s.pos_y - self._prev_pos[1]
            dz = s.pos_z - self._prev_pos[2]
            if (dx * dx + dy * dy + dz * dz) ** 0.5 > FALL_SNAP_DISTANCE:
                fell = True

        # speed/progress-gain are skipped on the fall tick itself, since
        # they'd otherwise reflect the position teleport, not a real change.
        if out_of_bounds or fell:
            reward = -(OUT_OF_BOUNDS_PENALTY if out_of_bounds else FALL_PENALTY) - TIME_PENALTY
        else:
            speed_gain = speed - self._prev_speed
            progress_gain = prog - self._prev_progress
            reward = (
                W_SPEED * speed_gain
                + W_PROGRESS * progress_gain
                - TIME_PENALTY
            )

            # Disabled: a soft per-tick penalty can't hold under a strictly-speed
            # reward if facing backward ever nets more speed. Needs a sustained-
            # duration hard-terminate instead — see CLAUDE.md's "Open questions".
            # if ENABLE_STYLE_SHAPING and speed > BACKWARD_FACING_MIN_SPEED:
            #     vel_yaw = math.atan2(s.vel_y, s.vel_x)
            #     view_yaw = math.radians(s.yaw_deg)
            #     if math.cos(vel_yaw - view_yaw) < 0.0:
            #         reward -= BACKWARD_FACING_PENALTY

            if prog > self._best_progress + STALL_PROGRESS_EPSILON:
                self._best_progress = prog
                self._ticks_since_progress = 0
            else:
                self._ticks_since_progress += 1

        terminated = False
        truncated = False

        if prog >= 1.0:                      # reached the finish
            reward += FINISH_BONUS
            terminated = True
        elif out_of_bounds or fell:           # failed this attempt
            terminated = True
        elif self._ticks_since_progress >= STALL_TIMEOUT_TICKS:  # gave up / looping
            reward -= STALL_PENALTY
            terminated = True

        self._ticks += 1
        if self._ticks >= MAX_EPISODE_TICKS:
            truncated = True

        self._prev_speed = speed
        self._prev_progress = prog
        self._prev_pos = (s.pos_x, s.pos_y, s.pos_z)

        info = {"speed": speed, "progress": prog}
        return obs, float(reward), terminated, truncated, info

    def close(self):
        if self.injector is not None:
            self.injector.release_all()
