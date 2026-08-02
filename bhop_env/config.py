from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Process / engine
# ---------------------------------------------------------------------------
PROCESS_NAME: str = "hl.exe"
ENGINE_MODULE: str = "hw.dll"      # OFFSETS below are relative to this module's base
CLIENT_MODULE: str = "client.dll"  # some WRITE_OFFSETS live here instead — see WRITE_OFFSETS_MODULE

# ---------------------------------------------------------------------------
# Physics regime — pin fps to match everywhere (BC/PPO/run), never change
# mid-project. WON: fps 100, speed accelerates toward maxvelocity 2000 ups.
# Steam: uncapped fps, speed resets above the 544 ups bhop cap.
# ---------------------------------------------------------------------------
SPEED_REF: float = 2000.0   # WON regime ceiling; use ~544.0 for Steam-cap regime
VZ_REF: float = 400.0       # vertical-velocity normalization scale

TARGET_TICK_RATE_HZ: float = 100.0
FPS_MONITOR_CHECK_STEPS: int = 500     # sampling period, in env steps
FPS_MONITOR_TOLERANCE: float = 0.25    # warn if measured rate is off by >25%

# fastrun map track geometry; progress = position projected onto this line.
# Live-measured — the WR .dat file's coordinate space doesn't match live memory.
TRACK_START: np.ndarray = np.array([-8.0, 3936.0, 117.0], dtype=np.float64)
TRACK_FINISH: np.ndarray = np.array([-5.9140625, -3894.0078125, 100.03125], dtype=np.float64)

LATERAL_REF: float = 200.0  # normalization scale for the signed lateral track-offset obs dim

# ---------------------------------------------------------------------------
# Action encoding (actions.py)
# ---------------------------------------------------------------------------
MAX_YAW_RATE_DEG: float = 25.0   # max yaw change per tick, in degrees; tune to tickrate
STRAFE_DEADZONE: float = 0.33    # dead zone for the thresholded strafe axis

# Seconds per tick-counter increment; solves for cl_yawspeed via the engine's
# CL_AdjustAngles formula. Empirically calibrated, NOT 1/fps_max — keyboard-turn
# processing runs ~3x per tick-counter increment.
FRAMETIME: float = 0.029858

# ---------------------------------------------------------------------------
# Memory offsets (memory.py). Relative to ENGINE_MODULE's base unless behind
# a pointer chain (put those in POINTER_CHAINS instead).
# ---------------------------------------------------------------------------
OFFSETS = {
    "pos_x":     0x1282B68,
    "pos_y":     0x1282B6C,
    "pos_z":     0x1282B70,
    "vel_x":     0x1282B74,
    "vel_y":     0x1282B78,
    "vel_z":     0x1282B7C,
    "yaw_deg":   0x1282B18,
    "pitch_deg": 0x1282B14,
    "on_ground": 0x145E754,   # flags & FL_ONGROUND
    "tick":      0x140E4B8,   # monotonically increasing frame counter; frame-locks step()
}

# Button-state write targets for memory-write injection. Relative to whichever
# module WRITE_OFFSETS_MODULE says (default ENGINE_MODULE). Yaw is realized via
# btn_turnleft/btn_turnright + cl_yawspeed below, not a direct viewangle write —
# the engine's own per-frame mouse processing overwrites a direct write within
# a tick (see viewangle.md).
WRITE_OFFSETS = {
    # kbutton_t.state field (bit0=held), not down[0] at +0x00 (bookkeeping only).
    "btn_jump":       0x157AF8,
    # Strafe (sideways movement, no turning) — distinct kbutton_t from turn below.
    "btn_moveleft":   0x157A24,
    "btn_moveright":  0x157AB4,
    # Turn (keyboard view rotation, rate set by cl_yawspeed) — distinct from strafe.
    # Direction convention: turn_left = yaw_delta_deg > 0 = yaw increasing.
    "btn_turnleft":   0x157AEC,
    "btn_turnright":  0x157B08,
}

WRITE_OFFSETS_MODULE = {
    "btn_jump":       CLIENT_MODULE,
    "btn_moveleft":   CLIENT_MODULE,
    "btn_moveright":  CLIENT_MODULE,
    "btn_turnleft":   CLIENT_MODULE,
    "btn_turnright":  CLIENT_MODULE,
}

POINTER_CHAINS: dict = {
    # cl_yawspeed's cvar_t.value field (heap-allocated, not a stable static
    # address). Chain: hw.dll+0x319F50 -> deref -> cvar_t base -> +0xC (value).
    "cl_yawspeed": [0x319F50, 0xC],
}

POINTER_CHAINS_MODULE = {
    "cl_yawspeed": ENGINE_MODULE,
}

# ---------------------------------------------------------------------------
# GoldSrc usercmd button bitmask constants (demo_to_transitions.py) — fixed by
# the engine's network protocol.
# ---------------------------------------------------------------------------
IN_JUMP: int = 1 << 1
IN_MOVELEFT: int = 1 << 9
IN_MOVERIGHT: int = 1 << 10

# ---------------------------------------------------------------------------
# Reward shaping (env.py) — tune these; they are the real experiment.
# ---------------------------------------------------------------------------

# False: correctness only (falls, bounds, stall detection), no style shaping.
# True: style shaping re-enabled, continue training from the phase-1 checkpoint.
ENABLE_STYLE_SHAPING: bool = False

W_SPEED: float = 1.0          # reward per ups of horizontal-speed gain this tick
W_PROGRESS: float = 300.0     # reward per unit of track progress (0..1) gained
TIME_PENALTY: float = 0.05    # small per-tick cost -> encourages FINISHING FASTER
FINISH_BONUS: float = 100.0   # one-time bonus for reaching the finish
FALL_PENALTY: float = 75.0    # must exceed a typical attempt's banked W_PROGRESS
                              # reward, or falling isn't a deterrent

# Track best `progress` reached; if it hasn't improved by
# STALL_PROGRESS_EPSILON within STALL_TIMEOUT_TICKS, terminate with
# STALL_PENALTY — prevents a policy converging on "coast safely forever."
STALL_TIMEOUT_TICKS: int = 300
STALL_PROGRESS_EPSILON: float = 0.01
STALL_PENALTY: float = 10.0

# Hard out-of-bounds safety net, separate from the recoverable near-track
# fall logic below — catches a policy wedged in disconnected void geometry
# the normal kill-trigger doesn't reach. Legitimate on-track pos_z is
# positive (~48-145); void readings are deeply negative (~-166).
HARD_OUT_OF_BOUNDS_Z: float = -10.0
OUT_OF_BOUNDS_PENALTY: float = 10.0

MAX_EPISODE_TICKS: int = 3000  # truncation guard

# Fall/respawn detection: fastrun's kill-trigger snaps the player to spawn
# near-instantly. Detected via a discontinuous position jump bigger than
# physically possible in one tick (sv_maxvelocity * FRAMETIME ~= 59.7
# units/tick max legitimate displacement), not a Z-height threshold — track
# surface height isn't constant along its length.
FALL_SNAP_DISTANCE: float = 120.0

# Human-repeatability guard, both axes: moveleft/moveright and
# btn_turnleft/btn_turnright are discrete keypresses under the hood (see
# viewangle.md) - a policy with per-tick memory access can flip either
# faster than any human keyboard input can reproduce. Enforced as a hard
# block in env.py (a direction flip attempted before the dwell time has
# elapsed is zeroed for that tick, not just penalized) so the exploit is
# physically impossible rather than merely costly under a strictly-speed
# reward. 15 ticks ~= 150ms at 100 ticks/sec.
STRAFE_MIN_DWELL_TICKS: int = 15
YAW_MIN_DWELL_TICKS: int = 15

# Discourage facing >90 deg from direction of travel — the action space has
# no forward key, so nothing else stops the agent moving one way while
# looking another. Not full velocity alignment (air-strafe needs some offset).
BACKWARD_FACING_PENALTY: float = 1.0
BACKWARD_FACING_MIN_SPEED: float = 50.0  # gate: velocity direction is noisy near-stationary

EPISODE_START_YAW_DEG: float = 270.0  # face the finish at episode start

# ---------------------------------------------------------------------------
# Respawn (env.py reset()). No console command resets a bhop run mid-episode,
# so reset() faces a fixed direction and holds strafe until the player walks
# off the track edge and falls, reusing fastrun's own kill-trigger respawn.
# "Back at spawn" = polling position against a bounds radius around TRACK_START.
# ---------------------------------------------------------------------------
RESPAWN_YAW_DEG: float = 180.0       # look direction to hold while walking off the edge
RESPAWN_STRAFE: str = "right"        # "right" or "left" — which way walks off the track
RESPAWN_BOUNDS_RADIUS: float = 64.0  # world units; "at spawn" once within this of TRACK_START (x/y)
RESPAWN_TIMEOUT_S: float = 5.0       # safety cap so reset() can't hang if respawn detection fails

# Jitter avoids wedging into a flat wall/corner near spawn. Re-rolled only
# every RESPAWN_JITTER_PERIOD_TICKS, not every tick, or it becomes a random
# walk instead of a wobbly straight line.
RESPAWN_YAW_JITTER_DEG: float = 6.0
RESPAWN_JITTER_PERIOD_TICKS: int = 20
RESPAWN_JUMP_PERIOD_TICKS: int = 15   # periodic jump to hop small lips

# ---------------------------------------------------------------------------
# Training pipeline (bhop_env/cli.py)
# ---------------------------------------------------------------------------
BC_POLICY_PATH: str = "bhop_bc_policy.zip"
PPO_MODEL_PATH: str = "models/fastrun/bhop_ppo"
DEMO_GLOB: str = "demos/*.dem"

BC_EPOCHS: int = 20                     # tune; watch train loss
PPO_TOTAL_TIMESTEPS: int = 2_000_000
PPO_CHECKPOINT_FREQ: int = 50_000

# Outside the repo — G:\My Drive\... is a Google Drive virtual filesystem;
# frequent multi-MB checkpoint writes there risk sync stalls (see the venv
# location note in CLAUDE.md).
PPO_CHECKPOINT_DIR: str = "C:/Users/Erc/AppData/Local/bhop-checkpoints/"
PPO_CHECKPOINT_PREFIX: str = "bhop_ppo"
