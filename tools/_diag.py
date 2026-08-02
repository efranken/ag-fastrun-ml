from __future__ import annotations

import math
from dataclasses import asdict, fields

from bhop_env.state import PlayerState, encode_observation, OBSERVATION_SPACE
from bhop_env.memory import OFFSETS, WRITE_OFFSETS

GREEN = "\033[92m"; RED = "\033[91m"; YELLOW = "\033[93m"; DIM = "\033[2m"; END = "\033[0m"


def ok(msg: str) -> str:   return f"{GREEN}PASS{END} {msg}"
def bad(msg: str) -> str:  return f"{RED}FAIL{END} {msg}"
def warn(msg: str) -> str: return f"{YELLOW}WARN{END} {msg}"


def offsets_unfilled() -> list[str]:
    unfilled = [k for k, v in OFFSETS.items() if v == 0x0]
    unfilled += [f"write:{k}" for k, v in WRITE_OFFSETS.items() if v == 0x0]
    return unfilled


def sanity_flags(s: PlayerState) -> list[str]:
    flags = []
    for name, val in asdict(s).items():
        if isinstance(val, bool):
            continue
        if math.isnan(val):
            flags.append(f"{name} is NaN (reading non-float memory?)")
        elif math.isinf(val):
            flags.append(f"{name} is inf")
        elif abs(val) > 1e7:
            flags.append(f"{name}={val:.1f} implausibly large")
    if not (-360.0 <= s.yaw_deg <= 360.0):
        flags.append(f"yaw={s.yaw_deg:.1f} outside [-360,360] (wrong angle offset?)")
    if not (-90.0 <= s.pitch_deg <= 90.0):
        flags.append(f"pitch={s.pitch_deg:.1f} outside [-90,90]")
    return flags


def format_state(s: PlayerState) -> str:
    hs = math.hypot(s.vel_x, s.vel_y)
    return (f"pos=({s.pos_x:8.1f},{s.pos_y:8.1f},{s.pos_z:8.1f})  "
            f"vel=({s.vel_x:7.1f},{s.vel_y:7.1f},{s.vel_z:7.1f})  "
            f"hspeed={hs:7.1f}  yaw={s.yaw_deg:6.1f}  "
            f"ground={'Y' if s.on_ground else 'n'}")


def format_obs(obs) -> str:
    names = ["hspd", "sinT", "cosT", "vz", "grnd", "sinY", "cosY", "prog", "lat"]
    return "  ".join(f"{n}={v:+.2f}" for n, v in zip(names, obs))


class FieldTracker:
    def __init__(self):
        self._first = {}
        self._min = {}
        self._max = {}
        self._changed = {}
        self._n = 0

    def update(self, s: PlayerState) -> None:
        self._n += 1
        for name, val in asdict(s).items():
            v = float(val)
            if name not in self._first:
                self._first[name] = v
                self._min[name] = v
                self._max[name] = v
                self._changed[name] = False
            else:
                if v != self._first[name]:
                    self._changed[name] = True
                self._min[name] = min(self._min[name], v)
                self._max[name] = max(self._max[name], v)

    def summary(self) -> str:
        lines = [f"\nField-change summary over {self._n} samples:",
                 f"  {'field':<10} {'changed':<8} {'min':>12} {'max':>12}"]
        suspects = []
        for name in self._first:
            changed = self._changed[name]
            mark = f"{GREEN}yes{END}" if changed else f"{RED}NEVER{END}"
            lines.append(f"  {name:<10} {mark:<17} "
                         f"{self._min[name]:>12.2f} {self._max[name]:>12.2f}")
            if not changed:
                suspects.append(name)
        if suspects:
            lines.append(f"\n{YELLOW}Fields that never changed: {', '.join(suspects)}{END}")
            lines.append(f"{DIM}If you were moving/turning/jumping during the run, "
                         f"these offsets are likely WRONG.{END}")
        else:
            lines.append(f"\n{GREEN}Every field changed at least once — offsets look live.{END}")
        return "\n".join(lines)
