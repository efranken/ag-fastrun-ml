from __future__ import annotations

import os
from dataclasses import dataclass
from io import BytesIO
from typing import Iterator, List

import numpy as np

from imitation.data.types import Trajectory
from py_goldsrc_demo.BaseDemoParser import BaseDemoParser, DEMO_MAGIC
from py_goldsrc_demo.exceptions import InvalidMagicException
from py_goldsrc_demo.macros.base import NetMsgMacro
from py_goldsrc_demo.utils import read_binary_string, unpack_le

from .state import PlayerState, encode_observation
from .actions import encode_action, shortest_angle_delta
from .config import IN_JUMP, IN_MOVELEFT, IN_MOVERIGHT  # GoldSrc usercmd button bit masks


@dataclass
class DemoFrame:
    state: PlayerState
    yaw_deg: float        # view yaw this frame (for computing the per-tick delta)
    buttons: int          # usercmd button bitmask


class _OpenModDemoParser(BaseDemoParser):
    # Accepts any mod_name, not just the library's hardcoded 'valve'/'cstrike'
    # whitelist — reads the demo's own header values back as the "expected"
    # ones so BaseDemoParser's check becomes a tautology.
    def __init__(self, bs: BytesIO):
        demo_protocol, net_protocol, mod_name = self._peek_header(bs)
        super().__init__(bs, demo_protocol, net_protocol, mod_name)

    @staticmethod
    def _peek_header(bs: BytesIO) -> tuple[int, int, str]:
        bs.seek(0)
        magic = bs.read(len(DEMO_MAGIC))
        if magic != DEMO_MAGIC:
            raise InvalidMagicException(DEMO_MAGIC, magic)
        demo_protocol, net_protocol = unpack_le('II', bs.read(4 + 4))
        bs.seek(260, os.SEEK_CUR)  # skip the map name, same as parse_demo()
        mod_name = read_binary_string(bs, 260)
        bs.seek(0)
        return demo_protocol, net_protocol, mod_name

    def get_macro_by_id(self, base_macro):
        return BaseDemoParser.get_macro_by_id(self, base_macro)


def iter_demo_frames(demo_path: str) -> Iterator[DemoFrame]:
    # A demo typically has a short "loading" directory before the real
    # playback one; frames from it show a zeroed/uninitialized origin.
    with open(demo_path, "rb") as f:
        bs = BytesIO(f.read())
    parser = _OpenModDemoParser(bs)

    for directory in parser.directories:
        for macro in directory.macros:
            if not isinstance(macro, NetMsgMacro):
                continue
            info = macro.net_msg.net_msg_info
            rp = info.ref_params
            uc = info.user_cmd
            state = PlayerState(
                pos_x=rp.sim_org.x, pos_y=rp.sim_org.y, pos_z=rp.sim_org.z,
                vel_x=rp.sim_vel.x, vel_y=rp.sim_vel.y, vel_z=rp.sim_vel.z,
                yaw_deg=uc.view_angles.yaw, pitch_deg=uc.view_angles.pitch,
                on_ground=bool(rp.on_ground),
            )
            yield DemoFrame(state=state, yaw_deg=uc.view_angles.yaw, buttons=uc.buttons)


def demo_to_trajectory(demo_path: str) -> Trajectory:
    frames: List[DemoFrame] = list(iter_demo_frames(demo_path))
    if len(frames) < 2:
        raise ValueError(f"Demo {demo_path} has too few frames.")

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []

    prev_yaw = frames[0].yaw_deg
    for i, fr in enumerate(frames):
        obs_list.append(encode_observation(fr.state))

        if i == 0:
            prev_yaw = fr.yaw_deg
            continue

        yaw_delta = shortest_angle_delta(prev_yaw, fr.yaw_deg)
        act = encode_action(
            yaw_delta_deg=yaw_delta,
            in_moveleft=bool(fr.buttons & IN_MOVELEFT),
            in_moveright=bool(fr.buttons & IN_MOVERIGHT),
            in_jump=bool(fr.buttons & IN_JUMP),
        )
        act_list.append(act)
        prev_yaw = fr.yaw_deg

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    acts_arr = np.asarray(act_list, dtype=np.float32)
    assert len(obs_arr) == len(acts_arr) + 1

    return Trajectory(obs=obs_arr, acts=acts_arr, infos=None, terminal=True)


def load_demonstrations(demo_paths: List[str]) -> List[Trajectory]:
    trajs: List[Trajectory] = []
    for p in demo_paths:
        trajs.append(demo_to_trajectory(p))
    return trajs
