from __future__ import annotations

import argparse
import math
import sys

import numpy as np

sys.path.insert(0, ".")

from bhop_env.state import OBSERVATION_SPACE
from bhop_env.actions import ACTION_SPACE, decode_action
from bhop_env.demo_to_transitions import (
    demo_to_trajectory, DemoFrame, IN_JUMP, IN_MOVELEFT, IN_MOVERIGHT,
)
import bhop_env.demo_to_transitions as d2t
from bhop_env.state import PlayerState
from tools._diag import ok, bad, warn


def _synthetic_frames(_path):
    for i in range(120):
        speed = 300 + i * 12
        yaw = (i * 4.0) % 360
        vx = speed * math.cos(math.radians(yaw))
        vy = speed * math.sin(math.radians(yaw))
        on_ground = (i % 6 == 0)
        st = PlayerState(pos_x=i * 20, pos_y=math.sin(i / 5) * 30, pos_z=0,
                         vel_x=vx, vel_y=vy, vel_z=(200 if on_ground else -50),
                         yaw_deg=yaw, pitch_deg=0, on_ground=on_ground)
        buttons = IN_JUMP if on_ground else 0
        buttons |= IN_MOVELEFT if (i // 6) % 2 == 0 else IN_MOVERIGHT
        yield DemoFrame(state=st, yaw_deg=yaw, buttons=buttons)


def summarize(traj):
    obs = np.asarray(traj.obs)
    acts = np.asarray(traj.acts)

    print(f"\nframes: obs={len(obs)}  acts={len(acts)}")
    print((ok if len(obs) == len(acts) + 1 else bad)("Trajectory invariant len(obs)==len(acts)+1"))

    nan = int(np.isnan(obs).sum() + np.isnan(acts).sum())
    print((ok if nan == 0 else bad)(f"NaN count: {nan}"))

    out_obs = sum(0 if OBSERVATION_SPACE.contains(o.astype(np.float32)) else 1 for o in obs)
    out_act = sum(0 if ACTION_SPACE.contains(a.astype(np.float32)) else 1 for a in acts)
    frac = out_obs / max(len(obs), 1)
    print((ok if frac < 0.02 else warn)(f"obs outside space: {out_obs}/{len(obs)} ({frac:.1%})"))
    print((ok if out_act == 0 else bad)(f"acts outside space: {out_act}/{len(acts)}"))

    onames = ["hspd", "sinT", "cosT", "vz", "grnd", "sinY", "cosY", "prog", "lat"]
    print("\nobs per-dim [min, mean, max]  (compare to live check_memory ranges):")
    for i, n in enumerate(onames):
        c = obs[:, i]
        print(f"  {n:<5} [{c.min():+7.2f}, {c.mean():+7.2f}, {c.max():+7.2f}]")

    dec = [decode_action(a) for a in acts]
    jump_frac = np.mean([d.jump for d in dec])
    left = np.mean([d.move_left for d in dec])
    right = np.mean([d.move_right for d in dec])
    speed_first = obs[:5, 0].mean()
    speed_last = obs[-5:, 0].mean()
    print("\nbhop plausibility:")
    print(f"  jump held: {jump_frac:.0%} of frames "
          f"({'ok' if 0.05 < jump_frac < 0.6 else 'suspicious'})")
    print(f"  strafe L/R: {left:.0%} / {right:.0%} "
          f"({'ok, alternating' if left > 0.1 and right > 0.1 else 'suspicious'})")
    trend = "UP (good)" if speed_last > speed_first else "flat/down (not bhop-like)"
    print(f"  norm. hspeed {speed_first:+.2f} -> {speed_last:+.2f}: {trend}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("demo", nargs="?", help="path to .dem")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        print("SYNTHETIC mode: exercising the conversion pipeline with fake frames.")
        d2t.iter_demo_frames = _synthetic_frames
        traj = demo_to_trajectory("synthetic.dem")
    elif args.demo:
        traj = demo_to_trajectory(args.demo)
    else:
        ap.error("provide a demo path or --synthetic")

    summarize(traj)


if __name__ == "__main__":
    main()
