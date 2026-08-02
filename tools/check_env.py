from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, ".")

from bhop_env.env import BhopEnv
from bhop_env.memory import FakeReader
from bhop_env.config import PROCESS_NAME
from tools._diag import ok, bad, format_obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--process", default=PROCESS_NAME)
    args = ap.parse_args()

    env = BhopEnv(reader=FakeReader()) if args.fake else BhopEnv(args.process)

    obs, info = env.reset()
    print((ok if env.observation_space.contains(obs) else bad)("reset obs in space"))
    print("  ", format_obs(obs))

    all_good = True
    for t in range(args.steps):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        in_space = env.observation_space.contains(obs)
        finite = np.isfinite(r)
        all_good &= in_space and finite
        print(f"step {t}: r={r:+7.3f} term={int(term)} trunc={int(trunc)} "
              f"| {format_obs(obs)}")
        if term or trunc:
            print("  episode ended; resetting"); env.reset()

    print((ok if all_good else bad)("all steps returned in-space obs and finite reward"))
    env.close()


if __name__ == "__main__":
    main()
