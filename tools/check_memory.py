from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, ".")

from bhop_env.state import encode_observation, OBSERVATION_SPACE
from bhop_env.memory import MemoryReader, FakeReader
from bhop_env.config import PROCESS_NAME
from tools._diag import (
    FieldTracker, format_state, format_obs, sanity_flags, offsets_unfilled,
    ok, bad, warn,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--process", default=PROCESS_NAME)
    ap.add_argument("--fake", action="store_true", help="use static FakeReader (no game)")
    ap.add_argument("--hz", type=float, default=10.0)
    args = ap.parse_args()

    unfilled = offsets_unfilled()
    if unfilled and not args.fake:
        print(warn(f"{len(unfilled)} offset(s) still 0x0: {', '.join(unfilled)}"))
        print("     Reads for these will be garbage until you fill them in memory.py.\n")

    reader = FakeReader() if args.fake else MemoryReader(args.process)
    if args.fake:
        print(warn("FAKE mode: reader is static, so every field will read 'NEVER "
                   "changed'. This only proves the script runs.\n"))

    tracker = FieldTracker()
    period = 1.0 / args.hz
    flagged_once = False
    print("Monitoring. Move every axis in-game, then Ctrl-C.\n")
    try:
        while True:
            s = reader.read()
            tracker.update(s)
            obs = encode_observation(s)

            flags = sanity_flags(s)
            line = format_state(s)
            print(f"\r{line}", end="")
            if flags and not flagged_once:
                print("\n" + "\n".join(bad(f) for f in flags))
                flagged_once = True

            if not OBSERVATION_SPACE.contains(obs):
                print(f"\n{warn('encoded obs outside OBSERVATION_SPACE:')} {format_obs(obs)}")
                print("     -> your SPEED_REF / bounds in state.py may need widening.")

            time.sleep(period)
    except KeyboardInterrupt:
        print(tracker.summary())


if __name__ == "__main__":
    main()
