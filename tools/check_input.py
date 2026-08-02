from __future__ import annotations

import argparse
import math
import sys
import time

sys.path.insert(0, ".")

from bhop_env.actions import GameInput
from bhop_env.memory import MemoryReader, InputInjector, WRITE_OFFSETS
from bhop_env.config import PROCESS_NAME
from tools._diag import ok, bad, warn, format_state


def _wait_tick(reader: MemoryReader, n: int = 1):
    if not hasattr(reader, "read_tick"):
        time.sleep(0.02); return
    start = reader.read_tick()
    t0 = time.time()
    while reader.read_tick() < start + n and time.time() - t0 < 1.0:
        time.sleep(0.0005)


def test_yaw(reader: MemoryReader, inj: InputInjector) -> bool:
    print("\n[yaw] closed-loop write/read-back. DON'T touch the mouse.")
    s0 = reader.read()
    for delta in (45.0, -90.0, 30.0):
        target = (s0.yaw_deg + delta) % 360.0
        inj.apply(GameInput(yaw_delta_deg=delta, move_left=False,
                            move_right=False, jump=False), current_yaw_deg=s0.yaw_deg)
        _wait_tick(reader, 2)
        s1 = reader.read()
        err = abs(((s1.yaw_deg - target + 180) % 360) - 180)
        status = ok if err < 2.0 else bad
        print(status(f"wrote yaw {s0.yaw_deg:.1f}->{target:.1f}, read {s1.yaw_deg:.1f} (err {err:.2f}deg)"))
        if err >= 2.0:
            print("     -> yaw WRITE_OFFSET is wrong, or the engine overwrites viewangles")
            print("        after your write (try a different angle var, or write later in frame).")
            return False
        s0 = s1
    return True


def test_jump(reader: MemoryReader, inj: InputInjector) -> bool:
    print("\n[jump] Stand still on the ground. Press Enter, then watch your character.")
    input()
    base = reader.read()
    print("  baseline:", format_state(base))
    if not base.on_ground:
        print(warn("not on ground at baseline; stand on solid floor and retry"))
    max_vz = base.vel_z
    left_ground = False
    for _ in range(10):
        inj.apply(GameInput(0.0, False, False, True), current_yaw_deg=base.yaw_deg)
        _wait_tick(reader, 1)
        s = reader.read()
        max_vz = max(max_vz, s.vel_z)
        left_ground = left_ground or (not s.on_ground)
    inj.release_all()
    jumped = max_vz > base.vel_z + 50.0 or left_ground
    print((ok if jumped else bad)(
        f"peak vz {max_vz:.1f} (baseline {base.vel_z:.1f}), left_ground={left_ground}"))
    if not jumped:
        print("     -> jump bit had no physical effect. Check WRITE_OFFSETS['btn_jump'],")
        print("        or the engine reads a different button field than the one you wrote.")
    return jumped


def test_strafe(reader: MemoryReader, inj: InputInjector) -> bool:
    print("\n[strafe] Get moving forward at some speed, then press Enter.")
    input()
    base = reader.read()
    v0 = math.atan2(base.vel_y, base.vel_x)
    for _ in range(15):
        inj.apply(GameInput(5.0, True, False, False), current_yaw_deg=base.yaw_deg)
        _wait_tick(reader, 1)
    inj.release_all()
    s = reader.read()
    v1 = math.atan2(s.vel_y, s.vel_x)
    turned = abs(((math.degrees(v1 - v0) + 180) % 360) - 180)
    changed = turned > 5.0
    print((ok if changed else bad)(f"velocity direction rotated {turned:.1f}deg while strafing"))
    if not changed:
        print("     -> strafe bits had no effect. Check btn_moveleft/btn_moveright offsets.")
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["yaw", "jump", "strafe", "all"])
    ap.add_argument("--process", default=PROCESS_NAME)
    args = ap.parse_args()

    zero = [k for k, v in WRITE_OFFSETS.items() if v == 0x0]
    if zero:
        print(warn(f"WRITE_OFFSETS still 0x0: {', '.join(zero)} — fill them first.\n"))

    reader = MemoryReader(args.process)
    inj = InputInjector(reader)

    results = {}
    if args.test in ("yaw", "all"):    results["yaw"] = test_yaw(reader, inj)
    if args.test in ("jump", "all"):   results["jump"] = test_jump(reader, inj)
    if args.test in ("strafe", "all"): results["strafe"] = test_strafe(reader, inj)

    print("\n=== results ===")
    for k, v in results.items():
        print((ok if v else bad)(k))


if __name__ == "__main__":
    main()
