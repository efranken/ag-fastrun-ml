from __future__ import annotations

import argparse
import sys

sys.path.insert(0, ".")

from bhop_env.memory import MemoryReader, FakeReader
from bhop_env.config import PROCESS_NAME
from tools._diag import ok, warn


def capture_point(reader, label: str) -> tuple[float, float, float]:
    input(f"\nStand at the {label}, then press Enter here to capture...")
    s = reader.read()
    print(ok(f"{label}: ({s.pos_x:.2f}, {s.pos_y:.2f}, {s.pos_z:.2f})"))
    return s.pos_x, s.pos_y, s.pos_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--process", default=PROCESS_NAME)
    ap.add_argument("--fake", action="store_true", help="use static FakeReader (no game)")
    args = ap.parse_args()

    reader = FakeReader() if args.fake else MemoryReader(args.process)
    if args.fake:
        print(warn("FAKE mode: both captures will read the same static point. "
                    "This only proves the script runs.\n"))

    start = capture_point(reader, "START")
    finish = capture_point(reader, "FINISH")

    print("\nPaste into bhop_env/config.py, replacing the TRACK_START / "
          "TRACK_FINISH placeholders:\n")
    print(f"TRACK_START: np.ndarray = np.array("
          f"[{start[0]:.2f}, {start[1]:.2f}, {start[2]:.2f}], dtype=np.float64)")
    print(f"TRACK_FINISH: np.ndarray = np.array("
          f"[{finish[0]:.2f}, {finish[1]:.2f}, {finish[2]:.2f}], dtype=np.float64)")


if __name__ == "__main__":
    main()
