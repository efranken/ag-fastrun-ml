from __future__ import annotations

import glob
import sys
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

from .env import BhopEnv
from .memory import MemoryReader
from .window_focus import find_hwnd_for_pid, force_foreground, is_foreground
from .config import (
    BC_POLICY_PATH, PPO_MODEL_PATH, DEMO_GLOB, BC_EPOCHS,
    PPO_TOTAL_TIMESTEPS, PPO_CHECKPOINT_FREQ, PPO_CHECKPOINT_DIR,
    PPO_CHECKPOINT_PREFIX, PROCESS_NAME,
    TARGET_TICK_RATE_HZ, FPS_MONITOR_CHECK_STEPS, FPS_MONITOR_TOLERANCE,
)


def make_env() -> BhopEnv:
    return BhopEnv(process_name=PROCESS_NAME)


def force_game_focus(env: BhopEnv) -> int | None:
    # A plain SetForegroundWindow() from this background process would
    # silently no-op; force_foreground() works around Windows' focus-stealing
    # restriction (see window_focus.py).
    if not isinstance(env.reader, MemoryReader):
        return None
    hwnd = find_hwnd_for_pid(env.reader.pm.process_id)
    if hwnd is None:
        print("[focus] WARNING: could not find the game's window handle — "
              "make sure it's focused manually")
        return None
    ok = force_foreground(hwnd)
    print(f"[focus] forced game window to foreground: {'ok' if ok else 'FAILED — check manually'}")
    return hwnd


class FocusFpsMonitorCallback(BaseCallback):
    # Re-forces game window focus if lost, and warns if measured tick rate
    # drifts from TARGET_TICK_RATE_HZ — losing focus silently changes the
    # effective tick rate (see CLAUDE.md constraint 5) with no other symptom.
    def __init__(self, hwnd: int, reader: MemoryReader, verbose: int = 0):
        super().__init__(verbose)
        self.hwnd = hwnd
        self.reader = reader
        self._last_check_step = 0
        self._last_check_time: float | None = None
        self._last_check_tick: int | None = None

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_check_step < FPS_MONITOR_CHECK_STEPS:
            return True

        now = time.time()
        tick = self.reader.read_tick()

        if not is_foreground(self.hwnd):
            print(f"[focus] WARNING: game lost foreground focus at step "
                  f"{self.num_timesteps} — attempting to re-force it")
            ok = force_foreground(self.hwnd)
            print(f"[focus] re-force {'succeeded' if ok else 'FAILED — check manually'}")

        if self._last_check_time is not None:
            dt = now - self._last_check_time
            dticks = tick - self._last_check_tick
            if dt > 0 and dticks > 0:
                measured_fps = dticks / dt
                ratio = measured_fps / TARGET_TICK_RATE_HZ
                if abs(ratio - 1.0) > FPS_MONITOR_TOLERANCE:
                    print(f"[fps] WARNING: measured tick rate {measured_fps:.1f}/s vs "
                          f"target {TARGET_TICK_RATE_HZ:.0f}/s (ratio {ratio:.2f}) — "
                          f"possible focus loss or regime drift")
                else:
                    print(f"[fps] step {self.num_timesteps}: {measured_fps:.1f} ticks/s (on target)")

        self._last_check_step = self.num_timesteps
        self._last_check_time = now
        self._last_check_tick = tick
        return True


def cmd_bc() -> None:
    from imitation.algorithms import bc
    from imitation.data import rollout
    from .demo_to_transitions import load_demonstrations

    rng = np.random.default_rng(0)
    env = make_env()

    demo_paths = sorted(glob.glob(DEMO_GLOB))
    if not demo_paths:
        print(f"No demos found at {DEMO_GLOB}. Record some fastrun demos first "
              f"(bxt_autorecord), or drop in a WR demo.")
        return
    print(f"Loading {len(demo_paths)} demo(s)...")
    trajectories = load_demonstrations(demo_paths)
    transitions = rollout.flatten_trajectories(trajectories)

    ppo = PPO("MlpPolicy", env, verbose=1)

    bc_trainer = bc.BC(
        observation_space=env.observation_space,
        action_space=env.action_space,
        demonstrations=transitions,
        policy=ppo.policy,           # <-- BC trains the SAME network PPO will use
        rng=rng,
    )
    print("Behavior cloning...")
    bc_trainer.train(n_epochs=BC_EPOCHS)

    ppo.save(BC_POLICY_PATH)
    print(f"Saved BC-pretrained policy -> {BC_POLICY_PATH}")


def cmd_ppo() -> None:
    env = make_env()
    hwnd = force_game_focus(env)

    try:
        model = PPO.load(BC_POLICY_PATH, env=env)
        print(f"Loaded BC-pretrained policy from {BC_POLICY_PATH}")
    except FileNotFoundError:
        print("No BC policy found; starting PPO from scratch (cold — expect a "
              "long flail before it discovers bhop). Run `bhop-train bc` first.")
        model = PPO("MlpPolicy", env, verbose=1)

    checkpoint = CheckpointCallback(
        save_freq=PPO_CHECKPOINT_FREQ, save_path=PPO_CHECKPOINT_DIR,
        name_prefix=PPO_CHECKPOINT_PREFIX,
    )
    callbacks = [checkpoint]
    if hwnd is not None and isinstance(env.reader, MemoryReader):
        callbacks.append(FocusFpsMonitorCallback(hwnd, env.reader))

    model.learn(total_timesteps=PPO_TOTAL_TIMESTEPS, callback=CallbackList(callbacks))
    model.save(PPO_MODEL_PATH)
    print(f"Saved -> {PPO_MODEL_PATH}.zip")


def cmd_run(loop: bool = False) -> None:
    env = make_env()
    force_game_focus(env)

    model = PPO.load(PPO_MODEL_PATH, env=env)
    attempt = 0
    try:
        while True:
            attempt += 1
            start_time = time.monotonic()
            obs, _ = env.reset()
            done = False
            info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)   # <- stop exploring
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                tick_elapsed = time.monotonic() - start_time
                print(f"t={tick_elapsed:.2f}s speed={info['speed']:.0f} progress={info['progress']:.3f}")
            elapsed = time.monotonic() - start_time
            result = "FINISH" if info.get("progress", 0.0) >= 0.999 else "fail"
            print(f"--- attempt {attempt}: {result} (progress={info.get('progress', 0.0):.3f}, elapsed={elapsed:.2f}s) ---")
            if not loop:
                break
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        env.close()


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        cmd_run(loop="--loop" in sys.argv)
    else:
        {"bc": cmd_bc, "ppo": cmd_ppo}.get(cmd, cmd_run)()


if __name__ == "__main__":
    main()
