from __future__ import annotations

from typing import Optional

from .state import PlayerState
from .actions import GameInput
from .config import (
    ENGINE_MODULE, OFFSETS, WRITE_OFFSETS, WRITE_OFFSETS_MODULE,
    POINTER_CHAINS, POINTER_CHAINS_MODULE, FRAMETIME, PROCESS_NAME,
)

try:
    import pymem
    import pymem.process
    _HAVE_PYMEM = True
except Exception:  # pragma: no cover - pymem is Windows-only
    _HAVE_PYMEM = False


class MemoryReader:
    def __init__(self, process_name: str = PROCESS_NAME):
        if not _HAVE_PYMEM:
            raise RuntimeError(
                "pymem not available. Install with `pip install pymem` on Windows."
            )
        self.pm = pymem.Pymem(process_name)
        module = pymem.process.module_from_name(
            self.pm.process_handle, ENGINE_MODULE
        )
        if module is None:
            raise RuntimeError(f"Could not find module {ENGINE_MODULE}")
        self.base = module.lpBaseOfDll

    def _addr(self, key: str) -> int:
        if key in POINTER_CHAINS:
            addr = self.base + POINTER_CHAINS[key][0]
            for off in POINTER_CHAINS[key][1:]:
                addr = self.pm.read_int(addr) + off
            return addr
        return self.base + OFFSETS[key]

    def read(self) -> PlayerState:
        rf = lambda k: self.pm.read_float(self._addr(k))
        return PlayerState(
            pos_x=rf("pos_x"), pos_y=rf("pos_y"), pos_z=rf("pos_z"),
            vel_x=rf("vel_x"), vel_y=rf("vel_y"), vel_z=rf("vel_z"),
            yaw_deg=rf("yaw_deg"), pitch_deg=rf("pitch_deg"),
            on_ground=self._read_on_ground(),
        )

    def _read_on_ground(self) -> bool:
        return self.pm.read_int(self._addr("on_ground")) != 0

    def read_tick(self) -> int:
        return self.pm.read_int(self._addr("tick"))


class InputInjector:
    # kbutton_t.state: bit 0 = currently held, bit 2 (value 4) = "released
    # this frame" impulse flag. We only need level-holding, so write 1/0 —
    # try 3 instead of 1 if a button proves unresponsive on a correct address.
    _HELD = 1
    _RELEASED = 0

    def __init__(self, reader: MemoryReader):
        self.pm = reader.pm
        self._bases = {ENGINE_MODULE: reader.base}

    def _module_base(self, module_name: str) -> int:
        if module_name not in self._bases:
            module = pymem.process.module_from_name(self.pm.process_handle, module_name)
            if module is None:
                raise RuntimeError(f"Could not find module {module_name}")
            self._bases[module_name] = module.lpBaseOfDll
        return self._bases[module_name]

    def _waddr(self, key: str) -> Optional[int]:
        # None if unfilled — base+0x0 would hit the module's PE header, not a real field.
        offset = WRITE_OFFSETS[key]
        if offset == 0x0:
            return None
        module_name = WRITE_OFFSETS_MODULE.get(key, ENGINE_MODULE)
        return self._module_base(module_name) + offset

    def _pointer_addr(self, key: str) -> Optional[int]:
        if key not in POINTER_CHAINS:
            return None
        chain = POINTER_CHAINS[key]
        module_name = POINTER_CHAINS_MODULE.get(key, ENGINE_MODULE)
        addr = self._module_base(module_name) + chain[0]
        for off in chain[1:]:
            addr = self.pm.read_int(addr) + off
        return addr

    def _apply_yaw(self, yaw_delta_deg: float) -> None:
        turn_left_addr = self._waddr("btn_turnleft")
        turn_right_addr = self._waddr("btn_turnright")
        yawspeed_addr = self._pointer_addr("cl_yawspeed")

        turn_left = yaw_delta_deg > 0.0
        turn_right = yaw_delta_deg < 0.0

        if yawspeed_addr is not None and yaw_delta_deg != 0.0:
            needed_yawspeed = abs(yaw_delta_deg) / FRAMETIME
            self.pm.write_float(yawspeed_addr, float(needed_yawspeed))

        if turn_left_addr is not None:
            self.pm.write_int(turn_left_addr, self._HELD if turn_left else self._RELEASED)
        if turn_right_addr is not None:
            self.pm.write_int(turn_right_addr, self._HELD if turn_right else self._RELEASED)

    def apply(self, cmd: GameInput, current_yaw_deg: float) -> None:
        # current_yaw_deg is unused, kept for the call-site signature.
        self._apply_yaw(cmd.yaw_delta_deg)

        jump_addr = self._waddr("btn_jump")
        if jump_addr is not None:
            self.pm.write_int(jump_addr, self._HELD if cmd.jump else self._RELEASED)

        left_addr = self._waddr("btn_moveleft")
        if left_addr is not None:
            self.pm.write_int(left_addr, self._HELD if cmd.move_left else self._RELEASED)

        right_addr = self._waddr("btn_moveright")
        if right_addr is not None:
            self.pm.write_int(right_addr, self._HELD if cmd.move_right else self._RELEASED)

    def release_all(self) -> None:
        for key in ("btn_jump", "btn_moveleft", "btn_moveright",
                    "btn_turnleft", "btn_turnright"):
            addr = self._waddr(key)
            if addr is not None:
                self.pm.write_int(addr, self._RELEASED)


class FakeReader:
    def read(self) -> PlayerState:
        return PlayerState(0, 0, 0, 0, 0, 0, 0, 0, True)

    def read_tick(self) -> int:
        return 0
