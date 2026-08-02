from __future__ import annotations

import ctypes
from ctypes import wintypes

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

SW_RESTORE = 9


def find_hwnd_for_pid(pid: int) -> int | None:
    result: list[int] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        found_pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(found_pid))
        if found_pid.value == pid:
            result.append(hwnd)
        return True

    try:
        user32.EnumWindows(EnumWindowsProc(_callback), 0)
    except Exception:
        # some window handles trip a ctypes ArgumentError inside the callback
        pass

    return result[0] if result else None


def is_foreground(hwnd: int) -> bool:
    return user32.GetForegroundWindow() == hwnd


def force_foreground(hwnd: int) -> bool:
    # Windows blocks a plain SetForegroundWindow() from an unrelated
    # background process; AttachThreadInput shares input state with the
    # target window's thread to satisfy the foreground-lock heuristic.
    fg_hwnd = user32.GetForegroundWindow()
    current_thread = kernel32.GetCurrentThreadId()
    target_thread = user32.GetWindowThreadProcessId(hwnd, None)
    fg_thread = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0

    attached_target = user32.AttachThreadInput(current_thread, target_thread, True)
    attached_fg = False
    if fg_thread and fg_thread != target_thread:
        attached_fg = user32.AttachThreadInput(current_thread, fg_thread, True)

    user32.ShowWindow(hwnd, SW_RESTORE)
    user32.SetForegroundWindow(hwnd)

    if attached_target:
        user32.AttachThreadInput(current_thread, target_thread, False)
    if attached_fg:
        user32.AttachThreadInput(current_thread, fg_thread, False)

    return is_foreground(hwnd)
