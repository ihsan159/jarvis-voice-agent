"""Run JARVIS hidden in the background (like Siri): no console window, output to
a log file, and only one copy at a time (tracked with a PID file)."""

from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path

DATA = Path("data")
PID_FILE = DATA / "jarvis.pid"
LOG_FILE = DATA / "jarvis.log"


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def running_pid(pid_file: Path = PID_FILE) -> int | None:
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if pid_alive(pid) else None


def enter_background(pid_file: Path = PID_FILE, log_file: Path = LOG_FILE) -> bool:
    """Claim the single-instance lock and send output to the log file.
    Returns False if JARVIS is already running."""
    if running_pid(pid_file) not in (None, os.getpid()):
        return False
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(os.getpid()))
    atexit.register(lambda: pid_file.unlink(missing_ok=True))
    log = open(log_file, "a", buffering=1, encoding="utf-8")  # noqa: SIM115 - lives for the process
    sys.stdout = sys.stderr = log  # pythonw.exe has no console; print() would fail
    print("\n=== JARVIS started in background (pid %d) ===" % os.getpid())
    return True
