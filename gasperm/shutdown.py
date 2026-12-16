"""Ask a running loop to stop cleanly, however the operator or the OS asks.

Ctrl+C is not the only way a long run ends. ``taskkill`` and service managers
send SIGTERM, Ctrl+Break arrives as SIGBREAK on Windows, and closing the
console window or logging off delivers a console-control event that Python's
``signal`` module never sees. A month-long log that is only cleanly closed by
Ctrl+C is closed uncleanly most of the time it ends, so every one of those is
routed to the same "stop after the current sample" request.

Console-close is the awkward one: Windows kills the process as soon as the
handler returns, giving it only a few seconds in total. The handler therefore
asks for the stop and then *waits*, so the main thread has time to flush and
close the file before the process goes.
"""

from __future__ import annotations

import logging
import signal
import sys
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

__all__ = [
    "STOP_SIGNALS",
    "CONSOLE_CLOSE_GRACE_S",
    "console_event_handler",
    "install_stop_handlers",
]

#: Signals that mean "stop", where the platform has them. SIGBREAK is Windows-only
#: and SIGTERM is never delivered by Windows itself, but costs nothing to catch.
STOP_SIGNALS: tuple[int, ...] = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGTERM", "SIGBREAK")
    if hasattr(signal, name)
)

#: How long the console-close handler holds the process open for the main thread
#: to finish. Windows allows about five seconds in all.
CONSOLE_CLOSE_GRACE_S: float = 4.0

# Windows console-control events that end the process and are invisible to
# ``signal``. Ctrl+C (0) and Ctrl+Break (1) are deliberately absent: they already
# arrive as SIGINT / SIGBREAK.
_CTRL_CLOSE_EVENT = 2
_CTRL_LOGOFF_EVENT = 5
_CTRL_SHUTDOWN_EVENT = 6
_ENDING_EVENTS = frozenset({_CTRL_CLOSE_EVENT, _CTRL_LOGOFF_EVENT, _CTRL_SHUTDOWN_EVENT})


def console_event_handler(
    handler: Callable[[int, Any], None],
    event: int,
    *,
    grace_s: float = CONSOLE_CLOSE_GRACE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Handle one console-control event; ``True`` when it was ours to handle.

    Split out from the ctypes plumbing so the decision is testable on any
    platform.
    """
    if event not in _ENDING_EVENTS:
        return False
    logger.warning("Console is closing (event %d); stopping and flushing.", event)
    handler(signal.SIGTERM, None)
    sleep(grace_s)
    return True


def install_stop_handlers(handler: Callable[[int, Any], None]) -> Callable[[], None]:
    """Route every stop request to ``handler(signum, frame)``.

    Returns a function that puts the previous handlers back. Must be called on
    the main thread to affect signals; anywhere else it quietly installs
    nothing, as ``signal.signal`` itself would refuse.
    """
    previous: dict[int, Any] = {}
    for signum in STOP_SIGNALS:
        try:
            previous[signum] = signal.signal(signum, handler)
        except (ValueError, OSError):  # not the main thread, or unsupported here
            continue

    remove_console = _install_console_handler(handler) if previous else None

    def restore() -> None:
        for signum, old in previous.items():
            try:
                signal.signal(signum, old)
            except (ValueError, OSError) as exc:  # pragma: no cover - as above
                logger.debug("Could not restore handler for signal %s: %s", signum, exc)
        if remove_console is not None:
            remove_console()

    return restore


def _install_console_handler(
    handler: Callable[[int, Any], None],
) -> Callable[[], None] | None:
    """Register for console close / logoff / shutdown on Windows. Else nothing."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        routine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def callback(event: int) -> bool:
            return console_event_handler(handler, int(event))

        # Held in the closure below: a garbage-collected callback is a crash.
        native = routine(callback)
        kernel32 = ctypes.windll.kernel32
        if not kernel32.SetConsoleCtrlHandler(native, True):
            return None
    except Exception as exc:  # noqa: BLE001 - never let this stop a run starting
        logger.debug("Could not register a console-close handler: %s", exc)
        return None

    def remove() -> None:
        try:
            kernel32.SetConsoleCtrlHandler(native, False)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            logger.debug("Could not remove the console-close handler: %s", exc)

    return remove
