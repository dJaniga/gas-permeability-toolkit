"""Stop requests from anywhere but the keyboard: SIGTERM, Ctrl+Break, a closed console."""

from __future__ import annotations

import signal

from gasperm.shutdown import (
    CONSOLE_CLOSE_GRACE_S,
    STOP_SIGNALS,
    console_event_handler,
    install_stop_handlers,
)


class TestConsoleEvents:
    def test_closing_the_console_asks_for_a_stop_and_then_waits(self):
        calls, slept = [], []
        handled = console_event_handler(
            lambda signum, frame: calls.append(signum), 2, sleep=slept.append
        )
        assert handled is True
        assert calls == [signal.SIGTERM]
        # Windows ends the process when the handler returns, so it must wait.
        assert slept == [CONSOLE_CLOSE_GRACE_S]

    def test_logoff_and_shutdown_count_too(self):
        for event in (5, 6):
            calls = []
            assert console_event_handler(
                lambda s, f: calls.append(s), event, sleep=lambda _: None
            )
            assert calls

    def test_ctrl_c_and_ctrl_break_are_left_to_the_signal_module(self):
        calls: list[int] = []
        results = [
            console_event_handler(lambda s, f: calls.append(s), event, sleep=lambda _: None)
            for event in (0, 1)
        ]
        assert results == [False, False]
        assert calls == []


class TestInstall:
    def test_every_stop_signal_reaches_the_handler_and_is_restored(self):
        before = {s: signal.getsignal(s) for s in STOP_SIGNALS}
        received = []
        restore = install_stop_handlers(lambda signum, frame: received.append(signum))
        try:
            for signum in STOP_SIGNALS:
                signal.getsignal(signum)(signum, None)
        finally:
            restore()
        assert received == list(STOP_SIGNALS)
        assert {s: signal.getsignal(s) for s in STOP_SIGNALS} == before

    def test_sigterm_is_among_them(self):
        assert signal.SIGTERM in STOP_SIGNALS and signal.SIGINT in STOP_SIGNALS
