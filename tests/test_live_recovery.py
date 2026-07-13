"""Unit tests for LiveRecovery coordination fence."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from zeroband.comms import LiveRecovery


class _FakeStore:
    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}

    def get(self, key: str) -> bytes:
        return self._data.get(key, b"idle")

    def set(self, key: str, value: str | bytes) -> None:
        if isinstance(value, str):
            value = value.encode("utf-8")
        self._data[key] = value


def _make_live_recovery() -> LiveRecovery:
    lr = LiveRecovery.__new__(LiveRecovery)
    lr.logger = MagicMock()
    lr.world_info = MagicMock(global_rank=0)
    lr.store = _FakeStore()
    return lr


def test_live_recovery_fence_blocks_until_idle():
    lr = _make_live_recovery()
    assert not lr.is_recovery_in_progress()

    lr.begin_recovery(src_rank=1, dest_rank=3)
    assert lr.is_recovery_in_progress()

    done = {"value": False}

    def waiter() -> None:
        lr.wait_until_recovery_done(timeout=2.0)
        done["value"] = True

    import threading

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.1)
    assert not done["value"]

    lr.end_recovery()
    thread.join(timeout=2.0)
    assert done["value"]


def test_live_recovery_wait_is_noop_when_idle():
    lr = _make_live_recovery()
    lr.wait_until_recovery_done(timeout=0.1)
