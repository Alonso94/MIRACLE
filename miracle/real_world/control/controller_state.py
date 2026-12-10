"""Controller state machine for the robot server (stdlib-only, torch-free)."""
from __future__ import annotations

import threading
from enum import Enum


class ControllerState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    IDLE = "idle"                 # connected, no active FCI control mode
    ENGAGING = "engaging"
    STREAMING = "streaming"       # servo/velocity control mode active
    STOPPING = "stopping"
    RESETTING = "resetting"       # blocking free-space / reset motion
    RECOVERING = "recovering"
    FAULT = "fault"
    SHUTDOWN = "shutdown"


S = ControllerState
_LEGAL = {
    S.DISCONNECTED: {S.CONNECTING, S.SHUTDOWN},
    S.CONNECTING: {S.IDLE, S.DISCONNECTED, S.FAULT},
    S.IDLE: {S.ENGAGING, S.RESETTING, S.RECOVERING, S.CONNECTING, S.STOPPING,
             S.SHUTDOWN, S.FAULT},
    S.ENGAGING: {S.STREAMING, S.IDLE, S.FAULT},
    S.STREAMING: {S.STOPPING, S.RECOVERING, S.SHUTDOWN, S.FAULT},
    S.STOPPING: {S.IDLE, S.FAULT},
    S.RESETTING: {S.IDLE, S.RECOVERING, S.FAULT},
    S.RECOVERING: {S.IDLE, S.DISCONNECTED, S.FAULT},
    S.FAULT: {S.RECOVERING, S.CONNECTING, S.DISCONNECTED, S.SHUTDOWN},
    S.SHUTDOWN: set(),
}


class IllegalTransition(RuntimeError):
    pass


class StateMachine:
    """Thread-safe controller state with enforced transitions; on_change(old,new)
    fires (outside the lock) after each accepted move."""

    def __init__(self, initial=S.DISCONNECTED, on_change=None):
        self._state = initial
        self._lock = threading.Lock()
        self._on_change = on_change

    @property
    def state(self):
        with self._lock:
            return self._state

    def can(self, target):
        with self._lock:
            return target == self._state or target in _LEGAL[self._state]

    def to(self, target, *, force=False):
        with self._lock:
            old = self._state
            if target == old:
                return old
            if not force and target not in _LEGAL[old]:
                raise IllegalTransition(f"{old.value} -> {target.value}")
            self._state = target
        if self._on_change:
            self._on_change(old, target)
        return old

    def fault(self):
        return self.to(S.FAULT, force=True)
