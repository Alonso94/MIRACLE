"""Structured classification of control/perception faults (stdlib-only).

Labels a fault by category while preserving the original exception; used for
telemetry and to drop a faulted transition, NOT to drive the driver's retry.
"""
from __future__ import annotations

from enum import Enum


class FaultCategory(str, Enum):
    COMMUNICATION = "communication"
    DISCONTINUITY = "discontinuity"
    CONTACT_REFLEX = "contact_reflex"
    LIMIT = "limit"
    TIMEOUT = "timeout"
    SERVER_TRANSPORT = "server_transport"
    INVALID_ACTION = "invalid_action"
    PERCEPTION = "perception"
    RESET = "reset"
    UNKNOWN = "unknown"


# First match wins; most specific / consequential categories first.
_RULES = (
    (FaultCategory.CONTACT_REFLEX, ("cartesian_reflex", "joint_reflex")),
    (FaultCategory.COMMUNICATION, ("communication_constraints_violation",
                                   "control_command_success_rate")),
    (FaultCategory.DISCONTINUITY, ("discontinuity", "still moving",
                                   'current mode ("reflex")')),
    (FaultCategory.SERVER_TRANSPORT, ("broken pipe", "brokenpipe", "eoferror",
                                      "connectionrefused", "connection refused",
                                      "robot server", "robotserverfault")),
    (FaultCategory.TIMEOUT, ("timed out", "timeout", "did not finish",
                             "did not answer", "did not come up")),
    (FaultCategory.INVALID_ACTION, ("finite", "must have", "nan")),
    (FaultCategory.LIMIT, ("singular", "singularity", "limit", "workspace")),
    (FaultCategory.PERCEPTION, ("perception", "no view", "calibrat", "aruco",
                                "camera", "marker")),
    (FaultCategory.RESET, ("socket", "place_block", "drag", "reset")),
)


class ControlFault(RuntimeError):
    """Classified fault; str() is the original message, .original the exception."""

    def __init__(self, category, original, context=None):
        super().__init__(str(original))
        self.category = category
        self.original = original
        self.context = context


def classify(exc, *, context=None):
    if isinstance(exc, ControlFault):
        return exc
    text = f"{type(exc).__name__} {exc}".lower()
    for category, subs in _RULES:
        if any(s in text for s in subs):
            return ControlFault(category, exc, context)
    return ControlFault(FaultCategory.UNKNOWN, exc, context)
