"""Position-target attractor servo on top of a `BaseArm` velocity stream.

The two step()-time control regimes both have a failure built in: a fresh
blocking CartesianMotion per step stop-starts the arm (abrupt jumps), while raw
velocity streaming is smooth but always-on (the stream keeps the FCI under
real-time deadline pressure even when the policy is not stepping) and
conservative (the watchdog zeroes it between slow steps). The attractor is the
union of the two: the policy moves a persistent POSITION TARGET, and this servo
chases it with velocity commands -- smooth like the velocity regime, decisive
like the position regime, and the arm holds at the target naturally (velocity
-> 0 inside the deadband) instead of relying on a watchdog stop.

This module deliberately layers ON TOP of `BaseArm.set_velocity` /
`stop_velocity` rather than beside them: the Franka driver's hardened
acceleration ramp, 20 Hz re-issue/preempt pattern, hardware backstop and
transient-fault recovery (`franka_control._FrankyArm._velocity_loop`) are reused
unchanged, and the servo is testable against `_MockArm` (whose set_velocity
integrates kinematically).

Torch-free by design: the robot-server process imports this and must never pull
torch (see robot_server.py).
"""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext

import numpy as np


class AttractorServo:
    """Chase a planar base-frame position target with velocity commands.

    v = clip(kp_per_s * (target_xy_m - ee_xy_m), max_speed_mps), zeroed inside
    deadband_m, issued to `arm.set_velocity` at servo_hz. All poses/velocities
    are robot-BASE-frame metres -- arena calibration stays with the caller
    (BaseArmInterface / the training process), which hands over metric targets.

    Thread model: one daemon servo thread; `_lock` guards target/flags/stats.
    The arm is never called under the lock (driver calls can block/raise).
    """

    def __init__(self, arm, kp_per_s=4.0, max_speed_mps=0.06, deadband_m=0.002,
                 servo_hz=25.0, workspace_clip=None, max_consecutive_faults=3,
                 arm_lock=None):
        self._arm = arm
        # Single-owner lock the server also holds around its arm calls, so no two
        # driver calls overlap; a no-op for an in-process local servo.
        self._arm_lock = arm_lock if arm_lock is not None else nullcontext()
        self.kp = float(kp_per_s)
        self.max_speed = float(max_speed_mps)
        self.deadband = float(deadband_m)
        self.hz = max(1.0, float(servo_hz))
        # {'x': (lo, hi), 'y': (lo, hi)} in base-frame metres; a last-resort
        # backstop -- the caller already clips targets to the arena safe box.
        self._clip = workspace_clip
        self._max_faults = max(1, int(max_consecutive_faults))

        self._lock = threading.Lock()
        self._target = None                 # np.ndarray (2,) base-frame metres
        self._run = False
        self._thread = None
        self._fatal = None                  # exception that stopped the servo
        # stats (read via state()): fault/tick counters + loop-timing jitter,
        # the direct observable for "the command source is being starved".
        self._faults = 0
        self._ticks = 0
        self._late_ticks = 0
        self._max_tick_s = 0.0

    # -- public API ---------------------------------------------------------
    @property
    def engaged(self):
        with self._lock:
            return self._run and self._thread is not None and self._thread.is_alive()

    def engage(self):
        """Start chasing (idempotent). Seeds the target from the CURRENT EE pose
        so engaging never moves the arm. Returns False if the arm has no working
        velocity controller (set_velocity reports unsupported)."""
        if self.engaged:
            return True
        with self._lock:
            self._fatal = None
        with self._arm_lock:
            ee = np.asarray(self._arm.get_ee_pose()[0][:2], float)
            # Probe (and, on the Franka, start) the velocity stream with a zero
            # command; a driver without velocity support returns False here.
            if self._arm.set_velocity(0.0, 0.0) is False:
                return False
        with self._lock:
            self._target = ee.copy()
            self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="attractor-servo")
        self._thread.start()
        return True

    def disengage(self, join_timeout=3.0):
        """Stop chasing and bring the arm to controller-Idle (idempotent). Returns
        True iff the servo thread actually exited -- a False signals a hung thread,
        which pause_and_verify escalates to FAULT."""
        with self._lock:
            self._run = False
        t, self._thread = self._thread, None
        exited = True
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)
            exited = not t.is_alive()          # verify it stopped, not just that we waited
        with self._arm_lock:
            self._arm.stop_velocity()
        return exited

    def set_target(self, xy_m):
        """Set the planar target (base-frame metres). Auto-engages so a caller
        that lost track of engagement state (reconnect, reset) still works; the
        accel-limited chase toward a far target is smooth and bounded either
        way. Raises if the servo previously died on repeated faults."""
        with self._lock:
            fatal = self._fatal
        if fatal is not None:
            self._fatal = None
            raise RuntimeError(f"attractor servo stopped on repeated faults: "
                               f"{type(fatal).__name__}: {fatal}")
        xy = np.asarray(xy_m, float).ravel()[:2].copy()
        if self._clip:
            for i, ax in enumerate("xy"):
                lo, hi = self._clip[ax]
                xy[i] = min(max(xy[i], lo), hi)
        if not self.engaged and not self.engage():
            return False
        with self._lock:
            self._target = xy
        return True

    def state(self):
        with self._lock:
            return {
                "engaged": self._run,
                "target_xy_m": None if self._target is None else self._target.tolist(),
                "faults": self._faults,
                "ticks": self._ticks,
                "late_ticks": self._late_ticks,
                "max_tick_s": self._max_tick_s,
                "fatal": None if self._fatal is None else str(self._fatal),
            }

    # -- servo thread -------------------------------------------------------
    def _loop(self):
        period = 1.0 / self.hz
        consecutive = 0
        while True:
            t0 = time.monotonic()
            with self._lock:
                if not self._run:
                    break
                target = self._target.copy()
            try:
                with self._arm_lock:                 # single-owner: atomic read+command
                    ee = np.asarray(self._arm.get_ee_pose()[0][:2], float)
                    err = target - ee
                    dist = float(np.linalg.norm(err))
                    if dist < self.deadband:
                        v = np.zeros(2)
                    else:
                        v = err * self.kp
                        n = float(np.linalg.norm(v))
                        if n > self.max_speed:
                            v *= self.max_speed / n
                    lost = self._arm.set_velocity(float(v[0]), float(v[1])) is False
                if lost:
                    # driver lost velocity support mid-run; nothing to chase with
                    with self._lock:
                        self._run = False
                    break
                consecutive = 0
            except Exception as e:
                # Same policy as BaseArmInterface.act(): a reflex/limit fault
                # mid-episode must not kill the rollout -- recover and keep
                # serving (the driver has already reaped its failed control
                # thread). Only REPEATED faults stop the servo; the stored
                # exception surfaces on the next set_target().
                consecutive += 1
                with self._lock:
                    self._faults += 1
                print(f"  attractor servo fault ({type(e).__name__}: {e}); "
                      f"recovering ({consecutive}/{self._max_faults})")
                try:
                    with self._arm_lock:
                        self._arm.recover()
                except Exception:
                    pass
                if consecutive >= self._max_faults:
                    with self._lock:
                        self._fatal = e
                        self._run = False
                    break
                time.sleep(0.25)
            took = time.monotonic() - t0
            with self._lock:
                self._ticks += 1
                self._max_tick_s = max(self._max_tick_s, took)
                if took > 1.5 * period:
                    self._late_ticks += 1
            sleep = period - took
            if sleep > 0:
                time.sleep(sleep)
