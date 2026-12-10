"""MIRACLE arena -> Franka control (self-contained).

`FrankaInterface` is the shared arena planar-pusher controller
(`base_arm_control.BaseArmInterface`) with a Franka `BaseArm` driver. Two drivers
are offered, picked by cfg['interface']['kind']:

  * `_FrankyArm` (kind: franky)        -- via the `franky` package (libfranka
    Python bindings, https://github.com/TimSchneider42/franky), talking straight
    to the arm over its network port.
  * `_RemoteArm` (kind: franky_server) -- the same franky driver hosted in a
    dedicated torch-free robot-server process (production kind for training runs).

All calibration / control / reset logic lives in BaseArmInterface; only the driver
differs.
Poses are (xyz_m, quat_xyzw) in the robot BASE frame.

Shared helpers (`Calib`, `_MockArm`, `_tilt_deg`, ...) are re-exported here so
existing `from ...franka_control import Calib, _MockArm` imports keep working.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from .base_arm_control import (   # noqa: F401  (re-exported for backward compatibility)
    BaseArm,
    BaseArmInterface,
    Calib,
    _MockArm,
    _fit_rigid_2d,
    _load_config,
    _tilt_deg,
    CONFIG_DIR,
    HALF_MM,
    TOOL_AXIS_LOCAL,
    TOP_DOWN_QUAT_XYZW,
)


class _FrankyArm(BaseArm):
    """ROS-free Franka driver via the `franky` package (libfranka Python bindings).

    franky is natively metres + quaternion: its `Affine(translation, quaternion)`
    takes a quaternion in [x, y, z, w] order -- exactly the backend contract -- so
    no unit/Euler conversion is needed. `robot.move(motion)`
    is blocking by default. Pass `robot` to inject a fake for tests."""

    # Franka default "ready" joints (rad); also our home pose.
    _HOME = (0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4)

    def __init__(self, ip, relative_dynamics_factor=0.05, home_joints=None, robot=None,
                 load=None, home_tries=5, home_relative_dynamics_factor=None,
                 motion_timeout_s=10.0, vel_control_hz=20.0, vel_watchdog_ms=150.0,
                 vel_accel_limit_mps2=0.1, vel_backstop_ms=400.0,
                 settle_velocity_tolerance_rps=2e-3):
        self.ip = ip
        self.rel_dyn = float(relative_dynamics_factor)
        self._home = list(home_joints or self._HOME)
        self._robot = robot
        # --- Cartesian velocity streaming (planar_velocity / realrobot rollout) ---
        # A background thread issues/preempts async CartesianVelocityMotion at
        # vel_control_hz so the pusher moves smoothly regardless of how long the
        # env's camera read takes (decoupled from step()). Only these fields are
        # touched from BOTH threads -- guarded by _vel_lock.
        self._vel_hz = float(vel_control_hz)
        self._vel_watchdog_s = float(vel_watchdog_ms) / 1000.0
        self._vel_accel = float(vel_accel_limit_mps2)
        self._vel_backstop_ms = float(vel_backstop_ms)   # per-motion duration: a dead
        #   thread's last velocity self-terminates after this (hardware backstop).
        self._vel_lock = threading.Lock()
        self._vel_target = np.zeros(2)      # commanded base-frame [vx, vy] m/s
        self._vel_current = np.zeros(2)     # accel-limited actual setpoint
        self._vel_stamp = 0.0               # time of last set_velocity (watchdog)
        self._vel_thread = None
        self._vel_run = False
        self._vel_error = None
        # connect() is called by several high-level reset/parking helpers.  Keep
        # the non-realtime connection setup (especially the idle-only set_load
        # command) one-shot for each Robot instance.
        self._connected = False
        # Only a connection WE opened (ip given, no robot injected) may be torn
        # down and re-opened on a stall; an injected robot (tests / a fake) is
        # owned by the caller, so _reconnect() must never touch it.
        self._owns_robot = robot is None and ip is not None
        self._load = load
        self._home_tries = max(1, int(home_tries))
        # A stalled real-time link can leave franky's blocking move() waiting
        # forever with NOTHING raised -- seen directly: a hung home() call that
        # only Ctrl+C could interrupt, stuck inside self._robot.move(), not in
        # any of our own retry/settle code. asynchronous=True + join_motion(this
        # timeout) turns that indefinite hang into a bounded wait we can act on.
        self._motion_timeout = float(motion_timeout_s)
        # Measured joint velocity never reaches mathematical zero. Keep this
        # above the Franka state estimate's small stationary noise floor, while
        # requiring several consecutive samples in _settle() before a mode switch.
        self._settle_vel_tol = max(1e-5, float(settle_velocity_tolerance_rps))
        # Homing runs at its own (by default the same, slow) dynamics; a lower
        # value makes the always-safe recovery move even less likely to trip a
        # velocity/acceleration discontinuity when the real-time link is briefly
        # loaded (camera grab / W&B sync / policy update competing for the CPU).
        self._home_rel_dyn = float(home_relative_dynamics_factor
                                   if home_relative_dynamics_factor is not None
                                   else relative_dynamics_factor)

    def connect(self):
        if self._connected and self._robot is not None:
            return True
        if self._robot is None:
            from franky import Robot
            self._robot = Robot(self.ip)
        self._robot.relative_dynamics_factor = self.rel_dyn
        self._robot.recover_from_errors()
        self._set_load()
        self._connected = True
        return True

    def _set_load(self):
        """Declare the mounted tool's payload (libfranka setLoad) from
        interface.load in robot.yaml. The controller's gravity compensation uses
        m_total = m_ee (Desk > Settings > End Effector) + m_load (this call), so
        for the value here to BE the tool mass, set the Desk end effector to
        "None" (0 kg) once. With the wrong total the arm drifts/overshoots in
        the zero-stiffness freedrive used for calibration. Idle-only command:
        called on connect(), before any motion."""
        if not self._load:
            return
        mass = float(self._load["mass_kg"])
        com = [float(v) for v in self._load.get("com_m", (0.0, 0.0, 0.04))]
        inertia = [float(v) for v in self._load.get(
            "inertia_kgm2", (1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4))]
        self._robot.set_load(mass, com, inertia)

    def get_ee_pose(self):
        aff = self._robot.current_pose.end_effector_pose      # franky Affine
        return np.asarray(aff.translation, float), np.asarray(aff.quaternion, float)   # xyzw

    # libfranka errors that are a CONTROLLER-TIMING or COMMS fault, not a physical
    # contact: the trajectory generator was handed a new motion before the arm had
    # fully settled from the last one (back-to-back sub-mm moves, or the first move
    # after a recover), or a real-time network hiccup dropped a control packet
    # (communication_constraints_violation -- despite the name this is NOT a
    # physical/safety limit, it's libfranka's real-time link timing out). Retrying
    # after a proper settle just works for both. A genuine contact -- cartesian or
    # joint reflex -- must NOT be retried: the touch probes depend on it propagating
    # so they can read where the pin stopped.
    _TRANSIENT = ("still moving", "discontinuity", 'current mode ("reflex")',
                  "communication_constraints_violation", "timed out")
    _CONTACT = ("cartesian_reflex", "joint_reflex")

    def _run_motion(self, motion, reduced_dyn=None):
        """Run ONE motion asynchronously with a bounded wait, GUARANTEEING the
        franky control thread is reaped before we return or raise.

        A franky async motion spawns a C++ control thread. If that thread is still
        joinable when the next move() reassigns it -- or when the Robot is later
        dropped (see _reconnect) -- libfranka aborts the whole PROCESS with
        'terminate called without an active exception' (a std::thread destroyed
        while joinable), with no Python traceback. join_motion() joins on a normal
        finish and on a reflex/error (then re-raises); the ONE path that leaves the
        thread unjoined is a timeout -> there we stop() AND join_motion() again to
        reap it before raising. Optionally scales dynamics for THIS motion only.

        reduced_dyn is applied via the robot's global relative_dynamics_factor
        (restored in finally), not as a per-motion argument: franky's per-motion
        factor multiplies the global one, so passing it to both compounds."""
        with self._vel_lock:
            velocity_dirty = (self._vel_run or self._vel_error is not None or
                              (self._vel_thread is not None and
                               self._vel_thread.is_alive()))
        if velocity_dirty:
            self.stop_velocity()      # velocity + position control must never overlap
        prev = None
        if reduced_dyn is not None:
            prev = self._robot.relative_dynamics_factor
            self._robot.relative_dynamics_factor = reduced_dyn
        try:
            self._robot.move(motion, asynchronous=True)
            if not self._robot.join_motion(self._motion_timeout):
                try:
                    self._robot.stop()
                except Exception:
                    pass
                try:
                    self._robot.join_motion(self._motion_timeout)   # reap the stopped thread
                except Exception:
                    pass
                raise TimeoutError(
                    f"motion did not finish within {self._motion_timeout}s "
                    f"(join_motion timed out) -- real-time link likely stalled")
            return True
        finally:
            if prev is not None:
                try:
                    self._robot.relative_dynamics_factor = prev
                except Exception:
                    pass

    def _move(self, make_motion):
        for attempt in range(2):
            try:
                self._run_motion(make_motion())
                time.sleep(0.05)          # let residual velocity die before the next command
                return True
            except Exception as e:
                msg = str(e).lower()
                contact = any(c in msg for c in self._CONTACT)
                transient = any(t in msg for t in self._TRANSIENT)
                if contact or not transient or attempt == 1:
                    raise
                try:
                    self._robot.recover_from_errors()
                except Exception:
                    pass
                time.sleep(0.4)           # settle, then retry once
        return True

    def move_cartesian(self, xyz, quat, dur=3.0):
        from franky import Affine, CartesianMotion
        xyz, quat = np.asarray(xyz, float), np.asarray(quat, float)
        return self._move(lambda: CartesianMotion(Affine(xyz, quat)))

    def move_joints(self, q, dur=3.0):
        from franky import JointMotion
        q = list(np.asarray(q, float))
        return self._move(lambda: JointMotion(q))

    # --- Cartesian velocity streaming -------------------------------------
    # Used during a policy rollout for the planar_velocity / realrobot: a smooth,
    # camera-timing-independent EE velocity instead of a fresh blocking position
    # motion per step (which stop-starts). set_velocity updates a shared base-frame
    # setpoint; a background thread issues/preempts async CartesianVelocityMotion at
    # vel_control_hz. franky preempts a SAME-mode async motion by replanning through
    # Ruckig on its existing control thread, so re-issuing every tick does NOT churn
    # control threads; the thread is reaped once, by stop_velocity's StopMotion +
    # join_motion. Every position/joint motion (see _run_motion) stops the stream
    # first, so velocity and position control never overlap on the arm.

    def set_velocity(self, vx, vy):
        """Command a base-frame planar EE velocity [vx, vy] (m/s); z/orientation
        held. Non-blocking: updates the setpoint the control thread tracks (and
        starts that thread on first call). The watchdog zeros the velocity if no
        fresh call arrives within vel_watchdog_ms, so a slow camera read can never
        leave the arm coasting. A transient asynchronous communication fault is
        reaped and recovered here on the caller thread, then this action restarts
        the stream instead of terminating a long rollout."""
        now = time.time()
        with self._vel_lock:
            err, self._vel_error = self._vel_error, None
        if err is not None:
            # The worker has already stopped/reaped the failed C++ motion. Join
            # the Python worker too, then recover only timing/comms faults; a
            # physical reflex or limit violation must still reach the caller.
            self.stop_velocity()
            msg = str(err).lower()
            if not any(t in msg for t in self._TRANSIENT):
                raise err
            print(f"  velocity stream transient fault ({type(err).__name__}: {err}); "
                  "stopped/recovered and restarting")
            self._stop_and_recover()
            time.sleep(0.25)

        now = time.time()
        with self._vel_lock:
            self._vel_target = np.array([float(vx), float(vy)])
            self._vel_stamp = now
            start = not self._vel_run
            if start:
                self._vel_run = True
                self._vel_current = np.zeros(2)
        if start:
            self._vel_thread = threading.Thread(target=self._velocity_loop, daemon=True)
            self._vel_thread.start()
        return True

    def _velocity_loop(self):
        from franky import CartesianVelocityMotion, Twist, Duration
        period = 1.0 / max(self._vel_hz, 1.0)
        dur = Duration(int(self._vel_backstop_ms))     # per-motion self-terminate backstop
        while True:
            t0 = time.time()
            with self._vel_lock:
                if not self._vel_run:
                    break
                target = self._vel_target.copy()
                stamp = self._vel_stamp
                cur = self._vel_current.copy()
            if (time.time() - stamp) > self._vel_watchdog_s:
                target = np.zeros(2)               # stale setpoint -> decelerate to stop
            dv_max = self._vel_accel * period          # accel-limit toward the target
            delta = target - cur
            n = float(np.linalg.norm(delta))
            if n > dv_max and n > 0:
                delta *= dv_max / n
            cur = cur + delta
            with self._vel_lock:
                self._vel_current = cur.copy()
            try:
                twist = Twist([float(cur[0]), float(cur[1]), 0.0])
                self._robot.move(CartesianVelocityMotion(twist, duration=dur), asynchronous=True)
            except Exception as e:
                # A reflex / joint-limit / comms fault: END the loop instead of
                # re-issuing a bad command 20x/s. Most importantly, reap franky's
                # failed async C++ control thread before publishing the exception;
                # destroying a Robot with that thread still joinable aborts the
                # whole Python process with "terminate called without an active
                # exception" after the traceback.
                try:
                    self._robot.stop()
                except Exception:
                    pass
                try:
                    self._robot.join_motion(self._motion_timeout)
                except Exception:
                    pass
                with self._vel_lock:
                    self._vel_error = e
                    self._vel_run = False
                break
            sleep = period - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)

    def stop_velocity(self):
        """Stop the velocity stream and reap its control thread so a position/joint
        motion can safely start. Joins the Python thread FIRST (so it can't issue a
        move() concurrently), then commands CartesianVelocityStopMotion and joins it
        to reap franky's control thread. Any fault stored by the worker is recovered
        here as well: evaluation can reset immediately after a rollout, without a
        subsequent set_velocity() call to consume that fault. Idempotent."""
        with self._vel_lock:
            running = self._vel_run
            self._vel_run = False
            self._vel_target = np.zeros(2)
            self._vel_current = np.zeros(2)
            pending_error, self._vel_error = self._vel_error, None
        t = self._vel_thread
        self._vel_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
            if t.is_alive():                   # refused to exit -> not verified idle
                print("  WARNING: velocity worker thread did not exit within 2s; "
                      "the controller is not verified idle")
        # The worker may have published an error between the first lock and join.
        with self._vel_lock:
            if self._vel_error is not None:
                pending_error, self._vel_error = self._vel_error, None
        if running and self._robot is not None:
            from franky import CartesianVelocityStopMotion
            try:
                self._robot.move(CartesianVelocityStopMotion(), asynchronous=True)
                if not self._robot.join_motion(self._motion_timeout):
                    raise TimeoutError("velocity stop motion timed out")
            except Exception:
                self._stop_and_recover()          # last resort: full halt + recover
        if pending_error is not None:
            # The worker already attempted stop/join. Recover once more on the
            # caller thread so the following position/joint command sees Idle.
            self._stop_and_recover()
        if self._robot is not None:
            try:
                self._settle(timeout=2.0)
            except Exception:
                # park_for_observation() calls stop_velocity() before home(); do
                # not abort that retry-capable recovery path here. Force a halt,
                # then let home() perform the strict settle check and retries.
                self._stop_and_recover()
        return True

    def _stop_and_recover(self):
        """Fully halt any (a)synchronous motion and clear error flags so the next
        motion starts from a clean, idle controller state. Each step is guarded:
        stop()/join_motion() raise when there is nothing running, which is fine."""
        if self._robot is None:
            return
        for step in (self._robot.stop,
                     lambda: self._robot.join_motion(2.0),
                     self._robot.recover_from_errors):
            try:
                step()
            except Exception:
                pass

    def _reconnect(self):
        """Tear down and re-open the libfranka (FCI) connection. When the
        real-time link stalls -- join_motion times out, control_command_success_rate
        collapses, packets drop in long runs -- the 1kHz loop on the SAME
        connection stays wedged; recover_from_errors() does not bring it back, only
        a fresh connection does. libfranka permits a single FCI connection at a
        time, so the old Robot must be dropped and its C++ destructor run (to close
        the socket) BEFORE a new one can bind the port. No-op for an injected/fake
        robot (the caller owns it)."""
        import gc
        if not self._owns_robot:
            return
        from franky import Robot
        # Reap any still-running control thread BEFORE dropping the Robot: gc'ing a
        # Robot whose async control thread is still joinable is itself a
        # 'terminate called without an active exception' abort.
        try:
            self._robot.stop()
        except Exception:
            pass
        try:
            self._robot.join_motion(2.0)
        except Exception:
            pass
        self._robot = None
        self._connected = False
        gc.collect()                 # run the old Robot's dtor -> close the FCI socket
        time.sleep(1.0)              # let the controller drop the stale connection
        robot = Robot(self.ip)       # may raise if the port is still held; caller retries
        robot.relative_dynamics_factor = self.rel_dyn
        robot.recover_from_errors()
        self._robot = robot
        self._set_load()
        self._connected = True

    def _settle(self, timeout=1.0, tol=None, stable_samples=5):
        """Block (briefly) until the arm is at rest. A JointMotion assumes zero
        initial velocity; commanding one while residual velocity remains is
        exactly what trips joint_motion_generator_velocity_discontinuity.

        franky's Python API exposes velocity through current_joint_state.velocity.
        Keep current_joint_velocities as a compatibility fallback, but never treat
        an unreadable state as "settled" -- the old silent return allowed home() to
        begin while the arm was still decelerating."""
        tol = self._settle_vel_tol if tol is None else float(tol)
        deadline = time.time() + timeout
        stable = 0
        last_max = float("inf")
        while time.time() < deadline:
            try:
                v = np.asarray(self._robot.current_joint_state.velocity, float)
            except Exception:
                try:
                    v = np.asarray(self._robot.current_joint_velocities, float)
                except Exception as direct_error:
                    raise RuntimeError("cannot read Franka joint velocities") from direct_error
            if v.size == 0 or not np.all(np.isfinite(v)):
                raise RuntimeError("Franka returned invalid joint velocities")
            last_max = float(np.max(np.abs(v)))
            if last_max < tol:
                stable += 1
                if stable >= max(1, int(stable_samples)):
                    return True
            else:
                stable = 0
            time.sleep(0.02)
        raise TimeoutError(
            f"arm did not settle within {timeout:.1f}s "
            f"(max joint velocity {last_max:.4g} rad/s)")

    def home(self):
        """Return to the home joints. Unlike a task move, homing is an ALWAYS-safe
        free-space recovery motion (a reflex here is never a probe contact we must
        preserve), so -- unlike _move -- it is retried on ANY error, each attempt
        stopping + recovering + settling to rest first, and it runs at reduced
        dynamics. This deliberately swallows transient reflexes instead of letting
        them propagate: home() runs at the reset between rollouts, and letting one
        abort escape there kills the whole (multi-hour) training run.

        The reduced dynamics are applied via the ROBOT'S global
        relative_dynamics_factor (temporarily, restored after), NOT as a
        per-motion argument to JointMotion -- franky's per-motion factor scales
        RELATIVE TO the robot's global one, so passing self._home_rel_dyn to
        BOTH would compound (0.05 global x 0.05 per-motion = 0.0025 effective,
        20x slower than intended). That compounding is what silently turned a
        normal-speed home into a trajectory too slow to ever finish inside any
        sane timeout, right after this reduced-dynamics homing was added."""
        from franky import JointMotion
        last = None
        for attempt in range(self._home_tries):
            try:
                if self._robot is None:          # a prior reconnect failed to re-open
                    self._reconnect()
                self._stop_and_recover()
                self._settle(timeout=2.0)
                self._run_motion(JointMotion(list(self._home)),
                                 reduced_dyn=self._home_rel_dyn)
                self._settle(timeout=2.0)
                return True
            except Exception as e:
                last = e
                if attempt == self._home_tries - 1:
                    break
                # The link stalls in BURSTS (success rate collapses, then recovers
                # to ~1.0). A stall is cleared only by a fresh FCI connection, so
                # reconnect on one; a plain reflex just needs the bad window to
                # pass. Back off progressively so a later try lands in a recovered
                # window instead of hammering the same stalled one.
                msg = str(e).lower()
                stalled = ("timed out" in msg or
                           "timeout" in type(e).__name__.lower() or
                           "communication_constraints_violation" in msg or
                           "control_command_success_rate" in msg or
                           "joint_motion_generator_velocity_discontinuity" in msg or
                           "joint_motion_generator_acceleration_discontinuity" in msg)
                if stalled:
                    try:
                        self._reconnect()
                    except Exception:
                        pass                     # port still held; next iteration retries
                time.sleep(min(0.4 * (attempt + 1), 3.0))
        raise last

    def joints(self):
        return np.asarray(self._robot.current_joint_state.position, float)

    def joint_velocities(self):
        """Joint velocities (rad/s) for the at-rest check; zeros when disconnected."""
        if self._robot is None:
            return np.zeros(7)
        try:
            return np.asarray(self._robot.current_joint_state.velocity, float)
        except Exception:
            try:
                return np.asarray(self._robot.current_joint_velocities, float)
            except Exception:
                return np.zeros(7)

    def control_active(self):
        """True while a velocity control mode / its worker thread is live."""
        with self._vel_lock:
            return bool(self._vel_run or (self._vel_thread is not None
                                          and self._vel_thread.is_alive()))

    def telemetry(self):
        """Best-effort franky/FCI health snapshot (never raises)."""
        with self._vel_lock:
            vel_alive = bool(self._vel_thread is not None and self._vel_thread.is_alive())
            info = {"backend": "franky", "vel_run": bool(self._vel_run),
                    "vel_thread_alive": vel_alive,
                    "vel_error": None if self._vel_error is None else str(self._vel_error)}
        r = self._robot
        if r is not None:
            try:
                info["has_errors"] = bool(r.has_errors)
            except Exception:
                pass
            try:
                st = r.state
                if hasattr(st, "control_command_success_rate"):
                    info["control_command_success_rate"] = float(st.control_command_success_rate)
            except Exception:
                pass
        return info

    def healthy(self):
        try: return not self._robot.has_errors
        except Exception: return True

    def recover(self):
        try: self._robot.recover_from_errors(); return True
        except Exception: return False
    # default_quat inherited (TOP_DOWN [1,0,0,0]); Franka flange-down in base frame.

    def start_freedrive(self):
        """Gravity-compensation freedrive: a ZERO-stiffness Cartesian-impedance
        motion run ASYNCHRONOUSLY, so the arm holds nothing (only gravity is
        compensated) and can be pushed by hand while we grab frames / read FK.
        EXPERIMENTAL -- raises if the controller cannot start, and the caller then
        falls back to keyboard jogging. Note: Franka's *button* hand-guiding needs
        the physical enabling buttons; this is the software-only equivalent."""
        from franky import CartesianImpedanceMotion, Duration
        self._robot.recover_from_errors()
        pose = self._robot.current_pose.end_effector_pose
        motion = CartesianImpedanceMotion(pose, Duration(30 * 60 * 1000),   # up to 30 min
                                          translational_stiffness=0.0,
                                          rotational_stiffness=0.0)
        self._robot.move(motion, asynchronous=True)     # returns immediately

    def stop_freedrive(self, tries=3):
        """End the async zero-stiffness impedance motion and WAIT for it to
        actually finish before returning. join_motion's return value says
        whether it really did -- ignoring it (as a single stop+join+recover
        pass would) risks leaving the impedance motion technically still
        active after a real-time hiccup, which can then silently block/hang
        the very next move() (seen directly: a home() hang immediately after
        calibration). Retries the whole sequence instead of assuming one pass
        was enough."""
        import time
        for attempt in range(tries):
            try:
                self._robot.stop()                  # end the async impedance motion
            except Exception:
                pass
            finished = False
            try:
                finished = bool(self._robot.join_motion(3.0))  # WAIT for it to fully finish
            except Exception:
                pass
            try:
                self._robot.recover_from_errors()    # else the next move() is "preempted"
            except Exception:
                pass
            if finished:
                break
            time.sleep(0.3)
        time.sleep(0.3)                         # let the controller settle before the next move


class FrankaInterface(BaseArmInterface):
    """Arena-normalized planar-pusher control over a Franka (franky)."""

    def _open_arm(self, itf):
        kind = itf.get("kind", "mock")
        if kind == "franky_server":
            # Franky in a DEDICATED torch-free process (robot_server.py): the
            # 1 kHz FCI loop and the servo/velocity command threads never share
            # an interpreter (GIL) or cores with training compute. This is the
            # production kind for training runs; plain 'franky' stays for the
            # single-purpose calibration/test scripts (no training compute, no
            # contention -- and the two must not run at once anyway: libfranka
            # allows a single FCI connection).
            from .remote_arm import _RemoteArm
            return _RemoteArm(itf, full_cfg=self.cfg)
        if kind == "franky":
            vel = itf.get("velocity", {}) or {}
            att = itf.get("attractor", {}) or {}
            # Attractor targets are already smooth, so that regime's (usually
            # higher) accel limit feeds the driver ramp; robot_server mirrors this.
            accel = (att.get("accel_limit_mps2", vel.get("accel_limit_mps2", 0.1))
                     if itf.get("control_regime") == "attractor"
                     else vel.get("accel_limit_mps2", 0.1))
            return _FrankyArm(itf.get("franka_ip"),
                              itf.get("relative_dynamics_factor", 0.05),
                              load=itf.get("load"),
                              home_tries=itf.get("home_tries", 5),
                              home_relative_dynamics_factor=itf.get(
                                  "home_relative_dynamics_factor"),
                              motion_timeout_s=itf.get("motion_timeout_s", 10.0),
                              vel_control_hz=vel.get("control_hz", 20.0),
                              vel_watchdog_ms=vel.get("watchdog_ms", 150.0),
                              vel_accel_limit_mps2=accel,
                              vel_backstop_ms=vel.get("backstop_ms", 400.0),
                              settle_velocity_tolerance_rps=itf.get(
                                  "settle_velocity_tolerance_rps", 2e-3))
        return super()._open_arm(itf)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Drive the arena Franka (mock demo).")
    ap.add_argument("--config", default=None, help="path to robot.yaml")
    args = ap.parse_args()
    cfg = _load_config(args.config)
    cfg.setdefault("interface", {})["kind"] = "mock"           # offline demo
    fi = FrankaInterface(cfg)
    fi.initialize(correspondences=([(0, 0), (100, 0), (0, 100)],
                                   [(0.40, 0.0), (0.50, 0.0), (0.40, 0.10)]))
    fi.reset(block_targets=[((-0.4, 0.3), (0.0, -0.4))], robot_start=(0.0, 0.0))
    print("ee:", np.round(fi.read_ee_norm(), 3), "joints:", fi.joints())
    print("act ->", np.round(fi.act((0.2, -0.1)), 3))


if __name__ == "__main__":
    main()
