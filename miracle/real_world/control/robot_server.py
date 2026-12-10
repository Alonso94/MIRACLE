#!/usr/bin/env python
"""Dedicated robot-server process: owns the franky FCI connection + all
realtime-sensitive control loops, isolated from training compute.

WHY A SEPARATE PROCESS. libfranka runs a 1 kHz UDP control loop; every missed
1 ms deadline is a communication_constraints_violation, and repeated misses
wedge the link. Running that in the SAME Python process as PyTorch means (a)
gradient updates saturate the CPU exactly while the stream is active, and (b)
the 20 Hz command threads share the GIL with perception + policy inference, so
their ticks jitter past the hardware backstop -> discontinuity faults. Multi-
hour training runs died on exactly this. Here the arm has its own interpreter,
its own (optionally pinned + SCHED_FIFO) cores, and goes controller-Idle
whenever the client disengages -- zero realtime pressure during compute.

The training process talks to this server through `remote_arm._RemoteArm`, a
`BaseArm` proxy over a stdlib multiprocessing.connection AF_UNIX socket: all
calibration / reset / arena logic stays client-side, only driver calls cross.

MUST NOT IMPORT TORCH. Importing anything as `miracle.real_world...` executes
`miracle/__init__`, which transitively imports torch (vec_env). The control
modules are therefore loaded under a synthetic package (`_import_control`),
which works both when this file is run as a script and via `python -m`.

Run:  python miracle/real_world/control/robot_server.py --config robot.yaml
Stop: python miracle/real_world/control/robot_server.py --config robot.yaml --shutdown
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import types

PROTOCOL_VERSION = 1
_CONTROL_DIR = os.path.dirname(os.path.abspath(__file__))


def _import_control():
    """Load base_arm_control/franka_control WITHOUT executing miracle/__init__
    (which pulls torch). A synthetic package with __path__ pointing at this
    directory lets their relative imports (.base_arm_control, .attractor)
    resolve normally."""
    pkg_name = "mrl_control"
    if pkg_name + ".franka_control" in sys.modules:
        return sys.modules[pkg_name + ".franka_control"]
    import importlib
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [_CONTROL_DIR]
    pkg.__package__ = pkg_name
    sys.modules.setdefault(pkg_name, pkg)
    return importlib.import_module(pkg_name + ".franka_control")


def config_hash(cfg):
    """Stable hash of the loaded config dict; client and server compare these in
    the hello handshake to flag attach-time config drift (warning, not fatal)."""
    return hashlib.sha1(
        json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


class RobotServer:
    """Single-client command server around one arm driver + one AttractorServo.

    Threading: ONE client-handler thread (the accept/dispatch loop below) plus
    the servo's own thread. Blocking-motion commands disengage the servo first
    (velocity streaming and position/joint control must never overlap on the
    arm -- same rule as _FrankyArm._run_motion), so the two threads never issue
    motions concurrently."""

    # Commands that take/keep the controller in a non-streaming mode: the servo
    # must be fully off (thread joined) before any of them runs. connect() is
    # included because libfranka's set_load is an idle-only command.
    _NEEDS_SERVO_OFF = {"connect", "move_cartesian", "move_joints", "home",
                        "recover", "set_velocity", "stop_velocity",
                        "start_freedrive", "stop_freedrive", "disengage"}

    def __init__(self, cfg, backend=None):
        fc = _import_control()
        self._fc = fc
        self.cfg = cfg
        itf = cfg.get("interface", {}) or {}
        ctrl = cfg.get("control", {}) or {}
        srv = itf.get("server", {}) or {}
        att = itf.get("attractor", {}) or {}
        vel = itf.get("velocity", {}) or {}
        self.socket_path = srv.get("socket", "/tmp/miracle_robot_server.sock")
        self.authkey = str(srv.get("authkey", "miracle-robot")).encode()
        self.idle_timeout = float(srv.get("idle_timeout_s", 300.0))
        backend = backend or srv.get("backend", "franky")
        # The attractor's targets are already smooth, so its (usually higher)
        # accel limit feeds the driver ramp when that regime is configured.
        accel = float(att.get("accel_limit_mps2", vel.get("accel_limit_mps2", 0.1))
                      if itf.get("control_regime") == "attractor"
                      else vel.get("accel_limit_mps2", 0.1))
        if backend == "mock":
            self.arm = fc._MockArm()
        elif backend == "franky":
            self.arm = fc._FrankyArm(
                itf.get("franka_ip"),
                itf.get("relative_dynamics_factor", 0.05),
                load=itf.get("load"),
                home_tries=itf.get("home_tries", 5),
                home_relative_dynamics_factor=itf.get("home_relative_dynamics_factor"),
                motion_timeout_s=itf.get("motion_timeout_s", 10.0),
                vel_control_hz=vel.get("control_hz", 20.0),
                vel_watchdog_ms=vel.get("watchdog_ms", 150.0),
                vel_accel_limit_mps2=accel,
                vel_backstop_ms=vel.get("backstop_ms", 400.0),
                settle_velocity_tolerance_rps=itf.get(
                    "settle_velocity_tolerance_rps", 2e-3))
        else:
            raise ValueError(f"unknown robot-server backend {backend!r}")
        import importlib
        attractor_mod = importlib.import_module("mrl_control.attractor")
        cs = importlib.import_module("mrl_control.controller_state")
        self.S = cs.ControllerState
        self.IllegalTransition = cs.IllegalTransition
        # One lock owns every arm call (dispatch + servo threads); one state
        # machine replaces the old boolean flags.
        self._arm_lock = threading.RLock()
        self._sm = cs.StateMachine(on_change=self._on_state_change)
        clip = ctrl.get("workspace_clip_m")
        self.servo = attractor_mod.AttractorServo(
            self.arm,
            kp_per_s=float(att.get("kp_per_s", 4.0)),
            max_speed_mps=float(att.get("max_speed_mps", 0.06)),
            deadband_m=float(att.get("deadband_m", 0.002)),
            servo_hz=float(att.get("servo_hz", 25.0)),
            workspace_clip=None if not clip else {"x": tuple(clip["x"]),
                                                  "y": tuple(clip["y"])},
            arm_lock=self._arm_lock)
        # pause_and_verify tuning (server-side; overridable from interface.server).
        self._settle_tol = float(srv.get("pause_settle_vel_tol_rps", 0.05))
        self._settle_samples = int(srv.get("pause_settle_samples", 3))
        self._shutdown = False
        self._last_activity = time.monotonic()

    def _on_state_change(self, old, new):
        print(f"[robot-server] {old.value} -> {new.value}", flush=True)

    # -- dispatch -----------------------------------------------------------
    def _dispatch(self, cmd, args):
        a = args or {}
        S = self.S
        # meta / read-only queries: no state change.
        if cmd == "hello":
            return self._hello()
        if cmd == "ping":
            return "pong"
        if cmd == "shutdown":
            self._sm.to(S.SHUTDOWN, force=True)
            self._shutdown = True
            return True
        if cmd == "servo_state":
            return self.servo.state()
        if cmd == "telemetry":
            return self.telemetry()
        # servo lifecycle.
        if cmd == "engage":
            return self._engage()
        if cmd == "set_target":
            return self._set_target(a["xy_m"])
        if cmd == "disengage":
            self._servo_off()
            return True
        if cmd == "pause_and_verify":
            return self.pause_and_verify(timeout=float(a.get("timeout", 5.0)))
        # everything below drives the arm directly; blocking/mode commands need
        # the servo off first.
        if cmd in self._NEEDS_SERVO_OFF and self.servo.engaged:
            self._servo_off()
        if cmd == "connect":
            return self._run_blocking(S.CONNECTING, self.arm.connect)
        if cmd == "recover":
            return self._run_blocking(S.RECOVERING, self.arm.recover)
        if cmd == "move_cartesian":
            return self._run_blocking(S.RESETTING,
                lambda: self.arm.move_cartesian(a["xyz"], a["quat"], a.get("dur", 3.0)))
        if cmd == "move_joints":
            return self._run_blocking(S.RESETTING,
                lambda: self.arm.move_joints(a["q"], a.get("dur", 3.0)))
        if cmd == "home":
            return self._run_blocking(S.RESETTING, self.arm.home)
        # reads + raw velocity, serialized on the arm lock (reads may run mid-stream).
        with self._arm_lock:
            if cmd == "get_ee_pose":
                xyz, quat = self.arm.get_ee_pose()
                return xyz, quat
            if cmd == "joints":
                return self.arm.joints()
            if cmd == "healthy":
                return self.arm.healthy()
            if cmd == "default_quat":
                return self.arm.default_quat()
            if cmd == "set_velocity":
                return self.arm.set_velocity(a["vx"], a["vy"])
            if cmd == "stop_velocity":
                return self.arm.stop_velocity()
            if cmd == "start_freedrive":
                return self.arm.start_freedrive()
            if cmd == "stop_freedrive":
                return self.arm.stop_freedrive()
        raise ValueError(f"unknown command {cmd!r}")

    def _hello(self):
        return {"protocol": PROTOCOL_VERSION,
                "config_hash": config_hash(self.cfg),
                "torch_loaded": "torch" in sys.modules,
                "pid": os.getpid(),
                "state": self._sm.state.value}

    # -- controller transitions --------------------------------------------
    def _engage(self):
        S = self.S
        if self._sm.state == S.STREAMING:
            return True
        self._sm.to(S.ENGAGING)
        ok = bool(self.servo.engage())
        self._sm.to(S.STREAMING if ok else S.IDLE)
        return ok

    def _set_target(self, xy_m):
        S = self.S
        if self._sm.state != S.STREAMING:
            self._sm.to(S.ENGAGING)               # set_target auto-engages
        ok = self.servo.set_target(xy_m)
        self._sm.to(S.STREAMING if ok else S.IDLE)
        return ok

    def _servo_off(self):
        """Stop the servo (STREAMING -> IDLE); FAULT if its thread will not exit."""
        S = self.S
        if self._sm.state in (S.STREAMING, S.ENGAGING):
            self._sm.to(S.STOPPING)
        exited = self.servo.disengage()
        if not exited:
            self._sm.fault()
            return False
        if self._sm.state != S.IDLE and self._sm.can(S.IDLE):
            self._sm.to(S.IDLE)
        return True

    def _run_blocking(self, busy_state, fn):
        """Blocking driver call under the arm lock, busy_state -> IDLE; FAULT + raise on error."""
        self._sm.to(busy_state)
        try:
            with self._arm_lock:
                result = fn()
        except Exception:
            self._sm.fault()
            raise
        self._sm.to(self.S.IDLE)
        return result

    def pause_and_verify(self, timeout=5.0):
        """Canonical Idle transition: stop the servo and verify its thread exited,
        reap the velocity motion, confirm no control mode is active and the joints
        are at rest for N samples. Returns a ControlStatus dict; any failure -> FAULT,
        ok=False. Never reports Idle while a thread may be alive."""
        S = self.S
        deadline = time.monotonic() + timeout
        if self._sm.state != S.IDLE and self._sm.can(S.STOPPING):
            self._sm.to(S.STOPPING)
        if not self.servo.disengage():                       # verified in disengage()
            self._sm.fault()
            return self._status(False, "servo thread did not exit")
        with self._arm_lock:
            self.arm.stop_velocity()
            active = bool(self.arm.control_active())
        if active:
            self._sm.fault()
            return self._status(False, "control mode still active after stop")
        stable = 0                                            # joints at rest for N samples
        while time.monotonic() < deadline:
            with self._arm_lock:
                v = self.arm.joint_velocities()
            maxv = max((abs(float(x)) for x in v), default=0.0)
            stable = stable + 1 if maxv < self._settle_tol else 0
            if stable >= self._settle_samples:
                if self._sm.state != S.IDLE and self._sm.can(S.IDLE):
                    self._sm.to(S.IDLE)
                return self._status(True)
            time.sleep(0.02)
        self._sm.fault()
        return self._status(False, "joints not at rest within timeout")

    def _status(self, ok, reason=None):
        st = self.servo.state()
        try:
            active = bool(self.arm.control_active())
        except Exception:
            active = None
        return {
            "ok": bool(ok),
            "state": self._sm.state.value,
            "reason": reason,
            "servo_engaged": bool(st.get("engaged")),
            "control_active": active,
            "servo_late_ticks": st.get("late_ticks"),
            "servo_max_tick_s": st.get("max_tick_s"),
            "servo_faults": st.get("faults"),
            "config_hash": config_hash(self.cfg),
            "pid": os.getpid(),
        }

    def telemetry(self):
        """A full controller/host snapshot for logging (never raises)."""
        import platform
        st = self.servo.state()
        info = {
            "state": self._sm.state.value,
            "config_hash": config_hash(self.cfg),
            "pid": os.getpid(),
            "torch_loaded": "torch" in sys.modules,
            "servo_engaged": bool(st.get("engaged")),
            "servo_ticks": st.get("ticks"),
            "servo_late_ticks": st.get("late_ticks"),
            "servo_max_tick_s": st.get("max_tick_s"),
            "servo_faults": st.get("faults"),
            "python": platform.python_version(),
            "kernel": platform.release(),
        }
        try:
            info["scheduler"] = os.sched_getscheduler(0)
        except Exception:
            info["scheduler"] = None
        try:
            import numpy as _np
            info["numpy"] = _np.__version__
        except Exception:
            pass
        try:
            with self._arm_lock:
                info["driver"] = self.arm.telemetry()
        except Exception as e:
            info["driver"] = {"error": str(e)}
        return info

    # -- serving ------------------------------------------------------------
    def serve_forever(self):
        from multiprocessing.connection import Listener
        self._claim_socket()
        with Listener(self.socket_path, authkey=self.authkey) as listener:
            os.chmod(self.socket_path, 0o600)
            print(f"[robot-server] pid {os.getpid()} listening on {self.socket_path} "
                  f"(config {config_hash(self.cfg)}, torch_loaded="
                  f"{'torch' in sys.modules})", flush=True)
            while not self._shutdown:
                try:
                    conn = listener.accept()
                except Exception as e:
                    print(f"[robot-server] accept failed: {e}", flush=True)
                    continue
                print("[robot-server] client connected", flush=True)
                try:
                    self._serve_client(conn)
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    # A vanished/parting client must never leave the FCI under
                    # streaming deadline pressure with nobody commanding it.
                    self._safe_disengage("client disconnected")
        self._safe_disengage("shutdown")
        try:
            os.unlink(self.socket_path)
        except OSError:
            pass
        print("[robot-server] shut down", flush=True)

    def _serve_client(self, conn):
        self._last_activity = time.monotonic()
        while not self._shutdown:
            if not conn.poll(1.0):
                # No traffic: an engaged servo with a silent client for too long
                # means the client hung/crashed without disconnecting -> Idle.
                if (self.servo.engaged and
                        time.monotonic() - self._last_activity > self.idle_timeout):
                    self._safe_disengage(
                        f"no client activity for {self.idle_timeout:.0f}s")
                continue
            try:
                msg = conn.recv()
            except EOFError:
                print("[robot-server] client hung up", flush=True)
                return
            self._last_activity = time.monotonic()
            cmd = msg.get("cmd") if isinstance(msg, dict) else None
            try:
                result = self._dispatch(cmd, msg.get("args") if isinstance(msg, dict) else None)
                resp = {"ok": True, "result": result,
                        "seq": msg.get("seq") if isinstance(msg, dict) else None}
            except Exception as e:
                # Exceptions cross the boundary as strings ONLY (franky
                # exception objects are not picklable); message text is
                # preserved verbatim -- client-side _TRANSIENT/"singular"
                # substring classification depends on it.
                resp = {"ok": False, "result": None,
                        "error_type": type(e).__name__, "error": str(e),
                        "seq": msg.get("seq") if isinstance(msg, dict) else None}
                print(f"[robot-server] {cmd} failed: {type(e).__name__}: {e}",
                      flush=True)
            try:
                conn.send(resp)
            except Exception:
                return
            if self._shutdown:
                return

    def _safe_disengage(self, why):
        try:
            if self.servo.engaged:
                print(f"[robot-server] disengaging servo ({why})", flush=True)
            self._servo_off()
        except Exception as e:
            print(f"[robot-server] disengage on '{why}' failed: {e}", flush=True)

    def _claim_socket(self):
        """Refuse to double-bind a live server; clean up a stale socket file."""
        if not os.path.exists(self.socket_path):
            return
        from multiprocessing.connection import Client
        try:
            probe = Client(self.socket_path, authkey=self.authkey)
            probe.close()
            raise RuntimeError(
                f"another robot server is already listening on {self.socket_path} "
                "(libfranka allows one FCI connection; attach to it or shut it "
                "down with --shutdown)")
        except (ConnectionRefusedError, FileNotFoundError, OSError):
            os.unlink(self.socket_path)          # stale leftover from a crash


def _apply_rt(cfg, disable=False):
    """Pin to the configured cores and raise to SCHED_FIFO. Both are best-effort:
    without CAP_SYS_NICE (grant once with
    `sudo setcap cap_sys_nice+ep $(readlink -f $(which python))` on the rig venv)
    the FIFO call fails and we degrade to normal scheduling with a warning."""
    srv = (cfg.get("interface", {}) or {}).get("server", {}) or {}
    if disable:
        return
    cores = srv.get("cpu_affinity") or []
    if cores:
        try:
            os.sched_setaffinity(0, set(int(c) for c in cores))
            print(f"[robot-server] pinned to cores {sorted(cores)}", flush=True)
        except Exception as e:
            print(f"[robot-server] cpu_affinity failed ({e}); continuing unpinned",
                  flush=True)
    prio = int(srv.get("rt_priority", 0) or 0)
    if prio > 0:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(prio))
            print(f"[robot-server] SCHED_FIFO priority {prio}", flush=True)
        except (PermissionError, OSError) as e:
            print(f"[robot-server] SCHED_FIFO failed ({e}); running without RT "
                  "priority (grant CAP_SYS_NICE to enable)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="path to robot.yaml")
    ap.add_argument("--socket", default=None, help="override interface.server.socket")
    ap.add_argument("--backend", default=None, choices=["franky", "mock"],
                    help="arm driver (default: interface.server.backend or franky)")
    ap.add_argument("--mock", action="store_true", help="shorthand for --backend mock")
    ap.add_argument("--no-rt", action="store_true",
                    help="skip cpu pinning / SCHED_FIFO (debugging)")
    ap.add_argument("--shutdown", action="store_true",
                    help="tell a running server to exit, then return")
    args = ap.parse_args(argv)

    fc = _import_control()
    cfg = fc._load_config(args.config)
    if args.socket:
        cfg.setdefault("interface", {}).setdefault("server", {})["socket"] = args.socket

    srv = (cfg.get("interface", {}) or {}).get("server", {}) or {}
    if args.shutdown:
        from multiprocessing.connection import Client
        sock = srv.get("socket", "/tmp/miracle_robot_server.sock")
        try:
            conn = Client(sock, authkey=str(srv.get("authkey", "miracle-robot")).encode())
        except (FileNotFoundError, ConnectionRefusedError):
            print("[robot-server] no server running")
            return 0
        conn.send({"cmd": "shutdown", "args": {}, "seq": 0})
        try:
            conn.poll(5.0) and conn.recv()
        except EOFError:
            pass
        conn.close()
        print("[robot-server] shutdown requested")
        return 0

    if "torch" in sys.modules:
        print("[robot-server] WARNING: torch is loaded in this process -- the "
              "whole point of the server is a torch-free interpreter; check how "
              "it was launched", flush=True)
    _apply_rt(cfg, disable=args.no_rt)
    server = RobotServer(cfg, backend=("mock" if args.mock else args.backend))
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
