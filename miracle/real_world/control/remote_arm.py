"""Client proxy for the robot-server process (`robot_server.py`).

`_RemoteArm` implements the full `BaseArm` driver contract (plus the attractor
servo and freedrive extensions) by forwarding each call over a stdlib
multiprocessing.connection AF_UNIX socket to the server, which owns the actual
franky driver. `BaseArmInterface` (calibration, act, autoreset, probes,
operator prompts) runs unchanged in the training process on top of this proxy;
only floats/ndarrays/bools cross the boundary. Selected with
cfg['interface']['kind'] = 'franky_server'.

Failure semantics:
  * A REMOTE exception arrives as {error_type, message} and is re-raised here
    as `RobotServerFault` with the original message text preserved -- the
    existing substring-based classification ("singular", _TRANSIENT names,
    reflex names) in the interface keeps working.
  * A DEAD server (EOF / refused / RPC timeout) pauses the run with a clear
    operator prompt instead of corrupting it; after Enter we re-attach (or
    re-spawn), re-issue connect(), and retry the interrupted command once.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml

from .base_arm_control import BaseArm

_SERVER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "robot_server.py")
_LOG_PATH = "/tmp/miracle_robot_server.log"


class RobotServerFault(RuntimeError):
    """A command failed INSIDE the server (arm/driver exception, not transport).
    str() is '<remote type>: <remote message>' so substring checks on the
    original libfranka message text keep working."""

    def __init__(self, error_type, message):
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type
        self.remote_message = message


class _RemoteArm(BaseArm):
    """`BaseArm` over RPC to the robot server. One connection, one client."""

    _FAST_TIMEOUT = 5.0

    def __init__(self, itf, full_cfg=None):
        srv = (itf or {}).get("server", {}) or {}
        self._itf = itf or {}
        self._cfg = full_cfg or {"interface": self._itf}
        self._socket = srv.get("socket", "/tmp/miracle_robot_server.sock")
        self._authkey = str(srv.get("authkey", "miracle-robot")).encode()
        self._autospawn = bool(srv.get("autospawn", True))
        self._spawn_timeout = float(srv.get("spawn_timeout_s", 20.0))
        motion_timeout = float(self._itf.get("motion_timeout_s", 10.0))
        # _FrankyArm._move runs up to two attempts of one bounded motion each.
        self._move_timeout = 2.0 * motion_timeout + 5.0
        self._timeouts = {
            "connect": 30.0,
            "move_cartesian": self._move_timeout,
            "move_joints": self._move_timeout,
            # home() internally retries home_tries times with reconnects+backoff;
            # its worst case is minutes, and cutting it off mid-recovery is how
            # runs die. Generous by design.
            "home": 120.0,
            "stop_velocity": 30.0,
            "disengage": 30.0,
            "engage": 15.0,
            "recover": 15.0,
            "start_freedrive": 15.0,
            "stop_freedrive": 30.0,
        }
        self._conn = None
        self._seq = 0
        self._ever_connected = False
        self._spawned_proc = None

    # -- BaseArm contract ---------------------------------------------------
    def connect(self):
        return self._call("connect")

    def get_ee_pose(self):
        xyz, quat = self._call("get_ee_pose")
        return np.asarray(xyz, float), np.asarray(quat, float)

    def move_cartesian(self, xyz, quat, dur=3.0):
        return self._call("move_cartesian", {"xyz": np.asarray(xyz, float),
                                             "quat": np.asarray(quat, float),
                                             "dur": float(dur)})

    def move_joints(self, q, dur=3.0):
        return self._call("move_joints", {"q": np.asarray(q, float),
                                          "dur": float(dur)})

    def home(self):
        return self._call("home")

    def joints(self):
        return np.asarray(self._call("joints"), float)

    def healthy(self):
        return bool(self._call("healthy"))

    def recover(self):
        return bool(self._call("recover"))

    def default_quat(self):
        return np.asarray(self._call("default_quat"), float)

    def set_velocity(self, vx, vy):
        return self._call("set_velocity", {"vx": float(vx), "vy": float(vy)})

    def stop_velocity(self):
        return self._call("stop_velocity")

    # -- attractor servo (runs inside the server) ---------------------------
    def supports_servo(self):
        return True

    def engage(self):
        return bool(self._call("engage"))

    def disengage(self):
        return bool(self._call("disengage"))

    def set_target(self, xy_m):
        return self._call("set_target", {"xy_m": np.asarray(xy_m, float)})

    def servo_state(self):
        return self._call("servo_state")

    def pause_and_verify(self, timeout=5.0):
        # RPC wait exceeds the server's verify timeout so a slow settle is reported.
        return self._call("pause_and_verify", {"timeout": float(timeout)},
                          timeout=float(timeout) + 10.0)

    def telemetry(self):
        """Server + host telemetry, annotated with the measured RPC latency (ms)."""
        t0 = time.monotonic()
        info = self._call("telemetry")
        info = dict(info) if isinstance(info, dict) else {"raw": info}
        info["rpc_latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        info["server_pid"] = info.get("pid")
        return info

    # -- freedrive (calibration helpers) ------------------------------------
    def start_freedrive(self):
        return self._call("start_freedrive")

    def stop_freedrive(self):
        return self._call("stop_freedrive")

    def shutdown_server(self):
        try:
            self._call("shutdown", timeout=5.0)
        except Exception:
            pass
        self._drop_conn()

    # -- transport ----------------------------------------------------------
    def _call(self, cmd, args=None, timeout=None):
        timeout = timeout if timeout is not None else \
            self._timeouts.get(cmd, self._FAST_TIMEOUT)
        try:
            return self._rpc(self._ensure_server(), cmd, args, timeout)
        except RobotServerFault:
            raise                       # remote arm error: transport is fine
        except (EOFError, ConnectionError, FileNotFoundError, OSError,
                TimeoutError) as e:
            self._drop_conn()
            self._operator_recover(cmd, e)
            # One retry after the operator confirmed the server is back. The
            # fresh server holds a fresh driver, so restore the FCI connection
            # (idempotent) before re-issuing the interrupted command.
            conn = self._ensure_server()
            if cmd != "connect":
                self._rpc(conn, "connect", None, self._timeouts["connect"])
            return self._rpc(conn, cmd, args, timeout)

    def _rpc(self, conn, cmd, args, timeout):
        self._seq += 1
        conn.send({"cmd": cmd, "args": args or {}, "seq": self._seq})
        if not conn.poll(timeout):
            raise TimeoutError(
                f"robot server did not answer {cmd!r} within {timeout:.0f}s")
        resp = conn.recv()
        if not resp.get("ok"):
            raise RobotServerFault(resp.get("error_type", "Error"),
                                   resp.get("error", ""))
        return resp.get("result")

    def _ensure_server(self):
        if self._conn is not None:
            return self._conn
        conn = self._try_attach()
        if conn is None:
            if not self._autospawn:
                raise ConnectionError(
                    f"no robot server on {self._socket} and autospawn is off -- "
                    f"start one: python {_SERVER_PATH} --config <robot.yaml>")
            self._spawn()
            deadline = time.monotonic() + self._spawn_timeout
            while conn is None and time.monotonic() < deadline:
                time.sleep(0.3)
                conn = self._try_attach()
            if conn is None:
                raise ConnectionError(
                    f"robot server did not come up within {self._spawn_timeout:.0f}s "
                    f"-- see its log: {_LOG_PATH}")
        hello = self._handshake(conn)
        from .robot_server import config_hash
        if hello.get("config_hash") != config_hash(self._cfg):
            print(f"  WARNING: attached robot server (pid {hello.get('pid')}) was "
                  "started with a DIFFERENT config than this client is using -- "
                  "restart it if robot.yaml changed")
        if hello.get("torch_loaded"):
            print("  WARNING: the robot server reports torch loaded in its "
                  "process; realtime isolation is compromised")
        self._conn = conn
        self._ever_connected = True
        return conn

    def _handshake(self, conn):
        conn.send({"cmd": "hello", "args": {}, "seq": 0})
        if not conn.poll(self._FAST_TIMEOUT):
            raise TimeoutError("robot server did not answer hello")
        resp = conn.recv()
        if not resp.get("ok"):
            raise RobotServerFault(resp.get("error_type", "Error"),
                                   resp.get("error", ""))
        return resp["result"]

    def _try_attach(self):
        from multiprocessing.connection import Client
        try:
            return Client(self._socket, authkey=self._authkey)
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            return None

    def _spawn(self):
        """Start a detached server with a snapshot of THIS client's config (so
        spawn works regardless of where robot.yaml came from). Its stdout goes
        to a log file the operator can tail."""
        fd, cfg_path = tempfile.mkstemp(prefix="miracle_robot_server_",
                                        suffix=".yaml")
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(self._cfg, f)
        log = open(_LOG_PATH, "a")
        print(f"  spawning robot server ({_SERVER_PATH}); log: {_LOG_PATH}")
        self._spawned_proc = subprocess.Popen(
            [sys.executable, _SERVER_PATH, "--config", cfg_path,
             "--socket", self._socket],
            stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)      # survives the training process

    def _drop_conn(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
        self._conn = None

    def _operator_recover(self, cmd, err):
        """The server died / stopped answering mid-run. Auto-respawning behind
        the operator's back would silently mask whatever killed it (and the arm
        state would be unknown), so pause the run and hand control over."""
        if not self._ever_connected and self._autospawn:
            return                      # first contact: autospawn already retried
        print(f"\n!! robot server connection lost during {cmd!r} "
              f"({type(err).__name__}: {err})")
        print(f"   The run is PAUSED, nothing is lost. Check the arm and the "
              f"server log ({_LOG_PATH});\n   restart the server if needed "
              f"(python {_SERVER_PATH} --config <robot.yaml>).")
        input("   Press Enter to reconnect and continue... ")
