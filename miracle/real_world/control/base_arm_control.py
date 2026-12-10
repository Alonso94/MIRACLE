"""Base MIRACLE arena -> robot-arm control (driver-agnostic, self-contained).

Two things to subclass:

  * `BaseArm` -- the DRIVER contract: connect / get_ee_pose / move_cartesian /
    move_joints / home / joints / healthy / recover / default_quat. One tiny
    subclass per robot (Franka via franky, a mock).
    All poses are (xyz_m, quat_xyzw) in the robot BASE frame, so a driver whose
    SDK speaks mm/Euler converts inside its own methods.
  * `BaseArmInterface` -- the CONTROLLER: the arena<->robot calibration and the
    planar-pusher logic shared by every robot (map MIRACLE-normalized (x, y) to
    base-frame Cartesian moves, keep the wrist flange-down, floor the EE above the
    play surface, read the EE back as a normalized arena pose, socket-drag a block
    for reset). A robot's Interface subclass only overrides `_open_arm` to pick its
    driver from cfg['interface']['kind'].

franka_control.FrankaInterface is the concrete interface used on hardware; the env
accepts any BaseArmInterface.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import yaml

from .config_schema import validate_robot_config

HALF_MM = 275.0                                   # normalized = arena_mm / HALF_MM
TOP_DOWN_QUAT_XYZW = np.array([1.0, 0.0, 0.0, 0.0])   # gripper straight down
TOOL_AXIS_LOCAL = np.array([0.0, 0.0, 1.0])           # EE +Z should point down
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def _load_config(cfg):
    cfg = cfg if isinstance(cfg, dict) else yaml.safe_load(
        open(cfg or os.path.join(CONFIG_DIR, "robot.yaml")))
    try:
        for issue in validate_robot_config(cfg):
            print(f"  [robot.yaml] WARNING: {issue}")
    except Exception:
        pass                              # validation must never block loading
    return cfg


def _tilt_deg(quat_xyzw, axis_local=TOOL_AXIS_LOCAL):
    """Angle (deg) between the EE tool axis and straight down (world -Z)."""
    from scipy.spatial.transform import Rotation
    w = Rotation.from_quat(np.asarray(quat_xyzw, float)).as_matrix() @ np.asarray(axis_local, float)
    w = w / (np.linalg.norm(w) + 1e-12)
    return math.degrees(math.acos(float(np.clip(np.dot(w, (0.0, 0.0, -1.0)), -1.0, 1.0))))


def _fit_rigid_2d(arena_mm, robot_m):
    """2D Kabsch/Umeyama (no scale): robot_m ~= R @ (arena_mm/1000) + t."""
    A, B = np.asarray(arena_mm, float) / 1000.0, np.asarray(robot_m, float)
    assert A.shape == B.shape and A.shape[0] >= 3, "need >=3 correspondences"
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca


@dataclass
class Calib:
    """Arena<->robot planar rigid transform + table/push heights (+ the wrist-cam
    hand-eye extrinsics when the calibration came from the wrist camera)."""
    R: np.ndarray
    t: np.ndarray
    push_z: float = 0.03
    hover_z: float = 0.08
    table_z: float = None
    flange_T_cam: np.ndarray = None          # 4x4 T_flange<-cam (wrist refine)

    def to_robot(self, x, y, z=None):        # normalized (x, y) -> base xyz (m)
        xy = self.R @ (np.array([x, y], float) * HALF_MM / 1000.0) + self.t
        return np.array([xy[0], xy[1], self.push_z if z is None else z], float)

    def to_norm(self, xy_m):                 # base xy (m) -> normalized (x, y)
        return np.linalg.solve(self.R, np.asarray(xy_m, float)[:2] - self.t) * 1000.0 / HALF_MM

    def save(self, path):
        d = dict(R=self.R, t=self.t, push_z=self.push_z, hover_z=self.hover_z,
                 table_z=np.nan if self.table_z is None else self.table_z)
        if self.flange_T_cam is not None:
            d["flange_T_cam"] = self.flange_T_cam
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        tz = float(d["table_z"])
        return cls(d["R"], d["t"], float(d["push_z"]), float(d["hover_z"]),
                   None if np.isnan(tz) else tz,
                   d["flange_T_cam"] if "flange_T_cam" in d.files else None)


# ---------------------------------------------------------------------------
# Driver contract
# ---------------------------------------------------------------------------
class BaseArm:
    """Arm-driver contract that `BaseArmInterface` talks to. Subclass per robot and
    override the methods below; poses are (xyz_m, quat_xyzw) in the robot BASE
    frame. connect() runs once before use; the defaults describe a healthy,
    already-down, recoverable arm so a driver only overrides what differs."""

    def connect(self): pass
    def get_ee_pose(self): raise NotImplementedError            # -> (xyz_m, quat_xyzw)
    def move_cartesian(self, xyz, quat, dur=3.0): raise NotImplementedError
    def move_joints(self, q, dur=3.0): raise NotImplementedError
    def home(self): raise NotImplementedError
    def joints(self): raise NotImplementedError
    def healthy(self): return True
    def recover(self): return True
    def default_quat(self): return TOP_DOWN_QUAT_XYZW.copy()
    # Cartesian velocity streaming (base-frame planar [vx, vy] m/s). Drivers that
    # support it (the Franka) run a background control thread; the default no-ops
    # so a driver only overrides what it supports. stop_velocity must be safe to
    # call when no stream is active.
    def set_velocity(self, vx, vy): return False
    def stop_velocity(self): return True
    # Position-target attractor servo (attractor.AttractorServo semantics:
    # engage seeds the target at the current EE and starts chasing; set_target
    # moves the base-frame metric target; disengage stops the chase AND the
    # underlying stream -> controller Idle). Only a driver whose servo runs
    # SOMEWHERE ELSE (the robot-server proxy) overrides these; a local arm with
    # velocity support gets an in-process AttractorServo wired by
    # BaseArmInterface instead, so supports_servo() stays False here.
    def supports_servo(self): return False
    def engage(self): return False
    def disengage(self): return True
    def set_target(self, xy_m): return False
    def servo_state(self): return {}
    # Idle-verification signals for pause_and_verify (safe defaults: idle + at rest).
    def control_active(self): return False
    def joint_velocities(self): return np.zeros(1)
    def telemetry(self): return {}


class _MockArm(BaseArm):
    """Kinematic stand-in (any robot): the EE instantly reaches commanded targets."""

    def __init__(self, home_xyz=(0.249, 0.001, 0.381), n_joints=7, vel_dt=0.1):
        self._home = np.asarray(home_xyz, float)
        self._xyz, self._quat = self._home.copy(), TOP_DOWN_QUAT_XYZW.copy()
        self._q = np.zeros(n_joints)
        self._vel_dt = float(vel_dt)          # kinematic integration step for set_velocity
        self._streaming = False               # mirrors an active velocity control mode

    def get_ee_pose(self): return self._xyz.copy(), self._quat.copy()
    def move_cartesian(self, xyz, quat, dur=3.0):
        self._xyz, self._quat = np.asarray(xyz, float), np.asarray(quat, float); return True
    def move_joints(self, q, dur=3.0): self._q = np.asarray(q, float); return True
    def home(self): self._xyz, self._quat = self._home.copy(), TOP_DOWN_QUAT_XYZW.copy(); return True
    def joints(self): return self._q.copy()

    def set_velocity(self, vx, vy):
        """Kinematically advance the EE one control step (base-frame m/s) so the
        offline env velocity path is testable without hardware."""
        self._xyz = self._xyz.copy()
        self._xyz[0] += float(vx) * self._vel_dt
        self._xyz[1] += float(vy) * self._vel_dt
        self._streaming = True
        return True

    def stop_velocity(self): self._streaming = False; return True
    def control_active(self): return self._streaming
    def joint_velocities(self): return np.zeros(self._q.shape)    # kinematic: always at rest
    def telemetry(self): return {"backend": "mock", "control_active": self._streaming}


# ---------------------------------------------------------------------------
# Autonomous-reset telemetry
# ---------------------------------------------------------------------------
class ResetStats:
    """Tally of autonomous-reset outcomes over a session.

    The reset controller already distinguishes every outcome worth reporting --
    `seated` (pin in the socket, the only success), `on_top` (found the object,
    missed the hole: the socket offset/yaw is wrong) and `free_air` (descended
    beside the object: the position estimate itself is wrong) -- but until now
    those only reached stdout. This accumulates them so a run can report how
    reliable unattended resetting actually is, instead of asserting that it works.

    Counting unit is one block placement (`place_block`), not one pin descent:
    that is what "the rig reset itself" means operationally.
    """

    def __init__(self):
        self.blocks_attempted = 0
        self.blocks_placed = 0          # reached tolerance without a human
        self.blocks_first_pass = 0      # placed on the first pass, no re-measure
        self.interventions = 0          # operator had to touch the rig
        self.episodes = 0               # reset() calls
        self.durations_s = []           # per block placement
        self.socket_outcomes = {}       # seated/on_top/free_air/aborted -> count
        self.socket_seated_on_retry = 0  # seated only after trying the 2nd socket
        self.place_errors_mm = []
        self.intervention_reasons = {}  # drag_failed/calib_drift/... -> count

    def note_socket(self, status):
        self.socket_outcomes[status] = self.socket_outcomes.get(status, 0) + 1

    def note_intervention(self, reason):
        self.interventions += 1
        self.intervention_reasons[reason] = self.intervention_reasons.get(reason, 0) + 1

    def note_block(self, placed, duration_s, err_mm=None, passes=None):
        self.blocks_attempted += 1
        if placed:
            self.blocks_placed += 1
            if passes == 1:
                self.blocks_first_pass += 1
        self.durations_s.append(float(duration_s))
        if err_mm is not None and np.isfinite(err_mm):
            self.place_errors_mm.append(float(err_mm))

    @staticmethod
    def _median(values):
        return float(np.median(values)) if values else None

    def as_dict(self):
        """Flat, JSON-serialisable summary -- the reset-reliability table."""
        n = self.blocks_attempted
        return {
            "episodes": self.episodes,
            "blocks_attempted": n,
            "blocks_placed_autonomously": self.blocks_placed,
            "autonomous_success_rate": (self.blocks_placed / n) if n else None,
            "first_pass_rate": (self.blocks_first_pass / n) if n else None,
            "interventions": self.interventions,
            "intervention_rate": (self.interventions / n) if n else None,
            "intervention_reasons": dict(self.intervention_reasons),
            "median_place_duration_s": self._median(self.durations_s),
            "median_place_error_mm": self._median(self.place_errors_mm),
            "socket_outcomes": dict(self.socket_outcomes),
            "socket_seated_on_retry": self.socket_seated_on_retry,
        }

    def summary_line(self):
        d = self.as_dict()
        if not d["blocks_attempted"]:
            return "auto-reset: no block placements attempted"
        pct = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"
        med = "n/a" if d["median_place_duration_s"] is None else f"{d['median_place_duration_s']:.1f}s"
        return (f"auto-reset: {d['blocks_placed_autonomously']}/{d['blocks_attempted']} blocks "
                f"placed autonomously ({pct(d['autonomous_success_rate'])}), "
                f"first-pass {pct(d['first_pass_rate'])}, "
                f"interventions {d['interventions']} ({pct(d['intervention_rate'])}), "
                f"median {med}, sockets {d['socket_outcomes']}")


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
class BaseArmInterface:
    """Arena-normalized planar-pusher control over any arm; driven by the env.

    Subclass and override `_open_arm(itf)` to plug in a real `BaseArm` driver keyed
    off cfg['interface']['kind']; the base handles the offline 'mock' driver."""

    def __init__(self, cfg=None, calib=None, arm=None):
        cfg = _load_config(cfg)
        self.cfg = cfg
        itf, ctrl, rst = cfg.get("interface", {}), cfg.get("control", {}), cfg.get("reset", {})
        self._arm = arm or self._open_arm(itf)
        self.duration_s = itf.get("move_duration_s", 3.0)
        self.clip = ctrl.get("workspace_clip_m")
        self.enforce_down = bool(ctrl.get("enforce_tool_down", True))
        self.max_tilt = float(ctrl.get("max_tool_tilt_deg", 15.0))
        self._tool_axis = np.asarray(ctrl.get("tool_axis_local", TOOL_AXIS_LOCAL), float)
        self.push_z = float(ctrl.get("push_height_m", 0.03))
        self.hover_z = float(ctrl.get("hover_height_m", 0.08))
        self._surface = (float(ctrl.get("play_surface_above_board_m", 0.008))
                         + float(ctrl.get("min_tip_clearance_above_surface_m", 0.003))
                         + float(ctrl.get("tool_tip_offset_m", 0.0)))
        self.max_place_err_mm = rst.get("max_place_error_mm", 8.0)
        self.refine_iters = rst.get("refine_iters", 0)
        self._socket_off = rst.get("socket_offset_mm", 15.0) / HALF_MM
        # Socket-drag z above the calibrated board plane: tip INSIDE the socket,
        # clear of its bottom (a fixed push_height_m can't serve both pushing --
        # tip below the object top -- and engaging -- tip near it). Keys unset
        # or no table_z -> fall back to push_z (old behaviour).
        top, depth = rst.get("object_top_above_board_m"), rst.get("socket_depth_m")
        self._drag_above = (None if top is None or depth is None else
                            float(top) - float(depth)
                            + float(rst.get("socket_engage_clearance_m", 0.0)))
        # TACTILE object-top height. Everything that must ride BELOW an object's
        # top surface (push_z, the socket-engage dz) is derived from where that
        # top actually IS -- and deriving it from table_z + object_top_above_board_m
        # stacks the calibration error, the known_table_z_m override and the print
        # tolerance into one number that can easily be several mm wrong. Several mm
        # is the whole margin: with push_height_m=30mm and the object top measured
        # at ~25.5mm, the pin flies OVER every object and the pusher never touches
        # anything. probe_object_top() measures it directly (one touch per session,
        # FK-only, no force sensor) and _apply_probed_heights() rewrites push_z from
        # it; the config values below are only the fallback/starting estimate.
        self._top_above = None if top is None else float(top)
        self._socket_depth = None if depth is None else float(depth)
        self._engage_clear = float(rst.get("socket_engage_clearance_m", 0.0))
        self._push_depth = float(ctrl.get("push_contact_depth_m", 0.006))
        self._probe_top = bool(rst.get("probe_object_top", True))
        self._probe_step = float(rst.get("probe_step_m", 0.001))
        self._probe_tol = float(rst.get("probe_contact_tol_m", 0.001))
        self.object_top_z = None              # measured by probe_object_top()
        # Socket engagement: ONE informed attempt at the estimated socket, with a
        # 3-way tactile classification (see _engage_socket) instead of a blind
        # grid. seat_probe_below_socket_m is how far PAST the socket's bottom the
        # probe is commanded -- that overshoot is what makes "stopped on the
        # socket bottom" (seated) distinguishable from "kept going in open air"
        # (missed the object).
        self._seat_z_tol_m = float(rst.get("seat_z_tol_m", 0.0015))
        self._seat_probe_below = float(rst.get("seat_probe_below_socket_m", 0.003))
        self._seat_min_depth = float(rst.get("seat_min_depth_m", 0.0015))
        self._seat_depth_tol = float(rst.get("seat_depth_tol_m", 0.0015))
        # Align-then-insert: drop fast only to seat_approach_clear_m ABOVE the object
        # top (no contact possible), then feel down in seat_step_m increments. One
        # long move from hover to the socket depth arrives still moving -- that is
        # what makes the insertion slam into the taper and trip cartesian_reflex.
        self._seat_approach_clear = float(rst.get("seat_approach_clear_m", 0.002))
        self._seat_step = float(rst.get("seat_step_m", 0.0005))
        # Jitter-in (see _jitter_into_socket): when the pin lands ON the object next
        # to the hole, press gently down and spiral a little so its conical lead-in
        # can catch the socket's tapered rim and drop in, instead of lifting off.
        self._jitter_pts = int(rst.get("seat_jitter_points", 12))
        self._jitter_radius_mm = float(rst.get("seat_jitter_radius_mm", 2.0))
        self._jitter_turns = float(rst.get("seat_jitter_turns", 2.0))
        self._jitter_press = float(rst.get("seat_jitter_press_m", 0.002))
        # Post-drag readback clearance: hover_height_m (already lowered for speed,
        # see hover_height_m above) is NOT necessarily enough for the EXTERNAL
        # camera to see the object we just placed -- the arm/pin can still be in
        # its sightline right after releasing it, especially from an oblique
        # mount. Seen directly: a 3-pass reset read back the EXACT SAME frozen
        # position after each of 3 separate drags, which is what an occluded
        # read looks like, not what 3 real (if unhelpful) drags look like. This
        # is a SEPARATE, smaller lift from clear_camera_view() (which goes all
        # the way to the workspace ceiling for the one-time pre-reset framing) --
        # it runs after every pass, so it needs to be quick.
        self._readback_z = rst.get("readback_height_m")
        if self._readback_z is not None:
            self._readback_z = float(self._readback_z)
        # A pure vertical lift is NOT enough to clear this rig's external camera:
        # it is mounted off to one side, so "straight up" from the object stays
        # on the same sightline no matter how high the arm goes. A lateral shift
        # in normalized y, added on top of the vertical lift, is what actually
        # moves the arm out of that camera's view -- confirmed on the real rig.
        # goto_norm() clamps to +-safe_norm_limit, so this can't push toward an
        # unreachable/wall pose even for objects already offset in y.
        self._readback_y_offset = float(rst.get("readback_lateral_offset_norm", 0.5))
        # Drag-to-target substeps: the shallow socket (a few mm engagement depth)
        # can pop the pin loose partway through a long drag with nothing to
        # notice -- a single goto_norm to the target reports "OK" even if the
        # object was left behind after the first cm. Splitting the drag into
        # steps and re-checking achieved_z at each catches that instead of
        # silently reporting success on an unmoved block.
        self._drag_substeps = max(1, int(rst.get("drag_substeps", 3)))
        self._wrist = None                    # WristRefine; see attach_wrist()
        self._wrist_view = float(rst.get("wrist_view_above_board_m", 0.30))
        self._drift_tol = float(rst.get("max_calib_drift_mm", 3.0))
        # Autonomous-reset telemetry; read back at run end and written into the
        # result sidecar so reset reliability is measured, not asserted.
        self.reset_stats = ResetStats()
        self._drift_checked = True            # armed (set False) by attach_wrist
        # Normalized [-1, 1] is NOT a safety margin -- it is the printed arena's
        # active-area edge, i.e. the wall itself (see arena_55cm.yaml's coordinate
        # frame doc). EVERY commanded (x, y) is clamped inside +-safe_norm_limit
        # (< 1) so an action/task target can never drive the pin into the wall.
        self._safe_norm = float(ctrl.get("safe_norm_limit", 0.9))
        # act() targets are ABSOLUTE arena-normalized (x, y); a task's sample_action()
        # (e.g. PointMassRobot: uniform(-4, 4, 2)) is sim VELOCITY-like -- integrated
        # over many small physics substeps there, so one call barely moves the sim
        # robot. Commanded directly as a one-shot Cartesian target on the real arm it
        # would teleport across the whole arena every step. Cap the PER-STEP
        # displacement here so act() only steps max_step_norm toward the (clamped)
        # target, in the direction requested -- multiple steps still reach anywhere.
        self._max_step_norm = float(ctrl.get("max_step_norm", 0.15))
        # Cartesian VELOCITY control (planar_velocity / realrobot rollout): the
        # normalized action [vx, vy] in [-1, 1] maps to this max EE speed (m/s) at
        # |v| = 1. See set_velocity; the per-motion streaming lives in the driver.
        vel_cfg = (cfg or {}).get("interface", {}).get("velocity", {}) or {}
        self._max_speed_mps = float(vel_cfg.get("max_speed_mps", 0.03))
        # A velocity action has no displacement unless it is held for a concrete
        # interval. RealWorldMiracleEnv waits this long before reading the
        # resulting pose/reward. Keep it below the driver's deadman timeout.
        self.velocity_action_duration_s = float(vel_cfg.get("action_duration_s", 0.10))
        # Position-target ATTRACTOR regime (see attractor.py): the action is a
        # per-step DELTA on a persistent normalized target; a servo (in-process
        # here, or inside the robot-server for kind: franky_server) chases that
        # target with velocity commands. control_regime picks what the env's
        # realrobot step uses; the older regimes remain selectable.
        att_cfg = (cfg or {}).get("interface", {}).get("attractor", {}) or {}
        self.control_regime = str(itf.get("control_regime", "position"))
        self._att_step_scale = float(att_cfg.get("step_scale_norm", 0.10))
        self.attractor_action_duration_s = float(att_cfg.get("action_duration_s", 0.25))
        self._att_cfg = att_cfg
        self._local_servo = None      # lazily-built AttractorServo for local arms
        self._servo_active = False    # client-side engagement tracking
        self._tgt_norm = None         # persistent normalized attractor target
        # Z-translation is typically the WEAKEST-conditioned axis of the wrist
        # hand-eye solve (the collected views mostly vary in x/y/tilt at a similar
        # height, not in height itself) -- calib.table_z has been seen to swing by
        # ~35mm between otherwise-fine calibration runs. table_z feeds the socket-
        # drag height (_drag_z), the safety floor (min_ee_z), and the wrist-refine
        # view height all at once, so a bad solve there throws the pin height off
        # everywhere. If you've directly measured the robot-base-to-arena-surface
        # distance, known_table_z_m overrides the calibrated table_z with it (the
        # calibration's better-conditioned planar (x, y) fit is kept as-is).
        self._known_table_z = ctrl.get("known_table_z_m")
        self.calib = calib
        self._quat = None
        self.min_ee_z = None

    def _open_arm(self, itf):
        """Build the `BaseArm` driver from cfg['interface']. The base knows only the
        offline mock; a robot subclass adds its own kind then calls super()."""
        if itf.get("kind", "mock") == "mock":
            return _MockArm()
        raise ValueError(f"{type(self).__name__} cannot build interface kind "
                         f"{itf.get('kind')!r} (expected 'mock' or its own driver)")

    # --- initialization / calibration -------------------------------------
    def initialize(self, correspondences=None):
        """Connect and establish the arena<->robot transform (call at env reset).
        Uses `correspondences` (arena_mm, robot_m) if given, else a saved
        calibration file, else touch-the-grid jogging over config grid points."""
        self._arm.connect()
        if not self._arm.healthy():
            self._arm.recover()
        ori = self.cfg.get("control", {}).get("ee_orientation_xyzw")
        self._quat = np.asarray(ori, float) if ori is not None else self._arm.default_quat()
        if self.enforce_down and _tilt_deg(self._quat, self._tool_axis) > self.max_tilt:
            raise ValueError("control.ee_orientation_xyzw is not flange-down")
        if self.calib is None:
            self.calib = self._calibrate(correspondences)
        self._apply_table_z_override()
        self.min_ee_z = None if self.calib.table_z is None else self.calib.table_z + self._surface
        self._arm.home()
        print(f"calibrated: arena<->robot fit, push_z={self.push_z} m, hover_z={self.hover_z} m")
        return self

    def clear_camera_view(self):
        """Lift the EE straight up to the top of the configured z workspace --
        call this before perception looks at the board (freezing goals,
        matching objects) so the arm/gripper isn't occluding the external
        camera's view. home()'s joint-space pose isn't guaranteed to clear
        it (it's whatever joint angles home_joints happens to be, not a
        Cartesian "out of the shot" guarantee), so this is a separate,
        explicit vertical move at the CURRENT (x, y) -- a pure lift, no
        lateral motion across the board."""
        zmax = (self.clip or {}).get("z", [None, None])[1]
        if zmax is None:
            return
        x, y = self.read_ee_norm()
        self.goto_norm(x, y, z=zmax)

    def _clear_for_readback(self):
        """Lift the EE up AND sideways (reset.readback_lateral_offset_norm, added
        to y) to a height clear enough for the EXTERNAL camera to see the object
        just (attempted to be) placed, before trusting read()'s result --
        reset.readback_height_m. hover_height_m alone is NOT enough: the arm/pin
        can still sit in an oblique camera's sightline right at hover, and a
        3-pass reset was seen reading back the EXACT SAME frozen position after
        3 separate drags -- the signature of an occluded read, not of 3 real (if
        unhelpful) drags. The lateral offset is what actually clears it: this
        rig's external camera is mounted off to one side, so climbing straight up
        from the object keeps it on the same sightline no matter the height --
        confirmed on the real rig, where adding the y offset was what let the
        camera see the object again. goto_norm() clamps to +-safe_norm_limit, so
        this can't drive toward an unreachable/wall pose even near the edges.
        Deliberately NOT the full clear_camera_view() (the workspace ceiling):
        that is a slower move meant for the one-time pre-reset framing, and
        this one runs after every pass, so it needs to stay quick. Falls back
        to a modest margin above hover_height_m, clipped to the z ceiling, if
        not explicitly configured."""
        z = self._readback_z
        if z is None:
            z = self.hover_z + 0.10
        zmax = (self.clip or {}).get("z", [None, None])[1]
        if zmax is not None:
            z = min(z, zmax)
        x, y = self.read_ee_norm()
        try:
            self.goto_norm(x, y + self._readback_y_offset, z=z)
        except Exception as e:
            # A reflex here must not crash the whole episode -- this lift is a
            # best-effort readback aid, not something the reset depends on.
            print(f"  clear-for-readback aborted ({type(e).__name__}: {e}); recovering")
            try:
                self._arm.recover()
            except Exception:
                pass

    def _apply_table_z_override(self):
        """If control.known_table_z_m is set, use it instead of whatever table_z
        the calibration produced (wrist hand-eye or otherwise) -- see __init__ for
        why this is worth doing. Called once self.calib exists, before anything
        reads calib.table_z (min_ee_z, _drag_z, wrist-refine view height, drift
        check)."""
        if self._known_table_z is not None and self.calib is not None:
            old = (f"{self.calib.table_z*1000:.1f} mm" if self.calib.table_z is not None
                  else "unset")
            print(f"  table_z: {old} (calibrated) -> "
                  f"{self._known_table_z*1000:.1f} mm (known_table_z_m override)")
            self.calib.table_z = float(self._known_table_z)

    def _calibrate(self, correspondences):
        cal = self.cfg.get("calibration", {})
        path = cal.get("file")
        if path and not os.path.isabs(path):
            path = os.path.join(CONFIG_DIR, path)
        if correspondences is None and path and os.path.exists(path):
            return Calib.load(path)
        if correspondences is None:
            pts = cal.get("grid_points_mm")
            if not pts:
                raise RuntimeError("no calibration: pass correspondences, provide a "
                                   "saved calibration.file, or calibration.grid_points_mm")
            robot = []
            for x, y in pts:
                input(f"Jog the pin tip to arena ({x:.0f}, {y:.0f}) mm and press Enter...")
                robot.append(self._arm.get_ee_pose()[0][:2])
            correspondences = (pts, robot)
        R, t = _fit_rigid_2d(*correspondences)
        calib = Calib(R, t, self.push_z, self.hover_z)
        if path:
            calib.save(path)
        return calib

    def calibrate_wrist(self, wrist_cam, view_poses, tag_mm=35.0, markers=None,
                        intrinsics=None, close_camera=True):
        """Automated hand-eye calibration: move the arm through `view_poses`, view
        the corner tags with the wrist camera, and solve the arena<->robot
        transform + camera mount in one shot. Sets self.calib (with table_z) and
        saves it to calibration.file.

        `wrist_cam` is a perception.BaseCamera (grab() + intrinsics() dict) -- the
        SAME abstraction the external perception camera uses, so it may be any type
        (ZED / RealSense / a USB cam with `intrinsics=` supplied). By default the
        wrist camera is CLOSED afterwards so it releases its device before the
        (possibly same-type) external camera opens; pass close_camera=False to keep
        it (e.g. one physical camera reused for both roles)."""
        from .wrist_calibration import run_wrist_calibration   # lazy: pulls in cv2
        if markers is None:
            markers = yaml.safe_load(open(os.path.join(CONFIG_DIR, "markers.yaml")))
        self._arm.connect()
        try:
            self.calib, self.flange_T_cam, rms_m = run_wrist_calibration(
                self._arm, wrist_cam, markers, view_poses, tag_mm=tag_mm,
                push_z_m=self.push_z, hover_z_m=self.hover_z, intrinsics=intrinsics)
        finally:
            close = getattr(wrist_cam, "close", None)
            if close_camera and close:
                close()
        self._apply_table_z_override()   # a measured table_z beats the hand-eye's Z solve
        self.min_ee_z = self.calib.table_z + self._surface
        path = self.cfg.get("calibration", {}).get("file")
        if path:
            self.calib.save(path if os.path.isabs(path) else os.path.join(CONFIG_DIR, path))
        print(f"wrist hand-eye calibrated: rms={rms_m*1000:.2f} mm, table_z={self.calib.table_z*1000:.1f} mm")
        return self.calib

    def attach_wrist(self, camera, markers=None, intrinsics=None, yaw_offset_by_id=None):
        """Attach the mounted wrist camera for reset-time use: every place_block
        pass re-measures the block through FK + flange_T_cam right before engaging
        (the arena<->robot calibration bias cancels -- see WristRefine) and the
        FIRST reset() checks the saved calibration for drift from the observe
        pose. Defaults: configs/markers.yaml, and marker_yaw_offset_deg per tag
        from configs/entities.yaml (the same convention perception applies)."""
        from .wrist_calibration import WristRefine   # lazy: pulls in cv2
        if markers is None:
            markers = yaml.safe_load(open(os.path.join(CONFIG_DIR, "markers.yaml")))
        if yaw_offset_by_id is None:
            ents = yaml.safe_load(open(os.path.join(CONFIG_DIR, "entities.yaml")))
            yaw_offset_by_id = {o["marker_id"]: o.get("marker_yaw_offset_deg", 0.0)
                                for o in ents.get("objects", [])}
        self._wrist = WristRefine(camera, markers, intrinsics, yaw_offset_by_id)
        self._drift_checked = False
        return self

    # --- lifecycle passthrough --------------------------------------------
    def home(self):
        self._servo_off()             # servo streaming + joint motion must never overlap
        return self._arm.home()
    def recover(self): return self._arm.recover()
    def healthy(self): return self._arm.healthy()
    def joints(self): return self._arm.joints()

    def park_for_observation(self):
        """Home the arm OUT of the external camera's view so perception can read
        object positions unoccluded. Call this before reading poses for a reset:
        the arm ends each episode sitting IN the arena, so reading with it there
        lets it hide objects (which mislocated a block to a corner on the 2nd
        reset). home() is the configured camera-clearing pose (same one
        calibrate_rig uses to get the arm out of the shot). Idempotent: stop any
        rollout velocity stream, connect, recover if needed, home."""
        # set_load and other non-realtime Franka commands are illegal in Move
        # mode.  A reset can arrive directly after the last velocity action, so
        # finish and reap that stream before connect() or any position motion.
        self.stop_velocity()
        self._arm.connect()
        if not self.healthy():
            self.recover()
        self.home()

    # --- control ----------------------------------------------------------
    def _clip(self, xyz):
        out = np.asarray(xyz, float).copy()
        if self.clip:
            for i, ax in enumerate("xyz"):
                lo, hi = self.clip[ax]
                out[i] = min(max(out[i], lo), hi)
        if self.min_ee_z is not None:
            out[2] = max(out[2], self.min_ee_z)
        return out

    def _down_ok(self):
        if not self.enforce_down:
            return True
        if _tilt_deg(self._arm.get_ee_pose()[1], self._tool_axis) > self.max_tilt:
            self._arm.recover(); return False
        return True

    def goto_norm(self, x, y, hover=False, z=None):
        """Command the EE to arena-normalized (x, y) with the fixed top-down TCP.
        (x, y) are clamped to +-safe_norm_limit FIRST -- the single funnel every
        Cartesian arena-frame command goes through (act(), reset's goto_start /
        place_block), so none of them can reach the literal wall at +-1."""
        x = float(np.clip(x, -self._safe_norm, self._safe_norm))
        y = float(np.clip(y, -self._safe_norm, self._safe_norm))
        z = (self.hover_z if hover else self.push_z) if z is None else z
        self._servo_off()             # position + servo streaming must never overlap
        ok = self._arm.move_cartesian(self._clip(self.calib.to_robot(x, y, z)),
                                      self._quat, self.duration_s)
        return ok and self._down_ok()

    def move_joints(self, q):
        """Send a joint-space command (angles, radians)."""
        self._servo_off()
        return self._arm.move_joints(np.asarray(q, float), self.duration_s)

    def read_ee_norm(self):
        """Current EE arena-normalized (x, y) from FK + calibration."""
        return self.calib.to_norm(self._arm.get_ee_pose()[0][:2])

    def act(self, action):
        """Apply one control action = absolute arena-normalized (x, y) target.

        The target is clamped to +-1 here first: RL policies emit unbounded Gaussian
        actions, and since read_ee_norm() feeds the observation back, an unclamped
        target is a positive feedback loop (obs -> action -> obs runs away to ~1e16
        in one rollout). goto_norm() then applies the TIGHTER safe_norm_limit (the
        actual physical-wall margin) that every Cartesian command goes through.

        The physical move toward that target is further capped to max_step_norm per
        call: a task's sample_action() is often sim VELOCITY-like (integrated over
        many small physics substeps there), so treating it as a one-shot Cartesian
        target on the real arm would teleport across the whole arena every step."""
        x, y = np.clip(np.asarray(action, float).ravel()[:2], -1.0, 1.0)
        cx, cy = self.read_ee_norm()
        dx, dy = x - cx, y - cy
        dist = math.hypot(dx, dy)
        if dist > self._max_step_norm:
            scale = self._max_step_norm / dist
            x, y = cx + dx * scale, cy + dy * scale
        try:
            self.goto_norm(float(x), float(y), hover=False)
        except Exception as e:
            # A reflex/collision here is no different from one during a reset drag --
            # it must not crash the whole episode. Recover and report the EE wherever
            # it actually ended up (possibly short of the target); the next act() call
            # continues normally from there.
            print(f"  act() move aborted ({type(e).__name__}: {e}); recovering")
            try:
                self._arm.recover()
                # A "singular pose" rejection means the arm is wedged in a
                # configuration from which NO cartesian command can even START:
                # recover() clears the error flag but leaves it in that config, so
                # every later act() this episode fails identically (the arm never
                # moves). Home to a known non-singular config so the rollout can
                # continue instead of collecting a whole episode of dead steps.
                if "singular" in str(e).lower():
                    self._arm.home()
            except Exception:
                pass
        return self.read_ee_norm()

    def set_velocity(self, vx, vy):
        """Stream a normalized planar velocity command [vx, vy] in [-1, 1] (RAW
        arena frame -- the env has already applied the MIRACLE->raw rotation).

        Magnitude-clamped to <=1, scaled to control.velocity.max_speed_mps, then
        rotated arena->robot-base by the calibration ROTATION only (velocity is a
        vector -- no translation, so calibration bias never enters a step, which is
        the point of velocity control), and handed to the driver's streaming
        controller. Outward components are suppressed at the +-safe_norm_limit
        boundary using the live FK position, so the pusher can't be driven into a
        wall. Returns whatever the driver reports (False if it has no velocity
        controller -- e.g. a non-Franka arm)."""
        v = np.clip(np.asarray([vx, vy], float), -1.0, 1.0)
        n = float(np.linalg.norm(v))
        if n > 1.0:
            v = v / n                       # no faster diagonal
        try:
            px, py = self.read_ee_norm()
        except Exception:
            px, py = 0.0, 0.0
        for i, p in enumerate((px, py)):    # kill velocity that pushes past the wall margin
            if p >= self._safe_norm and v[i] > 0:
                v[i] = 0.0
            elif p <= -self._safe_norm and v[i] < 0:
                v[i] = 0.0
        v_mps = v * self._max_speed_mps
        R = self.calib.R if self.calib is not None else np.eye(2)
        vb = np.asarray(R, float) @ v_mps   # arena -> robot base (rotation only)
        return self._arm.set_velocity(float(vb[0]), float(vb[1]))

    def stop_velocity(self):
        """Stop any active velocity stream and reap its control thread. Safe to
        call when nothing is streaming; MUST run before position/joint control (the
        driver also stops it defensively before any such motion). An active
        attractor servo would immediately RESTART the stream from its own thread,
        so it is disengaged first -- "stop_velocity implies servo off" everywhere."""
        self._servo_off()
        return self._arm.stop_velocity()

    # --- attractor regime (position-target servo; see attractor.py) --------
    def engage(self):
        """Start (or confirm) the attractor servo chasing at the current EE pose.
        Remote-servo arms (robot-server proxy) run it in their own process; any
        local arm with a working velocity controller gets an in-process
        AttractorServo. Returns False when neither is available (the caller
        falls back to blocking position moves)."""
        if self._arm.supports_servo():
            ok = bool(self._arm.engage())
        else:
            if self._local_servo is None:
                from .attractor import AttractorServo
                clip = None
                if self.clip:
                    clip = {"x": tuple(self.clip["x"]), "y": tuple(self.clip["y"])}
                self._local_servo = AttractorServo(
                    self._arm,
                    kp_per_s=float(self._att_cfg.get("kp_per_s", 4.0)),
                    max_speed_mps=float(self._att_cfg.get("max_speed_mps", 0.06)),
                    deadband_m=float(self._att_cfg.get("deadband_m", 0.002)),
                    servo_hz=float(self._att_cfg.get("servo_hz", 25.0)),
                    workspace_clip=clip)
            ok = self._local_servo.engage()
        if ok and not self._servo_active:
            # Fresh engagement: re-seed the client-side normalized target from
            # FK so the persistent target can never drift from the physical arm
            # across resets/recoveries/pauses.
            self._tgt_norm = np.asarray(self.read_ee_norm(), float)
        self._servo_active = bool(ok)
        return self._servo_active

    def disengage(self):
        """Stop the attractor servo and drop the arm to controller-Idle (no
        active FCI control mode -> no real-time deadline pressure). Idempotent;
        the canonical 'pause' between rollout collection and compute phases."""
        self._servo_off()
        return True

    def _servo_off(self):
        """Internal: tear down whichever servo is running, quietly and always."""
        if not self._servo_active and self._local_servo is None:
            return
        self._servo_active = False
        try:
            if self._arm.supports_servo():
                self._arm.disengage()
            elif self._local_servo is not None:
                self._local_servo.disengage()
        except Exception as e:
            print(f"  servo disengage failed ({type(e).__name__}: {e}); "
                  "forcing stop_velocity")
            try:
                self._arm.stop_velocity()
            except Exception:
                pass

    def act_attractor(self, action):
        """Apply one attractor-regime action: a per-step DELTA in [-1, 1]^2 on
        the persistent normalized target (scaled by attractor.step_scale_norm,
        clamped to +-safe_norm_limit). The servo chases the moved target
        smoothly; with no servo available (no velocity controller anywhere)
        the same integrated target is reached with a blocking position move,
        preserving the action semantics exactly."""
        a = np.clip(np.asarray(action, float).ravel()[:2], -1.0, 1.0)
        if not self._servo_active:
            self.engage()             # auto-engage: first step / post-pause / post-reset
        if self._tgt_norm is None:
            self._tgt_norm = np.asarray(self.read_ee_norm(), float)
        tgt = np.clip(self._tgt_norm + a * self._att_step_scale,
                      -self._safe_norm, self._safe_norm)
        self._tgt_norm = tgt
        if self._servo_active:
            try:
                xy_m = self.calib.to_robot(float(tgt[0]), float(tgt[1]))[:2]
                self._arm.set_target(xy_m) if self._arm.supports_servo() \
                    else self._local_servo.set_target(xy_m)
            except Exception as e:
                # Same contract as act(): a fault mid-episode must not kill the
                # rollout. Drop to disengaged; the next act_attractor re-engages.
                print(f"  act_attractor set_target failed ({type(e).__name__}: {e}); "
                      "disengaging, will re-engage next step")
                self._servo_off()
        else:
            self.act(tgt)
        return self.read_ee_norm()

    def servo_state(self):
        if self._arm.supports_servo():
            return self._arm.servo_state()
        return {} if self._local_servo is None else self._local_servo.state()

    def pause_and_verify(self, timeout=5.0):
        """Verified Idle for a compute phase (replaces disengage()+stop_velocity()).
        A single atomic RPC for a server arm; a local stop + control-mode check
        otherwise. Returns a ControlStatus dict."""
        if self._arm.supports_servo():
            return self._arm.pause_and_verify(timeout=timeout)
        self._servo_off()
        active = bool(self._arm.control_active())
        if active:
            self._arm.stop_velocity()
            active = bool(self._arm.control_active())
        return {"ok": not active, "state": "idle" if not active else "fault",
                "control_active": active, "servo_engaged": self._servo_active}

    def telemetry(self):
        """Server snapshot (with RPC latency) for a server arm, else local driver + servo."""
        arm_telemetry = getattr(self._arm, "telemetry", None)
        info = dict(arm_telemetry()) if arm_telemetry is not None else {}
        if not self._arm.supports_servo():
            info["servo"] = self.servo_state()
            info["state"] = "streaming" if self._servo_active else "idle"
        return info

    # --- reset primitives -------------------------------------------------
    def goto_start(self, start_norm):
        """Move the EE to the task's robot start pose (hover then descend)."""
        self.goto_norm(*start_norm, hover=True)
        self.goto_norm(*start_norm, hover=False)
        return self.read_ee_norm()

    def _socket_offsets(self, xy, yaw, tgt_xy, label=None):
        """BOTH engagement offsets for the object's two symmetric reset sockets, on
        its LOCAL x-axis at world `yaw`, ordered best-first.

        Returning both (rather than just the best) is what lets a failed engagement
        retry on the OTHER socket instead of giving up: the two are 35 mm apart, so
        whatever made the pin miss one -- a yaw error, a local bias, a chipped rim --
        is largely independent of the other, and it costs one extra descent rather
        than a whole re-measure pass. Preference goes to the socket that keeps BOTH
        the pick (`xy`) and place (`tgt_xy`) engagement points inside the arena: near
        an edge, one of the two points at the wall."""
        c, s = math.cos(yaw), math.sin(yaw)
        xy, tgt_xy = np.asarray(xy, float), np.asarray(tgt_xy, float)
        # R(yaw) @ [sign*socket_off, 0] = [c, s] * sign*socket_off
        cands = [(sign, np.array([c, s]) * (sign * self._socket_off)) for sign in (1.0, -1.0)]
        oob = lambda p: float(np.sum(np.clip(np.abs(p) - 1.0, 0.0, None)))
        cands.sort(key=lambda so: oob(xy + so[1]) + oob(tgt_xy + so[1]))
        tag = f"  {label}: " if label else "  "
        desc = " then ".join(f"sign={sg:+.0f} ({o[0]:+.3f},{o[1]:+.3f})" for sg, o in cands)
        reachable = sum(1 for _, o in cands
                        if oob(xy + o) + oob(tgt_xy + o) == 0.0)
        print(f"{tag}sockets: yaw={math.degrees(yaw):+.1f}deg -> try {desc} "
              f"[{reachable}/2 fully in-bounds]")
        return cands

    def probe_object_top(self, xy):
        """TOUCH-PROBE the top surface of the object at arena-normalized `xy`:
        descend in small steps until the EE stops tracking the commanded z
        (i.e. it is resting on something), and return that contact height in
        the base frame -- the object's true top. FK only; no force sensor.

        Descending in `probe_step_m` increments and watching the TRACKING ERROR
        is what keeps this gentle: in free air the arm reaches the commanded z
        (residual < probe_contact_tol_m), and the first step that lands short
        by more than that tolerance IS the contact -- so the pin settles onto
        the surface instead of being driven into it. A driver abort (the arm
        reflexing on the contact instead of just stalling) is treated as a
        contact too, at wherever the arm actually stopped.

        Returns the measured z, or None if it descended all the way to the
        safety floor without touching anything (no object at `xy` -- the
        caller keeps its prior estimate). Does NOT itself set
        self.object_top_z -- objects on this rig are not all exactly the same
        height (confirmed: two sockets 35mm apart on one object read
        penetrations 5mm apart against a single shared reference, which a
        flat rigid top cannot do), so a ONE-TIME session-wide measurement is
        systematically wrong for every object other than the one it was taken
        on. Callers that want a persistent default (e.g. reset()'s push_z
        derivation) assign the return value explicitly; _drag() calls this
        fresh per object instead, for the tactile classification that
        actually needs a height that's right for THIS object."""
        if self.calib.table_z is None or self._top_above is None:
            print("  object-top probe skipped: no table_z / object_top_above_board_m "
                  "to start the descent from")
            return None
        expected = self.calib.table_z + self._top_above
        floor = self.min_ee_z if self.min_ee_z is not None else self.calib.table_z
        z = expected + 0.008                     # start clear of the estimate, then feel down
        print(f"  probing the object top at ({xy[0]:+.3f}, {xy[1]:+.3f}): expected "
              f"{expected*1000:.1f} mm, feeling down from {z*1000:.1f} mm ...")
        self.goto_norm(*xy, hover=True)
        self.goto_norm(*xy, z=z)
        hit, reflex = self._feel_down(xy, z, floor, self._probe_step)
        self.goto_norm(*xy, hover=True)
        if hit <= floor + self._probe_tol and reflex is None:
            print(f"  object-top probe found nothing down to the safety floor "
                  f"({floor*1000:.1f} mm) -- no object at ({xy[0]:+.3f}, {xy[1]:+.3f})?")
            return None
        note = f"contact reflex: {type(reflex).__name__}" if reflex is not None else (
            f"config estimate said {expected*1000:.1f} mm, off by {(hit-expected)*1000:+.1f} mm")
        print(f"  object top MEASURED at {hit*1000:.1f} mm ({note})")
        return hit

    def _feel_down(self, pt, z_from, z_to, step):
        """Descend at `pt` from `z_from` to `z_to` in `step` increments, stopping the
        moment the EE stops tracking the command -- i.e. the moment it touches
        something. Returns (achieved_z, reflex_exception_or_None).

        Stepping and watching the TRACKING ERROR is what makes contact gentle: each
        command is a fraction of a millimetre beyond where the pin already is, so it
        settles onto the surface (or into the socket) instead of being driven into
        it at speed. A single long move to the target depth is a plunge -- it is
        already travelling when it arrives, which is what makes insertion aggressive
        and trips `cartesian_reflex`."""
        z = z_from
        while z > z_to + 1e-9:
            z_cmd = max(z - step, z_to)
            try:
                self.goto_norm(*pt, z=z_cmd)
            except Exception as e:                # reflexed on contact -> that IS the contact
                try:
                    self._arm.recover()
                except Exception:
                    pass
                time.sleep(0.3)
                return float(self._arm.get_ee_pose()[0][2]), e
            achieved = float(self._arm.get_ee_pose()[0][2])
            if achieved - z_cmd > self._probe_tol:      # stopped short -> touching
                return achieved, None
            z = z_cmd
        return float(self._arm.get_ee_pose()[0][2]), None

    def _apply_probed_heights(self):
        """Re-derive push_z from the MEASURED object top (see probe_object_top).
        The pusher must ride BELOW an object's top to touch it at all -- push_z
        is an absolute EE height, so it does not follow table_z and a stale
        config value silently sails over every object."""
        if self.object_top_z is None:
            return
        new_push = self.object_top_z - self._push_depth
        if self.min_ee_z is not None:
            new_push = max(new_push, self.min_ee_z)
        if abs(new_push - self.push_z) > 1e-9:
            print(f"  push_z: {self.push_z*1000:.1f} mm (config) -> {new_push*1000:.1f} mm "
                  f"({self._push_depth*1000:.1f} mm below the measured object top)")
        self.push_z = new_push

    def _drag_z(self):
        """EE z for one socket-drag: tip inside the socket, clear of its bottom.
        Prefers the MEASURED object top (probe_object_top) over the
        table_z + object_top_above_board_m estimate."""
        if self.object_top_z is not None and self._socket_depth is not None:
            return self.object_top_z - self._socket_depth + self._engage_clear
        if self._drag_above is None or self.calib.table_z is None:
            return self.push_z
        return self.calib.table_z + self._drag_above

    def _engage_socket(self, xy, off, label=None, top=None):
        """ONE informed insertion attempt at the ESTIMATED socket (xy+off), with a
        3-way TACTILE classification of what happened. No blind grid search.

        `top` should be THIS object's own measured top (see _drag, which
        re-probes it fresh at the object's centre every pass) -- objects on
        this rig are not all the same height, so falling back to the single
        session-wide self.object_top_z here would classify against a height
        that may belong to a different, already-placed object. Wrong by even
        a couple of mm and a genuinely seated pin reads as "on_top" (measured:
        two sockets 35mm apart on ONE object reporting penetrations 5mm apart
        against that shared reference -- physically impossible for a flat
        rigid top, so the reference was what was wrong, not the pin).

        The probe descends BELOW the socket's bottom (measured object top minus
        socket_depth, minus a margin). Where the pin actually STOPS then says
        exactly what it hit:

          * stops at the object's TOP     -> "on_top"    (on the object, missed the hole)
          * stops at the socket's BOTTOM  -> "seated"    (in the hole -- the only success)
          * reaches the commanded probe z -> "free_air"  (beside the object entirely)

        The old test -- "did the pin reach dz?" -- could not tell `seated` from
        `free_air`, because dz sits ABOVE the socket's bottom: a pin descending in
        open air NEXT to the object sails down to dz unobstructed and was reported
        SEATED, then dragged nothing. That false positive is what made square_green
        "seat" three passes in a row while its measured position never changed.
        Probing past the socket bottom is what makes the three cases physically
        distinguishable: only a real socket stops the pin at socket_bottom.

        Each outcome is actionable, which is why no grid is needed: "on_top" means
        the object IS where we think and the miss is small (yaw / socket-offset
        error), "free_air" means the position estimate itself is wrong. Both are
        reported to the caller, which retreats and re-measures rather than poking
        blindly around a spot the poking itself keeps disturbing.

        Returns (status, achieved_z)."""
        tag = f"  {label}: " if label else "  "
        pt = np.asarray(xy, float) + np.asarray(off, float)
        top = top if top is not None else self.object_top_z
        depth = self._socket_depth
        if top is None or depth is None:            # no measured geometry: legacy behaviour
            dz = self._drag_z()
            self.goto_norm(*pt, hover=True)
            try:
                self.goto_norm(*pt, z=dz)
            except Exception as e:
                print(f"{tag}engage: aborted ({type(e).__name__}: {e}); recovering")
                self._arm.recover()
                time.sleep(0.3)
                return "aborted", None
            achieved = float(self._arm.get_ee_pose()[0][2])
            seated = achieved - dz <= self._seat_z_tol_m
            print(f"{tag}engage: no measured object top -- falling back to the "
                  f"reach-dz test (achieved_z-dz={(achieved-dz)*1000:+.2f}mm), which "
                  f"CANNOT rule out a free-air descent; enable reset.probe_object_top")
            return ("seated" if seated else "on_top"), achieved

        socket_bottom = top - depth
        floor = self.min_ee_z if self.min_ee_z is not None else socket_bottom - 0.005
        z_probe = max(socket_bottom - self._seat_probe_below, floor)
        if socket_bottom - z_probe < 0.001:         # no room to feel the bottom
            print(f"{tag}engage: WARNING -- the safety floor ({floor*1000:.1f} mm) is too "
                  f"close under the socket bottom ({socket_bottom*1000:.1f} mm) to tell "
                  f"'seated' from 'free air'; lower min_tip_clearance_above_surface_m")
        # ALIGN, then insert SLOWLY. Descend fast only to a safe standoff just ABOVE
        # the object's top (no contact possible there), settle in xy, and only then
        # feel down in sub-millimetre steps. A single move from hover straight to the
        # probe depth is a ~30 mm plunge that is still moving when the pin reaches the
        # socket -- that is what makes the insertion aggressive and what trips
        # `cartesian_reflex` on the taper.
        approach = top + self._seat_approach_clear
        self.goto_norm(*pt, hover=True)
        self.goto_norm(*pt, z=approach)             # aligned, clear of the object
        achieved, reflex = self._feel_down(pt, approach, z_probe, self._seat_step)
        if reflex is not None:
            print(f"{tag}engage: contact reflex ({type(reflex).__name__}) at "
                  f"{achieved*1000:.1f} mm")

        # Classify by DEPTH BELOW THE OBJECT'S TOP, not by nearness to the socket
        # bottom. Nothing but a hole lets the pin get below the top surface at all,
        # so any real penetration means "in the socket" -- the pin very often jams
        # partway down the taper (friction) instead of bottoming out, and a
        # midpoint threshold throws those away as misses even though they are
        # perfectly good engagements (2.4mm of penetration was being rejected by
        # 0.1mm). Free air is the other end: the pin sails PAST where the socket
        # bottom would be, so a depth greater than the socket is deep means there
        # was no socket -- nor any object -- under the pin.
        classify = lambda pen: ("on_top" if pen < self._seat_min_depth else
                                "seated" if pen <= depth + self._seat_depth_tol else
                                "free_air")
        pen = top - achieved                        # penetration below the object top
        status = classify(pen)
        print(f"{tag}engage at ({pt[0]:+.3f}, {pt[1]:+.3f}): probed to {z_probe*1000:.1f} mm, "
              f"stopped at {achieved*1000:.1f} mm = {pen*1000:+.1f} mm into the object "
              f"(socket is {depth*1000:.0f} mm deep) -> {status.upper()}")

        # ON_TOP means the pin is resting on the object's surface right next to the
        # hole -- the tag put us within a couple of mm. Rather than lift off and give
        # up, WIGGLE it in: press gently down and spiral a little, so the pin's conical
        # lead-in can catch the socket's tapered rim and drop in. Pressing down also
        # pins the object to the board by friction, so the pin slides on the object
        # rather than shoving the object around.
        #
        # The spiral presses relative to the LOCAL surface height (where the pin
        # actually stopped), not the global measured top: the objects are not all the
        # same height (square_green's top sits ~3mm above the one we probe), so a
        # global reference would press far too hard on a tall object and not at all on
        # a short one.
        if status == "on_top" and self._jitter_pts > 0:
            local_top = achieved
            found = self._jitter_into_socket(pt, local_top, z_probe, label=label)
            if found is not None:
                achieved = found
                status = classify(local_top - achieved)
        return status, achieved

    def _jitter_into_socket(self, pt, local_top, z_probe, label=None):
        """Press the pin gently below the object's LOCAL surface and walk it around a
        small outward spiral, looking for the moment it drops into the socket.

        This is the compliant-insertion trick done in position control: the pin has a
        4mm conical lead-in and the socket a tapered rim, so it only has to graze the
        opening to be guided in -- but a stiff straight-down push just jams on the
        rim. A light downward preload plus a small lateral wiggle lets the cone find
        the edge and slide down it. Returns the achieved z once it drops in (the pin
        is left seated), or None if the whole spiral stayed on top."""
        tag = f"  {label}: " if label else "  "
        z_press = local_top - self._jitter_press          # small, bounded position error
        r_max = self._jitter_radius_mm / HALF_MM
        print(f"{tag}  jitter: pressing {self._jitter_press*1000:.1f}mm down and spiralling "
              f"out to {self._jitter_radius_mm:.1f}mm over {self._jitter_pts} steps ...")
        for k in range(self._jitter_pts):
            frac = (k + 1) / self._jitter_pts
            th = 2.0 * math.pi * self._jitter_turns * frac
            j = r_max * frac * np.array([math.cos(th), math.sin(th)])
            try:
                self.goto_norm(*(pt + j), z=z_press)
                achieved = float(self._arm.get_ee_pose()[0][2])
            except Exception:
                try:
                    self._arm.recover()
                except Exception:
                    pass
                time.sleep(0.3)
                continue
            if local_top - achieved > self._seat_min_depth:      # it dropped!
                deep, _ = self._feel_down(pt + j, achieved, z_probe, self._seat_step)
                print(f"{tag}  jitter: DROPPED IN after {k+1} step(s) "
                      f"({r_max*frac*HALF_MM:.1f}mm out) -- settled to {deep*1000:.1f} mm")
                return deep
        print(f"{tag}  jitter: spiralled {self._jitter_pts} steps without finding the hole")
        return None

    def _drag(self, xy, yaw, tgt, dz, label=None):
        """One engage->drag->release pass. First re-measures THIS object's own
        top height at its centre (guaranteed clear of both sockets by design),
        then goes for the ESTIMATED socket position (xy+off).

        The centre touch is NOT a "just in case" reference: objects on this
        rig are not all exactly the same height (confirmed -- two sockets
        35mm apart on one object read penetrations 5mm apart against the
        session-wide probe_object_top() reading, which a flat rigid top
        physically cannot do), so classifying against that ONE global height
        silently misjudges every object it wasn't measured on -- including
        reporting a genuinely seated pin as "on_top". A per-pass local
        measurement is the fix; it costs one extra gentle touch per pass, at
        the one spot on the object that can't be a socket.

        _engage_socket() then makes ONE attempt per candidate socket and
        classifies the result tactilely (seated / on_top / free_air) -- no
        grid search: poking around a spot that the poking itself keeps
        nudging is a random walk, not a search. A miss returns False and
        place_block's refine loop re-reads the camera before the next pass --
        retreat, refresh the estimate, retry -- rather than re-probing a now-
        stale spot.

        Once seated, the pull to target is split into self._drag_substeps
        waypoints, re-checking achieved_z at EACH one: the socket only has a
        few mm of engagement depth, so the pin can pop loose partway through a
        long drag with nothing to notice at the end -- a single goto_norm to
        the target reports "OK" even if the object was left behind after the
        first cm. If a waypoint shows the pin no longer at depth, the drag
        stops there (partial progress) and reports failure so place_block's
        refine loop re-measures from wherever the object actually ended up,
        instead of trusting a silent no-op drag.

        Returns (ok, believed_xy): once seating succeeds, the object IS being
        displaced, so a failure from that point on (a slip, a driver abort
        mid-drag/mid-release) means the pre-drag `xy` is stale -- the object
        moved partway and just isn't where we last thought. believed_xy is
        wherever the EE ended up (minus `off`) in that case, a much better
        guess for the next retry than silently assuming nothing moved (which
        is what re-searching around the ORIGINAL position amounts to, and
        looks like the search "starting over and disturbing the object" --
        it's actually colliding with the object at a stale assumed location).
        If seating itself never succeeded, the object never moved and
        believed_xy is just the original `xy`. False + recover on a driver
        abort (e.g. a libfranka reflex) so a miss costs a retry, not the whole
        reset."""
        tag = f"  {label}: " if label else "  "
        xy = np.asarray(xy, float)
        try:
            print(f"{tag}drag: xy=({xy[0]:+.3f}, {xy[1]:+.3f}) "
                  f"tgt=({tgt[0]:+.3f}, {tgt[1]:+.3f}) dz={dz:+.4f}")
            local_top = self.probe_object_top(xy) if self._probe_top else None
            if local_top is None and self.object_top_z is not None:
                print(f"{tag}  no local top at the centre -- falling back to the "
                      f"session-wide {self.object_top_z*1000:.1f} mm")
            elif local_top is not None and self.object_top_z is None:
                # First object this session to actually get dragged: this touch
                # doubles as the one-time push_z reference instead of a SEPARATE
                # upfront probe touching the same object again right after.
                self.object_top_z = local_top
                self._apply_probed_heights()
            # Try BOTH of the object's sockets before giving up on this pass: they are
            # 35mm apart, so a miss on one (yaw error, local bias, a chipped rim) says
            # very little about the other, and a second descent is far cheaper than a
            # whole re-measure pass.
            off, seat_z, status = None, None, None
            for k, (sign, cand) in enumerate(self._socket_offsets(xy, yaw, tgt, label), 1):
                status, seat_z = self._engage_socket(xy, cand, label=label, top=local_top)
                self.reset_stats.note_socket(status)
                if status == "seated":
                    if k > 1:
                        # Seated only because we tried the second socket: this is
                        # the retry path earning its keep, worth reporting.
                        self.reset_stats.socket_seated_on_retry += 1
                    off = cand
                    break
                why = {
                    "on_top": "landed ON the object but missed the hole (the object IS where "
                              "we think -- the error is in the socket offset / yaw)",
                    "free_air": "descended in FREE AIR beside the object (the object's "
                                "estimated position itself is wrong)",
                    "aborted": "aborted by the driver",
                }.get(status, status)
                more = " -- trying the other socket" if k == 1 else ""
                print(f"{tag}  socket {k}/2 (sign={sign:+.0f}) not seated ({status}): "
                      f"{why}{more}")
            if off is None:
                print(f"{tag}drag: neither socket seated; retreating to re-measure")
                self.goto_norm(*xy, hover=True)      # retreat; the caller re-measures
                return False, xy
            # Drag at the depth the pin ACTUALLY reached, not at the computed dz.
            # The pin frequently jams partway down the socket's taper rather than
            # bottoming out; commanding it deeper than it managed to go on its own
            # just grinds it into the taper and trips a reflex. Wherever it settled
            # IS an engagement -- hold that height and pull.
            dz = max(dz, seat_z) if seat_z is not None else dz   # lower z = deeper
            seated_xy = self.calib.to_norm(self._arm.get_ee_pose()[0][:2])
            drag_target = np.asarray(tgt, float) + np.asarray(off, float)
            n_sub = self._drag_substeps
            for k in range(1, n_sub + 1):
                wp = seated_xy + (drag_target - seated_xy) * (k / n_sub)
                self.goto_norm(*wp, z=dz)
                achieved_z = self._arm.get_ee_pose()[0][2]
                slip_mm = (achieved_z - dz) * 1000.0
                if achieved_z - dz > self._seat_z_tol_m:
                    print(f"{tag}drag: lost engagement at waypoint {k}/{n_sub} "
                          f"(achieved_z-dz={slip_mm:+.2f}mm) -- stopping the drag here")
                    self.goto_norm(*wp, hover=True)
                    return False, wp - off
            self.goto_norm(*drag_target, hover=True)    # ascend / release
            return True, drag_target - off
        except Exception as e:
            print(f"{tag}drag aborted ({type(e).__name__}: {e}); recovering")
            self._arm.recover()
            # Reaching here means we were past the seat-search phase (its own
            # per-candidate loop catches everything internally) -- i.e. the
            # object was already being dragged when this hit, so guess its
            # position from wherever the EE actually is now, not the stale
            # pre-drag xy.
            try:
                believed_xy = self.calib.to_norm(self._arm.get_ee_pose()[0][:2]) - off
            except Exception:
                believed_xy = xy
            return False, believed_xy

    def _wrist_view_xy(self, target_xy, z):
        """Normalized flange (x, y) that AIMS THE WRIST CAMERA at `target_xy` on
        the board plane, with the flange straight down at height `z`.

        The camera sits on a tilted handle: on this rig flange_T_cam carries a
        ~40 deg rotation, so parking the FLANGE over an object points the camera
        ~40 deg away from it -- from 300mm up that is a quarter of a metre off to
        the side, which is exactly why every wrist re-measure reported "no tag
        found near xy" and the calib drift check never saw the corner tags. Trace
        the camera's actual optical ray to the board plane and solve for the
        flange (x, y) that puts that intersection on the target. None if the
        extrinsics/table_z are unknown or the camera does not look downward."""
        ftc = self.calib.flange_T_cam
        if ftc is None or self.calib.table_z is None:
            return None
        from .wrist_calibration import quat_xyzw_to_R   # lazy: pulls in cv2
        R_fw = quat_xyzw_to_R(self._quat)               # flange orientation in base
        d = R_fw @ ftc[:3, :3] @ np.array([0.0, 0.0, 1.0])    # camera optical axis
        if d[2] > -1e-3:
            return None                                 # camera isn't looking down
        cam_off = R_fw @ ftc[:3, 3]                     # camera offset from the flange
        ray = (z + cam_off[2] - self.calib.table_z) / (-d[2])  # length to the board plane
        target_m = self.calib.to_robot(*np.asarray(target_xy, float)[:2], z=0.0)[:2]
        cam_xy = target_m - ray * d[:2]                 # where the camera must sit
        return self.calib.to_norm(cam_xy - cam_off[:2])

    def _wrist_object_norm(self, near_xy):
        """(x, y, yaw) of the object tag nearest `near_xy`, measured by the WRIST
        camera as FK @ flange_T_cam @ tag-PnP -> base -> to_norm. base_T_arena is
        never used, so commanding the result back through the same calib cancels
        its bias at the socket (~mm engagement instead of the full calib error).
        None (caller keeps the external estimate) if the wrist extrinsics are
        missing or no tag lands within 0.15 norm of the expected spot."""
        ftc = self.calib.flange_T_cam
        if ftc is None:
            return None
        z = (None if self.calib.table_z is None
             else self.calib.table_z + self._wrist_view)
        view_xy = self._wrist_view_xy(near_xy, z) if z is not None else None
        if view_xy is None:
            view_xy = near_xy                          # no extrinsics: old behaviour
        try:
            self.goto_norm(*view_xy, hover=True, z=z)  # aim the CAMERA at the block
            from .wrist_calibration import ee_pose_to_T   # lazy: pulls in cv2
            T_bf = ee_pose_to_T(*self._arm.get_ee_pose())
            seen = list(self._wrist.objects_in_base(T_bf, ftc))
        except Exception as e:
            # A wrist LOOK must never take down the reset: it is an optional refinement,
            # so a driver fault (or a camera hiccup) just means "no measurement".
            print(f"  wrist look failed ({type(e).__name__}: {e}); recovering")
            try:
                self._arm.recover()
            except Exception:
                pass
            time.sleep(0.3)
            return None
        best = None
        for tid, T in seen:
            xy = self.calib.to_norm(T[:2, 3])
            d = float(np.linalg.norm(xy - np.asarray(near_xy, float)))
            if d <= 0.15 and (best is None or d < best[0]):
                ex = self.calib.to_norm(T[:2, 3] + T[:2, 0]) - xy   # tag x-axis, norm frame
                best = (d, xy, math.atan2(ex[1], ex[0]) - self._wrist.yaw_off.get(tid, 0.0))
        if best is None:
            # Say WHY, so a silent "no tag found" can be told apart: nothing detected at
            # all (camera mis-aimed / blurred / exposure) vs tags detected but placed far
            # from where we expected them (flange_T_cam or the calibration is off).
            if not seen:
                print(f"  wrist: NO object tag detected in the frame at all "
                      f"(camera aim/exposure?)")
            else:
                dists = ", ".join(
                    f"id{t}@{np.linalg.norm(self.calib.to_norm(T[:2, 3]) - np.asarray(near_xy, float))*HALF_MM:.0f}mm"
                    for t, T in seen)
                print(f"  wrist: {len(seen)} tag(s) detected but none within "
                      f"{0.15*HALF_MM:.0f}mm of the expected spot -- {dists} "
                      f"(flange_T_cam / calibration off?)")
        return None if best is None else (best[1][0], best[1][1], best[2])

    def place_block(self, current, target, read=None, label=None):
        """Socket-drag a block from `current` to `target`. `current` is (x, y[, yaw])
        and `target` is (x, y) in normalized arena coords (yaw in world radians).
        Engagement is YAW-AWARE: the pin enters a reset socket on the object's local
        x-axis via R(yaw)@[+/-socket_off, 0], choosing the socket that stays inside
        the arena. Each pass first re-measures the block with the wrist camera when
        one is attached (attach_wrist; calibration bias cancels at the socket); a
        driver abort recovers and retries. `read()` -> measured (x, y[, yaw]) drives
        closed-loop refine, and the yaw is re-read every pass (the block can spin
        around the pin while dragging). `label` (e.g. the entity name) tags every
        diagnostic print from this call and everything it calls (_drag,
        _engage_socket, _socket_offsets), so a multi-pass reset log
        can be filtered/read per-object. A post-drag reading that implies the
        block is now MUCH farther from target than it was before this pass (more
        than 2x the pre-pass distance, floor 30mm) is treated as an untrustworthy
        misdetection -- e.g. perception briefly matching a different same-shape
        object's tag -- rather than a real drag outcome: it's logged clearly and
        ignored (xy falls back to _drag's own believed_xy -- see _drag -- rather
        than either the untrustworthy reading or a stale pre-pass guess) instead
        of being fed back into the refine loop, where it would otherwise send the
        next pass searching in a completely wrong neighbourhood. A real drag can
        only move the block roughly toward target or leave it near where it was;
        it can't make it end up much FARTHER away. Returns the final placement
        error in mm (or None if not measured)."""
        tag = f"  {label}: " if label else "  "
        cur, tgt = np.asarray(current, float), np.asarray(target, float)[:2]
        xy = cur[:2]
        yaw = float(cur[2]) if cur.size > 2 else 0.0
        dz = self._drag_z()
        n_passes = 1 + max(0, self.refine_iters)
        ok, err_mm = False, None
        _t0, _passes_used = time.time(), 0
        for i in range(n_passes):
            _passes_used = i + 1
            pre_err_mm = float(np.linalg.norm(tgt - xy) * HALF_MM)
            print(f"{tag}place_block pass {i+1}/{n_passes}: xy=({xy[0]:+.3f}, {xy[1]:+.3f}) "
                  f"yaw={math.degrees(yaw):+.1f}deg -> target=({tgt[0]:+.3f}, {tgt[1]:+.3f}) "
                  f"[{pre_err_mm:.1f}mm off before this pass]")
            if self._wrist is not None:
                m = self._wrist_object_norm(xy)
                if m is not None:
                    print(f"{tag}  wrist re-measured: ({m[0]:+.3f}, {m[1]:+.3f}) "
                          f"yaw={math.degrees(m[2]):+.1f}deg")
                    xy, yaw = np.asarray(m[:2], float), m[2]
                else:
                    print(f"{tag}  wrist re-measure: no tag found near xy -- keeping current estimate")
            ok, believed_xy = self._drag(xy, yaw, tgt, dz, label=label)

            if ok:
                # TRUST THE DRAG. _engage_socket's tactile classification already
                # proved the pin was genuinely SEATED (not just resting near the
                # hole), and the segmented pull re-checked that depth at every
                # waypoint on the way to the target -- if it had popped loose,
                # _drag would have returned False right there. That is a
                # camera-INDEPENDENT guarantee that the object reached `tgt`, and
                # it is a STRONGER signal than a post-drag external-camera read.
                #
                # That read happens the instant the arm releases the object --
                # exactly when it is still most likely to be near/under the
                # arm -- and an occluded read comes back looking like "no
                # movement", which used to override an already-successful drag
                # and send the NEXT pass hunting for the object at its stale,
                # already-vacated old position (searching empty space, wasted
                # time, and that retry's own engagement attempts are themselves
                # a real risk of disturbing an object that was already placed
                # correctly). So a read is only used to REFINE the reported
                # error/position here -- it can never turn a successful drag
                # back into a retry.
                err_mm = None
                if read:
                    try:
                        self._clear_for_readback()
                        meas = read()
                    except Exception as e:
                        print(f"{tag}  post-drag readback skipped ({type(e).__name__}: {e})")
                        meas = None
                    if meas is not None:
                        meas = np.asarray(meas, float)
                        meas_err_mm = float(np.linalg.norm(tgt - meas[:2]) * HALF_MM)
                        if meas_err_mm <= max(pre_err_mm, 30.0) * 2.0:
                            xy, err_mm = meas[:2], meas_err_mm
                            if meas.size > 2:
                                yaw = float(meas[2])
                            print(f"{tag}  post-drag read: measured=({xy[0]:+.3f}, "
                                  f"{xy[1]:+.3f}) err={err_mm:.1f}mm")
                        else:
                            print(f"{tag}  post-drag read: {meas_err_mm:.1f}mm is implausible "
                                  f"(likely occluded/misdetected) -- trusting the drag instead")
                print(f"{tag}place_block: done in {i+1}/{n_passes} pass(es) (drag confirmed"
                      f"{f', err~{err_mm:.1f}mm' if err_mm is not None else ''})")
                break

            # ok == False: the drag itself failed (neither socket seated, or the
            # pin lost the socket mid-pull) -- THIS is when a fresh read actually
            # matters, to know where things stand before retrying.
            meas = None
            if read:
                try:
                    self._clear_for_readback()
                    meas = read()
                except Exception as e:
                    print(f"{tag}  post-drag readback skipped ({type(e).__name__}: {e})")
            if meas is None:
                print(f"{tag}  post-drag read: unavailable (drag ABORTED)")
                xy = believed_xy              # no read to correct it -> use _drag's own best
                continue                      # guess (may have moved partway), and retry
            meas = np.asarray(meas, float)
            meas_xy = meas[:2]
            meas_err_mm = float(np.linalg.norm(tgt - meas_xy) * HALF_MM)
            if meas_err_mm > max(pre_err_mm, 30.0) * 2.0:
                print(f"{tag}  post-drag read: measured=({meas_xy[0]:+.3f}, {meas_xy[1]:+.3f}) "
                      f"err={meas_err_mm:.1f}mm is IMPLAUSIBLY worse than {pre_err_mm:.1f}mm before "
                      f"this pass -- likely a misdetection (wrong same-shape tag matched?), not a "
                      f"real drag outcome; ignoring this reading, using _drag's own position estimate")
                xy = believed_xy
                continue
            xy = meas_xy
            yaw = float(meas[2]) if meas.size > 2 else yaw
            err_mm = meas_err_mm
            print(f"{tag}  post-drag read: measured=({xy[0]:+.3f}, {xy[1]:+.3f}) "
                  f"yaw={math.degrees(yaw):+.1f}deg err={err_mm:.1f}mm "
                  f"(tolerance {self.max_place_err_mm:.1f}mm, drag ABORTED)")
        else:
            print(f"{tag}place_block: exhausted all {n_passes} pass(es) without reaching "
                  f"tolerance (last err={err_mm if err_mm is None else round(err_mm, 1)}mm)")
        self.reset_stats.note_block(placed=ok, duration_s=time.time() - _t0,
                                    err_mm=err_mm, passes=_passes_used)
        if not ok:
            self.reset_stats.note_intervention("drag_failed")
            input(f"  auto-reset could not drag this block; place it at "
                  f"({tgt[0]:+.2f}, {tgt[1]:+.2f}) by hand and press Enter...")
        return err_mm

    def _check_calib_drift(self):
        """Once per session (first reset with a wrist attached): view the corner
        tags from the observe pose and compare the arena origin implied by
        FK + flange_T_cam against the SAVED calibration -- catches a bumped
        board/camera before a stale calib drives the pin into an object.
        arena_in_base requires >=2 corner tags (the board solve, unambiguous)
        rather than trusting a single tag's PnP, which has a real 2-solution
        ambiguity -- a lone-tag reading could otherwise silently mis-report
        drift in either direction."""
        ftc = self.calib.flange_T_cam
        obs = self.cfg.get("calibration", {}).get("reset_observe_pose", {})
        if ftc is None or self.calib.table_z is None:
            print("  (calib drift check skipped: no wrist extrinsics/table_z in the calib)")
            return
        self.goto_norm(0, 0, z=self.calib.table_z
                       + float(obs.get("flange_above_board_m", 0.48)))
        from .wrist_calibration import ee_pose_to_T   # lazy: pulls in cv2
        T = self._wrist.arena_in_base(ee_pose_to_T(*self._arm.get_ee_pose()), ftc)
        if T is None:
            print("  (calib drift check skipped: fewer than 2 corner tags visible from "
                  "the observe pose -- check workspace_clip_m z allows the height)")
            return
        drift = float(np.linalg.norm(T[:2, 3] - self.calib.t)) * 1000.0
        print(f"  calibration drift vs saved: {drift:.1f} mm")
        if drift > self._drift_tol:
            self.reset_stats.note_intervention("calib_drift")
            input(f"  WARNING: drift {drift:.1f} mm > {self._drift_tol:.1f} mm -- the "
                  "board/rig moved since calibrate_rig.py. Ctrl-C and recalibrate, "
                  "or press Enter to continue anyway...")

    def reset(self, block_targets=None, robot_start=None, read_norm=None, names=None):
        """Full episode reset: home, socket-drag each block from its current place
        to its desired location, then send the EE to the robot start pose.
        `block_targets`: list of (current_norm, target_norm); `read_norm(i)`:
        optional callable giving block i's measured (x, y) for closed-loop refine;
        `names`: optional per-block label for the move log (defaults to "block i").

        A block already within max_place_err_mm of its target is left alone --
        resets don't need to land exactly on the target, and re-dragging an
        already-placed block is pure wasted motion (and another chance to miss
        the socket) for no accuracy gain."""
        self.reset_stats.episodes += 1
        # End any rollout velocity stream before connect(): the Franky driver
        # performs idle-only setup on a new connection.
        self.stop_velocity()
        self._arm.connect()
        if not self.healthy():
            self.recover()
        try:
            self.home()
        except Exception as e:
            # A reflex here must not crash the whole episode any more than one during
            # a drag -- recover and carry on from wherever the arm actually is.
            print(f"  home() aborted ({type(e).__name__}: {e}); recovering")
            self.recover()
        if self._wrist is not None and not self._drift_checked:
            self._drift_checked = True
            self._check_calib_drift()
        # push_z (an ABSOLUTE EE height, so it needs a concrete number) is derived
        # from a measured object top -- but NOT by a dedicated probe here: the first
        # place_block() call below already re-measures its own object's top fresh
        # (see _drag), so piggybacking on THAT reading is one touch, not two, for
        # whichever object goes first. This only sets it as a fallback afterwards,
        # for the edge case where every block was already at its target and no
        # drag ever ran to measure anything.
        for i, (current, target) in enumerate(block_targets or []):
            label = names[i] if names else f"block {i}"
            cur_xy = np.asarray(current, float)[:2]
            tgt_xy = np.asarray(target, float)[:2]
            err_mm = float(np.linalg.norm(tgt_xy - cur_xy) * HALF_MM)
            if err_mm <= self.max_place_err_mm:
                print(f"  {label}: already at target ({err_mm:.1f} mm) -- skipping")
                continue
            print(f"  {label}: moving from ({cur_xy[0]:+.2f}, {cur_xy[1]:+.2f}) to "
                  f"({tgt_xy[0]:+.2f}, {tgt_xy[1]:+.2f}) [{err_mm:.1f} mm off]")
            self.place_block(current, target,
                             read=(lambda i=i: read_norm(i)) if read_norm else None,
                             label=label)
        if self._probe_top and self.object_top_z is None and block_targets:
            self.object_top_z = self.probe_object_top(np.asarray(block_targets[0][0], float)[:2])
            self._apply_probed_heights()
        if robot_start is not None:
            try:
                self.goto_start(robot_start)
            except Exception as e:
                print(f"  goto_start aborted ({type(e).__name__}: {e}); recovering")
                self.recover()
        return self.read_ee_norm()
