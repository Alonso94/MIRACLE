#!/usr/bin/env python3
"""Drop-in real-world MIRACLE environment.

`RealWorldMiracleEnv` is a `miracle.base_env.BaseEnv` subclass that reuses the
ENTIRE simulator stack -- the same tasks, entities, scoring, observation format,
and semantic embeddings -- but sources entity poses from the physical arena
instead of MuJoCo physics.

Why this matches the simulator with almost no code
--------------------------------------------------
MIRACLE tasks are physics-agnostic: they read state only through
`entity.get_position()` / `entity.get_state()`, which read `self.state.xpos` and
`self.state.xmat`. We keep the full MuJoCo scene as the *state container* (so
sizes, names, embeddings, obs layout and `score_on_end_of_traj()` are identical
to sim) and simply replace "step physics" with "write the detected poses into
each object's free joint, then `mj_forward`". No core MIRACLE file is modified.

Sensor + actuator (the clean path)
----------------------------------
  * `perception` -- a `Perception` (real_world/perception.py): a camera stream
    that yields MIRACLE-normalized object poses (and, without a controller, the
    robot pose). Passed in already constructed; the env calls `initialize()`
    (freeze goals) and `start()` (thread) once, then `observe()` each step.
  * `robot` -- an arm interface (`FrankaInterface`, a subclass of
    `base_arm_control.BaseArmInterface`, so the env is arm-agnostic): calibrated
    once via `initialize()`; `reset()` socket-drags objects to their task-init
    poses and homes the EE; `act((x, y))` commands an arena target; the robot
    entity pose is read back from `read_ee_norm()`.

Goals are FIXED: they are placed physically and never moved by the env. Build
the task with the physical goal layout (goal randomization off); only objects
and the robot are updated online.

`DictPoseProvider` supplies explicit object poses (tests/replay) when no camera
is attached.

Usage
-----
    from miracle.real_world import RealWorldMiracleEnv, FrankaInterface
    from miracle.real_world.perception import Perception
    from miracle.tasks.fix_colour import FixColour

    env = RealWorldMiracleEnv(perception=Perception(source=0),
                              robot=FrankaInterface())
    env.register_task(FixColour(max_episode_steps=40), "continuous")
    obs, info = env.reset()                       # calibrate, freeze goals, place
    while True:
        obs, reward, term, trunc, info = env.step(action)
        if trunc:
            break
    print("score", info["eval_score"])
"""
import math
import os
import time
import re
import importlib

import mujoco as mj
import numpy as np
import yaml

from miracle.base_env import BaseEnv
import miracle.entities as en

from .perception import Perception, open_camera
from .control import Calib, FrankaInterface, _MockArm

_ROBOTS = {"franka": FrankaInterface}

def _task_cls(name):
    mod = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()   # MoveToRegion -> move_to_region
    return getattr(importlib.import_module(f"miracle.tasks.{mod}"), name)


def _miracle_to_raw(x, y):
    """MIRACLE-normalized (x, y) -> the robot interface's RAW normalized convention.

    `entities.base.Entity.to_arena_coords`/`to_normalized_coords` swap axes
    ([x, y] -> [y, -x], see arena_55cm.yaml's coordinate-frame doc: the "miracle"
    convention is a +90deg rotation of the physical/arena frame); both are
    centred/scaled the same. `base_arm_control.Calib.to_robot`/`read_ee_norm` do
    NOT apply that swap -- they work directly in arena-mm/HALF_MM ("raw"). Every
    (x, y) that crosses between a MIRACLE entity (task targets, perceived object
    poses) and the robot interface (act/goto_norm/read_ee_norm) MUST go through
    this conversion (or its inverse) or the two axes silently rotate 90deg."""
    return float(y), float(-x)


def _raw_to_miracle(x, y):
    return float(-y), float(x)


def _base_name(entity):
    """'square_red_0' -> 'square_red' (attach adds a trailing _<index>)."""
    parts = entity.name.split("_")
    if parts and parts[-1].isdigit():
        parts = parts[:-1]
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Explicit object-pose source (for tests / replay without a camera)
# ---------------------------------------------------------------------------
class PoseProvider:
    """Return {entity_obj: (miracle_x, miracle_y, yaw_rad)} for given entities.

    Only movable objects need to be returned; missing entities keep their pose.
    """

    def get_poses(self, entities):  # pragma: no cover - interface
        raise NotImplementedError


class DictPoseProvider(PoseProvider):
    """Static poses keyed by entity base name or shape type. For tests/replay."""

    def __init__(self, poses_by_name):
        self.poses_by_name = dict(poses_by_name)

    def get_poses(self, entities):
        out = {}
        for e in entities:
            key = _base_name(e)
            if key in self.poses_by_name:
                out[e] = self.poses_by_name[key]
            elif getattr(e, "shape_type", None) is not None and \
                    e.shape_type.value in self.poses_by_name:
                out[e] = self.poses_by_name[e.shape_type.value]
        return out


# ---------------------------------------------------------------------------
# Real-world environment
# ---------------------------------------------------------------------------
class RealWorldMiracleEnv(BaseEnv):
    """BaseEnv that reads object/robot poses from the real arena, not physics."""

    def __init__(self, perception=None, pose_provider=None, config='configs/robot.yaml',
                        task = "FixColour",robot_type="continuous", max_episode_steps=50,
                        source=None, robot=None, wrist=None,
                        camera=None, intrinsics=None, stereo=True, mock=False,
                        occlusion_tracking=None, confirm_placement=True, **kwargs):
        # An explicit config may be an absolute path (e.g. a rig copy of
        # robot.yaml outside the package); only resolve RELATIVE names against
        # this package directory. None falls back to the packaged default.
        config = config or 'configs/robot.yaml'
        config_path = (config if os.path.isabs(str(config))
                       else __file__.replace("real_world_env.py", config))
        kwargs.setdefault("settle_steps", 0)   # poses come from the world
        # BaseEnv normally initializes these. Set them before opening hardware
        # so __del__/close are safe if camera or robot initialization fails.
        self.viewer = None
        self.renderer = None
        self._renderer_context = None
        self.perception = None
        # Only build from `source` when no Perception was injected.
        if perception is None and source is not None:
            src = int(source) if source.isdigit() else source
            cfg = {}
            if camera:
                cfg["camera"] = camera
            if intrinsics:
                if intrinsics.endswith(".npz"):
                    z = np.load(intrinsics)
                    cfg["intrinsics"] = {"K": z["K"], "dist": z["dist"] if "dist" in z else None}
                else:
                    cfg["intrinsics"] = yaml.safe_load(open(intrinsics))
            perception = Perception(source=src, cfg=cfg, stereo=stereo, interactive=confirm_placement)
        self.perception = perception
        # robot: None (no arm), an injected arm interface (used as-is), or a driver
        # key string ('franka') built from config.
        if isinstance(robot, str):
            Interface = _ROBOTS[robot]
            if mock:
                # Keep the real config (control_regime, attractor gains, clips) so a
                # mock run exercises the same control path as the rig -- the mock
                # arm integrates set_velocity kinematically, so even the attractor
                # servo works offline. Only the driver + calibration are faked.
                try:
                    mock_cfg = yaml.safe_load(open(config_path))
                except OSError:
                    mock_cfg = {}
                itf_cfg = mock_cfg.setdefault("interface", {})
                itf_cfg["kind"] = "mock"
                # The per-step hold exists to give the REAL servo/stream time to
                # move the arm; the mock integrates instantly, so a long hold only
                # slows offline sanity runs (0.25 s x 10k steps = 40+ min of sleep).
                itf_cfg.setdefault("attractor", {})["action_duration_s"] = 0.02
                itf_cfg.setdefault("velocity", {})["action_duration_s"] = 0.02
                robot = Interface(cfg=mock_cfg, arm=_MockArm(),
                                  calib=Calib(np.eye(2), np.array([0.4, 0.0])))
            else:
                robot = Interface(cfg=config_path)
            if wrist and not mock:
                robot.attach_wrist(open_camera(wrist))
        self.robot = robot
        self.pose_provider = pose_provider
        # Camera authority is primary. When a nearby object disappears under the
        # arm, FK can bridge that short gap by carrying forward the last
        # camera-measured object-to-tip offset. This is deliberately gated and
        # time-bounded: a tag lost elsewhere must never be teleported to the tip,
        # and an object must not follow the tip indefinitely after contact ends.
        occ = dict(getattr(robot, "cfg", {}).get("occlusion_tracking", {}) or {})
        if occlusion_tracking:
            occ.update(occlusion_tracking)
        self._tip_occ_enabled = bool(occ.get("enabled", True))
        self._tip_occ_radius = max(0.0, float(occ.get("activation_radius_norm", 0.24)))
        self._tip_occ_max_steps = max(1, int(occ.get("max_proxy_steps", 12)))
        self._tip_occ_max_age_s = max(0.0, float(occ.get("max_proxy_age_s", 3.0)))
        self._tip_occ_tracks = {}
        self._ready = False
        # False for every process after the first in a bulk eval session: the
        # human confirms the physical layout once, then subsequent seeds (each a
        # fresh process against the same untouched board) skip the blocking
        # input() -- _robot_reset()'s socket-drag still re-places objects at
        # each in-process reset regardless of this flag.
        self._confirm_placement = confirm_placement
        self._undetected_warned = set()
        super().__init__(**kwargs)
        self.register_task(_task_cls(task)(max_episode_steps=max_episode_steps), robot_type)



    def set_perception(self, perception): self.perception = perception
    def set_robot(self, robot): self.robot = robot
    def set_pose_provider(self, provider): self.pose_provider = provider

    # --- state-container plumbing ------------------------------------------
    def _movable_entities(self):
        return [e for e in self._entities
                if not isinstance(e, en.GoalRegion) and "robot" not in e.name]

    def _free_qadr(self, entity):
        bid = self.model.body(entity.body_name).id
        jadr = self.model.body_jntadr[bid]
        if jadr < 0 or self.model.jnt_type[jadr] != mj.mjtJoint.mjJNT_FREE:
            return None
        return self.model.jnt_qposadr[jadr]

    def set_entity_pose(self, entity, x, y, yaw=0.0):
        """Place a movable entity at MIRACLE-normalized (x, y) with planar yaw."""
        qadr = self._free_qadr(entity)
        if qadr is None:
            return False
        arena = entity.to_arena_coords([float(x), float(y), 0.0])
        self.data.qpos[qadr + 0] = arena[0]
        self.data.qpos[qadr + 1] = arena[1]
        self.data.qpos[qadr + 3] = math.cos(yaw / 2.0)   # w
        self.data.qpos[qadr + 4] = 0.0
        self.data.qpos[qadr + 5] = 0.0
        self.data.qpos[qadr + 6] = math.sin(yaw / 2.0)   # z
        return True

    def _write_robot(self, x, y):
        if not self.set_entity_pose(self._robot, float(x), float(y), 0.0):
            raise RuntimeError("robot pose set but robot has no free joint; use "
                               "robot_type='continuous' so the EE pose can be written.")

    def set_goal_pose(self, entity, x, y):
        """Move a STATIC goal region (no free joint) to MIRACLE-normalized (x, y) by
        overwriting its body offset. Scoring reads the region's world xpos via
        get_position(), so a mj_forward afterwards makes the new pose visible. Used
        to replace the task's DEFAULT goal layout with the physically-detected
        cards (see _write_detected_goals)."""
        try:
            bid = self.model.body(entity.body_name).id
        except Exception:
            return False
        arena = entity.to_arena_coords([float(x), float(y), 0.0])
        self.model.body_pos[bid][0] = arena[0]
        self.model.body_pos[bid][1] = arena[1]
        return True

    def _write_detected_goals(self):
        """Overwrite the MuJoCo goal-region poses with the physically-detected goal
        cards, so FixColour scores against the REAL arena layout instead of the
        task's default constants (fixcolour_real is not loaded anywhere). Perception
        freezes the goal cards once at initialize(); the MuJoCo state container is
        rebuilt every reset(), so this re-applies them on each reset.

        Detected cards carry a colour (Entity.key = 'goal_<colour>') and a MIRACLE-
        normalized xy; task regions are matched by colour, and when a colour has
        several regions each is given its nearest detected card (which same-colour
        region is which does not change the colour-based FixColour score). A region
        with no detected card of its colour keeps its default pose, with a warning
        (its scoring won't match the physical arena)."""
        if self.perception is None:
            return
        detected = list(getattr(self.perception, "goals", []) or [])
        regions = [e for e in self._entities if isinstance(e, en.GoalRegion)]
        if not detected or not regions:
            return
        by_colour = {}
        for d in detected:
            by_colour.setdefault(d.key, []).append(d)      # key = 'goal_<colour>'
        written, missing = 0, []
        for e in regions:
            cands = by_colour.get(f"goal_{getattr(e, 'colour_name', None)}", [])
            if not cands:
                missing.append(e.name)
                continue
            cx, cy = e.get_position(d=2)                    # default pose -> nearest card
            d = min(cands, key=lambda c: (c.xy[0] - cx) ** 2 + (c.xy[1] - cy) ** 2)
            cands[:] = [c for c in cands if c is not d]     # one card per region (by identity:
            if self.set_goal_pose(e, d.xy[0], d.xy[1]):     # Entity.__eq__ on its ndarray xy
                written += 1                                # is ambiguous, so never use ==)
        if written:
            mj.mj_forward(self.model, self.data)            # propagate body_pos -> xpos
            print(f"goals: wrote {written} detected card pose(s) into the MuJoCo scoring layout")
        if missing:
            print(f"goals: no detected card for {missing} -- those keep the default task pose "
                  "(their scoring won't match the physical arena)")

    # --- object-pose resolution --------------------------------------------
    def _object_poses(self, entities):
        """{entity: (x, y, yaw)} from perception (matched by shape/color), else an
        explicit pose provider."""
        if self.perception is not None:
            state, _ = self.perception.observe()
            return self._match_perception(entities, state)
        if self.pose_provider is not None:
            return self.pose_provider.get_poses(entities)
        return {}

    def _match_perception(self, entities, state):
        objs = [e for e in state.values() if e.meta.get("is_object")]
        by_shape = {}
        for d in objs:
            by_shape.setdefault(d.key.split("_")[0], []).append(d)
        # How many TASK entities share each shape -- NOT how many were detected
        # this frame. "Only one candidate seen this frame" does not mean
        # unambiguous: if a same-shape sibling's tag is visible while ours is
        # briefly occluded (the arm/pin passing over it, motion blur), that
        # sibling is the sole candidate too, and handing back its pose drags
        # the WRONG (already-placed) object under its own colour's target.
        shape_counts = {}
        for e in entities:
            st = getattr(e, "shape_type", None)
            shape_counts[st.value if st else None] = \
                shape_counts.get(st.value if st else None, 0) + 1
        out = {}
        for e in entities:
            st = getattr(e, "shape_type", None)
            shape_key = st.value if st else None
            cands = by_shape.get(shape_key, [])
            if cands:
                col = getattr(e, "colour_name", None)
                d = next((c for c in cands if c.key.split("_")[-1] == col), None)
                if d is None and (col is None or shape_counts.get(shape_key, 0) == 1):
                    d = cands[0]              # genuinely unambiguous (this shape is unique)
                # Otherwise this is a same-shape sibling's tag, not ours. Never
                # guess here; the gated FK fallback below decides whether the
                # genuinely missing object was in contact with the tip.
            else:
                d = next((o for o in objs if o.name == _base_name(e)), None)
            if d is not None:
                out[e] = (d.xy[0], d.xy[1], d.yaw)
                self._undetected_warned.discard(e.name)
        return out

    def _tip_occlusion_fallback(self, entities, perceived, tip_xy):
        """Bridge a briefly occluded object with an FK-tip proxy.

        Perception always wins. While an object is visible *and* the tip is close
        enough to plausibly touch/occlude it, we remember its measured offset from
        the tip. If it then disappears while the tip stays near that last-seen
        spot, we report ``tip + offset`` so the object rides with the tip instead
        of freezing or being dropped -- the camera reclaims authority the moment
        its tag returns. Each object is tracked independently; a proxy is bounded
        in both steps and wall-clock time. An object whose tip is *not* close (or
        whose proxy has expired) simply keeps its last known pose.
        """
        out = dict(perceived)
        if not self._tip_occ_enabled or self.robot is None:
            return out
        tip = np.asarray(tip_xy, float).reshape(2)
        if not np.all(np.isfinite(tip)):
            return out
        now = time.monotonic()

        for e in entities:
            tr = self._tip_occ_tracks.setdefault(e.name, {})
            if e in perceived:
                # Camera measurement is authoritative and re-anchors the track.
                # The offset is armed only when the tip is already close, so a
                # tag lost elsewhere can never later snap to the tip.
                p = np.asarray(perceived[e], float)
                offset = p[:2] - tip
                near = np.linalg.norm(offset) <= self._tip_occ_radius
                tr.update(xy=p[:2].copy(), yaw=float(p[2]),
                          offset=offset if near else None,
                          active=False, misses=0, started=now)
                self._undetected_warned.discard(e.name)
                continue

            # Missing this frame. Only bridge if we last saw it right next to the
            # tip and the tip is still close to that spot; otherwise leave it at
            # its last known pose (omit from `out`).
            offset = tr.get("offset")
            close = (offset is not None and
                     np.linalg.norm(tip - tr["xy"]) <= self._tip_occ_radius)
            if close:
                tr["misses"] = tr.get("misses", 0) + 1
                age = now - tr.get("started", now)
                expired = (tr["misses"] > self._tip_occ_max_steps or
                           (self._tip_occ_max_age_s > 0 and age > self._tip_occ_max_age_s))
                if not expired:
                    xy = np.clip(tip + offset, -1.0, 1.0)
                    out[e] = (float(xy[0]), float(xy[1]), tr["yaw"])
                    if not tr.get("active"):
                        tr["active"] = True
                        print(f"perception: {e.name} occluded next to the tip -- "
                              "bridging with the FK tip proxy until its tag returns")
                    continue
                tr["offset"] = None   # bound reached: stop bridging, hold last pose

            tr["active"] = False
            if e.name not in self._undetected_warned:
                print(f"perception: {e.name} not detected near the tip -- holding "
                      "its last known position")
                self._undetected_warned.add(e.name)
        return out

    def _perception_robot(self):
        state, _ = self.perception.observe()
        r = state.get(getattr(self.perception, "_robot_name", "robot"))
        return None if r is None else (r.xy[0], r.xy[1])

    def _flush_perception(self, frames=6, dt=0.05):
        """Drop a few frames so observe() returns one taken AFTER the arm moved
        clear -- the perception thread may still be holding a frame from
        mid-retreat when we start reading."""
        if self.perception is None:
            return
        for _ in range(frames):
            try:
                self.perception.observe()
            except Exception:
                break
            time.sleep(dt)

    def observe_real(self):
        """Write object poses (+ robot from FK/camera) into the state container.

        Camera detections are authoritative. A contact-proximate object that is
        temporarily hidden by the arm may be bridged by `_tip_occlusion_fallback`.
        Goals are never touched.
        """
        movable = self._movable_entities()
        tip = None
        if self.robot is not None:
            tip = _raw_to_miracle(*self.robot.read_ee_norm())
        if movable and (self.perception is not None or self.pose_provider is not None):
            poses = self._object_poses(movable)
            if tip is not None and self.perception is not None:
                poses = self._tip_occlusion_fallback(movable, poses, tip)
            for e, (x, y, yaw) in poses.items():
                self.set_entity_pose(e, x, y, yaw)
        if tip is not None:
            self._write_robot(*tip)
        elif self.perception is not None:
            r = self._perception_robot()
            if r is not None:
                self._write_robot(*r)
        mj.mj_forward(self.model, self.data)   # updates xpos/xmat (no dynamics)

    # --- one-time setup (calibration + goal freeze) ------------------------
    def _setup(self):
        if self._ready:
            return
        if self.robot is not None:
            self.robot.initialize()            # arena<->robot calibration
            self.robot.clear_camera_view()     # lift clear before perception looks at the board
        if self.perception is not None:
            self.perception.initialize()       # freeze goals (tags visible)
            movable = self._movable_entities()
            if movable and self.robot is not None:
                # _robot_reset() socket-drags every movable entity below to its
                # task-init pose right after this; without the real objects on the
                # board perception detects none, so "current" silently falls back
                # to "= target" and the robot just descends onto each empty spot.
                names = ", ".join(f"{e.name} ({getattr(e, 'colour_name', '?')} "
                                  f"{getattr(getattr(e, 'shape_type', None), 'value', '?')})"
                                  for e in movable)
                if self._confirm_placement:
                    input(f"Place the objects for this task: {names}\n"
                          f"Press Enter once they're on the board...")
                else:
                    print(f"confirm_placement=False: assuming the board already has {names}")
            self.perception.start()            # background frame thread
        self._ready = True

    def pause(self):
        """Drop the arm to controller-Idle for a long non-stepping phase
        (gradient updates, advantage computation, anything slow). With no
        active FCI control mode there is ZERO real-time deadline pressure, so
        heavy compute on this machine cannot cause
        communication_constraints_violation faults. Idempotent; stepping
        auto-re-engages (act_attractor / set_velocity restart their stream)."""
        if self.robot is None:
            return
        pause_and_verify = getattr(self.robot, "pause_and_verify", None)
        if pause_and_verify is not None:        # verified Idle in one transition
            try:
                status = pause_and_verify()
                if not status.get("ok", True):
                    print(f"  env.pause(): not verified Idle: {status}")
                return status
            except Exception as e:
                print(f"  env.pause() failed ({type(e).__name__}: {e})")
                return
        try:                                    # legacy arm without pause_and_verify
            if hasattr(self.robot, "disengage"):
                self.robot.disengage()
            self.robot.stop_velocity()
        except Exception as e:
            print(f"  env.pause() failed ({type(e).__name__}: {e})")

    def resume(self):
        """No-op: the first act_attractor/set_velocity after a pause re-engages
        automatically. Kept for a symmetric API."""

    def close(self):
        """Stop the perception thread the env started (the external camera stays
        owned by the caller -- call perception.close() for full device release),
        stop the attractor servo / velocity stream + reap their control threads,
        then free the MuJoCo state container."""
        if self.perception is not None:
            try:
                self.perception.stop()
            except Exception:
                pass
        if self.robot is not None:
            try:
                if hasattr(self.robot, "disengage"):
                    self.robot.disengage()      # servo off + controller Idle
                self.robot.stop_velocity()      # reap the driver's velocity thread
            except Exception:
                pass
        super().close()

    # --- reset -------------------------------------------------------------
    def _robot_reset(self):
        """Socket-drag each object from where it is to its task-init pose, then
        send the EE to the robot start pose.

        Entity positions (task targets, perceived object poses) are MIRACLE-
        normalized; the robot interface (goto_norm/act/read_ee_norm) works in its
        own RAW normalized convention (no axis swap) -- see _miracle_to_raw. Every
        (x, y) handed to `self.robot.reset()` below is converted; yaw is NOT (it is
        already raw-frame -- perception's yaw comes from the un-swapped arena-mm
        tag edge vector, see perception.py::_objects)."""
        movable = self._movable_entities()
        # Read object positions with the arm OUT of the external camera's view.
        # The arm ends each episode sitting in the arena, so reading here directly
        # would let it occlude objects -- which mislocated a block to a corner on
        # the 2nd reset. _setup() clears the view before the FIRST read; do the
        # same before every subsequent one, then flush a few frames so perception
        # reports a view actually taken after the arm has cleared.
        if self.robot is not None:
            self.robot.park_for_observation()
            self._flush_perception()
        targets = [_miracle_to_raw(*e.get_position(d=2)) for e in movable]
        det = self._object_poses(movable)                     # {e: (x, y, yaw)} MIRACLE-frame
        # current pose carries yaw so socket engagement is yaw-aware; target is (x, y).
        currents = [(*_miracle_to_raw(*det[e][:2]), det[e][2]) if e in det
                    else (targets[i][0], targets[i][1], 0.0)
                    for i, e in enumerate(movable)]

        def read_norm(i):                                     # measured (x, y, yaw), RAW-frame
            d = self._object_poses([movable[i]]).get(movable[i])
            return None if d is None else (*_miracle_to_raw(*d[:2]), d[2])

        robot_start = _miracle_to_raw(*self._robot.get_position(d=2))
        self.robot.reset(block_targets=list(zip(currents, targets)),
                         robot_start=robot_start,
                         read_norm=read_norm if self.perception is not None else None,
                         names=[e.name for e in movable])

    # --- gym-style API -----------------------------------------------------
    def _obs_dict(self):
        qpos, qvel = self.get_qpos_qvel()
        return {
            "observation": self.get_obs(),
            "task_embedding": self.task.embedding,
            "robot_embedding": self._robot.embedding,
            "qpos": qpos,
            "qvel": qvel,
        }

    def _info(self, eval_score):
        return {
            "task": self.task.name,
            "robot": self._robot.robot_type,
            "robot_action_dim": self._robot.action_dim(),
            "eval_score": eval_score,
            "occlusion_tip_proxy": [n for n, t in self._tip_occ_tracks.items()
                                    if t.get("active")],
        }

    def reset(self):
        # A proxy is meaningful only inside one continuous rollout. Reset moves
        # the arm away and physically rearranges objects, invalidating its offset.
        self._tip_occ_tracks.clear()
        self._undetected_warned.clear()
        super().reset()
        # settle_steps=0 -> force kinematics so entities sit at their task-defined
        # init poses (needed to read reset targets before overwriting with real poses).
        mj.mj_forward(self.model, self.data)
        self._setup()
        # Overwrite the rebuilt model's default goal poses with the physically-
        # detected cards (frozen once at _setup's perception.initialize) so scoring
        # matches the real arena. Must run every reset -- super().reset() rebuilds
        # the model back to the task defaults each time.
        self._write_detected_goals()
        if self.robot is not None:
            self._robot_reset()
        if self.perception is not None or self.pose_provider is not None or self.robot is not None:
            self.observe_real()
        eval_score = self.task.score_on_end_of_traj()
        info = self._info(eval_score)
        if self.dense_reward:
            info.update(self.reward_calculator.reset(self.task, eval_score))
        return self._obs_dict(), info

    def step(self, action=None):
        """One control step, followed by a fresh observation and score.

        For ``realrobot``, action is normalized planar velocity ``[vx, vy]`` and
        is held for ``interface.velocity.action_duration_s`` before observing.
        Other robot types retain the absolute arena-target ``[x, y]`` contract.
        Without a robot, action is ignored (replay/observe-only)."""
        self._episode_steps += 1
        control_prev = None
        if self.dense_reward:
            # snapshot pre-action entity poses (from the previous observation)
            # so the RewardCalculator sees the same before/after pair as in sim
            control_prev = self.reward_calculator.begin_step(self.task)
        if action is not None and self.robot is not None:
            # The action's first two values are (x, y) / (vx, vy) in MIRACLE-
            # normalized coords, but the arm interface (act / set_velocity /
            # read_ee_norm) works in the RAW arena convention -- so they MUST go
            # through _miracle_to_raw, exactly as reset() and _write_robot already
            # do. _miracle_to_raw is a pure axis rotation ((x,y)->(y,-x)), correct
            # for a velocity vector too (no translation). Skipping it silently
            # rotates every command 90deg; a random smoke test can't see it, but a
            # trained policy's targets are corrupted. Reject NaN/short actions here
            # rather than let a diverged NaN reach the controller.
            a = np.asarray(action, dtype=float).ravel()
            if a.size < 2 or not np.all(np.isfinite(a[:2])):
                raise ValueError(
                    f"step() action must have >=2 finite values; got {action!r}")
            if getattr(self._robot, "robot_type", None) == 'realrobot':
                regime = getattr(self.robot, "control_regime", "velocity")
                if regime == "attractor":
                    # ATTRACTOR control (production): [dx, dy] normalized DELTA
                    # on a persistent position target; the servo (in the robot
                    # server for kind franky_server) chases it smoothly and
                    # holds at it. Union of the other two regimes: velocity-
                    # smooth motion, position-decisive exploration, and the
                    # arm goes Idle between rollouts via pause().
                    self.robot.act_attractor(_miracle_to_raw(a[0], a[1]))
                    hold_s = max(0.0, float(getattr(
                        self.robot, "attractor_action_duration_s", 0.25)))
                elif regime == "position":
                    # [x, y] absolute normalized target, blocking move.
                    self.robot.act(_miracle_to_raw(a[0], a[1]))
                    hold_s = 0.0
                else:
                    # VELOCITY control: [vx, vy] normalized. Smooth, camera-
                    # timing-independent streaming (the driver keeps the arm
                    # moving between steps); calibration bias cancels since
                    # velocity is rotation-only.
                    self.robot.set_velocity(*_miracle_to_raw(a[0], a[1]))
                    hold_s = max(0.0, float(self.robot.velocity_action_duration_s))
                # The action commands are deliberately non-blocking. Without a
                # defined hold interval, a fast no-camera loop can overwrite all
                # actions and close the controller before its servo/stream
                # thread advances once.
                if hold_s:
                    time.sleep(hold_s)
            else:
                # POSITION control: [x, y] absolute normalized target.
                self.robot.act(_miracle_to_raw(a[0], a[1]))
        self.observe_real()
        eval_score = self.task.score_on_end_of_traj()
        truncated = self._episode_steps >= self.max_episode_steps
        reward = eval_score
        info = self._info(eval_score)
        if self.dense_reward:
            reward, reward_info = self.reward_calculator.step(
                self.task, eval_score, control_prev)
            info.update(reward_info)
        return self._obs_dict(), reward, False, truncated, info
