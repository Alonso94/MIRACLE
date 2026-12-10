"""Camera -> MIRACLE state for the real arena (self-contained).

Opens a camera stream (USB index, ZED, or RealSense), calibrates
every frame against the four arena corner tags, and streams MIRACLE observations
on a background thread. Goals are static, so they are frozen at calibration (a
movable object may later occlude a goal tag); objects are read from every frame.

Two mountings are supported, and the SAME corner-tag calibration serves both --
the camera's pose is recovered from the tags, never measured or entered:

  * WRIST camera (on the flange, looking down): the robot pose is read from where
    the camera looks on the arena, shifted by a fixed (x, y) `camera_ee_offset_mm`.
  * EXTERNAL camera (bolted wherever there's a fixing point -- e.g. in front of
    the robot looking obliquely into the arena): give its intrinsics (K, dist)
    and object poses are made parallax-correct via a full-pose (solvePnP)
    back-projection to each tag's height (see _PoseProj). With a robot attached
    the env takes the robot pose from FK, so the external camera only supplies
    object poses -- its placement is unconstrained.

Without intrinsics the calibration is a z=0 homography (exact for a top-down
camera; a raised object tag under an oblique view keeps a small parallax).
"""
from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml

from miracle.utils.semantic_embedding import SemanticEmbedding
from .base_camera import open_camera

FIXED_Z = 0.05
QPOS_DIM = 30
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def _load_configs(cfg):
    def path(k, name):
        return cfg.get(k) or os.path.join(CONFIG_DIR, name)
    read = lambda p: yaml.safe_load(open(p))
    return (read(path("arena_config", "arena_55cm.yaml")),
            read(path("markers_config", "markers.yaml")),
            read(path("entities_config", "entities.yaml")))


def _detector(dict_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.adaptiveThreshWinSizeMax = 43
    p.minMarkerPerimeterRate = 0.01
    return cv2.aruco.ArucoDetector(d, p)


def _detect(detector, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for c, i in zip(corners, ids.flatten())}


def _homography(dets, markers):
    refs = markers.get("reference_markers") or markers["arena_corners"]
    src = [dets[r["id"]].mean(0) for r in refs if r["id"] in dets]
    dst = [r["physical_xy_mm"] for r in refs if r["id"] in dets]
    if len(src) < 3:
        raise RuntimeError(f"need >=3 corner tags, found {len(src)}")
    if len(src) == 3:
        # One corner occluded: an affine fit (6 DOF, exact for 3 non-collinear
        # points) instead of a full projective homography (needs 4). Fine for a
        # near-top-down camera; extend to a 3x3 so _project's perspectiveTransform
        # still applies.
        A = cv2.getAffineTransform(np.float32(src), np.float32(dst))
        return np.vstack([A, [0.0, 0.0, 1.0]])
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst))
    return H


def _project(H, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def _to_miracle(px_mm, py_mm, half):     # position swap+flip (see arena_55cm.yaml)
    return -py_mm / half, px_mm / half


# --- image -> arena projection --------------------------------------------
# Both calibrations auto-fit from the 4 arena-corner tags EVERY frame, so an
# externally-mounted camera works wherever it happens to be bolted as long as it
# sees the four tags -- its pose never has to be measured or entered.
#   * _PlaneProj -- a homography onto the board plane (z=0). Exact for anything
#     lying ON the board (corner/goal cards); an object's raised top tag
#     (z ~ object_height) is projected as if flat, so a low/oblique view
#     mislocates it by the tag-height parallax (worse the more front-on the view).
#   * _PoseProj  -- solvePnP recovers the FULL camera pose from the same tags,
#     then each tag is back-projected onto ITS OWN height plane, removing that
#     parallax. Needs the camera intrinsics (K, dist); used when they are known,
#     otherwise we fall back to _PlaneProj.
def _solvepnp(dets, markers, K, dist):
    """Camera pose from the z=0 corner tags: (R arena->cam, C camera centre in
    arena mm)."""
    refs = markers.get("reference_markers") or markers["arena_corners"]
    obj = np.float32([[r["physical_xy_mm"][0], r["physical_xy_mm"][1], 0.0]
                      for r in refs if r["id"] in dets])
    img = np.float32([dets[r["id"]].mean(0) for r in refs if r["id"] in dets])
    if len(obj) < 4:
        raise RuntimeError(f"need >=4 corner tags, found {len(obj)}")
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed on the corner tags")
    R = cv2.Rodrigues(rvec)[0]
    return R, (-R.T @ tvec).ravel()


def _ray_to_plane(pts, R, C, K, dist, z):
    """Back-project image points onto the arena z=`z` mm plane: the camera ray from
    C through each undistorted pixel, intersected with the plane."""
    und = cv2.undistortPoints(np.float32(pts).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    out = np.empty((len(und), 2))
    for k, (u, v) in enumerate(und):
        d = R.T @ np.array([u, v, 1.0])              # ray direction, arena frame
        out[k] = (C + (z - C[2]) / d[2] * d)[:2]     # intersect the z-plane
    return out


class _PlaneProj:
    """Homography image -> arena z=0 mm (any camera pose; tag height ignored)."""

    def __init__(self, dets, markers):
        self.H = _homography(dets, markers)

    def at(self, pts, z=0.0):
        return _project(self.H, pts)


class _PoseProj:
    """solvePnP pose -> back-project each tag to its own height plane (parallax-
    correct for oblique/front cameras). Needs intrinsics (K, dist)."""

    def __init__(self, dets, markers, K, dist):
        self.R, self.C, self.K, self.dist = *_solvepnp(dets, markers, K, dist), K, dist

    def at(self, pts, z=0.0):
        return _ray_to_plane(pts, self.R, self.C, self.K, self.dist, z)


@dataclass
class Entity:
    name: str
    xy: tuple                # MIRACLE normalized (x, y)
    yaw: float               # world yaw
    size: tuple              # (h, w) normalized
    key: str                 # semantic key ('square_red', 'goal_green', 'robot')
    meta: dict = field(default_factory=dict)

    def vector(self, semantics=True):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        v = [self.xy[0], self.xy[1], FIXED_Z, c, -s, 0, s, c, 0, 0, 0, 1,
             self.size[0], self.size[1]]
        if semantics:
            v = np.concatenate([v, SemanticEmbedding.get_embedding(self.key)])
        return np.round(v, 3)


def goal_reference_from_task(task_cls, robot_type="continuous", max_episode_steps=10, **kw):
    """Sim goal regions as reference dicts {name, color, xy, hw} -- the exact
    simulator names/sizes; detected goals are matched to these by colour+nearest."""
    import mujoco as mj
    from miracle.base_env import BaseEnv
    env = BaseEnv(settle_steps=0)
    env.register_task(task_cls(max_episode_steps=max_episode_steps, **kw), robot_type)
    env.reset(); mj.mj_forward(env.model, env.data)
    refs = [{"name": e.name, "color": e.colour_name,
             "xy": tuple(np.round(e.get_position(d=2), 3)),
             "hw": (round(e.scale_size_to_normalized(e.h), 4),
                    round(e.scale_size_to_normalized(e.w), 4))}
            for e in env._entities if "goal" in e.name]
    env.close()
    return refs


def camera_ee_offset_mm(camera, mount, handle="down"):
    """Horizontal camera -> pin (EE) offset [dx, dy] mm, computed from the camera-
    holder CAD (`mount` = the camera_mount config in arena_55cm.yaml). All three
    cameras look straight down; perception subtracts this to get the pin pose.
    `camera` in {'zed_x_mini', 'realsense', 'zed2'}; `handle` in {'down', 'tilt'}.
    The ZED-X-Mini / RealSense sit at the pad centre (`offset_mm` out); the ZED 2
    sits on the inner perpendicular tab. Returned along the arm (+x) -- rotate it to
    the arena frame for your mount orientation / observe yaw."""
    off = mount["offset_mm"]; pr = mount["pad_radial_mm"]; t = mount["plate_thickness_mm"]
    narrow = mount["zed_hole_dy_mm"]; bc = mount.get("body_clearance_mm", 8.0)
    cx = off if handle == "down" else 15.0 + pr / 2.0            # ZED-X / RealSense pad centre
    local = (cx - narrow / 2.0 - bc - 2.0 - t / 2.0) if camera == "zed2" else cx
    dist = local if handle == "down" else \
        mount["fold_mm"] + local * math.cos(math.radians(mount["tilt_deg"]))
    return [round(dist, 1), 0.0]


class Perception:
    """Camera-driven MIRACLE state; runs on a background thread for the env."""

    def __init__(self, source=0, cfg=None, goal_reference=None, stereo=False,
                 interactive=True):
        cfg = cfg or {}
        self._stereo = stereo    # fuse both stereo views to see markers past the pin
        self._interactive = interactive   # False -> initialize() skips the operator prompt
        self._arena, self._markers, self._entities = _load_configs(cfg)
        self._detector = _detector(self._markers["aruco"]["dictionary"])
        self._obj = {o["marker_id"]: o for o in self._entities["objects"]}
        self._goal = {g["id"]: g for g in (self._markers.get("goal_region_markers") or [])}
        # per-card region size (mm), keyed by the SAME marker_id as self._goal --
        # one entry per physical card, so two same-colour cards can differ in size.
        self._goal_size = {g["marker_id"]: g["nominal_size_mm"]
                           for g in (self._entities.get("goal_regions") or [])}
        self._half = float(self._arena["half_size_mm"])
        # horizontal camera -> pin (EE) offset in arena mm, [dx, dy]. The camera
        # looks straight down, so the image centre projects to its nadir on the
        # board and pin_xy = nadir_xy - offset. If a `camera` type + `camera_mount`
        # dims are given, the offset is SCRIPTED from the holder CAD; otherwise take
        # the explicit `camera_ee_offset_mm` (see configs/robot.yaml).
        mount = cfg.get("camera_mount") or (self._arena.get("camera_mount")
                                            if isinstance(self._arena, dict) else None)
        if cfg.get("camera") and mount:
            self._offset = np.asarray(camera_ee_offset_mm(
                cfg["camera"], mount, cfg.get("handle", "down")), float)
        else:
            self._offset = np.asarray(cfg.get("camera_ee_offset_mm", (0.0, 0.0)), float)
        self._robot_name = cfg.get("robot_name", "robot")
        self._semantics = cfg.get("add_semantics", True)
        self._robot_emb = SemanticEmbedding.get_robot_embed(cfg.get("robot_type", "continuous"))
        self._reference = goal_reference
        self.camera = open_camera(source)     # a BaseCamera (a callable/spec is adapted)
        # Pose-based (parallax-correct) calibration for an external/oblique camera:
        # needs intrinsics -- explicit cfg["intrinsics"] {"K": 3x3, "dist": [...]}
        # or, if the backend knows them (ZED/RealSense), camera.intrinsics(). Without
        # them we fall back to the z=0 homography (fine for a top-down camera).
        arena = self._arena if isinstance(self._arena, dict) else {}
        intr = cfg.get("intrinsics")
        if intr is None:
            try:
                intr = self.camera.intrinsics()
            except Exception:
                intr = None
        if intr:
            self._K = np.asarray(intr["K"], float).reshape(3, 3)
            self._dist = np.asarray(intr.get("dist") if intr.get("dist") is not None
                                    else np.zeros(5), float).ravel()
        else:
            self._K = self._dist = None
        # height (mm) of an object's top tag above the board (recessed into the top)
        self._obj_h = float(arena.get("object_height_mm", 0.0)) \
            - float(arena.get("object_top_recess_depth_mm", 0.0))
        self.goals = []
        self._latest = None
        self._lock = threading.Lock()
        self._thread = None
        self._running = False

    def initialize(self):
        if self._interactive:
            input("Place the goals (no objects) and press Enter to calibrate...")
        dets = _detect(self._detector, self.grab())
        proj = self._make_proj(dets)                  # goal cards lie on the board (z=0)
        detected = [{"color": self._goal[i]["color_name"],
                     "xy": tuple(np.round(_to_miracle(*proj.at([c.mean(0)])[0], self._half), 3)),
                     "size_mm": self._goal_size.get(i, 0.0)}
                    for i, c in dets.items() if i in self._goal]
        self.goals = self._match(detected) if self._reference else self._index(detected)
        print(f"calibrated: {len(self.goals)} goals ({', '.join(g.name for g in self.goals)})")

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():        # verify it exited, don't just wait
                print("  WARNING: perception thread did not exit within 1s")
        self._thread = None

    def close(self):
        """Stop the background thread and release the camera device (so a same-type
        camera -- e.g. the wrist unit -- can be opened afterwards)."""
        self.stop()
        close = getattr(self.camera, "close", None)
        if close:
            close()

    def observe(self, timeout=5.0, frame=None):
        """({name: Entity}, observation dict). Returns the latest frame's state.
        Pass `frame` to build the state from an image you already grabbed."""
        if frame is not None:
            return self._build(frame)
        if self._thread is None:
            return self._build(self._grab())
        deadline = time.time() + timeout
        while True:
            with self._lock:
                if self._latest is not None:
                    return self._latest
            if time.time() > deadline:
                raise RuntimeError("no frame available yet")
            time.sleep(0.005)

    def _loop(self):
        while self._running:
            try:
                out = self._build(self._grab())
            except RuntimeError:
                continue
            with self._lock:
                self._latest = out

    def grab(self):
        """A single BGR frame from the camera (public: show/annotate then pass the
        same frame to observe(frame=...))."""
        return self.camera.grab()

    def _grab(self):
        """A single BGR frame, or (left, right) when stereo anti-occlusion is on and
        the camera supports it."""
        if self._stereo:
            pair = self.camera.stereo()
            if pair is not None:
                return pair
        return self.camera.grab()

    def _make_proj(self, dets):
        """Per-frame image->arena calibration from the corner tags: pose-based
        (parallax-correct) when intrinsics are known, else a z=0 homography."""
        if self._K is not None:
            return _PoseProj(dets, self._markers, self._K, self._dist)
        return _PlaneProj(dets, self._markers)

    def _detect_proj(self, frame):
        dets = _detect(self._detector, frame)
        return dets, self._make_proj(dets)

    def _try_view(self, frame):
        """(dets, proj, shape) for one image, or None if that lens can't self-
        calibrate from the corner tags this frame. Letting one view fail instead
        of raising is what keeps the *other* lens usable -- the whole point of the
        stereo pair is that a corner (or object) lost in one view survives in the
        other."""
        try:
            dets, proj = self._detect_proj(frame)
        except RuntimeError:
            return None
        return dets, proj, frame.shape

    def _merge_objects(self, views):
        """Union object detections across the stereo views by marker name; a marker
        the pin occludes in one view is recovered from the other (left view wins)."""
        merged = {}
        for dets, proj, _ in views:
            for e in self._objects(dets, proj):
                merged.setdefault(e.name, e)
        return list(merged.values())

    def _build(self, frame):
        if isinstance(frame, (tuple, list)):        # stereo pair -> anti-occlusion
            views = [v for v in map(self._try_view, frame) if v is not None]
            if not views:
                raise RuntimeError("no stereo view could calibrate from the corner tags")
            objs, (_, proj, shape) = self._merge_objects(views), views[0]
        else:
            dets, proj = self._detect_proj(frame)
            objs, shape = self._objects(dets, proj), frame.shape
        ents = list(self.goals) + objs + [self._robot(proj, shape)]
        obs = {
            "observation": np.stack([e.vector(self._semantics) for e in ents]),
            "entity_names": [e.name for e in ents],
            "task_embedding": np.zeros(8),
            "robot_embedding": self._robot_emb,
            "qpos": np.zeros(QPOS_DIM), "qvel": np.zeros(QPOS_DIM),
        }
        return {e.name: e for e in ents}, obs

    def _objects(self, dets, proj):
        out = []
        for i, c in dets.items():
            m = self._obj.get(i)
            if m is None:
                continue
            phys = proj.at(c, z=self._obj_h)          # tag sits on the object top
            centre, edge = phys.mean(0), phys[1] - phys[0]
            x, y = _to_miracle(centre[0], centre[1], self._half)
            r = round((m["nominal_size_mm"] / 2.0) / self._half, 4)
            # tag TL->TR edge minus the per-object glue offset -> yaw of the object's
            # socket axis (see marker_yaw_offset_deg in entities.yaml; 0 if glued true).
            yaw = math.atan2(edge[1], edge[0]) - math.radians(m.get("marker_yaw_offset_deg", 0.0))
            out.append(Entity(m["entity_name"], (round(x, 3), round(y, 3)),
                              yaw, (r, r), m.get("semantic_key", ""), {"is_object": True}))
        return out

    def _robot(self, proj, shape):
        # WRIST camera: image centre -> camera nadir on the board (straight-down
        # ZED); the pin is `offset` away along the arm -> subtract the full 2-D
        # offset. (An EXTERNAL camera has no such relation -- with a robot attached
        # the env uses FK, so this field is ignored there.)
        centre = proj.at([[shape[1] / 2.0, shape[0] / 2.0]])[0]
        px, py = centre[0] - self._offset[0], centre[1] - self._offset[1]
        x, y = _to_miracle(px, py, self._half)
        return Entity(self._robot_name, (round(x, 3), round(y, 3)), 0.0, (0.2, 0.2),
                      "robot", {"is_robot": True})

    def _index(self, detected):
        counts, goals = {}, []
        for d in sorted(detected, key=lambda x: x["color"]):
            i = counts.get(d["color"], 0); counts[d["color"]] = i + 1
            r = round((d["size_mm"] / 2.0) / self._half, 4)
            goals.append(Entity(f"goal_{d['color']}_{i}", d["xy"], 0.0, (r, r),
                                f"goal_{d['color']}", {"is_goal": True}))
        return goals

    def _match(self, detected):
        remaining, goals = list(detected), []
        for ref in self._reference:
            cands = [d for d in remaining if d["color"] == ref["color"]]
            if not cands:
                continue
            best = min(cands, key=lambda d: (d["xy"][0] - ref["xy"][0]) ** 2
                                            + (d["xy"][1] - ref["xy"][1]) ** 2)
            remaining.remove(best)
            goals.append(Entity(ref["name"], best["xy"], 0.0, tuple(ref["hw"]),
                                f"goal_{ref['color']}", {"is_goal": True}))
        return goals


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Stream MIRACLE state from a camera.")
    ap.add_argument("--source", default="0", help="USB index, 'zed', or 'realsense'")
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source

    p = Perception(src)
    p.initialize()
    input("Place the objects and press Enter to stream (Ctrl-C to stop)...")
    p.start()
    while True:
        state, _ = p.observe()
        print({n: e.xy for n, e in state.items()})
        time.sleep(0.1)


if __name__ == "__main__":
    main()
