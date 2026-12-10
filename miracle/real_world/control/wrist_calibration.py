#!/usr/bin/env python3
"""Automated arena<->robot calibration from a wrist camera + the border tags.

Method (robot-world / eye-in-hand hand-eye, the AX=ZB form):
  The robot moves the wrist camera (e.g. a ZED, left rectified RGB) to several
  poses that view the four arena-CORNER ArUco tags. At each pose:
    * solvePnP on the corner tags (their arena-mm positions are known) gives
      T_cam<-arena  (the arena/"world" target seen by the eye-in-hand);
    * Franka FK gives T_base<-flange.
  cv2.calibrateRobotWorldHandEye then solves, in ONE shot, BOTH:
    * Z = T_base<-arena   -> the arena<->robot (task->robot) transform we want;
    * X = T_flange<-cam    -> the wrist-camera mount (no separate extrinsic step).

So there is NO mechanical alignment and NO touch-the-grid: the only manual step
is the one-time wrist-camera intrinsics (you already have them). Everything else
is automated -- the robot moves itself, detects, and solves.

The wrist camera is used only for calibration / initialization. Live object
tracking uses the external overhead camera; the robot EE comes from FK (always
available, the ground truth when the external view is occluded).

Verified offline by selftest_wrist_calib.py (synthetic recovery).
"""
from __future__ import annotations

import cv2
import numpy as np

from .base_arm_control import Calib


# ---------------------------------------------------------------------------
# 4x4 transform helpers
# ---------------------------------------------------------------------------
def rt_to_T(R, t):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(t, float).ravel()
    return M


def T_inv(M):
    R = M[:3, :3]
    return rt_to_T(R.T, -R.T @ M[:3, 3])


def quat_xyzw_to_R(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def ee_pose_to_T(xyz, quat_xyzw):
    return rt_to_T(quat_xyzw_to_R(quat_xyzw), xyz)


# ---------------------------------------------------------------------------
# Corner-tag board (known 3D) + per-image arena pose via solvePnP
# ---------------------------------------------------------------------------
def build_corner_board(markers_cfg, tag_mm, dict_name):
    """ArUco Board of the 4 arena-corner tags at their known arena positions.

    Tags lie flat (z=0) at physical_xy_mm, axis-aligned (same up-direction), in
    METRES. Corner order matches cv2 detection (TL, TR, BR, BL).
    """
    refs = markers_cfg.get("reference_markers") or markers_cfg["arena_corners"]
    h = (tag_mm / 1000.0) / 2.0
    obj_points, ids, obj_by_id = [], [], {}
    for r in refs:
        cx, cy = (v / 1000.0 for v in r["physical_xy_mm"])
        pts = np.array([
            [cx - h, cy + h, 0], [cx + h, cy + h, 0],
            [cx + h, cy - h, 0], [cx - h, cy - h, 0]], dtype=np.float32)
        obj_points.append(pts)
        ids.append(r["id"])
        obj_by_id[int(r["id"])] = pts        # for per-tag reprojection diagnostics
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    ids = np.array(ids, dtype=np.int32)
    try:
        board = cv2.aruco.Board(obj_points, dictionary, ids)
    except Exception:                        # OpenCV < 4.7 API
        board = cv2.aruco.Board_create(obj_points, dictionary, ids)
    return board, dictionary, obj_by_id


def _single_tag_pose(corners, tid, obj_by_id, K, dist):
    """T_cam<-arena from ONE corner tag's own 4 corners (cv2.SOLVEPNP_IPPE_SQUARE),
    or None. A flat single tag has a 2-solution ambiguity (near fronto-parallel
    views especially); solvePnPGeneric returns both and we keep the one with
    lower reprojection error. Used only as a fallback when a single view doesn't
    have 2+ tags -- e.g. the FAR side of the arena, where the wrist camera's FOV
    at a natural viewing distance often frames just one corner. Multi-tag board
    poses (more points, no ambiguity) are always preferred when available."""
    op = obj_by_id.get(tid) if obj_by_id else None
    if op is None:
        return None
    img_pts = corners.reshape(4, 2).astype(np.float64)
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        op.astype(np.float64), img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or not rvecs:
        return None
    best = int(np.argmin(np.asarray(errs).ravel()))
    return rvecs[best], tvecs[best], img_pts


def detect_arena_pose(image, K, dist, board, dictionary, obj_by_id=None):
    """T_cam<-arena (4x4) from one wrist image, or None if no usable corner tag.
    With `obj_by_id`, also return {tag_id: mean reprojection error px} -- a corner
    tag glued rotated fits the shared board pose poorly, so its error is an
    outlier.

    >=2 corner tags: solved via the shared board (more points -> more accurate,
    no pose ambiguity) -- unchanged from before. EXACTLY ONE tag: falls back to
    _single_tag_pose instead of failing. Without this, any view that only frames
    one corner is silently DROPPED, and since the wrist camera's FOV at a normal
    viewing distance usually frames just one tag on the FAR side of the arena,
    those views (and that whole side's geometry) end up under-represented in the
    collected views -- the "problem in the far part" pattern."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if hasattr(cv2.aruco, "ArucoDetector"):
        det = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        corners, ids, _ = det.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    fail = (None, {}) if obj_by_id is not None else None
    if ids is None:
        return fail
    ids_flat = ids.flatten()

    if len(ids_flat) == 1:
        got = _single_tag_pose(corners[0], int(ids_flat[0]), obj_by_id, K, dist)
        if got is None:
            return fail
        rvec, tvec, img_pts = got
        T = rt_to_T(cv2.Rodrigues(rvec)[0], tvec.ravel())
        if obj_by_id is None:
            return T
        op = obj_by_id[int(ids_flat[0])]
        proj, _ = cv2.projectPoints(op, rvec, tvec, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
        return T, {int(ids_flat[0]): err}

    if len(ids_flat) < 2:
        return fail
    objp, imgp = board.matchImagePoints(corners, ids)
    if objp is None or len(objp) < 6:
        return fail
    ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return fail
    T = rt_to_T(cv2.Rodrigues(rvec)[0], tvec.ravel())   # T_cam<-arena (world2cam)
    if obj_by_id is None:
        return T
    per = {}
    for c, tid in zip(corners, ids_flat):
        op = obj_by_id.get(int(tid))
        if op is None:
            continue
        proj, _ = cv2.projectPoints(op, rvec, tvec, K, dist)
        per[int(tid)] = float(np.mean(np.linalg.norm(
            proj.reshape(-1, 2) - c.reshape(-1, 2), axis=1)))
    return T, per


def _report_tag_errors(tag_errs):
    """Print per-tag mean reprojection error across all poses and NAME any tag whose
    error is a robust outlier -- the signature of a rotated/misplaced corner tag,
    otherwise hidden inside the aggregate RMS. Returns the flagged tag ids."""
    means = {t: float(np.mean(e)) for t, e in tag_errs.items() if e}
    if not means:
        return []
    vals = np.array(list(means.values()))
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-9
    flagged = []
    print("wrist-cal per-tag reprojection error (px):")
    for t in sorted(means):
        z = (means[t] - med) / (1.4826 * mad)     # robust z-score
        bad = z > 3.5 and means[t] > 2.0          # outlier AND absolutely large
        if bad:
            flagged.append(t)
        print(f"  tag {t}: {means[t]:.2f} px" +
              ("   <-- OUTLIER: check tag {} is glued flat + axis-aligned".format(t) if bad else ""))
    return flagged


# ---------------------------------------------------------------------------
# Robot-world hand-eye solve
# ---------------------------------------------------------------------------
def solve_arena_base(cam_T_arena_list, base_T_flange_list):
    """Solve T_base<-arena and T_flange<-cam from per-pose observations.

    cam_T_arena_list[i]   = T_cam<-arena (solvePnP, world2cam)
    base_T_flange_list[i] = T_base<-flange (FK)
    Returns (base_T_arena 4x4, flange_T_cam 4x4, rms_mm).
    """
    Rw2c = [M[:3, :3] for M in cam_T_arena_list]
    tw2c = [M[:3, 3] for M in cam_T_arena_list]
    # base2gripper expected by OpenCV = T_gripper<-base = inv(FK)
    g2b = [T_inv(M) for M in base_T_flange_list]
    Rb2g = [M[:3, :3] for M in g2b]
    tb2g = [M[:3, 3] for M in g2b]
    R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(Rw2c, tw2c, Rb2g, tb2g)
    arena_T_base = rt_to_T(R_b2w, t_b2w)     # base2world = T_world<-base = T_arena<-base
    base_T_arena = T_inv(arena_T_base)
    flange_T_cam = T_inv(rt_to_T(R_g2c, t_g2c))   # gripper2cam = T_cam<-flange

    # residual: base_T_arena should be consistent across poses
    ests = [base_T_flange_list[i] @ flange_T_cam @ cam_T_arena_list[i]
            for i in range(len(cam_T_arena_list))]
    origins = np.array([E[:3, 3] for E in ests])
    rms_mm = float(np.sqrt(np.mean(np.sum((origins - origins.mean(0)) ** 2, 1)))) * 1000.0
    return base_T_arena, flange_T_cam, rms_mm


def to_arena_robot_calibration(base_T_arena, push_z_m, hover_z_m):
    """Project the 6-DoF base_T_arena to the planar arena<->robot calibration."""
    R = base_T_arena[:3, :3]
    yaw = np.arctan2(R[1, 0], R[0, 0])
    R2 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    t2 = base_T_arena[:2, 3]
    return Calib(R2, t2, push_z_m, hover_z_m,
                 table_z=float(base_T_arena[2, 3]))   # arena plane height in base


# ---------------------------------------------------------------------------
# Automated orchestrator
# ---------------------------------------------------------------------------
def _wrist_intrinsics(wrist_cam, override):
    """(K 3x3, dist) from an intrinsics override or the camera. The wrist camera is
    a perception.BaseCamera (intrinsics() -> {"K", "dist"} dict), so ANY camera type
    can be the wrist camera -- the same abstraction as the external one."""
    intr = override if override is not None else wrist_cam.intrinsics()
    if intr is None:
        raise RuntimeError(
            "wrist camera has no intrinsics(): pass intrinsics={'K':.., 'dist':..} "
            "or use a ZED/RealSense BaseCamera that self-reports them")
    K = np.asarray(intr["K"], float).reshape(3, 3)
    dist = np.asarray(intr.get("dist") if intr.get("dist") is not None else np.zeros(5),
                      float).ravel()
    return K, dist


def run_wrist_calibration(robot_itf, wrist_cam, markers_cfg, view_poses,
                          tag_mm=35.0, dict_name="DICT_5X5_100",
                          push_z_m=0.03, hover_z_m=0.08, settle=0.4, intrinsics=None):
    """Move the robot through `view_poses` (Cartesian, base frame), capture the
    wrist image + FK at each, and solve the arena<->robot calibration.

    `robot_itf` is an arm backend (move_cartesian + get_ee_pose); `wrist_cam` is a
    perception.BaseCamera (grab() + intrinsics() dict) -- so the wrist and external
    cameras use the ONE camera abstraction and may be different types. `view_poses`
    is a list of (xyz_m, quat_xyzw) where the wrist camera can see the corner tags.
    `intrinsics` overrides the camera's (e.g. a USB wrist cam with a known K).
    Returns (Calib, flange_T_cam, rms_mm). Does NOT close the camera (the caller
    owns its lifecycle)."""
    import time
    K, dist = _wrist_intrinsics(wrist_cam, intrinsics)
    board, dictionary, obj_by_id = build_corner_board(markers_cfg, tag_mm, dict_name)
    cam_T_arena, base_T_flange, tag_errs = [], [], {}
    for (xyz, quat) in view_poses:
        robot_itf.move_cartesian(xyz, quat)
        time.sleep(settle)
        img = wrist_cam.grab()
        Tca, per = detect_arena_pose(img, K, dist, board, dictionary, obj_by_id)
        if Tca is None:
            continue
        exyz, equat = robot_itf.get_ee_pose()
        cam_T_arena.append(Tca)
        base_T_flange.append(ee_pose_to_T(exyz, equat))
        for tid, e in per.items():
            tag_errs.setdefault(tid, []).append(e)
    if len(cam_T_arena) < 3:
        raise RuntimeError(f"only {len(cam_T_arena)} usable views; need >=3 with "
                           "the corner tags visible and varied orientation")
    _report_tag_errors(tag_errs)             # names a rotated corner tag by id
    base_T_arena, flange_T_cam, rms = solve_arena_base(cam_T_arena, base_T_flange)
    calib = to_arena_robot_calibration(base_T_arena, push_z_m, hover_z_m)
    calib.flange_T_cam = flange_T_cam        # persisted with the calib (reset refine)
    return calib, flange_T_cam, rms


# ---------------------------------------------------------------------------
# Runtime wrist-camera measurements (reset refinement + drift check)
# ---------------------------------------------------------------------------
class WristRefine:
    """Wrist-camera measurements DURING a session (BaseArmInterface.attach_wrist):
    object tags / the corner board located as FK @ flange_T_cam @ solvePnP, i.e.
    in the BASE frame -- base_T_arena never enters, so commanding the result back
    through the arena<->robot calibration cancels its bias at the contact point."""

    def __init__(self, camera, markers_cfg, intrinsics=None, yaw_offset_by_id=None):
        self.cam = camera
        self.K, self.dist = _wrist_intrinsics(camera, intrinsics)
        tag_mm = float(markers_cfg["aruco"]["marker_size_mm"])
        self.board, self.dictionary, self.obj_by_id = build_corner_board(
            markers_cfg, tag_mm, markers_cfg["aruco"]["dictionary"])
        lo, hi = markers_cfg["id_ranges"]["objects"]
        self.obj_ids = set(range(int(lo), int(hi) + 1))
        # OBJECT tags are a DIFFERENT (smaller) size than the corner tags: they are
        # printed to fit the object's marker recess. objects_in_base does a full
        # solvePnP on an object tag, so tag_pts MUST use the object size -- feeding
        # it the 35 mm corner size for a 20 mm tag makes solvePnP report the tag
        # 35/20 = 1.75x too far, a fixed ~90 mm systematic error in the located position.
        obj_tag_mm = float(markers_cfg["aruco"].get("object_marker_size_mm", tag_mm))
        h = obj_tag_mm / 1000.0 / 2.0                 # cv2 corner order TL,TR,BR,BL
        self.tag_pts = np.array([[-h, h, 0], [h, h, 0],
                                 [h, -h, 0], [-h, -h, 0]], np.float32)
        self.yaw_off = {int(k): float(np.radians(v))  # tag id -> glue offset (rad)
                        for k, v in (yaw_offset_by_id or {}).items()}

    def _detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if hasattr(cv2.aruco, "ArucoDetector"):
            det = cv2.aruco.ArucoDetector(self.dictionary, cv2.aruco.DetectorParameters())
            return det.detectMarkers(gray)[:2]
        return cv2.aruco.detectMarkers(gray, self.dictionary)[:2]

    def arena_in_base(self, base_T_flange, flange_T_cam, min_tags=2):
        """T_base<-arena from a wrist view of >=min_tags corner tags (None if
        fewer are visible) -- the drift check compares this against the SAVED
        calibration. Deliberately requires >=2 tags (the shared-board solve,
        more points, no ambiguity) rather than accepting detect_arena_pose's
        single-tag fallback: a lone square tag has a genuine 2-solution PnP
        ambiguity (see _single_tag_pose) that can silently under- or
        over-report drift -- fine for calibration collection (more views just
        get discarded if wrong), but not for a single reading this check trusts
        outright. Passing obj_by_id makes detect_arena_pose also report a
        per-tag count via the returned dict, which is how many tags actually
        contributed is checked here."""
        T, per = detect_arena_pose(self.cam.grab(), self.K, self.dist,
                                   self.board, self.dictionary, self.obj_by_id)
        if T is None or len(per) < min_tags:
            return None
        return base_T_flange @ flange_T_cam @ T

    def objects_in_base(self, base_T_flange, flange_T_cam):
        """[(tag_id, T_base<-tag)] for every visible OBJECT tag (IPPE-square PnP)."""
        corners, ids = self._detect(self.cam.grab())
        out = []
        for c, tid in zip(corners, [] if ids is None else ids.flatten()):
            if int(tid) not in self.obj_ids:
                continue
            ok, rvec, tvec = cv2.solvePnP(self.tag_pts, c.reshape(4, 2), self.K,
                                          self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                out.append((int(tid), base_T_flange @ flange_T_cam
                            @ rt_to_T(cv2.Rodrigues(rvec)[0], tvec.ravel())))
        return out