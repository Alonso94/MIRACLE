#!/usr/bin/env python3
"""One-command rig calibration at session start: wrist hand-eye + external check.

Reference rig: Franka + RealSense wrist camera (on the tilt handle) + external
ZED 2. Both cameras key off the SAME four corner tags (shared arena frame), so
no camera-to-camera extrinsic is ever needed. One run of this script produces
everything an experiment needs:

  1. EXTERNAL camera AIMING: opens an annotated preview first (both views when
     stereo is enabled), so the fixed camera can be positioned and focused before
     any calibration is recorded. It is then closed while wrist calibration runs.
     Use --no-preview for a headless run.
  2. WRIST hand-eye (arena<->robot): the wrist camera views the corner tags from
     several poses and cv2.calibrateRobotWorldHandEye solves the arena<->robot
     transform AND the camera mount in one shot. The result is saved to the
     config's calibration.file and reused by every later run.
     View poses come from calibration.view_poses in the robot config; if that
     list is empty it is HUMAN-GUIDED with a LIVE camera preview: the operator
     moves the wrist by hand under gravity-comp FREEDRIVE (or with the KEYBOARD
     jog if freedrive can't be started), presses 'c' to collect a view whenever
     2-3 corner tags are in frame, then ENTER to solve (see guided_collection).
     Vary the wrist ANGLE between views -- the hand-eye needs rotation about more
     than one axis. No single view must see all four tags. Run with --jog to skip
     freedrive and use the keyboard.
  3. EXTERNAL camera VALIDATION: after the wrist solve and arm parking, reopens
     the now-fixed external camera, verifies the four corner tags, reports whether
     the parallax-correct (solvePnP) path is active, freezes the goal cards,
     streams a few frames, and lists the detected goals/objects.

Usage (from the MIRACLE repo):

    python scripts/real_world/calibrate_rig.py \
        --robot franka --wrist realsense --external zed \
        --robot_config ~/miracle_rig/robot.yaml

    # several units of one type: address by serial
    python scripts/real_world/calibrate_rig.py \
        --wrist realsense:834412070000 --external zed:12345678

    # arena/robot unchanged since last session: only re-check the external camera
    python scripts/real_world/calibrate_rig.py --skip_wrist --external zed
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import yaml

from miracle.real_world.control import (FrankaInterface, CONFIG_DIR,
                                         _load_config, TOP_DOWN_QUAT_XYZW)
from miracle.real_world.control.wrist_calibration import (
    build_corner_board, detect_arena_pose, ee_pose_to_T, solve_arena_base,
    to_arena_robot_calibration, _wrist_intrinsics, _report_tag_errors)
from miracle.real_world.perception import Perception, open_camera
from miracle.real_world.perception.perception import _detect, _detector

_ROBOTS = {"franka": FrankaInterface}


def _corner_ids(markers):
    refs = markers.get("reference_markers") or markers["arena_corners"]
    return {r["id"] for r in refs}


def _count_corners(camera, detector, markers):
    dets = _detect(detector, camera.grab())
    return len(_corner_ids(markers) & set(dets))


def _clip_xyz(xyz, cfg, z_ceiling=None):
    """Clip a base-frame (x, y, z) to control.workspace_clip_m so a jog can't leave
    the reachable/safe box. `z_ceiling` (m) optionally RAISES the z upper bound for
    camera-only probe lifts (the residual pass looks down from above the box top);
    x/y stay clipped to the box, so nothing can drive toward a wall."""
    clip = cfg.get("control", {}).get("workspace_clip_m", {})
    out = np.asarray(xyz, float).copy()
    for i, ax in enumerate("xyz"):
        if ax in clip:
            lo, hi = clip[ax]
            if ax == "z" and z_ceiling is not None:
                hi = max(float(hi), float(z_ceiling))
            out[i] = float(np.clip(out[i], lo, hi))
    return out


def _safe_move(itf, xyz, quat, cfg=None, z_ceiling=None):
    """Issue ONE Cartesian move (clipped to the workspace box, z ceiling optionally
    raised for camera-only lifts), catching an unreachable pose / libfranka reflex
    so a jog step is skipped, not fatal."""
    target = _clip_xyz(xyz, cfg, z_ceiling) if cfg else np.asarray(xyz, float)
    try:
        itf._arm.move_cartesian(target, np.asarray(quat, float))
        return True
    except Exception as e:
        print(f"  (move skipped: {type(e).__name__})")
        try:
            itf._arm.recover()
        except Exception:
            pass
        return False


def _joint_speed(itf):
    """Norm of the current joint velocity (rad/s), or None if unavailable (e.g.
    the mock/ROS driver). Used to make sure the arm is actually STILL before
    trusting a collected view: FK and the grabbed frame are read a moment apart,
    and in freedrive the arm can still be settling/drifting right after being
    let go -- collecting then quietly mismatches the pose used for the hand-eye
    solve against where the camera actually was, which shows up as extra rms
    without showing up in the (clean) per-tag pixel reprojection error."""
    try:
        return float(np.linalg.norm(itf._arm._robot.state.dq))
    except Exception:
        return None


def _tilt_from_down_deg(base_T_flange):
    """Angle (deg) of the flange tool axis (+z) from straight down -- ~0 for a
    straight-down view, larger when the wrist is tilted (what the hand-eye needs)."""
    z_tool = base_T_flange[:3, :3] @ np.array([0.0, 0.0, 1.0])
    return float(np.degrees(np.arccos(np.clip(np.dot(z_tool, [0.0, 0.0, -1.0]), -1.0, 1.0))))


def _annotate_preview(frame, detector, markers, n_collected, mode):
    """Draw detected corner tags + a status/instructions HUD on a copy of `frame`.
    Returns (annotated_bgr_frame, n_corner_tags_visible)."""
    import cv2
    dets = _detect(detector, frame)
    vis = {i: c for i, c in dets.items() if i in _corner_ids(markers)}
    disp = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if vis:
        corners = [c.reshape(1, 4, 2).astype("float32") for c in vis.values()]
        cv2.aruco.drawDetectedMarkers(disp, corners, np.array(list(vis.keys())))
    # green >=2 tags (preferred, no pose ambiguity), yellow 1 tag (usable -- e.g. the
    # far side of the arena -- but prefer 2+ when you can get them), red 0 (not usable)
    colour = (0, 200, 0) if len(vis) >= 2 else (0, 200, 220) if len(vis) == 1 else (0, 0, 255)
    white = (255, 255, 255)
    cv2.putText(disp, f"corner tags: {len(vis)}   collected: {n_collected}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    cv2.putText(disp, "c/SPACE=collect   ENTER=solve   q=abort", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, white, 2)
    hud = ("FREEDRIVE: move the wrist by hand; VARY the angle" if mode == "freedrive"
           else "arrows=xy  w/s=z  i/k=pitch  j/l=roll  u/o=yaw")
    cv2.putText(disp, hud, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, white, 2)
    return disp, len(vis)


def _jog(itf, cfg, dxyz, deuler):
    """Move the EE by a small base-frame translation `dxyz` (m) and a tool-frame
    rotation `deuler` (xyz radians), clipped to the workspace box. Blocking."""
    from scipy.spatial.transform import Rotation
    xyz, quat = itf._arm.get_ee_pose()
    xyz = np.asarray(xyz, float) + np.asarray(dxyz, float)
    if np.any(deuler):
        quat = (Rotation.from_quat(quat) * Rotation.from_euler("xyz", deuler)).as_quat()
    _safe_move(itf, xyz, quat, cfg)


def refine_from_saved_views(itf, cfg, cam, markers, tag_mm, intrinsics,
                            view_joints, cam_T_arena, base_T_flange, tag_errs, calib, rms):
    """Autonomous residual pass that is SAFE BY CONSTRUCTION.

    It does NOT compute fresh Cartesian targets from the (still rough) initial
    solve and drive the wrist to them -- if that calib is off, the arm can go
    somewhere unexpected. Instead it REPLAYS the exact JOINT configurations
    recorded during the manual freedrive collection -- poses the arm was already
    physically in, that a human vetted, and that already saw corner tags -- via
    move_joints (joint space, no Cartesian extrapolation). At each replayed pose
    it then applies only SMALL tool-frame tilts (and optional tiny translations)
    to add the rotation diversity the hand-eye needs; the perturbations go through
    the workspace-clipped _safe_move, and each stays close to a pose already known
    to see the tags.

    Every added view still requires >=2 corner tags, so its pose comes from the
    shared-board solvePnP over all 4 corners of each of the 2 markers (8 points,
    no single-tag ambiguity). Everything folds into ONE joint least-squares over
    all observations, and the refined solve is kept only if its rms is no worse
    than the original -- otherwise the manually-collected result stands."""
    from scipy.spatial.transform import Rotation
    joints = [q for q in view_joints if q is not None]
    if not joints:
        print("\nResidual calibration: no recorded joint poses to replay -- skipping "
              "(the driver did not report joint angles during collection).")
        return calib, rms
    K, dist = _wrist_intrinsics(cam, intrinsics)
    board, dictionary, obj_by_id = build_corner_board(
        markers, tag_mm, markers["aruco"]["dictionary"])
    cal = cfg.get("calibration", {})
    tilts_deg = [float(t) for t in cal.get("refine_tilts_deg", [8.0, 14.0])]
    nudge_m = float(cal.get("refine_nudge_m", 0.0))    # optional tiny xy translation (0 = off)

    # Perturbations RELATIVE to each replayed pose: tool-frame tilts about the two
    # in-plane axes (rotation diversity for the hand-eye), plus optional small xy
    # nudges. Kept small so a pose that saw the tags still does. The (0, 0) entry
    # re-collects the replayed pose itself.
    deltas = [(np.zeros(3), np.zeros(3))]
    for deg in tilts_deg:
        r = np.radians(deg)
        deltas += [(np.zeros(3), np.array(d, float))
                   for d in ([r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0])]
    if nudge_m > 0:
        deltas += [(np.array(d, float), np.zeros(3))
                   for d in ([nudge_m, 0, 0], [-nudge_m, 0, 0], [0, nudge_m, 0], [0, -nudge_m, 0])]

    print(f"\nResidual calibration: replaying {len(joints)} recorded freedrive pose(s), "
          f"+{len(deltas) - 1} small tilt/nudge(s) each (>=2 tags required) ...")
    added = 0
    for q in joints:
        try:
            itf._arm.move_joints(np.asarray(q, float))   # return to a vetted-safe config
        except Exception as e:
            print(f"  (couldn't replay a saved joint pose: {type(e).__name__}) -- skipping")
            try:
                itf._arm.recover()
            except Exception:
                pass
            continue
        time.sleep(0.4)
        xyz0, quat0 = itf._arm.get_ee_pose()
        z_ceiling = float(xyz0[2]) + 0.02                # don't clip the replayed height down
        for dxyz, deuler in deltas:
            xyz = np.asarray(xyz0, float) + dxyz
            quat = (quat0 if not np.any(deuler) else
                    (Rotation.from_quat(quat0) * Rotation.from_euler("xyz", deuler)).as_quat())
            if not _safe_move(itf, xyz, quat, cfg, z_ceiling=z_ceiling):
                continue
            time.sleep(0.3)
            Tca, per = detect_arena_pose(cam.grab(), K, dist, board, dictionary, obj_by_id)
            if Tca is None or len(per) < 2:
                continue                 # need >=2 tags -> unambiguous 8-corner pose
            exyz, equat = itf._arm.get_ee_pose()
            cam_T_arena.append(Tca)
            base_T_flange.append(ee_pose_to_T(exyz, equat))
            for tid, e in per.items():
                tag_errs.setdefault(tid, []).append(e)
            added += 1

    if added == 0:
        print("  no extra 2-tag views from the replayed poses -- keeping the original "
              "calibration (widen calibration.refine_tilts_deg if the tilts lost the tags).")
        return calib, rms
    print(f"  added {added} extra 2-tag view(s) around the recorded poses.")
    missing = sorted(set(obj_by_id) - set(tag_errs))
    if missing:
        print(f"  note: corner(s) {missing} were never seen -- coverage stays partial "
              "(collect a manual view near them next time).")
    _report_tag_errors(tag_errs)
    try:
        base_T_arena, flange_T_cam, new_rms = solve_arena_base(cam_T_arena, base_T_flange)
    except Exception as e:
        print(f"  refined solve failed ({type(e).__name__}) -- keeping the original calibration.")
        return calib, rms
    if new_rms > rms:
        print(f"  refined rms={new_rms:.2f} mm is worse than {rms:.2f} mm -- keeping the original.")
        return calib, rms
    new_calib = to_arena_robot_calibration(base_T_arena, itf.push_z, itf.hover_z)
    new_calib.flange_T_cam = flange_T_cam
    itf.flange_T_cam = flange_T_cam
    print(f"  refined from {added} extra 2-tag view(s): rms {rms:.2f} -> {new_rms:.2f} mm, "
          f"table_z {calib.table_z*1000:.1f} -> {new_calib.table_z*1000:.1f} mm")
    return new_calib, new_rms


def _try_solve(cam_T_arena, base_T_flange, tag_errs, itf, obj_by_id=None):
    """Solve the hand-eye from the collected views, or explain why not (too few /
    not enough rotation variation / degenerate) and return None so the operator can
    keep collecting."""
    n_tilted = sum(1 for M in base_T_flange if _tilt_from_down_deg(M) > 5.0)
    if len(cam_T_arena) < 4 or n_tilted < 2:
        print(f"  {len(cam_T_arena)} views ({n_tilted} at a tilted angle) -- need >=4 with "
              ">=2 tilted. Collect more, TILTING the wrist between them, then ENTER.")
        return None
    # Tilt diversity alone doesn't catch every view framing the SAME pair of
    # corners (e.g. all collected near the starting vantage): that under-
    # conditions the hand-eye solve (poor spatial/rotation-axis diversity) and
    # shows up as an inflated rms even though every individual tag detection
    # is clean -- solving anyway (rather than refusing) since a partial-
    # coverage solve is still usable, just worth the operator's attention.
    if obj_by_id is not None:
        missing = sorted(set(obj_by_id) - set(tag_errs))
        if missing:
            print(f"  WARNING: corner(s) {missing} were never seen across any collected "
                  f"view -- the solve below may have an inflated rms from poor spatial "
                  f"coverage. Consider collecting more views from those corners instead.")
    _report_tag_errors(tag_errs)
    try:
        base_T_arena, flange_T_cam, rms = solve_arena_base(cam_T_arena, base_T_flange)
    except Exception as e:                     # poorly-conditioned views -> degenerate solve
        print(f"  hand-eye solve failed ({type(e).__name__}) -- views too similar; collect "
              "a few more at DIFFERENT angles, then ENTER.")
        return None
    calib = to_arena_robot_calibration(base_T_arena, itf.push_z, itf.hover_z)
    calib.flange_T_cam = flange_T_cam        # persisted with the calib (reset refine)
    itf.flange_T_cam = flange_T_cam
    print(f"  solved from {len(cam_T_arena)} views: rms={rms:.2f} mm, "
          f"table_z={calib.table_z*1000:.1f} mm")
    return calib, rms


def guided_collection(itf, cfg, cam, detector, markers, tag_mm, intrinsics,
                      use_freedrive=True):
    """Human-guided wrist-camera hand-eye calibration with a LIVE preview window.

    The operator positions the wrist so 2-3 corner tags are in view -- by hand in
    gravity-comp FREEDRIVE, or with the KEYBOARD jog if freedrive can't be started
    -- and presses 'c' to collect a view; ENTER solves from what's collected. VARY
    the wrist angle between views: the hand-eye needs rotation about more than one
    axis (straight-down / translation-only views are degenerate). Returns
    (Calib, rms_mm) or None (aborted)."""
    import cv2
    from pynput import keyboard
    K, dist = _wrist_intrinsics(cam, intrinsics)
    board, dictionary, obj_by_id = build_corner_board(
        markers, tag_mm, markers["aruco"]["dictionary"])

    # Try gravity-comp freedrive (with a safety checkpoint); fall back to keyboard.
    freedrive = False
    if use_freedrive and hasattr(itf._arm, "start_freedrive"):
        ans = input("\nEnable gravity-comp FREEDRIVE (move the arm by hand)? Keep the "
                    "e-stop in reach. [Enter=yes / k=keyboard]: ").strip().lower()
        if ans != "k":
            try:
                itf._arm.start_freedrive()
                freedrive = True
                print("  freedrive ON -- push the wrist by hand (press q in the preview "
                      "if it feels stiff, then rerun with --jog).")
            except Exception as e:
                print(f"  freedrive unavailable ({type(e).__name__}: {e}); using keyboard jog.")
    mode = "freedrive" if freedrive else "keyboard"
    if mode == "keyboard":
        print("\nKEYBOARD JOG: arrows=xy, w/s=z, i/k=pitch, j/l=roll, u/o=yaw "
              "(hold the physical guiding button too, if your hand has one).")
    print("In the preview window: c/SPACE = collect a view (>=1 corner tag; 1-tag views "
          "are usable too, e.g. the FAR side where the FOV often frames just one), ENTER "
          "= solve, q = abort. Aim for >=6-8 views: vary the wrist ANGLE (needed for the "
          "solve) and move to cover the NEAR and FAR corners, not just one spot.")

    STEP, ROT = 0.02, np.radians(8)
    st = {"collect": False, "solve": False, "abort": False, "jog": None}

    def on_press(key):
        try:
            ch = key.char
        except AttributeError:
            ch = None
        if ch in ("c", " "):
            st["collect"] = True
        elif ch == "q" or key == keyboard.Key.esc:
            st["abort"] = True
        elif key == keyboard.Key.enter:
            st["solve"] = True
        elif mode == "keyboard":
            trans = {keyboard.Key.up: [0, STEP, 0], keyboard.Key.down: [0, -STEP, 0],
                     keyboard.Key.right: [STEP, 0, 0], keyboard.Key.left: [-STEP, 0, 0]}
            if key in trans:
                st["jog"] = (trans[key], [0, 0, 0])
            else:
                rot = {"w": ([0, 0, STEP], [0, 0, 0]), "s": ([0, 0, -STEP], [0, 0, 0]),
                       "i": ([0, 0, 0], [ROT, 0, 0]), "k": ([0, 0, 0], [-ROT, 0, 0]),
                       "j": ([0, 0, 0], [0, ROT, 0]), "l": ([0, 0, 0], [0, -ROT, 0]),
                       "u": ([0, 0, 0], [0, 0, ROT]), "o": ([0, 0, 0], [0, 0, -ROT])}
                if ch in rot:
                    st["jog"] = rot[ch]

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    cam_T_arena, base_T_flange, tag_errs, result = [], [], {}, None
    view_joints = []          # joint config at each collected view (for the safe replay refine)
    win = "wrist calibration -- live"
    try:
        while True:
            frame = cam.grab()
            disp, _ = _annotate_preview(frame, detector, markers, len(cam_T_arena), mode)
            cv2.imshow(win, disp)
            cv2.waitKey(1)
            if st["abort"]:
                print("aborted.")
                break
            if st["collect"]:
                st["collect"] = False
                speed = _joint_speed(itf)
                if speed is not None and speed > 0.02:
                    print(f"  arm still moving (joint speed {speed:.3f} rad/s) -- hold "
                          "still a moment, then press c again")
                    continue
                f2 = cam.grab()
                exyz, equat = itf._arm.get_ee_pose()
                Tca, per = detect_arena_pose(f2, K, dist, board, dictionary, obj_by_id)
                if Tca is None:
                    print("  need >=1 corner tag to collect -- reposition")
                else:
                    cam_T_arena.append(Tca)
                    base_T_flange.append(ee_pose_to_T(exyz, equat))
                    try:                       # record where the arm WAS (safe replay later)
                        view_joints.append(np.asarray(itf._arm.joints(), float))
                    except Exception:
                        view_joints.append(None)
                    for tid, e in per.items():
                        tag_errs.setdefault(tid, []).append(e)
                    missing = sorted(set(obj_by_id) - set(tag_errs))
                    coverage = (f"still missing corner(s) {missing} -- move that way too"
                               if missing else "all 4 corners covered")
                    print(f"  collected view {len(cam_T_arena)} ({len(per)} tags, wrist "
                          f"{_tilt_from_down_deg(base_T_flange[-1]):.0f} deg from down); "
                          f"{coverage}")
            if st["solve"]:
                st["solve"] = False
                result = _try_solve(cam_T_arena, base_T_flange, tag_errs, itf, obj_by_id)
                if result is not None:
                    calib, rms = result
                    if freedrive:                # release the impedance motion FIRST --
                        try:                      # a stiff CartesianMotion can't start
                            itf._arm.stop_freedrive()  # while it's still active
                            freedrive = False          # (don't re-stop in finally)
                        except Exception:
                            pass
                    # Autonomous residual pass: now under position control, REPLAY the
                    # recorded freedrive joint poses (already vetted-safe + tag-seeing)
                    # and add small tilts around each for rotation diversity. Folds into
                    # one joint solve; keeps the manual result unless rms is no worse.
                    calib, rms = refine_from_saved_views(itf, cfg, cam, markers, tag_mm,
                                                         intrinsics, view_joints, cam_T_arena,
                                                         base_T_flange, tag_errs, calib, rms)
                    result = (calib, rms)
                    break
            if mode == "keyboard" and st["jog"] is not None:
                dxyz, deuler = st["jog"]
                st["jog"] = None
                _jog(itf, cfg, dxyz, deuler)
    finally:
        listener.stop()
        try:
            cv2.destroyWindow(win)
        except Exception:
            pass
        if freedrive:
            try:
                itf._arm.stop_freedrive()
            except Exception:
                pass
    return result


def wrist_calibration(itf, cfg, wrist_spec, use_freedrive=True):
    # Connect and go to a sensible starting vantage FIRST -- straight down over
    # the roughly-known arena centre -- before anything else (camera setup,
    # freedrive/jog, or an explicit view_poses sweep). So the arm always starts
    # from a known-good pose instead of wherever it was left (e.g. home, possibly
    # facing away from the arena).
    itf._arm.connect()
    search = cfg.get("calibration", {}).get("search") or {}
    zmax = cfg.get("control", {}).get("workspace_clip_m", {}).get("z", [0.02, 0.30])[1]
    start_xyz = [float(search.get("center_x_m", 0.50)), float(search.get("center_y_m", 0.0)),
                float(search.get("z_m", zmax))]
    print(f"\nMoving to the starting vantage (x={start_xyz[0]:.2f}, y={start_xyz[1]:.2f}, "
          f"z={start_xyz[2]:.2f} m, straight down) ...")
    _safe_move(itf, start_xyz, TOP_DOWN_QUAT_XYZW, cfg)

    cal = cfg.get("calibration", {})
    wcam_cfg = cal.get("wrist_camera", {})
    markers = yaml.safe_load(open(os.path.join(CONFIG_DIR, "markers.yaml")))
    detector = _detector(markers["aruco"]["dictionary"])
    cam = open_camera(wrist_spec)
    tag_mm = float(wcam_cfg.get("tag_mm", 35.0))

    intrinsics = None
    npz = wcam_cfg.get("intrinsics_npz")
    if cam.intrinsics() is None and npz:
        path = npz if os.path.isabs(npz) else os.path.join(CONFIG_DIR, npz)
        z = np.load(path)
        intrinsics = {"K": z["K"], "dist": z["dist"] if "dist" in z else None}

    # Explicit poses from the config: keep the original move-through-and-solve path.
    poses = [(np.asarray(p[0], float), np.asarray(p[1], float))
             for p in (cal.get("view_poses") or [])]
    if poses:
        itf.calibrate_wrist(cam, poses, tag_mm=tag_mm, markers=markers, intrinsics=intrinsics)
        return itf.calib

    # Human-guided collection with a live preview (freedrive, else keyboard jog).
    result = guided_collection(itf, cfg, cam, detector, markers, tag_mm, intrinsics,
                               use_freedrive=use_freedrive)
    if result is None:
        close = getattr(cam, "close", None)
        if close:
            close()
        raise SystemExit("wrist calibration aborted / not enough views -- rerun and "
                         "collect >=4 views (>=2 at a tilted wrist angle).")

    calib, rms = result
    itf.calib = calib
    itf.min_ee_z = calib.table_z + itf._surface
    path = cal.get("file")
    if path:
        calib.save(path if os.path.isabs(path) else os.path.join(CONFIG_DIR, path))
    close = getattr(cam, "close", None)
    if close:
        close()                                       # release device for the external cam
    print(f"wrist hand-eye calibrated: rms={rms:.2f} mm, table_z={calib.table_z*1000:.1f} mm")
    return calib


def _external_preview(p):
    """Annotated external-camera preview before its hard visibility checks.

    This mirrors test_perception.py's preview, but when stereo fusion is enabled
    it shows both views side by side so the operator can verify that the second
    eye actually recovers tags hidden in the first. Press q/Enter/Escape to keep
    the current camera pose and continue calibration.
    """
    import cv2

    win = "external camera preview"
    corner_ids = _corner_ids(p._markers)
    print("\nExternal preview: reposition/focus the camera and check the corner tags. "
          "Press q, Enter, or Esc when ready.")
    try:
        while True:
            grabbed = p._grab()       # stereo pair when requested/supported, else one frame
            frames = list(grabbed) if isinstance(grabbed, (tuple, list)) else [grabbed]
            shown = []
            for i, frame in enumerate(frames):
                disp = frame.copy()
                dets = _detect(p._detector, frame)
                if dets:
                    corners = [c.reshape(1, 4, 2).astype("float32") for c in dets.values()]
                    cv2.aruco.drawDetectedMarkers(
                        disp, corners, np.asarray(list(dets), dtype=np.int32))
                n_corner = len(corner_ids & set(dets))
                eye = ("left" if i == 0 else "right") if len(frames) > 1 else "camera"
                colour = (0, 200, 0) if n_corner == 4 else (0, 200, 220)
                cv2.putText(disp, f"{eye}: corners {n_corner}/4, markers {len(dets)}",
                            (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
                shown.append(disp)
            canvas = np.hstack(shown) if len(shown) > 1 else shown[0]
            max_w = 1800
            if canvas.shape[1] > max_w:
                scale = max_w / canvas.shape[1]
                canvas = cv2.resize(canvas, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_AREA)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 13, 27):
                break
    finally:
        try:
            cv2.destroyWindow(win)
        except Exception:
            pass


def preview_external(external_spec, stereo):
    """Open only for aiming, then release the external device before wrist work."""
    p = Perception(source=external_spec, stereo=stereo)
    try:
        _external_preview(p)
    finally:
        p.close()


def external_check(external_spec, stereo, frames=10):
    p = Perception(source=external_spec, stereo=stereo)
    try:
        seen = _count_corners(p.camera, p._detector, p._markers)
        proj = "solvePnP (parallax-correct)" if p._K is not None else \
               "z=0 homography (top-down mounting only)"
        print(f"\nExternal camera: {seen}/4 corner tags visible; projection: {proj}")
        if seen < 4:
            raise SystemExit("external camera must see all four corner tags -- "
                             "re-aim it (or home the arm out of the view) and rerun")
        p.initialize()                               # place goals, Enter, freeze
        input("Place the objects and press Enter to stream a few frames...")
        p.start()
        time.sleep(1.0)
        for _ in range(frames):
            state, _ = p.observe()
            time.sleep(0.1)
        objs = {n: e.xy for n, e in state.items() if e.meta.get("is_object")}
        print(f"goals frozen: {len(p.goals)} ({', '.join(g.name for g in p.goals)})")
        print("objects:", " | ".join(f"{n}=({x:+.2f},{y:+.2f})" for n, (x, y) in objs.items())
              or "(none on the board)")
    finally:
        p.close()                                    # stop + release, including early failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="franka", choices=list(_ROBOTS))
    ap.add_argument("--robot_config", default=None,
                    help="robot YAML (default: the packaged robot.yaml); its "
                         "calibration.file receives the result")
    ap.add_argument("--wrist", default="realsense",
                    help="wrist camera spec: 'realsense[:serial]' | 'zed[:serial]' | USB index")
    ap.add_argument("--external", default="zed",
                    help="external camera spec: 'zed[:serial]' | 'realsense[:serial]' | USB index")
    ap.add_argument("--stereo", action="store_true",
                    help="fuse the external camera's stereo views (anti-occlusion)")
    ap.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True,
                    help="show/aim the annotated external camera before wrist calibration "
                         "(default: on; use --no-preview for headless runs)")
    ap.add_argument("--jog", action="store_true",
                    help="skip gravity-comp freedrive; jog the wrist with the keyboard")
    ap.add_argument("--skip_wrist", action="store_true",
                    help="reuse the saved arena<->robot calibration; only check the external camera")
    args = ap.parse_args()

    cfg = _load_config(args.robot_config)

    # Establish the external camera's final mechanical pose FIRST. Close it again
    # before opening/moving the wrist rig, then do not reposition it when it is
    # reopened below for goal freeze and object validation.
    if args.preview:
        preview_external(args.external, args.stereo)

    if not args.skip_wrist:
        itf = _ROBOTS[args.robot](cfg=cfg)
        wrist_calibration(itf, cfg, args.wrist, use_freedrive=not args.jog)
        cal_file = cfg.get("calibration", {}).get("file", "arena_robot_calib.npz")
        print(f"arena<->robot calibration saved to: "
              f"{cal_file if os.path.isabs(cal_file) else os.path.join(CONFIG_DIR, cal_file)}")
        try:
            itf.home()                               # clear the external camera's view
        except Exception as e:                       # non-fatal: calibration is already saved
            print(f"(home move skipped: {type(e).__name__}; move the arm clear manually)")
            try:
                itf.recover()
            except Exception:
                pass

    external_check(args.external, args.stereo)

    print("\nRig calibrated. Next steps:")
    print("  python scripts/real_world/test_franka_control.py --config", args.robot_config)
    stereo_arg = " --stereo" if args.stereo else ""
    print(f"  python scripts/real_world/test_real_world_env.py --task FixColour "
          f"--config {args.robot_config} --robot {args.robot} --source {args.external} "
          f"--wrist {args.wrist}{stereo_arg} --steps 30")


if __name__ == "__main__":
    main()
