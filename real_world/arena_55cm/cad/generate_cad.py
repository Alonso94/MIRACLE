#!/usr/bin/env python3
"""Parametric CAD generator for the MIRACLE Real Arena 55 cm kit.

Generates STL (for printing) and STEP (for CAD editing) files for:
  A. Arena frame   - 4 L-shaped corner pieces + 8 straight wall pieces, joined by
                     an integral dovetail (no loose pins); drop-in overlay ledge
  B. Objects       - circle puck, square block, pentagon, star
  C. Pusher tip    - generic Franka gripper push tool + the ISO 9409-1-50-4-M6
                     pin tool (8-hole any-orientation mount)
  D. Camera mount  - two ZED-Mini wrist handles (down + tilt) that share the
                     flange ring and stack with the pin tool

All dimensions are read from ../configs/arena_55cm.yaml so the printed
hardware and the rest of the software stay in sync.

Usage:
    python generate_cad.py                 # generate everything + run checks
    python generate_cad.py --only objects  # subset: frame|objects|pusher|camera
    python generate_cad.py --no-step       # skip STEP export (faster)

Requires: cadquery (pip/uv install cadquery), pyyaml, numpy.
This script is additive and does not touch the MIRACLE simulator.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import yaml

try:
    import cadquery as cq
except ImportError:  # pragma: no cover - helpful message for users
    sys.stderr.write(
        "ERROR: cadquery is required.\n"
        "  pip install cadquery   (or)   uv pip install cadquery\n"
    )
    raise

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONFIG = os.path.join(ROOT, "configs", "arena_55cm.yaml")
STL_DIR = os.path.join(ROOT, "stl")
STEP_DIR = os.path.join(ROOT, "step")


def load_cfg():
    with open(CONFIG) as f:
        return yaml.safe_load(f)


def try_fillet(wp, selector, radius, label=""):
    """Fillet edges chosen by `selector`; warn and continue if it fails.

    Fillets on bodies with many coincident edges can fail in the kernel; we
    never want a single failed cosmetic fillet to block STL/STEP export.
    """
    if radius <= 0:
        return wp
    try:
        return wp.edges(selector).fillet(radius)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        print(f"    [warn] fillet skipped ({label} r={radius}): {exc}")
        return wp


def try_chamfer(wp, selector, dist, label=""):
    if dist <= 0:
        return wp
    try:
        return wp.edges(selector).chamfer(dist)
    except Exception as exc:  # noqa: BLE001
        print(f"    [warn] chamfer skipped ({label} d={dist}): {exc}")
        return wp


def _ring_holes(wp, n, pcd, dia, z0, depth, offset_deg=0.0):
    """Cut `n` holes on a bolt circle (PCD), equal angles, each Ø`dia` extruded in
    +Z from `z0` by `depth`. The shared Franka mount pattern (flange + handles)."""
    off = math.radians(offset_deg)
    for i in range(n):
        a = off + 2 * math.pi * i / n
        hole = (cq.Workplane("XY").circle(dia / 2.0).extrude(depth)
                .translate((pcd / 2.0 * math.cos(a), pcd / 2.0 * math.sin(a), z0)))
        wp = wp.cut(hole)
    return wp


def _key_box(width, height, pcd, angle_deg, length=8.0):
    """A small radial alignment key centred on the PCD at `angle_deg`: `length`
    radial, `width` tangential, `height` in +Z with its base at z=0. Used as a
    tongue (handle) or, enlarged, as the mating groove cutter (flange top)."""
    box = (cq.Workplane("XY").box(length, width, height, centered=(True, True, False))
           .rotate((0, 0, 0), (0, 0, 1), angle_deg))
    a = math.radians(angle_deg)
    return box.translate((pcd / 2.0 * math.cos(a), pcd / 2.0 * math.sin(a), 0))


KEY_ANGLE_DEG = 22.5   # between the 0 and 45 deg mount holes
KEY_CLEARANCE_MM = 0.3


# ---------------------------------------------------------------------------
# A. Arena frame
# ---------------------------------------------------------------------------
def _add_tape_channel(wp, length, c):
    """Subtract a shallow tape channel from the underside (z=0 face).
    No-op when tape_channel_depth_mm <= 0 (flat base)."""
    w = c["tape_channel_width_mm"]
    d = c["tape_channel_depth_mm"]
    if d <= 0 or w <= 0:
        return wp
    wall_w = c["wall_width_mm"]
    channel = (
        cq.Workplane("XY")
        .box(length, w, d, centered=(True, True, False))
        .translate((length / 2.0, wall_w / 2.0, 0))
    )
    return wp.cut(channel)


def _overlay_ledge_dims(c):
    """(ledge_height, ledge_overhang) for the inward overlay-support flange, or
    None if no overlay. The overlay rests ON this flange (drop-in, no lip)."""
    ov = c.get("overlay")
    if not ov:
        return None
    return float(ov["ledge_height_mm"]), float(ov["ledge_overhang_mm"])


# --- integral dovetail joint (replaces the separate alignment pins) -----------
def _dovetail_tip_width(c):
    j = c["joint"]
    return j["root_width_mm"] + 2.0 * j["tenon_length_mm"] * math.tan(
        math.radians(j["dovetail_angle_deg"]))


def _dovetail_pts(face, center, root_w, tip_w, length, axis, sign):
    """Dovetail trapezoid corner points in the board (XY) plane.

    Root sits on the end face at coord `face` (centered at `center` on the other
    axis, width root_w); the tip is `length` away in direction `sign` along
    `axis` ('x'/'y'), width tip_w (> root_w -> flare locks the joint in-plane).
    Used for the protruding tongue and (enlarged) for the groove cutter.
    """
    f1 = face + sign * length
    hr, ht = root_w / 2.0, tip_w / 2.0
    if axis == "x":
        return [(face, center - hr), (face, center + hr),
                (f1, center + ht), (f1, center - ht)]
    return [(center - hr, face), (center + hr, face),
            (center + ht, f1), (center - ht, f1)]


def _add_tongue(wp, c, H, face, center, axis, sign):
    """Union a full-height dovetail tongue protruding from an end face."""
    j = c["joint"]
    pts = _dovetail_pts(face, center, j["root_width_mm"], _dovetail_tip_width(c),
                        j["tenon_length_mm"], axis, sign)
    return wp.union(cq.Workplane("XY").polyline(pts).close().extrude(H))


def _cut_groove(wp, c, H, face, center, axis, sign):
    """Cut a full-height dovetail groove (socket) into an end face. Enlarged by
    `clearance` for an FDM slide fit and made slightly deeper so faces butt."""
    j = c["joint"]; cl = j["clearance_mm"]
    pts = _dovetail_pts(face, center, j["root_width_mm"] + 2 * cl,
                        _dovetail_tip_width(c) + 2 * cl, j["tenon_length_mm"] + cl,
                        axis, sign)
    groove = cq.Workplane("XY").polyline(pts).close().extrude(H + 2).translate((0, 0, -1))
    return wp.cut(groove)


def make_straight_wall(c):
    """Straight wall segment.

    Local frame: length along +x in [0, L], width along +y in [0, W]
    (inner/active face at y=0, active area at y<0), height +z in [0, H]. The
    overlay rests on an inward LEDGE flange (no lip); a rectangular top finger
    dent + a thin through-wall lift slot at the centre let you reach above the
    overlay edge and poke a stick under it to lift it. Joints: dovetail GROOVE at x=0,
    dovetail TONGUE at x=L (faces butt -> exact side length).
    """
    L = c["straight_wall_length_mm"]
    W = c["wall_width_mm"]
    H = c["wall_height_mm"]

    wp = cq.Workplane("XY").box(L, W, H, centered=(False, False, False))
    wp = try_fillet(wp, "|X and <Y and >Z", c["inner_top_fillet_mm"], "inner-top")
    wp = try_fillet(wp, "|X and >Y and >Z", c["outer_fillet_mm"], "outer-top")

    ledge = _overlay_ledge_dims(c)
    if ledge is not None:
        lh, lo = ledge
        # inward support flange under the overlay (into the active area, -y)
        flange = (cq.Workplane("XY").box(L, lo, lh, centered=(False, False, False))
                  .translate((0, -lo, 0)))
        wp = wp.union(flange)

    wp = _add_tape_channel(wp, L, c)

    # Centred lift features (corners are plain):
    ov = c.get("overlay") or {}
    if ledge is not None:
        lh, lo = ledge
        # (a) rectangular TOP finger dent: lower the wall to the overlay bottom at
        #     mid-length (open top) so you can reach the overlay edge from above.
        fw = ov.get("finger_slot_width_mm", 0.0)
        if fw:
            slot = (cq.Workplane("XY").box(fw, W + lo + 2, H - lh + 1, centered=(False, False, False))
                    .translate((L / 2.0 - fw / 2.0, -lo - 1, lh)))
            wp = wp.cut(slot)
        # (b) thin slot THROUGH the wall centre at the overlay-bottom level: poke a
        #     flat stick in from OUTSIDE, under the overlay edge, to lift it. Only
        #     the top `sh` mm of the ledge is removed, so the ledge (z < lh-sh) still
        #     supports the overlay; the wall above and below the slot keep it one
        #     part. The overlay spans the slot with a small gap underneath.
        sw = ov.get("lift_slot_width_mm", 0.0)
        sh = ov.get("lift_slot_height_mm", 0.0)
        if sw and sh:
            slot2 = (cq.Workplane("XY").box(sw, W + lo + 2, sh, centered=(False, False, False))
                     .translate((L / 2.0 - sw / 2.0, -lo - 1, lh - sh)))
            wp = wp.cut(slot2)

    wp = _cut_groove(wp, c, H, 0.0, W / 2.0, "x", +1)     # groove at x=0
    wp = _add_tongue(wp, c, H, L, W / 2.0, "x", +1)       # tongue at x=L
    return wp


def make_corner(c):
    """L-shaped corner piece.

    Inner faces lie on x=W and y=W (active area at x>W, y>W); walls fill the
    bottom-left L. The overlay rests on inward LEDGE flanges on both inner faces.
    Joints: dovetail GROOVE on the +x leg-end, dovetail TONGUE on the +y leg-end.
    """
    leg = c["corner_leg_length_mm"]
    W = c["wall_width_mm"]
    H = c["wall_height_mm"]
    outer = leg + W

    base = cq.Workplane("XY").box(outer, outer, H, centered=(False, False, False))
    notch = (cq.Workplane("XY").box(outer, outer, H + 2, centered=(False, False, False))
             .translate((W, W, -1)))
    wp = base.cut(notch)

    try:
        wp = wp.edges(">X").edges(">Y").fillet(c["outer_fillet_mm"])
    except Exception as exc:  # noqa: BLE001
        print(f"    [warn] fillet skipped (corner-outer-vert): {exc}")

    # Tape channels under both legs (skipped for a flat base, depth <= 0).
    wch = c["tape_channel_width_mm"]; dch = c["tape_channel_depth_mm"]
    if dch > 0 and wch > 0:
        ch_x = (cq.Workplane("XY").box(outer, wch, dch, centered=(False, True, False))
                .translate((0, W / 2.0, 0)))
        ch_y = (cq.Workplane("XY").box(wch, outer, dch, centered=(True, False, False))
                .translate((W / 2.0, 0, 0)))
        wp = wp.cut(ch_x).cut(ch_y)

    ledge = _overlay_ledge_dims(c)
    if ledge is not None:
        lh, lo = ledge
        # inward L of support flange on the two inner faces (into the active area)
        l1 = (cq.Workplane("XY").box(lo, leg, lh, centered=(False, False, False))
              .translate((W, W, 0)))            # along the x=W inner face (+x)
        l2 = (cq.Workplane("XY").box(leg, lo, lh, centered=(False, False, False))
              .translate((W, W, 0)))            # along the y=W inner face (+y)
        wp = wp.union(l1).union(l2)

    # Corners are plain (no finger dent — the dents are centred on the straight
    # walls). Just the dovetail joints:
    wp = _cut_groove(wp, c, H, outer, W / 2.0, "x", -1)   # groove on +x leg-end
    wp = _add_tongue(wp, c, H, outer, W / 2.0, "y", +1)   # tongue on +y leg-end
    return wp


# ---------------------------------------------------------------------------
# B. Objects
# ---------------------------------------------------------------------------
def _star_points(outer_r, inner_r, n=5):
    pts = []
    for i in range(2 * n):
        r = outer_r if i % 2 == 0 else inner_r
        a = math.pi / 2 + i * math.pi / n  # point-up
        pts.append((r * math.cos(a), r * math.sin(a)))
    return pts


def _object_profile(shape, size, star_inner_ratio=0.5):
    """2D Workplane cross-section centered at origin, bounding size = `size`."""
    r = size / 2.0
    wp = cq.Workplane("XY")
    if shape == "circle":
        return wp.circle(r)
    if shape == "square":
        return wp.rect(size, size)
    if shape == "pentagon":
        return wp.polygon(5, size)  # circumscribed diameter
    if shape == "star":
        return wp.polyline(_star_points(r, r * star_inner_ratio, 5)).close()
    raise ValueError(f"unknown shape {shape}")


def make_object(shape, c):
    """A pushable object: flat smooth bottom, chamfered lower edge, flat top
    with optional shallow recessed marker pad."""
    size = c["object_nominal_size_mm"]
    H = c["object_height_mm"]
    cham = c["object_bottom_chamfer_mm"]
    star_ratio = c.get("object_star_inner_ratio", 0.5)

    wp = _object_profile(shape, size, star_ratio).extrude(H)

    # Bottom chamfer all around (prevents catching on laminated card edges).
    wp = try_chamfer(wp, "<Z", cham, f"{shape}-bottom-chamfer")
    # Small top edge break.
    wp = try_fillet(wp, ">Z", 1.0, f"{shape}-top-fillet")

    # Optional shallow recessed marker pad on top.
    recess = c.get("object_top_marker_recess_mm", 0)
    depth = c.get("object_top_recess_depth_mm", 0)
    if recess and depth:
        if shape == "circle":
            pad = cq.Workplane("XY").circle(recess / 2.0).extrude(depth)
        else:
            pad = cq.Workplane("XY").rect(recess, recess).extrude(depth)
        pad = pad.translate((0, 0, H - depth))
        wp = wp.cut(pad)

    # Two off-center tapered reset sockets (for the pusher-pin drag reset).
    sd = c.get("object_reset_socket_diameter_mm", 0)
    sdep = c.get("object_reset_socket_depth_mm", 0)
    soff = c.get("object_reset_socket_offset_mm", 0)
    staper = c.get("object_reset_socket_taper_mm", 0)
    if sd and sdep and soff:
        for sx in (-soff, soff):
            bore = cq.Workplane("XY").circle(sd / 2.0).extrude(sdep)
            # conical lead-in at the rim so the tapered pin self-centers
            if staper > 0:
                lead = (cq.Workplane("XY")
                        .circle(sd / 2.0 + staper)
                        .workplane(offset=staper)
                        .circle(sd / 2.0)
                        .loft())
                bore = bore.union(lead.translate((0, 0, sdep - staper)))
            wp = wp.cut(bore.translate((sx, 0, H - sdep)))
    return wp


# ---------------------------------------------------------------------------
# C. Pusher tip
# ---------------------------------------------------------------------------
def make_pusher(c, variant="pla"):
    """Generic pusher tip. Back face (y=0) is the flat mounting face; the
    pushing face bulges out in +y with a large radius for gentle contact.

    variant 'pla'  -> two through mounting holes (M5 clearance).
    variant 'tpu'  -> no holes; a strap slot for a zip-tie/elastic mount.
    """
    W = c["pusher_width_mm"]
    T = c["pusher_thickness_mm"]
    H = c["pusher_height_mm"]
    R = c["pusher_face_radius_mm"]

    half = W / 2.0
    sag = R - math.sqrt(max(R * R - half * half, 0.0))  # arc sagitta

    profile = (
        cq.Workplane("XY")
        .moveTo(-half, 0)
        .lineTo(half, 0)
        .lineTo(half, T)
        .threePointArc((0, T + sag), (-half, T))
        .close()
    )
    wp = profile.extrude(H)

    # Round all vertical corners and break top/bottom edges.
    wp = try_fillet(wp, "|Z", 4.0, "pusher-vert")
    wp = try_fillet(wp, ">Z", 1.5, "pusher-top")
    wp = try_chamfer(wp, "<Z", 1.0, "pusher-bottom")

    if variant == "pla":
        # Two horizontal through holes into the flat back face (generic M5).
        for z in (H * 0.35, H * 0.70):
            hole = (
                cq.Workplane("XZ")
                .circle(5.5 / 2.0)
                .extrude(-(T + sag + 2))
                .translate((0, T + sag + 1, z))
            )
            wp = wp.cut(hole)
    else:  # tpu - vertical strap slot near the back for a zip-tie/elastic
        slot = (
            cq.Workplane("XY")
            .slot2D(20, 6, 0)
            .extrude(H + 2)
            .translate((0, T * 0.4, -1))
        )
        wp = wp.cut(slot)
    return wp


def make_pusher_pin(c):
    """Tapered single-pin tool on a Franka flange (ISO 9409-1-50-4-M6).

    Used for BOTH pushing objects (cylindrical side) and dragging them during
    reset (conical tip self-centers into an object reset socket). Built tip-down,
    flange on top; the flange TOP is the mating face. It carries the shared
    any-orientation mount -- 8 x Ø6.5 holes on the 50 mm PCD (4 take the robot M6
    screws + one the Ø6 pin in any 45 deg rotation) -- a centering spigot recess,
    and a small key GROOVE that mates the camera-handle tongue when stacked (the
    groove is harmless when the tool is bolted to the robot alone). The pin is the
    LOWEST point so a stacked handle never touches the objects. EE pose from FK.
    """
    tip_d = c["pusher_pin_tip_diameter_mm"]
    length = c["pusher_pin_length_mm"]
    taper = c["pusher_pin_taper_mm"]
    fl_d = c["pusher_pin_flange_diameter_mm"]
    fl_t = c["pusher_pin_flange_thickness_mm"]
    bcd = c["pusher_pin_bolt_circle_mm"]
    nmount = c.get("pusher_pin_mount_hole_count", c["pusher_pin_bolt_count"])
    mdia = c.get("pusher_pin_mount_hole_mm", c["pusher_pin_bolt_hole_mm"])
    moff = c.get("pusher_pin_mount_hole_offset_deg",
                 c.get("pusher_pin_bolt_angle_offset_deg", 0))
    spigot = c.get("pusher_pin_spigot_recess_mm", 0)
    spigot_d = c.get("pusher_pin_spigot_recess_depth_mm", 0)
    key_w = c.get("pusher_pin_key_width_mm", 0)
    key_d = c.get("pusher_pin_key_depth_mm", 0)
    holder_alignmnet_base = c["camera_mount"]["base_bore_mm"] / 2.0 - 1.0

    # conical lead-in tip (z: 0..taper), a cylindrical CONTACT section (constant
    # push/socket geometry) up to `cyl_len`, then a conical reinforcement
    # widening to `root_d` at the flange -- bending strength at the root goes
    # with d^3, so the printed pin no longer snaps there. root_d == tip_d (the
    # default) gives the old straight pin.
    root_d = c.get("pusher_pin_root_diameter_mm", tip_d)
    cyl_len = min(float(c.get("pusher_pin_contact_length_mm", length)), length)
    tip = (cq.Workplane("XY")
           .circle(tip_d / 2.0 * 0.35)
           .workplane(offset=taper)
           .circle(tip_d / 2.0)
           .loft())
    shaft = (cq.Workplane("XY").circle(tip_d / 2.0)
             .extrude(cyl_len - taper).translate((0, 0, taper)))
    if root_d > tip_d and cyl_len < length:
        cone = (cq.Workplane("XY")
                .circle(tip_d / 2.0)
                .workplane(offset=length - cyl_len)
                .circle(root_d / 2.0)
                .loft().translate((0, 0, cyl_len)))
        shaft = shaft.union(cone)
    flange = (cq.Workplane("XY").circle(fl_d / 2.0)
              .extrude(fl_t).translate((0, 0, length)))
    mount_base_alignment = (cq.Workplane("XY").circle(holder_alignmnet_base).extrude(fl_t).translate((0, 0, length-fl_t)))
    wp = tip.union(shaft).union(flange).union(mount_base_alignment)

    top_z = length + fl_t
    # 8-hole any-orientation mount through the flange
    wp = _ring_holes(wp, nmount, bcd, mdia, length - 1, fl_t + 2, moff)
    # centering spigot recess in the mating (top) face
    if spigot and spigot_d:
        rec = (cq.Workplane("XY").circle(spigot / 2.0).extrude(spigot_d)
               .translate((0, 0, top_z - spigot_d)))
        wp = wp.cut(rec)
    # key groove in the top face (receives the handle tongue; slight clearance)
    if key_w and key_d:
        groove = _key_box(key_w + KEY_CLEARANCE_MM, key_d + 0.5, bcd, KEY_ANGLE_DEG)
        wp = wp.cut(groove.translate((0, 0, top_z - key_d)))
    # rotate the part so the pin tip is down (z=0) and the flange is up (z=length+fl_t)
    wp = wp.rotate((0, 0, 0), (1, 0, 0), 180)
    return wp


def _cut_zed(plate, cm, thick, cx=0.0, cy=0.0):
    """Cut the ZED-X-Mini REAR mount into a plate at (cx, cy): 4 x Ø4 screws (short
    spacing dy along x = radial, WIDE two-lens spacing dx along y = tangential /
    horizontal) + a central cable opening. The ZED bolts to this face from behind
    and its cable passes up through the opening."""
    zhd, wide, narrow = cm["zed_hole_mm"], cm["zed_hole_dx_mm"], cm["zed_hole_dy_mm"]
    op = cm["zed_cable_opening_mm"]      # [tangential(y), radial(x)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            plate = plate.cut(cq.Workplane("XY").circle(zhd / 2).extrude(thick + 2)
                              .translate((cx + sx * narrow / 2, cy + sy * wide / 2, -1)))
    return plate.cut(cq.Workplane("XY").box(op[1], op[0], thick + 2,
                                            centered=(True, True, False)).translate((cx, cy, -1)))


def _cut_realsense(plate, cm, thick, cx=0.0, cy=0.0):
    """Cut the RealSense D4xx mount at (cx, cy): 2 x Ø4 screws `rs_span` apart on
    the pad's radial centre line (between the ZED-X-Mini screws) so both cameras
    point the same way."""
    d, span = cm["rs_hole_mm"], cm["rs_span_mm"]
    for sy in (-1, 1):
        plate = plate.cut(cq.Workplane("XY").circle(d / 2).extrude(thick + 2)
                          .translate((cx, cy + sy * span / 2, -1)))
    return plate


def _zed2_tab(cm, thick):
    """Perpendicular ZED-2 tab (bottom-mount): a wall standing up on the gusset side
    with 2 x Ø4 screws `zed2_span` apart, `zed2_from_base` mm above the pad. Built
    thin in x (faces radially), rising +z, with a small foot to weld to the arm;
    the caller places it at the fold. The ZED 2 hangs off it, looking down."""
    d, span, fb, h = (cm["zed2_hole_mm"], cm["zed2_span_mm"],
                      cm["zed2_from_base_mm"], cm["zed2_tab_height_mm"])
    w = cm["pad_tangential_mm"]                  # FULL width -> the arm-edge gussets brace it
    # foot = the pad thickness, so (placed at the pad top) the tab's lower end lands
    # FLUSH with the pad bottom (the ZED-X-Mini / RealSense mount face), not poking below.
    wall = (cq.Workplane("XY").box(thick, w, h + thick, centered=(True, True, False))
            .translate((0, 0, -thick)))
    for sy in (-1, 1):
        wall = wall.cut(cq.Workplane("YZ").circle(d / 2).extrude(thick + 2)
                        .translate((-thick / 2 - 1, sy * span / 2, fb)))
    return wall


def make_camera_handle(c, variant):
    """ZED-X-Mini wrist camera handle, 'down' | 'tilt'. Both share the Ø50 8-hole
    base (bolts to the robot ISO flange, stacks with the pin tool; Ø33 bore clears
    the spigot/pin). The ZED mounts FROM BEHIND (4 rear screws + central cable
    opening) on the arena-facing side; its wide two-lens axis runs HORIZONTAL.

    'down': ONE FLAT plate -- flange disc + neck + a camera pad `offset` mm out,
    looking straight down (fixings well clear of the pin). Prints flat, no support.
    'tilt': the SAME flat arm, BENT down-inward by `tilt_deg` at `fold` with a
    support gusset, so the camera still looks down but is tilted to also see the pin
    tip. Everything past the fold sits outside the Ø63 face; the pin stays lowest.
    """
    cm = c["camera_mount"]
    bore, pcd = cm["base_bore_mm"], cm["mount_pcd_mm"]
    n, md = cm["mount_hole_count"], cm["mount_hole_mm"]
    t, base_d = cm["plate_thickness_mm"], cm["base_diameter_mm"]
    off, aw = cm["offset_mm"], cm["arm_width_mm"]
    pr, ptan = cm["pad_radial_mm"], cm["pad_tangential_mm"]
    tilt = 0.0 if variant == "down" else cm["tilt_deg"]
    g_o = cm.get("gusset_offset_mm", 0.0)
    x_f = off if variant == "down" else cm["fold_mm"]
    narrow = cm["zed_hole_dy_mm"]                     # ZED-X inner-screw radial spacing
    body_clr = cm.get("body_clearance_mm", 8.0)      # body extent past the closest screw

    def _tab_x(cx):
        # place the ZED-2 tab so its outer edge clears the ZED-X/RealSense BODY
        # (body_clr past the inner screw) + a 2 mm print margin.
        return cx - narrow / 2 - body_clr - 2.0 - t / 2

    # flange disc + a flat neck out to the fold/camera
    base = cq.Workplane("XY").circle(base_d / 2).extrude(t)
    neck = cq.Workplane("XY").box(x_f, aw, t, centered=(False, True, False))   # x: 0..x_f
    part = base.union(neck)
    part = _ring_holes(part, n, pcd, md, -1, t + 2, 0)
    part = part.cut(cq.Workplane("XY").circle(bore / 2).extrude(t + 2).translate((0, 0, -1)))

    if variant == "down":
        pad = cq.Workplane("XY").box(pr, ptan, t, centered=(True, True, False)).translate((off, 0, 0))
        part = part.union(pad)
        part = _cut_zed(part, cm, t, cx=off)          # ZED-X-Mini (4 screws + cable)
        part = _cut_realsense(part, cm, t, cx=off)    # + RealSense (2 screws)
        # perpendicular ZED-2 tab, placed inner so the ZED-X/RealSense body clears it
        part = part.union(_zed2_tab(cm, t).translate((_tab_x(off), 0, t)))
        cut_negative = cq.Workplane("XY").box(1*g_o, 1.2*g_o, g_o, centered=(False, True, False))
        part = part.cut(cut_negative.translate((x_f-2.1*g_o, 0, 0)))
        return try_chamfer(part, "|Z", 1.0, "down")

    # tilt: pad bent DOWN-inward by `tilt`, hinged at the fold, + a support gusset
    th = math.radians(tilt)
    pad = cq.Workplane("XY").box(pr + 12, ptan, t, centered=(False, True, False))  # x: 0..pr+6
    pad = _cut_zed(pad, cm, t, cx=15 + pr / 2)                 # ZED centred on the pad
    pad = _cut_realsense(pad, cm, t, cx=15 + pr / 2)           # + RealSense (2 screws)
    # perpendicular ZED-2 tab attached to the PAD (so it stays perpendicular to the
    # camera mounts -- not the flange -- after the pad tilts), on the inner/gusset side
    pad = pad.union(_zed2_tab(cm, t).translate((_tab_x(15 + pr / 2), 0, t)))
    pad = (pad.rotate((0, 0, 0), (0, 1, 0), -tilt)           # bend the whole camera head
           .translate((x_f, 0, 0)))                     # hinge overlaps the neck top
    part = part.union(pad)

    # support gusset: two symmetrical triangles bracing the tab. Its OUTER reach
    # ends at the ZED-2 tab (pad-distance _tab_x + t/2), so it no longer overshoots.
    gd = _tab_x(14 + pr / 2) + t / 2
    polyline_points = [(x_f-g_o, t), (x_f, t), (x_f + gd*math.cos(th), gd*math.sin(th)), (x_f + gd*math.cos(th+math.radians(30))+t, gd*math.sin(th+math.radians(30)))]
    gusset = cq.Workplane("XZ").polyline(polyline_points).close().extrude(t)
    gusset = gusset.translate((0, -aw/2+t, 0))  # center along the arm width
    gusset = gusset.union(gusset.mirror("XZ"))  # other side
    part = part.union(gusset)
    # add a rectangular cut between the gussets to reduce material and weight
    cut_negative = cq.Workplane("XY").box(1.5*g_o, 1.2*g_o, 1.5*g_o, centered=(False, True, False))
    part = part.cut(cut_negative.translate((x_f-1.2*g_o, 0, 0)))
    return try_chamfer(part, "|Z", 1.0, "tilt")


# ---------------------------------------------------------------------------
# Export + quality checks
# ---------------------------------------------------------------------------
def bbox(wp):
    bb = wp.val().BoundingBox()
    return (bb.xlen, bb.ylen, bb.zlen)


def export(wp, name, do_step=True):
    os.makedirs(STL_DIR, exist_ok=True)
    stl_path = os.path.join(STL_DIR, name + ".stl")
    cq.exporters.export(wp, stl_path, tolerance=0.05, angularTolerance=0.1)
    if do_step:
        os.makedirs(STEP_DIR, exist_ok=True)
        cq.exporters.export(wp, os.path.join(STEP_DIR, name + ".step"))
    return stl_path


def main():
    ap = argparse.ArgumentParser(description="Generate MIRACLE real-arena CAD.")
    ap.add_argument("--only", choices=["frame", "objects", "pusher", "camera"],
                    help="generate only one group")
    ap.add_argument("--no-step", action="store_true", help="skip STEP export")
    args = ap.parse_args()
    do_step = not args.no_step

    c = load_cfg()
    bv = c["printer_build_volume_mm"]
    parts = {}   # name -> (workplane, bbox)
    checks = []  # (description, passed)

    def emit(name, wp):
        path = export(wp, name, do_step)
        bb = bbox(wp)
        parts[name] = bb
        fits = all(d <= bv[i] + 1e-6 for i, d in enumerate(bb))
        checks.append((f"{name} fits in {bv} mm build volume", fits))
        print(f"  + {name:22s} bbox = "
              f"({bb[0]:.1f} x {bb[1]:.1f} x {bb[2]:.1f}) mm  -> {path}")

    want = lambda g: args.only is None or args.only == g  # noqa: E731

    print("Generating MIRACLE Real Arena 55cm CAD ...")
    if want("frame"):
        print(" [A] Arena frame")
        emit("frame_corner", make_corner(c))
        emit("frame_straight_wall", make_straight_wall(c))
    if want("objects"):
        print(" [B] Objects")
        for shape in ("circle", "square", "pentagon", "star"):
            emit(f"object_{shape}", make_object(shape, c))
    if want("pusher"):
        print(" [C] Pusher tip")
        emit("pusher_tip_pla", make_pusher(c, "pla"))
        emit("pusher_tip_tpu", make_pusher(c, "tpu"))
        emit("pusher_pin_tool", make_pusher_pin(c))
    if want("camera"):
        print(" [D] Camera mount")
        emit("camera_handle_down", make_camera_handle(c, "down"))
        emit("camera_handle_tilt", make_camera_handle(c, "tilt"))

    # --- dimensional / by-construction checks ---
    print("\nQuality checks:")
    def check(desc, ok):
        checks.append((desc, ok))

    check(f"straight wall length == 195 mm (cfg={c['straight_wall_length_mm']})",
          c["straight_wall_length_mm"] == 195)
    check(f"corner inner leg == 85 mm (cfg={c['corner_leg_length_mm']})",
          c["corner_leg_length_mm"] == 85)
    # integral dovetail joint: the tongue must fit inside the wall width with
    # margin, and the flare must actually lock the joint (tip wider than root).
    _j = c["joint"]
    _tip = _j["root_width_mm"] + 2 * _j["tenon_length_mm"] * math.tan(
        math.radians(_j["dovetail_angle_deg"]))
    check(f"dovetail tongue fits the wall (tip {_tip:.2f} + clearance < "
          f"wall_width {c['wall_width_mm']} - 1)",
          _tip + 2 * _j["clearance_mm"] <= c["wall_width_mm"] - 1.0)
    check(f"dovetail flare locks the joint in-plane (tip {_tip:.2f} > root "
          f"{_j['root_width_mm']})", _tip > _j["root_width_mm"] + 0.5)
    # The frame INNER opening holds the acrylic; the 550 active area + all
    # coordinates come from the background ArUco markers, not the frame.
    side = 2 * c["corner_leg_length_mm"] + 2 * c["straight_wall_length_mm"]
    _cut0 = (c.get("overlay") or {}).get("cut_size_mm", [side, side])[0]
    check(f"frame opening {side} mm holds the {_cut0} mm acrylic (drop-in)",
          side >= _cut0)
    check(f"active area is marker-defined 550 mm (2*{c['half_size_mm']}=550)",
          2 * c["half_size_mm"] == c["active_size_mm"] == 550)
    check(f"wall width == 12 mm (cfg={c['wall_width_mm']})", c["wall_width_mm"] == 12)
    _ov = c.get("overlay") or {}
    _ov_top = _ov.get("thickness_mm", 0) + _ov.get("ledge_height_mm", 0)  # above board
    _margin = c["wall_height_mm"] - _ov_top - c["object_height_mm"]
    check(f"wall height {c['wall_height_mm']} mm gives >=2 mm containment over "
          f"object + overlay-on-ledge (top={_ov_top:.1f}, margin={_margin:.1f})",
          _margin >= 2.0 - 1e-9)
    # reset sockets (incl. tapered top opening) must sit OUTSIDE the marker pad
    _sock_rim = (c["object_reset_socket_diameter_mm"] / 2
                 + c.get("object_reset_socket_taper_mm", 0))
    _sock_inner = c["object_reset_socket_offset_mm"] - _sock_rim
    _pad_half = c["object_top_marker_recess_mm"] / 2
    check(f"tapered reset socket clears marker pad (inner {_sock_inner:.2f} > pad "
          f"half {_pad_half:.2f})", _sock_inner > _pad_half)
    # the socket (outer tapered rim) must also stay inside the THINNEST shape
    # along the +x socket axis -> the star. Compute the star surface radius at 0.
    _R = c["object_nominal_size_mm"] / 2
    _ir = c.get("object_star_inner_ratio", 0.5) * _R
    _star_x = math.cos(math.radians(18)) * _ir * (2 * _R / (_R + _ir))
    _sock_outer = c["object_reset_socket_offset_mm"] + _sock_rim
    check(f"reset socket stays inside the star ({_sock_outer:.2f} < star "
          f"surface {_star_x:.2f} mm at 0deg)", _sock_outer < _star_x)
    check(f"object nominal size == 58 mm (cfg={c['object_nominal_size_mm']})",
          c["object_nominal_size_mm"] == 58)
    check(f"object height == 22 mm (cfg={c['object_height_mm']})",
          c["object_height_mm"] == 22)

    # overlay / ledge / finger-dent checks (drop-in design, no lip, no re-cut)
    ov = c.get("overlay")
    if ov:
        _open = side                       # frame inner opening
        _cut = ov["cut_size_mm"][0]
        _ec = ov.get("edge_clearance_mm", 0)
        _lo = ov.get("ledge_overhang_mm", 0)
        # the acrylic drops INTO the frame opening (held laterally by the walls)
        check(f"overlay drops into the frame (cut {_cut} <= opening {_open} "
              f"- 2*edge_clearance {_ec})", _cut <= _open - 2 * _ec + 1e-9)
        # ... and rests on the inward ledges (overlap = overhang - clearance)
        _overlap = _lo - _ec
        check(f"overlay rests on the ledge (overlap {_overlap:.1f} = overhang "
              f"{_lo} - clearance {_ec} >= 3 mm)", _overlap >= 3.0)
        # Lift features: a top finger dent + a thin through-wall lift slot, centred.
        _fw = ov.get("finger_slot_width_mm", 0)
        _sw = ov.get("lift_slot_width_mm", 0)
        _sh = ov.get("lift_slot_height_mm", 0)
        check(f"top finger dent fits the wall (width {_fw} <= straight "
              f"{c['straight_wall_length_mm']} - 40)",
              0 < _fw <= c["straight_wall_length_mm"] - 40.0)
        # the lift slot stays shallow so the ledge keeps supporting the overlay
        check(f"through-wall lift slot is shallow (height {_sh} <= ledge_height "
              f"{ov['ledge_height_mm']} - 2)", 0 < _sh <= ov["ledge_height_mm"] - 2.0)

    # pusher-pin flange (Franka ISO 9409-1-50-4-M6) sanity
    _pcd = c["pusher_pin_bolt_circle_mm"]
    _nmount = c.get("pusher_pin_mount_hole_count", c["pusher_pin_bolt_count"])
    _mdia = c.get("pusher_pin_mount_hole_mm", c["pusher_pin_bolt_hole_mm"])
    check(f"flange OD ({c['pusher_pin_flange_diameter_mm']}) clears bolt circle "
          f"({_pcd}) + M6 heads",
          c["pusher_pin_flange_diameter_mm"] >= _pcd + 11)
    check(f"spigot recess ({c.get('pusher_pin_spigot_recess_mm')}) inside the "
          f"bolt circle ({_pcd})",
          c.get("pusher_pin_spigot_recess_mm", 0) < _pcd - _mdia)
    # any-orientation mount: 8 x Ø6.5 on the 50 PCD (4 take M6 + one the pin in
    # every 45 deg rotation)
    check(f"flange mount is 8 x Ø{_mdia} on 50 PCD (n={_nmount}, PCD={_pcd})",
          _nmount == 8 and _pcd == 50 and _mdia >= 6.4)

    # camera-mount handles (share the flange ring, stack with the pin tool)
    cm = c.get("camera_mount")
    if cm:
        _obj_h = c["object_height_mm"]
        check(f"handle ring matches the flange ring (stackable): n={cm['mount_hole_count']}"
              f"/{_nmount}, PCD={cm['mount_pcd_mm']}/{_pcd}, Ø{cm['mount_hole_mm']}/{_mdia}",
              cm["mount_hole_count"] == _nmount and cm["mount_pcd_mm"] == _pcd
              and abs(cm["mount_hole_mm"] - _mdia) < 1e-6)
        check(f"handle centre bore ({cm['base_bore_mm']}) clears the spigot "
              f"({c.get('pusher_pin_spigot_recess_mm', 0)})",
              cm["base_bore_mm"] >= c.get("pusher_pin_spigot_recess_mm", 0) + 1.0)
        # THE PIN MUST STAY THE LOWEST POINT: the handles sit at/above the flange
        # face, so pin + flange must lift them clear of the tallest object.
        _lift = c["pusher_pin_length_mm"] + c["pusher_pin_flange_thickness_mm"]
        check(f"pin+flange ({_lift}) lifts the handle clear of objects "
              f"({_obj_h} + 10 clr)", _lift >= _obj_h + 10.0)
        # ZED-X-Mini rear mount: cable opening + holes fit the pad; wide holes
        # (tangential) sit outside the opening, in the pad rails.
        _op = cm["zed_cable_opening_mm"]           # [tangential, radial]
        check(f"ZED cable opening ({_op[0]}x{_op[1]}) >= 25x21",
              _op[0] >= 25 and _op[1] >= 21)
        _pr, _ptan = cm["pad_radial_mm"], cm["pad_tangential_mm"]
        _hw = cm["zed_hole_dx_mm"] / 2 + cm["zed_hole_mm"] / 2   # wide, tangential
        _hn = cm["zed_hole_dy_mm"] / 2 + cm["zed_hole_mm"] / 2   # narrow, radial
        check(f"ZED holes fit the pad ({_pr}x{_ptan}) and sit outside the opening",
              _hw <= _ptan / 2 - 1 and _hn <= _pr / 2 - 1
              and cm["zed_hole_dx_mm"] / 2 > _op[0] / 2)
        # camera fixings well clear of the pin (offset outside the flange OD)
        check(f"camera offset ({cm['offset_mm']}) clears the pin/flange "
              f"(> {c['pusher_pin_flange_diameter_mm'] / 2:.1f})",
              cm["offset_mm"] > c["pusher_pin_flange_diameter_mm"] / 2)
        # tilt handle covers the arena: reset camera height gives a footprint >= 550
        # (ray-traced along-tilt near/far edges + near cross-width; VFOV/HFOV/tilt)
        h = cm["reset_cam_height_mm"]; th = math.radians(cm["tilt_deg"])
        av = math.radians(cm["cam_vfov_deg"] / 2); ah = math.radians(cm["cam_hfov_deg"] / 2)
        x_near = h * math.tan(th - av); x_far = h * math.tan(th + av)
        span = x_far - x_near
        ywid_near = 2 * math.hypot(h, x_near) * math.tan(ah)
        check(f"tilt handle covers the 550 arena at reset h={h}mm "
              f"(x-span {span:.0f}, near width {ywid_near:.0f} >= 550)",
              span >= 550 and ywid_near >= 550)

    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {desc}")
    print(f"\n{n_pass}/{len(checks)} checks passed.")
    if n_pass != len(checks):
        sys.exit(1)
    print("All checks passed. STL -> stl/   STEP -> step/")


if __name__ == "__main__":
    main()
