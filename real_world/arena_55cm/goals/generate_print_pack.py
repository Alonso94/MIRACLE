#!/usr/bin/env python3
"""Build ONE A4 PDF (print_pack.pdf) with every marker and goal you need.

Pages:
  * MARKER cut-outs (full printable size, labelled where each goes):
      - 4 ARENA-CORNER tags (placed INSIDE the play area at the 4 corners),
      - 4 OBJECT tags (stick on each object top);
  * a ROBOT-BASE mounting template (1:1): the two base tags at their true
    spacing, joined by a line you align with the FRONT FACE of the robot;
  * a PLACEMENT-GUIDANCE text page (instructions + coordinate table), followed
    by a 1:1 PLACEMENT MAP tiled across A4 (arena outline + corner-tag squares +
    goal-region OUTLINES) -- a board template you can lay down to mark spots;
  * GOAL-REGION prints: a clean COLOURED RECTANGLE with the goal ArUco CENTRED
    in it, true 1:1 scale, auto-tiled across A4 for large regions.

Geometry is read live from the MIRACLE tasks, so prints match scoring.

    python generate_print_pack.py        # -> ../print_pack.pdf
"""
from __future__ import annotations

import io
import math
import os
import sys

import cv2
import yaml

from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "markers"))
from generate_markers import marker_png  # noqa: E402

HALF = 275.0
A4 = (210.0, 297.0)            # portrait, mm
BROTHER_SCALE = 1.046          # pre-scale for fit-to-page-only apps; see __main__
# SCALE pre-enlarges ALL printed content by this factor so that apps which can
# ONLY fit-to-page (e.g. Brother iPrint&Scan) land at true 1:1 after their fixed
# ~6% shrink. The tiler re-splits enlarged content into more A4 sheets (no
# clipping), single pages scale about their centre, and the 50 mm scale bar is
# drawn at 50*SCALE so it still measures 50 mm on paper. 1.0 = exact-size pack.
SCALE = 1.0
TILE_MARGIN = 10.0   # print margin for single / goal pages (room for the scale bar)
TILE_OVERLAP = 0.0   # 0 = BUTT-JOIN: cut on the trim box and butt the sheets. A
                     # non-zero overlap is double-counted if sheets are butted
                     # (that is what made the assembled board 595 instead of 550).
MAP_MARGIN = 4.5     # tighter margin for the 1:1 placement map -> 3x2 = 6 sheets
PALETTE = {"red": "#F2547D", "green": "#6B7A2E", "blue": "#4C8FBF",
           "yellow": "#D99A12", "grey": "#A2A3AF", "none": "#888888"}


def C(h):
    """HexColor that also accepts 3-digit shorthand (#abc -> #aabbcc)."""
    if isinstance(h, str) and h.startswith("#") and len(h) == 4:
        h = "#" + "".join(ch * 2 for ch in h[1:])
    return HexColor(h)


def load(name):
    with open(os.path.join(ROOT, "configs", name)) as f:
        return yaml.safe_load(f)


def set_alpha(c, a):
    try:
        c.setFillAlpha(a)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Portrait helpers (mm, top-left origin) for the simple pages
# ---------------------------------------------------------------------------
def begin_portrait(c):
    c.setPageSize((A4[0] * mm, A4[1] * mm))
    c.saveState()
    if SCALE != 1.0:                 # pre-scale the whole page about its centre
        cx, cy = A4[0] / 2 * mm, A4[1] / 2 * mm
        c.translate(cx, cy); c.scale(SCALE, SCALE); c.translate(-cx, -cy)


def end_portrait(c):
    c.restoreState()
    c.showPage()


def Yp(y):
    return (A4[1] - y) * mm


def text(c, x, y, s, size=9, anchor="center", bold=False, color="#000"):
    c.setFillColor(C(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    fn = {"center": c.drawCentredString, "right": c.drawRightString}.get(anchor, c.drawString)
    fn(x * mm, Yp(y), s)


def _glue_guide(c, cx, cy, draw, kind):
    """Orientation guide in the tag's margin so it is glued the right way round.
    Marks sit >=1 module beyond the ArUco border (outside the quiet zone), so
    detection is unaffected.
      * 'dots'  -- two filled dots along the tag's LOCAL +x edge (TL->TR, the axis
        perception measures); the assembler aligns the dot-dot line with the
        object's socket-socket line (the 180deg flip is harmless, sockets symmetric).
      * 'arrow' -- an 'up' arrow above a corner tag; glue all four the same way up
        (axis-aligned), which the wrist hand-eye board assumes."""
    c.setFillColor(C("#000")); c.setStrokeColor(C("#000"))
    if kind == "dots":
        gx, r = draw / 2 + 0.6, 1.0                 # just inside the cut line, mid-height
        for sx in (-1, 1):
            c.circle((cx + sx * gx) * mm, Yp(cy), r * mm, fill=1, stroke=0)
    elif kind == "arrow":
        tip = cy - draw / 2 - 5.0                    # in the page margin above the tag
        c.setLineWidth(1.1)
        c.line(cx * mm, Yp(tip + 3.0), cx * mm, Yp(tip))           # shaft (up = smaller y)
        c.line(cx * mm, Yp(tip), (cx - 1.3) * mm, Yp(tip + 1.3))   # head
        c.line(cx * mm, Yp(tip), (cx + 1.3) * mm, Yp(tip + 1.3))
        text(c, cx + 4.5, tip + 2.5, "up", size=6, anchor="left", color="#555")


def cutout(c, png, cx, cy, black_mm, title, sub="", guide=None):
    draw = black_mm * (1 + 2 / 8.0)
    c.drawImage(ImageReader(io.BytesIO(png)), (cx - draw / 2) * mm,
                Yp(cy + draw / 2), draw * mm, draw * mm)
    c.setStrokeColor(C("#bbbbbb")); c.setLineWidth(0.4); c.setDash([3, 2])
    c.rect((cx - draw / 2 - 1) * mm, Yp(cy + draw / 2 + 1), (draw + 2) * mm, (draw + 2) * mm)
    c.setDash([])
    if guide:
        _glue_guide(c, cx, cy, draw, guide)
    text(c, cx, cy + draw / 2 + 5, title, size=9, bold=True)
    if sub:
        text(c, cx, cy + draw / 2 + 9, sub, size=7, color="#555")


# ---------------------------------------------------------------------------
# Live task geometry
# ---------------------------------------------------------------------------
def board_xy(nx, ny):
    return ny * HALF, -nx * HALF      # MIRACLE normalized -> board mm (px,py)


def region_list(task_cls, task_name):
    import mujoco as mj
    from miracle.base_env import BaseEnv
    env = BaseEnv(settle_steps=0)
    env.register_task(task_cls(max_episode_steps=10), "discrete")
    env.reset(); mj.mj_forward(env.model, env.data)
    out = []
    for e in env._entities:
        if "goal" in e.name:
            cx, cy = e.get_position(d=2)
            wn = e.scale_size_to_normalized(e.w); hn = e.scale_size_to_normalized(e.h)
            out.append(dict(task=task_name, color=e.colour_name, board=board_xy(cx, cy),
                            size_mm=(round(hn * HALF), round(wn * HALF))))
    env.close()
    return out


def allocate_goal_ids(regions, mcfg):
    """One UNIQUE aruco id per distinct printed goal card, so no two cards ever
    share a marker. A colour can have several distinct region cards (e.g.
    FixColour puts TWO green regions on the board at once), so keying the id by
    colour alone would stamp the same marker on all of them -- perception's
    detector returns one detection per id and could not tell them apart. Instead
    the Nth distinct card of a colour takes that colour's Nth id from
    markers.yaml::goal_region_markers (listed order). Deterministic in region
    order, so the stamped marker, the guidance table and the perception config
    all agree. Returns {(colour, size_mm): id}."""
    from collections import defaultdict
    ids_by_color = defaultdict(list)
    for g in mcfg["goal_region_markers"]:
        ids_by_color[g["color_name"]].append(g["id"])
    card_id, seen, used = {}, set(), defaultdict(int)
    for r in regions:
        key = (r["color"], r["size_mm"])
        if key in seen:
            continue
        seen.add(key)
        avail = ids_by_color.get(r["color"], [])
        n = used[r["color"]]
        if n >= len(avail):
            raise SystemExit(
                f"markers.yaml lists {len(avail)} '{r['color']}' goal_region_markers "
                f"id(s) but the print pack needs at least {n + 1} (distinct "
                f"{r['color']} region cards across the tasks). Add another "
                f"goal_region_markers entry for '{r['color']}' (and a matching "
                f"goal_regions entry in entities.yaml).")
        card_id[key] = avail[n]
        used[r["color"]] += 1
    return card_id


# ---------------------------------------------------------------------------
# Generic A4 poster tiler: draw_fn(c) draws in CONTENT mm coords (origin at the
# content bottom-left), using reportlab pt via *mm. Content larger than A4 is
# split into BUTT-JOIN tiles: each sheet is cut on its solid trim box and butted
# to its neighbours (no overlap), so the assembled size equals the true size.
# Furniture (labels, scale bar) stays in the margin when there is printable room
# (m >= 7); for the tight-margin placement map it goes lightly inside the content.
# ---------------------------------------------------------------------------
def tiled_content(c, W, H, draw_fn, label, margin=None):
    m, ov = (TILE_MARGIN if margin is None else margin), TILE_OVERLAP
    # Tile against the PRE-SCALED content size so an enlarged poster simply gets
    # more tiles (never clipped); draw_fn still works in true content mm because
    # we apply c.scale(SCALE) below.
    Wc, Hc = W * SCALE, H * SCALE
    best = None
    for pwh in [A4, (A4[1], A4[0])]:
        pw, ph = pwh[0] - 2 * m, pwh[1] - 2 * m
        cols = 1 if Wc <= pw else math.ceil((Wc - ov) / (pw - ov))
        rows = 1 if Hc <= ph else math.ceil((Hc - ov) / (ph - ov))
        if best is None or cols * rows < best[0]:
            best = (cols * rows, cols, rows, pwh, pw, ph)
    _, cols, rows, pwh, pw, ph = best
    sx, sy = pw - ov, ph - ov
    tiled = cols * rows > 1
    in_margin = m >= 7                 # enough printable room for furniture in the margin
    for j in range(rows):
        for i in range(cols):
            c.setPageSize((pwh[0] * mm, pwh[1] * mm))
            cox, coy = i * sx, j * sy          # tile offset in pre-scaled mm
            c.saveState()
            path = c.beginPath(); path.rect(m * mm, m * mm, pw * mm, ph * mm)
            c.clipPath(path, stroke=0, fill=0)
            c.translate((m - cox) * mm, (m - coy) * mm)
            c.scale(SCALE, SCALE)              # draw_fn draws in true content mm
            draw_fn(c)
            c.restoreState()
            T = pwh[1] - m                     # top edge of the content area
            # --- cut guide: solid trim box (only when tiled) + inward corner ticks
            c.setStrokeColor(C("#000")); c.setDash([])
            if tiled:
                c.setLineWidth(0.5); c.rect(m * mm, m * mm, pw * mm, ph * mm)
            c.setLineWidth(0.4)
            for (mx, my) in [(m, m), (m + pw, m), (m, m + ph), (m + pw, m + ph)]:
                ix = 4 if mx == m else -4      # ticks point INWARD (stay printable)
                iy = 4 if my == m else -4
                c.line(mx * mm, my * mm, (mx + ix) * mm, my * mm)
                c.line(mx * mm, my * mm, mx * mm, (my + iy) * mm)
            # --- tile label ---
            lab = f"{label}  ({i+1},{j+1})/({cols},{rows})  true {round(W)}x{round(H)} mm"
            if in_margin:
                c.setFont("Helvetica-Bold", 7); c.setFillColor(C("#000"))
                c.drawString(m * mm, (T + 1.5) * mm, lab)
            else:
                c.setFont("Helvetica", 6); c.setFillColor(C("#777"))
                c.drawString((m + 2) * mm, (T - 4) * mm, lab)
            # --- butt-join instructions (tiled only) ---
            if tiled:
                msg = ("BUTT-JOIN: cut each sheet on the solid box, trim the outer "
                       "sheets to the bold outline, butt edges and tape (NO overlap).")
                c.setFont("Helvetica", 6); c.setFillColor(C("#a00"))
                if in_margin:
                    c.drawString(m * mm, (m - 5) * mm, msg)        # bottom margin
                else:
                    c.drawString((m + 2) * mm, (m + 2) * mm, msg)  # inside, bottom-left
            # --- scale bar: single-tile pages only (goals); needs margin room ---
            if not tiled and in_margin:
                blen = 50 * SCALE              # drawn at 50*SCALE -> prints 50 mm
                bx1 = (pwh[0] - m) * mm; bx0 = bx1 - blen * mm; by = (T + 2) * mm
                c.setStrokeColor(C("#000")); c.setLineWidth(0.8)
                c.line(bx0, by, bx1, by)
                c.line(bx0, by - 2 * mm, bx0, by + 2 * mm)
                c.line(bx1, by - 2 * mm, bx1, by + 2 * mm)
                c.setFont("Helvetica", 6); c.setFillColor(C("#000"))
                c.drawRightString(bx0 - 1 * mm, (T + 1) * mm, "50 mm")
            c.showPage()
    return cols * rows


# ---------------------------------------------------------------------------
# One page with ALL cut-out tags: 4 corner + the object tags. (Goal tags are
# centred inside the goal-region prints; base tags/jig are retired -- the wrist
# camera + corner tags do the robot calibration now.)
# ---------------------------------------------------------------------------
def page_markers(c, dict_, mcfg, ecfg, marker_mm, obj_mm, border):
    begin_portrait(c)
    text(c, 105, 14, "ArUco tags - cut out and place", size=15, bold=True)
    text(c, 105, 21, "Corner tags: 'up' arrow points the SAME way for all four (axis-"
         "aligned). Object tags: the two dots align with the object's socket grooves.",
         size=8, color="#555")
    refs = sorted(mcfg["reference_markers"],
                  key=lambda r: (not r.get("near_robot"), r["physical_xy_mm"][0]))
    for x, r in zip([26, 79, 131, 184], refs):
        px, py = r["physical_xy_mm"]
        cutout(c, marker_png(dict_, r["id"], border), x, 58, marker_mm,
               f"id {r['id']}: corner", f"({px:+.0f},{py:+.0f}) mm", guide="arrow")
    text(c, 105, 100, f"Objects ({len(ecfg['objects'])}) - 20 mm (dots = socket axis); "
         "the type is labelled below each tag", size=10, bold=True)
    ox = [32, 82, 132, 182]                        # 4-column grid -> 4x4 = 16 tags
    for i, o in enumerate(ecfg["objects"]):
        cutout(c, marker_png(dict_, o["marker_id"], border),
               ox[i % 4], 125 + (i // 4) * 42, obj_mm,
               f"id {o['marker_id']}", o["entity_name"], guide="dots")
    text(c, 105, 290, "Goal tags (ids 30-33) are printed centred inside the "
         "goal-region prints - not here.", size=8, color="#555")
    end_portrait(c)


# ---------------------------------------------------------------------------
# Compact placement guidance: ONE page (small diagram + coordinate table).
# Goal regions are OUTLINES only.
# ---------------------------------------------------------------------------
def page_guidance(c, mcfg, card_id, regions):
    begin_portrait(c)
    text(c, 105, 16, "Placement guidance", size=15, bold=True)
    text(c, 105, 23, "Board frame: +x right, +y toward the robot; origin at arena "
         "centre. Robot calibration is automatic (wrist camera + corner tags).",
         size=8, color="#555")
    S, ox, oy = 0.20, 105.0, 122.0
    def P(px, py):
        return ox + px * S, oy - py * S
    top, bot = oy - HALF * S, oy + HALF * S
    c.setStrokeColor(C("#000")); c.setLineWidth(1.0); c.setDash([])
    x0, _ = P(-HALF, HALF); x1, _ = P(HALF, -HALF)
    c.rect(x0 * mm, Yp(bot), (x1 - x0) * mm, (bot - top) * mm)
    text(c, ox, bot + 5, "550 x 550 active area", size=6.5, color="#999")
    text(c, ox, top + 6, "NEAR robot (+y)", size=7, bold=True, color="#1a7")    # inside top
    text(c, ox, bot - 4, "FAR (-y)", size=7, bold=True, color="#a17")           # inside bottom
    for r in mcfg["reference_markers"]:
        x, y = P(*r["physical_xy_mm"])
        c.setFillColor(C("#ffffff")); c.setStrokeColor(C("#333")); c.setLineWidth(0.6)
        c.rect((x - 3) * mm, Yp(y + 3), 6 * mm, 6 * mm, fill=1, stroke=1)
        text(c, x, y + 6, f"id{r['id']}", size=5, color="#333")
    for r in regions:                       # goal regions: OUTLINES only
        x, y = P(*r["board"]); sx, sy = r["size_mm"]
        col = PALETTE.get(r["color"], "#888")
        c.setStrokeColor(C(col)); c.setLineWidth(1.0); c.setDash([4, 2])
        c.rect((x - sx * S / 2) * mm, Yp(y + sy * S / 2), sx * S * mm, sy * S * mm)
        c.setDash([])
    ty = 192
    text(c, 18, ty, "Where things go:", size=10, bold=True, anchor="left"); ty += 7
    for line in [
        "- Corner tags id0-3: at the 4 corners, board +/-245 mm (under the overlay).",
        "- Object tags id10-19: stick on each object's top pad.",
        "- Goal prints: lay each coloured rectangle so its CENTRE (the ArUco) sits",
        "  on the listed centre below.",
        "- Placement map (6 sheets): cut each on its solid box, trim the outer sheets",
        "  to the bold 550 mm outline, BUTT edges and tape (no overlap). Assembled",
        "  square must be 550 x 550 mm; each grid cell = 50 mm.",
        "- Homography: compute once at setup with the corner tags clear of objects.",
    ]:
        text(c, 18, ty, line, size=8.5, anchor="left", color="#333"); ty += 5.5
    ty += 4
    for col, lab in [(20, "task"), (72, "colour (tag id)"), (124, "centre mm"), (172, "size mm")]:
        text(c, col, ty, lab, size=8.5, bold=True, anchor="left")
    ty += 2; c.setStrokeColor(C("#999")); c.setLineWidth(0.3)
    c.line(18 * mm, Yp(ty), 192 * mm, Yp(ty)); ty += 6
    for r in regions:
        gid = card_id.get((r["color"], r["size_mm"]), "-")
        text(c, 20, ty, r["task"], size=8.5, anchor="left")
        text(c, 72, ty, f"{r['color']} ({gid})", size=8.5, anchor="left")
        text(c, 124, ty, f"({r['board'][0]:+.0f}, {r['board'][1]:+.0f})", size=8.5, anchor="left")
        text(c, 172, ty, f"{r['size_mm'][0]} x {r['size_mm'][1]}", size=8.5, anchor="left")
        ty += 6
    end_portrait(c)


def page_placement_map(c, mcfg, regions):
    """1:1 arena board template (tiled across A4): outline + corner-tag squares
    + goal-region OUTLINES. Tape together and lay it in the arena to mark spots."""
    def to_c(px, py):
        return px + HALF, py + HALF

    def draw_fn(cc):
        cc.setDash([])
        cc.setStrokeColor(C("#e6e6e6")); cc.setLineWidth(0.2)
        for g in range(0, 551, 50):
            cc.line(g * mm, 0, g * mm, 550 * mm); cc.line(0, g * mm, 550 * mm, g * mm)
        cc.setStrokeColor(C("#000")); cc.setLineWidth(1.2); cc.rect(0, 0, 550 * mm, 550 * mm)
        cc.setFont("Helvetica-Bold", 10); cc.setFillColor(C("#1a7"))
        cc.drawCentredString(275 * mm, 540 * mm, "NEAR robot (+y)")
        cc.setFillColor(C("#a17")); cc.drawCentredString(275 * mm, 6 * mm, "FAR (-y)")
        cc.setStrokeColor(C("#000")); cc.setLineWidth(0.8)
        for r in mcfg["reference_markers"]:
            x, y = to_c(*r["physical_xy_mm"])
            cc.rect((x - 17.5) * mm, (y - 17.5) * mm, 35 * mm, 35 * mm)
            cc.setFont("Helvetica-Bold", 8); cc.setFillColor(C("#000"))
            cc.drawCentredString(x * mm, y * mm, f"id{r['id']}")
        for r in regions:
            x, y = to_c(*r["board"]); sx, sy = r["size_mm"]
            col = PALETTE.get(r["color"], "#888")
            cc.setStrokeColor(C(col)); cc.setLineWidth(1.0); cc.setDash([5, 3])
            cc.rect((x - sx / 2) * mm, (y - sy / 2) * mm, sx * mm, sy * mm)
            cc.setDash([])
            cc.setFont("Helvetica", 7); cc.setFillColor(C(col))
            cc.drawCentredString(x * mm, (y - sy / 2 + 3) * mm, f"{r['task']}: {r['color']}")
            cc.setFillColor(C("#000")); cc.circle(x * mm, y * mm, 1.5 * mm, fill=1, stroke=0)

    return tiled_content(c, 550, 550, draw_fn, "PLACEMENT MAP (1:1 board template)",
                         margin=MAP_MARGIN)


# ---------------------------------------------------------------------------
# Goal-region prints (coloured rectangle + centred ArUco), A4-tiled
# ---------------------------------------------------------------------------
def goal_print(c, W, H, color_hex, mk_png, mk_mm, label):
    draw = mk_mm * (1 + 2 / 8.0)

    def draw_fn(cc):
        cc.setFillColor(C(color_hex)); cc.setStrokeColor(C(color_hex)); cc.setLineWidth(1.0)
        set_alpha(cc, 0.55); cc.rect(0, 0, W * mm, H * mm, fill=1, stroke=1); set_alpha(cc, 1.0)
        cc.drawImage(ImageReader(io.BytesIO(mk_png)), (W / 2 - draw / 2) * mm,
                     (H / 2 - draw / 2) * mm, draw * mm, draw * mm)

    tiled_content(c, W, H, draw_fn, label)


def main():
    acfg, mcfg, ecfg = load("arena_55cm.yaml"), load("markers.yaml"), load("entities.yaml")
    dict_ = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mcfg["aruco"]["dictionary"]))
    border = mcfg["aruco"]["border_bits"]
    marker_mm = mcfg["aruco"]["marker_size_mm"]
    obj_mm = acfg.get("object_marker_size_mm", marker_mm)

    from miracle.tasks.move_to_region import MoveToRegion
    from miracle.tasks.match_regions import MatchRegions
    from miracle.tasks.fix_colour import FixColour
    regions = (region_list(MoveToRegion, "MoveToRegion")
               + region_list(MatchRegions, "MatchRegions")
               + region_list(FixColour, "FixColour"))
    # One UNIQUE aruco id per distinct printed card -> no two cards (not even two
    # same-colour region cards) ever share a marker. See allocate_goal_ids.
    card_id = allocate_goal_ids(regions, mcfg)

    # Exact-size pack (SCALE=1) plus a pre-scaled twin for apps that can ONLY
    # fit-to-page (e.g. Brother iPrint&Scan). See SCALE / BROTHER_SCALE above.
    build_pack(os.path.join(ROOT, "print_pack.pdf"), 1.0,
               dict_, mcfg, ecfg, marker_mm, obj_mm, border, card_id, regions,
               "print with 100% / Actual size")
    build_pack(os.path.join(ROOT, "print_pack_brother.pdf"), BROTHER_SCALE,
               dict_, mcfg, ecfg, marker_mm, obj_mm, border, card_id, regions,
               "print with app/Brother DEFAULT (fit to page); verify bar = 50 mm")


def build_pack(out, scale, dict_, mcfg, ecfg, marker_mm, obj_mm, border, card_id,
               regions, how):
    global SCALE
    SCALE = scale
    c = canvas.Canvas(out, pagesize=(A4[0] * mm, A4[1] * mm))

    page_markers(c, dict_, mcfg, ecfg, marker_mm, obj_mm, border)
    page_guidance(c, mcfg, card_id, regions)
    n_map = page_placement_map(c, mcfg, regions)

    seen = set()
    for r in regions:
        key = (r["color"], r["size_mm"])
        if key in seen:
            continue
        seen.add(key)
        gid = card_id[key]
        W, H = r["size_mm"]
        goal_print(c, W, H, PALETTE.get(r["color"], "#ccc"),
                   marker_png(dict_, gid, border), marker_mm, f"goal_{r['color']} (id {gid})")

    c.save()
    SCALE = 1.0
    tag = f" content x{scale:g}" if scale != 1.0 else ""
    print(f"  + {os.path.basename(out)}{tag}  (placement map = {n_map} tiles)  -> {how}")


if __name__ == "__main__":
    # Default 1.046, tuned to the measured Brother fit-to-page shrink. Override
    # with the reading off the printed bar:  new = current * 50 / measured, e.g.
    #   python generate_print_pack.py --brother-scale 1.03
    if "--brother-scale" in sys.argv:
        BROTHER_SCALE = float(sys.argv[sys.argv.index("--brother-scale") + 1])
    main()
