#!/usr/bin/env python3
"""Generate A5-landscape MIRACLE goal cards as SVG and PDF.

Cards are defined in ../configs/goals.yaml and share geometry from
../configs/arena_55cm.yaml. Each card is laid out in millimetres on a
210 x 148 mm (A5 landscape) sheet with a 200 x 140 mm safe area, a 100 mm
scale-check line, MIRACLE axes, ArUco marker placeholders at the corners,
an optional documentation QR code, and a version label.

A single backend-agnostic drawing model is rendered to both SVG (svgwrite)
and PDF (reportlab) so the two formats stay identical.

Usage:
    python generate_goals.py            # write all cards to this folder
"""
from __future__ import annotations

import base64
import io
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Page in millimetres (mutable per card via set_page). Region cards switch to A4
# landscape so the true-scale simulator region fits; others stay A5 landscape.
A5_W, A5_H = 210.0, 148.0
SAFE_W, SAFE_H = 200.0, 140.0
MARGIN_X = (A5_W - SAFE_W) / 2.0
MARGIN_Y = (A5_H - SAFE_H) / 2.0

PAGES_MM = {"A5": (210.0, 148.0), "A4": (297.0, 210.0)}
HALF_MM = 275.0


def set_page(name):
    """Set the module page globals to the named page size."""
    global A5_W, A5_H, SAFE_W, SAFE_H, MARGIN_X, MARGIN_Y
    A5_W, A5_H = PAGES_MM[name]
    margin = 5.0
    SAFE_W, SAFE_H = A5_W - 2 * margin, A5_H - 2 * margin
    MARGIN_X, MARGIN_Y = margin, margin


def region_geometry(task_cls):
    """Read the EXACT scoring region of a region task from the simulator.

    Returns the region as MIRACLE-normalized center/extent AND physical board
    placement (mm), so the printed card matches score_on_end_of_traj() by
    construction (simulator-matched goal sheets, Option A).
    """
    import mujoco as mj
    from miracle.base_env import BaseEnv
    env = BaseEnv(settle_steps=0)
    env.register_task(task_cls(max_episode_steps=10), "discrete")
    env.reset()
    mj.mj_forward(env.model, env.data)
    g = [e for e in env._entities if "goal" in e.name][0]
    cx, cy = (float(v) for v in g.get_position(d=2))
    wn = float(g.scale_size_to_normalized(g.w))      # normalized x-extent
    hn = float(g.scale_size_to_normalized(g.h))      # normalized y-extent
    color = g.colour_name
    env.close()
    # MIRACLE-normalized -> physical board mm: px = my*275, py = -mx*275, and the
    # swap maps normalized x-extent -> board y-size, normalized y-extent -> x-size.
    return {
        "color": color,
        "center_norm": (round(cx, 3), round(cy, 3)),
        "extent_norm": (round(wn, 3), round(hn, 3)),
        "board_center_mm": (round(cy * HALF_MM), round(-cx * HALF_MM)),
        "board_size_mm": (round(hn * HALF_MM), round(wn * HALF_MM)),
    }

# Approximate MIRACLE palette (see miracle/utils/style.py). Decorative only.
PALETTE = {
    "red": "#F2547D",
    "green": "#6B7A2E",
    "blue": "#4C8FBF",
    "yellow": "#D99A12",
    "grey": "#A2A3AF",
}


# ---------------------------------------------------------------------------
# Backend-agnostic drawing model: a list of primitive dicts in mm (y-down).
# ---------------------------------------------------------------------------
def rect(x, y, w, h, stroke="#000", fill="none", sw=0.3, dash=None):
    return dict(t="rect", x=x, y=y, w=w, h=h, stroke=stroke, fill=fill, sw=sw, dash=dash)


def line(x1, y1, x2, y2, stroke="#000", sw=0.3, dash=None):
    return dict(t="line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, sw=sw, dash=dash)


def text(x, y, s, size=3.5, anchor="start", color="#000", weight="normal"):
    return dict(t="text", x=x, y=y, s=s, size=size, anchor=anchor, color=color, weight=weight)


def circle(cx, cy, r, stroke="#000", fill="none", sw=0.3):
    return dict(t="circle", cx=cx, cy=cy, r=r, stroke=stroke, fill=fill, sw=sw)


def image(x, y, w, h, png_bytes):
    return dict(t="image", x=x, y=y, w=w, h=h, png=png_bytes)


# ---------------------------------------------------------------------------
# Shared furniture present on every card
# ---------------------------------------------------------------------------
def qr_png(data):
    try:
        import qrcode
    except ImportError:
        return None
    img = qrcode.make(data).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def marker_placeholder(cx, cy, size, marker_id, dict_name):
    """Outlined ArUco placeholder centered at (cx, cy)."""
    half = size / 2.0
    prims = [rect(cx - half, cy - half, size, size, stroke="#000", fill="#fff", sw=0.4)]
    # quiet-zone hint + diagonal so it reads as a placeholder, not a real tag
    prims.append(line(cx - half, cy - half, cx + half, cy + half, stroke="#bbb", sw=0.2))
    prims.append(line(cx + half, cy - half, cx - half, cy + half, stroke="#bbb", sw=0.2))
    prims.append(text(cx, cy + half + 3.5, f"{dict_name} id={marker_id}",
                      size=2.6, anchor="middle", color="#444"))
    return prims


def axes_widget(cx, cy):
    """Small indicator of MIRACLE normalized axes vs physical board.

    With the default 'miracle' convention (see arena_55cm.yaml):
      miracle_x = -physical_y/275  -> MIRACLE +x points toward the operator
      miracle_y =  physical_x/275  -> MIRACLE +y points to the right
    On this card (operator looking at it, +phys_y = up), that means MIRACLE +y
    is drawn to the right and MIRACLE +x is drawn downward.
    """
    L = 12.0
    p = []
    p.append(line(cx, cy, cx + L, cy, stroke="#1a7", sw=0.6))      # MIRACLE +y
    p.append(text(cx + L + 1.5, cy + 1.2, "+y", size=3.0, color="#1a7"))
    p.append(line(cx, cy, cx, cy + L, stroke="#a17", sw=0.6))      # MIRACLE +x
    p.append(text(cx + 1.0, cy + L + 3.0, "+x", size=3.0, color="#a17"))
    p.append(text(cx - 1.0, cy - 2.0, "MIRACLE", size=2.4, anchor="end", color="#666"))
    return p


def base_card(card, mcfg, dict_name):
    """Common elements: border, safe area, title, version, scale line, axes,
    corner marker placeholders, QR code."""
    prims = []
    label = f"{mcfg['card_label_prefix']} {mcfg['version']}"

    # Outer cut border + safe area
    prims.append(rect(0, 0, A5_W, A5_H, stroke="#000", sw=0.5))
    prims.append(rect(MARGIN_X, MARGIN_Y, SAFE_W, SAFE_H, stroke="#ccc", sw=0.2, dash="2,2"))

    # Title / version
    prims.append(text(MARGIN_X + 2, MARGIN_Y + 6, card["title"], size=6.0, weight="bold"))
    prims.append(text(A5_W - MARGIN_X - 2, A5_H - MARGIN_Y - 2, label,
                      size=2.8, anchor="end", color="#666"))
    prims.append(text(MARGIN_X + 2, A5_H - MARGIN_Y - 2,
                      f"task: {card['task']}", size=2.8, color="#666"))

    # 100 mm scale-check line (bottom-center of safe area)
    scale_len = 100.0
    sx = (A5_W - scale_len) / 2.0
    sy = A5_H - MARGIN_Y - 8
    prims.append(line(sx, sy, sx + scale_len, sy, stroke="#000", sw=0.5))
    prims.append(line(sx, sy - 2, sx, sy + 2, stroke="#000", sw=0.5))
    prims.append(line(sx + scale_len, sy - 2, sx + scale_len, sy + 2, stroke="#000", sw=0.5))
    prims.append(text(A5_W / 2.0, sy - 2.5, "100 mm scale check",
                      size=3.0, anchor="middle"))

    # MIRACLE axes widget (upper-right inside safe area)
    prims += axes_widget(A5_W - MARGIN_X - 22, MARGIN_Y + 16)

    # ArUco placeholders at the four corners (just inside safe area)
    msize = 12.0
    off = msize / 2.0 + 3.0
    corner_id = card.get("marker_id", "NN")
    for (cx, cy) in [
        (MARGIN_X + off, MARGIN_Y + off + 8),
        (A5_W - MARGIN_X - off, MARGIN_Y + off + 8),
        (MARGIN_X + off, A5_H - MARGIN_Y - off - 12),
        (A5_W - MARGIN_X - off, A5_H - MARGIN_Y - off - 12),
    ]:
        prims += marker_placeholder(cx, cy, msize, corner_id, dict_name)

    # Optional documentation QR (small, lower-right). NOT a pose marker.
    png = qr_png(f"MIRACLE-REAL-ARENA-55CM {mcfg['version']} {card['key']}")
    if png is not None:
        q = 16.0
        prims.append(image(A5_W - MARGIN_X - q, A5_H - MARGIN_Y - q - 2, q, q, png))
        prims.append(text(A5_W - MARGIN_X - q, A5_H - MARGIN_Y - q - 3,
                          "doc QR (not for pose)", size=2.2, color="#888"))
    return prims


# ---------------------------------------------------------------------------
# Per-card content
# ---------------------------------------------------------------------------
def card_content(card):
    prims = []
    key = card["key"]
    cx0, cy0 = A5_W / 2.0, A5_H / 2.0

    if key in ("move_to_region", "match_regions"):
        # SIMULATOR-MATCHED: geometry computed from the actual task (see
        # region_geometry); drawn at TRUE 1:1 board scale so the printed region
        # equals score_on_end_of_traj()'s region. Place the card so its center
        # crosshair sits on the board mark at board_center_mm.
        g = card["_geom"]
        bw, bh = g["board_size_mm"]
        col = PALETTE.get(g["color"], "#ccc")
        rx, ry = cx0 - bw / 2.0, cy0 - bh / 2.0
        prims.append(rect(rx, ry, bw, bh, stroke=col, fill=col + "44", sw=0.8))
        # center crosshair (the board placement reference)
        prims.append(line(cx0 - 8, cy0, cx0 + 8, cy0, stroke="#000", sw=0.4))
        prims.append(line(cx0, cy0 - 8, cx0, cy0 + 8, stroke="#000", sw=0.4))
        # corner registration ticks at the true region corners
        for sx in (-1, 1):
            for sy in (-1, 1):
                tx, ty = cx0 + sx * bw / 2.0, cy0 + sy * bh / 2.0
                prims.append(line(tx, ty, tx - sx * 6, ty, stroke="#000", sw=0.4))
                prims.append(line(tx, ty, tx, ty - sy * 6, stroke="#000", sw=0.4))
        nx, ny = g["center_norm"]
        pcx, pcy = g["board_center_mm"]
        prims.append(text(cx0, cy0 - bh / 2.0 - 4, f"{g['color']} region (true scale)",
                          size=4.0, anchor="middle", color=col, weight="bold"))
        prims.append(text(cx0, cy0 - 9,
                          f"MIRACLE center ({nx:+.2f}, {ny:+.2f})  |  size {bw}x{bh} mm",
                          size=3.0, anchor="middle"))
        prims.append(text(cx0, cy0 + 12,
                          f"PLACE crosshair at board mark ({pcx:+d}, {pcy:+d}) mm "
                          f"from arena center", size=3.0, anchor="middle", color="#333"))
        for i, a in enumerate(card.get("annotations", [])):
            prims.append(text(cx0, cy0 + 18 + 5 * i, a, size=2.8,
                              anchor="middle", color="#444"))

    elif key == "move_to_corner":
        nx, ny = card["corner_norm"]
        # MIRACLE top-left corner (-1, 1). On the card: +y right, +x down, so
        # MIRACLE (-1, +1) maps to physical (+x small? ) -> draw target top-left.
        tx, ty = MARGIN_X + 24, MARGIN_Y + 30
        prims.append(circle(tx, ty, 14, stroke="#a17", fill="#a1733322", sw=0.8))
        prims.append(circle(tx, ty, 4, stroke="#a17", fill="#a17", sw=0.5))
        prims.append(text(tx, ty + 22, f"corner (MIRACLE norm) = ({nx:+.1f}, {ny:+.1f})",
                          size=3.0, anchor="middle"))
        for i, a in enumerate(card.get("annotations", [])):
            prims.append(text(cx0, cy0 + 8 + 5 * i, a, size=2.8, anchor="middle", color="#444"))

    elif key in ("make_line", "calibration"):
        grid = card.get("grid", {})
        subtle = grid.get("subtle", False)
        gcol = "#e6e6e6" if subtle else "#cfcfcf"
        step = 20.0
        x = MARGIN_X
        while x <= A5_W - MARGIN_X + 1e-6:
            prims.append(line(x, MARGIN_Y, x, A5_H - MARGIN_Y, stroke=gcol, sw=0.15))
            x += step
        y = MARGIN_Y
        while y <= A5_H - MARGIN_Y + 1e-6:
            prims.append(line(MARGIN_X, y, A5_W - MARGIN_X, y, stroke=gcol, sw=0.15))
            y += step
        if key == "calibration":
            # bold center axes
            prims.append(line(MARGIN_X, cy0, A5_W - MARGIN_X, cy0, stroke="#1a7", sw=0.5))
            prims.append(line(cx0, MARGIN_Y, cx0, A5_H - MARGIN_Y, stroke="#a17", sw=0.5))
        if grid.get("reference_line"):
            prims.append(line(MARGIN_X + 20, cy0 + 10, A5_W - MARGIN_X - 20, cy0 - 10,
                              stroke="#bbb", sw=0.4, dash="3,2"))
        for i, a in enumerate(card.get("annotations", [])):
            prims.append(text(cx0, MARGIN_Y + 14 + 5 * i, a, size=2.8,
                              anchor="middle", color="#555"))
    return prims


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def _split_alpha(col):
    """#rrggbbaa -> ('#rrggbb', opacity_float). Otherwise (col, None)."""
    if isinstance(col, str) and len(col) == 9 and col.startswith("#"):
        return col[:7], int(col[7:9], 16) / 255.0
    return col, None


def render_svg(prims, path):
    import svgwrite
    dwg = svgwrite.Drawing(path, size=(f"{A5_W}mm", f"{A5_H}mm"),
                           viewBox=f"0 0 {A5_W} {A5_H}")
    for p in prims:
        t = p["t"]
        if t == "rect":
            fill, fop = _split_alpha(p["fill"])
            kw = dict(insert=(p["x"], p["y"]), size=(p["w"], p["h"]),
                      stroke=p["stroke"], fill=fill, stroke_width=p["sw"])
            if fop is not None:
                kw["fill_opacity"] = fop
            if p.get("dash"):
                kw["stroke_dasharray"] = p["dash"]
            dwg.add(dwg.rect(**kw))
        elif t == "line":
            kw = dict(start=(p["x1"], p["y1"]), end=(p["x2"], p["y2"]),
                      stroke=p["stroke"], stroke_width=p["sw"])
            if p.get("dash"):
                kw["stroke_dasharray"] = p["dash"]
            dwg.add(dwg.line(**kw))
        elif t == "text":
            dwg.add(dwg.text(p["s"], insert=(p["x"], p["y"]),
                             font_size=f"{p['size']}px", fill=p["color"],
                             text_anchor=p["anchor"], font_weight=p["weight"],
                             font_family="sans-serif"))
        elif t == "circle":
            fill, fop = _split_alpha(p["fill"])
            kw = dict(center=(p["cx"], p["cy"]), r=p["r"],
                      stroke=p["stroke"], fill=fill, stroke_width=p["sw"])
            if fop is not None:
                kw["fill_opacity"] = fop
            dwg.add(dwg.circle(**kw))
        elif t == "image":
            b64 = base64.b64encode(p["png"]).decode("ascii")
            dwg.add(dwg.image(href=f"data:image/png;base64,{b64}",
                              insert=(p["x"], p["y"]), size=(p["w"], p["h"])))
    dwg.save()


def render_pdf(prims, path):
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(path, pagesize=(A5_W * mm, A5_H * mm))

    def Y(y):  # mm y-down (model) -> pdf y-up
        return (A5_H - y) * mm

    def setcol(method, col):
        from reportlab.lib.colors import HexColor
        if col == "none":
            return False
        # support 8-digit hex (#rrggbbaa) by dropping alpha
        hexcol = col[:7] if len(col) == 9 else col
        method(HexColor(hexcol))
        return True

    for p in prims:
        t = p["t"]
        if t == "rect":
            c.setLineWidth(p["sw"] * mm / mm * 1)  # width in pts ~ sw*mm
            c.setLineWidth(p["sw"] * 2.834)
            if p.get("dash"):
                c.setDash([float(v) * 2.834 for v in p["dash"].split(",")])
            else:
                c.setDash([])
            fill = setcol(c.setFillColor, p["fill"])
            stroke = setcol(c.setStrokeColor, p["stroke"])
            c.rect(p["x"] * mm, Y(p["y"] + p["h"]), p["w"] * mm, p["h"] * mm,
                   stroke=1 if stroke else 0, fill=1 if fill else 0)
        elif t == "line":
            c.setLineWidth(p["sw"] * 2.834)
            if p.get("dash"):
                c.setDash([float(v) * 2.834 for v in p["dash"].split(",")])
            else:
                c.setDash([])
            setcol(c.setStrokeColor, p["stroke"])
            c.line(p["x1"] * mm, Y(p["y1"]), p["x2"] * mm, Y(p["y2"]))
        elif t == "text":
            setcol(c.setFillColor, p["color"])
            font = "Helvetica-Bold" if p["weight"] == "bold" else "Helvetica"
            c.setFont(font, p["size"] * 2.834)
            anchor = p["anchor"]
            if anchor == "middle":
                c.drawCentredString(p["x"] * mm, Y(p["y"]), p["s"])
            elif anchor == "end":
                c.drawRightString(p["x"] * mm, Y(p["y"]), p["s"])
            else:
                c.drawString(p["x"] * mm, Y(p["y"]), p["s"])
        elif t == "circle":
            c.setLineWidth(p["sw"] * 2.834)
            c.setDash([])
            fill = setcol(c.setFillColor, p["fill"])
            stroke = setcol(c.setStrokeColor, p["stroke"])
            c.circle(p["cx"] * mm, Y(p["cy"]), p["r"] * mm,
                     stroke=1 if stroke else 0, fill=1 if fill else 0)
        elif t == "image":
            img = ImageReader(io.BytesIO(p["png"]))
            c.drawImage(img, p["x"] * mm, Y(p["y"] + p["h"]),
                        p["w"] * mm, p["h"] * mm, mask="auto")
    c.showPage()
    c.save()


def main():
    with open(os.path.join(ROOT, "configs", "goals.yaml")) as f:
        gcfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, "configs", "markers.yaml")) as f:
        dict_name = yaml.safe_load(f)["aruco"]["dictionary"]

    mcfg = {"card_label_prefix": gcfg["card_label_prefix"], "version": gcfg["version"]}
    out = HERE
    # region tasks -> simulator-matched geometry + A4 true-scale; others -> A5.
    import importlib
    region_tasks = {"move_to_region": "MoveToRegion", "match_regions": "MatchRegions"}
    sizes = {}
    for card in gcfg["cards"]:
        key = card["key"]
        if key in region_tasks:                       # module name == card key
            mod = importlib.import_module(f"miracle.tasks.{key}")
            card["_geom"] = region_geometry(getattr(mod, region_tasks[key]))
            page = "A4"
        else:
            page = "A5"
        set_page(page)
        prims = base_card(card, mcfg, dict_name) + card_content(card)
        svg_path = os.path.join(out, f"goal_{key}.svg")
        pdf_path = os.path.join(out, f"goal_{key}.pdf")
        render_svg(prims, svg_path)
        render_pdf(prims, pdf_path)
        sizes[key] = page
        extra = f"  [sim-matched {card['_geom']['board_size_mm']}mm]" if "_geom" in card else ""
        print(f"  + {key:16s} ({page}) -> goal_{key}.svg/.pdf{extra}")

    # Quality check: each SVG declares the expected page size
    ok = True
    for card in gcfg["cards"]:
        w, h = PAGES_MM[sizes[card["key"]]]
        with open(os.path.join(out, f"goal_{card['key']}.svg")) as f:
            head = f.read(400)
        if f"{w}mm" not in head or f"{h}mm" not in head:
            print(f"  [FAIL] {card['key']} SVG != {w}x{h}mm")
            ok = False
    print("Page-size check:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
