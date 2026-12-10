#!/usr/bin/env python3
"""Generate ArUco fiducial marker images and printable sheets.

Default perception uses OpenCV ArUco (DICT_5X5_100, configurable in
../configs/markers.yaml). This script writes:
  - png/aruco_id_<NN>.png       individual high-res marker images
  - objects_sheet.pdf           object markers (circle/square/pentagon/star)
  - arena_corners_sheet.pdf     the four arena-corner reference markers
  - goal_ids_sheet.pdf          goal-card identity markers
  - qr_sheet.pdf                optional documentation QR codes (NOT for pose)

Every marker is rendered at the physical size from the config (default 35 mm)
so the sheets print 1:1 (verify with the 100 mm scale check on a goal card).

AprilTag users: see ../docs/camera_calibration.md for the equivalent
tag family and generation notes; the YAML id->entity mapping is unchanged.

Usage:
    python generate_markers.py
"""
from __future__ import annotations

import io
import os

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PNG_DIR = os.path.join(HERE, "png")

RENDER_PX = 700  # individual PNG resolution (scaled to physical size in PDFs)


def load_yaml(name):
    with open(os.path.join(ROOT, "configs", name)) as f:
        return yaml.safe_load(f)


def get_dictionary(name):
    const = getattr(cv2.aruco, name)
    return cv2.aruco.getPredefinedDictionary(const)


def marker_png(dictionary, marker_id, border_bits, px=RENDER_PX):
    """Return PNG bytes for a single ArUco marker with a white quiet zone."""
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, px, borderBits=border_bits)
    quiet = px // 8
    canvas = np.full((px + 2 * quiet, px + 2 * quiet), 255, dtype=np.uint8)
    canvas[quiet:quiet + px, quiet:quiet + px] = img
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    return buf.tobytes()


def qr_png(data, px=RENDER_PX):
    import qrcode
    img = qrcode.make(data).convert("L")
    img = img.resize((px, px))
    arr = np.array(img)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def write_sheet(path, title, items, marker_mm, cols=3):
    """Lay out (png_bytes, label) items on A4 portrait at physical size."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    pw, ph = A4
    c = canvas.Canvas(path, pagesize=A4)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(18 * mm, ph - 18 * mm, title)

    cell = (marker_mm + 22) * mm     # marker + label + gap
    margin = 18 * mm
    x0, y0 = margin, ph - 30 * mm
    col = row = 0
    for png, label in items:
        cx = x0 + col * cell
        cy = y0 - row * cell
        img = ImageReader(io.BytesIO(png))
        # PNG includes a 1/8 quiet zone; the *black* marker is marker_mm.
        draw_mm = marker_mm * (1 + 2 / 8.0)
        c.drawImage(img, cx, cy - draw_mm * mm, draw_mm * mm, draw_mm * mm)
        c.setFont("Helvetica", 8)
        c.drawString(cx, cy - draw_mm * mm - 4 * mm, label)
        col += 1
        if col >= cols:
            col = 0
            row += 1
            if y0 - row * cell < margin:
                c.showPage()
                c.setFont("Helvetica-Bold", 13)
                c.drawString(18 * mm, ph - 18 * mm, title + " (cont.)")
                row = 0
    c.showPage()
    c.save()


def main():
    mcfg = load_yaml("markers.yaml")
    ecfg = load_yaml("entities.yaml")
    acfg = load_yaml("arena_55cm.yaml")

    dict_name = mcfg["aruco"]["dictionary"]
    border = mcfg["aruco"]["border_bits"]
    marker_mm = mcfg["aruco"]["marker_size_mm"]
    dictionary = get_dictionary(dict_name)

    os.makedirs(PNG_DIR, exist_ok=True)
    print(f"ArUco dictionary: {dict_name}, marker size: {marker_mm} mm")

    # --- collect id -> label from configs ---
    object_items, corner_items, goal_items = [], [], []
    used_ids = {}

    for obj in ecfg["objects"]:
        mid = obj["marker_id"]
        used_ids[mid] = obj["entity_name"]
        png = marker_png(dictionary, mid, border)
        with open(os.path.join(PNG_DIR, f"aruco_id_{mid:02d}.png"), "wb") as f:
            f.write(png)
        object_items.append((png, f"id {mid}: {obj['entity_name']}"))

    for cm in (mcfg.get("reference_markers") or mcfg.get("arena_corners")):
        mid = cm["id"]
        used_ids[mid] = cm["name"]
        png = marker_png(dictionary, mid, border)
        with open(os.path.join(PNG_DIR, f"aruco_id_{mid:02d}.png"), "wb") as f:
            f.write(png)
        corner_items.append((png, f"id {mid}: {cm['name']}"))

    for gm in (mcfg.get("goal_region_markers") or mcfg.get("goal_card_markers", [])):
        mid = gm["id"]
        gname = gm.get("name") or gm.get("goal_key")
        used_ids[mid] = gname
        png = marker_png(dictionary, mid, border)
        with open(os.path.join(PNG_DIR, f"aruco_id_{mid:02d}.png"), "wb") as f:
            f.write(png)
        goal_items.append((png, f"id {mid}: {gname}"))

    obj_mm = acfg.get("object_marker_size_mm", marker_mm)  # object tags are smaller
    write_sheet(os.path.join(HERE, "objects_sheet.pdf"),
                f"MIRACLE Real Arena 55cm - Object Markers ({obj_mm:.0f} mm)",
                object_items, obj_mm)
    write_sheet(os.path.join(HERE, "arena_corners_sheet.pdf"),
                "MIRACLE Real Arena 55cm - Reference Markers (board margin)",
                corner_items, marker_mm)
    write_sheet(os.path.join(HERE, "goal_ids_sheet.pdf"),
                "MIRACLE Real Arena 55cm - Goal Card ID Markers", goal_items, marker_mm)
    print(f"  + objects_sheet.pdf       ({len(object_items)} markers)")
    print(f"  + arena_corners_sheet.pdf ({len(corner_items)} markers)")
    print(f"  + goal_ids_sheet.pdf      ({len(goal_items)} markers)")

    # --- optional QR documentation sheet ---
    qr = mcfg.get("qr_codes", {})
    if qr.get("enabled"):
        qitems = []
        for entry in qr.get("payloads", []):
            png = qr_png(entry["data"])
            qitems.append((png, f"{entry['label']}: {entry['data'][:40]}"))
        write_sheet(os.path.join(HERE, "qr_sheet.pdf"),
                    "MIRACLE Real Arena 55cm - Documentation QR (NOT for pose)",
                    qitems, 40, cols=2)
        print(f"  + qr_sheet.pdf            ({len(qitems)} QR codes)")

    # --- quality check: object marker ids match entities.yaml ---
    print("\nQuality checks:")
    ok = True
    ent_ids = {o["entity_name"]: o["marker_id"] for o in ecfg["objects"]}
    for name, mid in ent_ids.items():
        png_ok = os.path.exists(os.path.join(PNG_DIR, f"aruco_id_{mid:02d}.png"))
        status = png_ok
        ok = ok and status
        print(f"  [{'PASS' if status else 'FAIL'}] {name} -> id {mid} png present")

    # disjoint-range sanity (objects 10-19, corners 0-9, goals 30-39)
    ranges = mcfg["id_ranges"]
    def in_range(mid, rng):
        return rng[0] <= mid <= rng[1]
    for o in ecfg["objects"]:
        good = in_range(o["marker_id"], ranges["objects"])
        ok = ok and good
        if not good:
            print(f"  [FAIL] {o['entity_name']} id {o['marker_id']} outside "
                  f"object range {ranges['objects']}")
    print("  [PASS] object marker ids within configured range" if ok else
          "  [FAIL] id range check")
    print("\nAll marker IDs consistent with entities.yaml." if ok else "CHECK FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
