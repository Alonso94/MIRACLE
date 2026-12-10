#!/usr/bin/env python3
"""Arrange the kit parts onto print plates for a Creality K1C (220x220x250).

Plate 1: the 4 L-corners.
Plate 2: the 8 straight walls.
Plate extras: the Franka pusher-pin tool (flange-down) + the 4 objects.
Plate test: a 2-corner + 2-wall + tool + cube quick-start subset.

The border now uses an INTEGRAL dovetail joint (no separate alignment pins), so
there are no loose pins to nest. Each plate is exported as a single STL with all
(non-overlapping) parts in print orientation, ready for Creality Print / OrcaSlicer.
Run after generate_cad.py (it reuses the same parametric builders).

    python make_plates.py
"""
from __future__ import annotations

import os

import cadquery as cq

import generate_cad as gc

BED = (220.0, 220.0, 250.0)   # Creality K1C build volume
MARGIN = 6.0                  # keep parts this far from the bed edge
STL_DIR = gc.STL_DIR


def place(wp, x, y, flip=False):
    """Return the solid translated so its min (x,y) -> (x,y) and min z -> 0.
    `flip` rotates 180 deg about X first (e.g. to print the pin tool flange-down).
    """
    if flip:
        wp = wp.rotate((0, 0, 0), (1, 0, 0), 180)
    bb = wp.val().BoundingBox()
    return wp.val().translate((x - bb.xmin, y - bb.ymin, -bb.zmin))


def plate_compound(solids):
    return cq.Compound.makeCompound(solids)


def check_fits(name, solids):
    comp = plate_compound(solids)
    bb = comp.BoundingBox()
    fits = (bb.xlen <= BED[0] - 2 * MARGIN + 1e-6 and
            bb.ylen <= BED[1] - 2 * MARGIN + 1e-6 and
            bb.zlen <= BED[2] + 1e-6)
    # no-overlap check: compound volume == sum of part volumes (nesting in the
    # empty corner notches is fine because it adds no actual material overlap)
    sep = abs(comp.Volume() - sum(s.Volume() for s in solids)) < 1.0
    ok = fits and sep
    flag = "FITS" if fits else "TOO BIG"
    if not sep:
        flag += " + OVERLAP!"
    print(f"  {name}: {len(solids)} parts, footprint {bb.xlen:.0f} x {bb.ylen:.0f} "
          f"mm, height {bb.zlen:.0f} mm -> {flag}")
    return ok, comp


def center_on_bed(comp):
    bb = comp.BoundingBox()
    return comp.translate(((BED[0] - bb.xlen) / 2 - bb.xmin,
                           (BED[1] - bb.ylen) / 2 - bb.ymin, -bb.zmin))


def main():
    c = gc.load_cfg()
    os.makedirs(STL_DIR, exist_ok=True)

    cbb = gc.make_corner(c).val().BoundingBox()
    cwx, cwy = cbb.xlen, cbb.ylen                          # ~97 x ~103 (with tongue)
    wl = gc.make_straight_wall(c).val().BoundingBox()      # ~196 x 12 (with tongue)
    wpitch = wl.ylen + 4                                   # 12 + 4 gap

    def corner(cx, cy):
        return place(gc.make_corner(c), cx, cy)

    def wall(x, y):
        return place(gc.make_straight_wall(c), x, y)

    def nest(cx, cy, obj=None, flip=False):
        """An object nested in a corner's empty notch (no material overlap)."""
        return [] if obj is None else [place(obj, cx + 15, cy + 15, flip=flip)]

    # --- Plate 1: 4 corners ONLY (2x2). Small y-gap (each corner carries a
    # +6 mm dovetail tongue).
    px = MARGIN + cwx + 8
    py = MARGIN + cwy + 2
    cpos = [(MARGIN, MARGIN), (px, MARGIN), (MARGIN, py), (px, py)]
    p1 = [corner(*p) for p in cpos]

    # --- Plate 2: all 8 straight walls (along x, stacked in y) ---
    p2 = [wall(MARGIN, MARGIN + i * wpitch) for i in range(8)]

    # --- Plate extras: the Franka pusher-pin tool + the 4 objects ---
    pe = [place(gc.make_pusher_pin(c), MARGIN, MARGIN, flip=True)]
    ox = MARGIN + 70
    for i, shape in enumerate(("circle", "square", "pentagon", "star")):
        pe.append(place(gc.make_object(shape, c), ox + (i % 2) * 64,
                        MARGIN + (i // 2) * 64))

    # --- Camera plate: the two ZED-X-Mini wrist handles ('down' prints flat/no
    # support; 'tilt' is a bent bracket that needs support). ---
    down = gc.make_camera_handle(c, "down")
    pcam = [place(down, MARGIN, MARGIN)]
    dy = down.val().BoundingBox().ylen + 6
    pcam.append(place(gc.make_camera_handle(c, "tilt"), MARGIN, MARGIN + dy))

    # --- Quick-start test plate: 2 corners + 2 walls + flange + cube ---
    A, B = (MARGIN, MARGIN), (MARGIN + cwx + 8, MARGIN)
    pt = [corner(*A), corner(*B)]
    pt += nest(*A, obj=gc.make_pusher_pin(c), flip=True)
    pt += nest(*B, obj=gc.make_object("square", c))
    wy = MARGIN + cwy + 4
    pt += [wall(MARGIN, wy), wall(MARGIN, wy + wpitch)]

    print("Plates for Creality K1C (220 x 220 x 250 mm):")
    ok1, c1 = check_fits("plate_1 (4 corners)", p1)
    ok2, c2 = check_fits("plate_2 (8 straight walls)", p2)
    oke, ce = check_fits("plate_extras (pusher-pin tool + 4 objects)", pe)
    okt, ct = check_fits("plate_test (2 corners + 2 walls + flange + cube)", pt)
    okc, cc = check_fits("plate_camera (ZED-Mini down + tilt handles)", pcam)

    outs = {
        "plate_1_corners.stl": c1,
        "plate_2_walls.stl": c2,
        "plate_extras_tool_objects.stl": ce,
        "plate_test_corner_walls_flange_cube.stl": ct,
        "plate_camera_zed_handles.stl": cc,
    }
    for name, comp in outs.items():
        path = os.path.join(STL_DIR, name)
        cq.exporters.export(center_on_bed(comp), path,
                            tolerance=0.05, angularTolerance=0.1)
        print(f"  -> {os.path.basename(path)}")
    if not (ok1 and ok2 and oke and okt and okc):
        raise SystemExit("A plate does not fit / has overlaps!")
    print("All plates fit, no overlaps. Black PLA/PETG, 0.2 mm. Frame prints "
          "SUPPORT-FREE (dovetail joints + drop-in overlay ledge; print walls/"
          "corners standing on their base). plate_1 + plate_2 = the FULL frame "
          "(4 corners + 8 walls); plate_extras = pin tool + objects; plate_camera "
          "= the two ZED-Mini handles (need support). No alignment pins.")


if __name__ == "__main__":
    main()
