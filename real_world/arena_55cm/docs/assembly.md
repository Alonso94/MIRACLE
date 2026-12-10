# Assembly & Board Layout

## Goal: an exact 550 × 550 mm active area with 90° corners

The frame is intentionally split so geometry — not careful eyeballing —
guarantees the active area:

```
Each side (inner opening) = 85 + 195 + 195 + 85 = 560 mm
                            corner wall  wall corner
```

The frame inner opening is **560 mm** so the **559 mm acrylic drops in** and the
walls retain it. The **550 × 550 mm play area and all coordinates come from the
background ArUco markers**, not the frame — the frame just holds the acrylic.

- **4 corner pieces** (L-shaped, each leg 85 mm inner length) define the four
  90° corners. Because the corner is printed as a single rigid L, the corner
  angle is exactly 90° by construction.
- **8 straight walls** (195 mm each, two per side) fill the edges.
- **Integral dovetail joints** (a tongue on one end face, a groove on the other)
  align and lock adjacent pieces — no loose pins. Lower a piece so its tongue
  slides down into the neighbour's groove; lift straight up to remove.

## Top-down layout on the 620 × 800 mm board

```
        <----------------- 620 mm ----------------->
        +-------------------------------------------+    ^
        |                                           |    |
        |     C---wall---wall---C   <- back side    |    |
        |     |                 |                   |    |
        |   wall   ACTIVE AREA  wall                |  800 mm
        |   wall    550 x 550   wall                |    |
        |     |                 |                   |    |
        |     C---wall---wall---C   <- front side   |    |
        |                       (operator side)     |    |
        +-------------------------------------------+    v

  C = L-shaped corner piece.   Active inner square = 550 x 550 mm.
  The 620 x 800 board leaves margin around the arena and room for the
  camera mount / goal-card staging area.
```

The frame (560 mm inner) is centered left-to-right on the 620 mm width and biased
toward the back so the operator/robot side has working room on the 800 mm length.
Exact placement is up to you — what matters is that the **background markers
define the 550 mm active area**, and the camera sees all four corner markers.

## Step-by-step

1. **Lay out the inner square.** Mark a 560 × 560 mm square on the board with a
   set square / large triangle. This is your reference; the frame sits on its
   outside.
2. **Place the four corners first.** Set each L-corner so its inner faces sit on
   the marked square's corner. Verify diagonals are equal (√2 × 560 ≈ 791.9 mm)
   — equal diagonals ⇒ a true square.
3. **Drop in the straight walls.** Two per side, 195 mm each; lower each between
   its neighbours so its dovetail tongue slides into their grooves (orient every
   tongue the same way round). They butt cleanly: 85 + 195 + 195 + 85 = 560.
4. **Check the opening** with a tape measure: 560 mm on all four sides,
   equal diagonals.
5. **Fix it down (optional).** The base is **flat** — leave the frame loose (the
   acrylic's weight holds it) or press it onto a few dabs of putty / microsuction
   tape on the flat bottom.
6. **Place the arena-corner markers.** Stick the four corner ArUco tags
   (`markers/arena_corners_sheet.pdf`, ids 0–3) centered on the inner corners,
   facing the camera. These define the perception homography.
7. **Add goal cards** as needed (see main README for lamination/taping).

## Keeping the frame opening square (560 × 560 mm)

- Trust the **corner pieces** for square; trust the **195 mm walls** for length.
- If a side measures slightly over/under, check that each dovetail is fully
  seated (tongue bottomed in the groove) and the faces are butted with no gaps —
  gaps are the usual culprit.
- Square comes from the corners + equal diagonals; the dovetail flare keeps the
  joint from spreading.

## Overlay & reference markers (final recommended setup)

After the frame square is verified:

1. **Place goal card(s)** loose on the white board (region cards on A4, true
   scale) with each card's center crosshair on the board mark at its printed
   `board_center_mm`. No tape.
2. **Drop in the overlay.** Lower the **3 mm acrylic, 559 × 559 mm** sheet (no
   re-cut) into the frame; it rests on the border **ledges** (5 mm above the board)
   and is held by its own weight — no groove to slide into, nothing clamps it on
   top. Objects slide only on the overlay. To swap goals later: slide a finger or
   the **lift features at a wall centre** (a top notch, plus a thin slot through
   the wall so a flat stick poked in from outside gets under the overlay) to lift
   it straight out, change the card, drop it back.
3. **Place the 4 reference ArUco tags (ids 0–3)** FLAT ON THE WHITE BOARD beyond
   the front/back walls at the `markers.yaml` positions (≈ ±285, ±330 mm) — NOT
   on the arena corners. Mark these 4 points on the board (tape measure from
   arena center). For best accuracy measure the true tag centers and overwrite
   `markers.yaml`, or mount the tags on ~24 mm risers to share the object plane.
4. **Stick object tags (ids 10–13)** on each object's central top pad and the
   (the robot is located by the wrist-camera calibration, no robot tag needed).

Nothing here uses double-sided tape on the goals or the play surface.
