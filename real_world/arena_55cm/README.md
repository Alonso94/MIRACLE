# MIRACLE Real Arena — 55 cm tabletop kit (v0.1)

An open-source, 3D-printable real-world counterpart to the MIRACLE simulated
tabletop. Print the black arena frame (dovetail-joined, drop-in overlay), objects,
and pusher tip; lay laminated goal cards loose on a white board under a clear
**PETG 2 mm overlay** (no tape on goals); stick on fiducial markers; and
reconstruct a **MIRACLE-compatible object-centric state** from a single camera
using off-the-shelf OpenCV ArUco detection.

This package is **additive and optional** — it does not touch the MIRACLE
simulator. Everything is parametric and uses open formats (STL, STEP, SVG, PDF,
YAML).

> **New here? Follow [INSTRUCTIONS.md](INSTRUCTIONS.md)** — a single,
> self-contained guide from 3D printing → assembly → calibration → running
> experiments (works for all tasks, with or without a real Franka).

```
real_world/arena_55cm/
  cad/          generate_cad.py            -> parametric CadQuery generator
  stl/          *.stl                      -> printable meshes
  step/         *.step                     -> editable CAD
  goals/        generate_print_pack.py -> print_pack[_brother].pdf (markers + task maps)
  markers/      generate_markers.py, *.pdf, png/ -> individual ArUco sheets
  print_pack.pdf          print at 100%: all markers + per-task placement maps
  print_pack_brother.pdf  same, pre-scaled for fit-to-page-only apps (Brother)
  (runtime code lives in the installed package at miracle/real_world/:
   perception/ (perception.py + one BaseCamera per source: opencv/realsense/
   zed), control/ (base_arm_control.py, franka_control.py, robot_server.py,
   attractor.py, wrist_calibration.py), real_world_env.py;
   self-tests in miracle/real_world/tests/; runtime configs in miracle/real_world/configs/;
   interactive/hardware scripts -- incl. the one-command calibrate_rig.py --
   in scripts/real_world/)
  configs/      arena_55cm.yaml, markers.yaml, entities.yaml, goals.yaml
  docs/         coordinate_frames.md, print_settings.md, assembly.md
  README.md     (this file)
```

## Overview

| Part | What it gives you |
|------|-------------------|
| **CAD** (`cad/generate_cad.py`) | STL+STEP for a frame (4 corners + 8 walls, integral dovetail joints — no pins), 4 objects, a pusher tip. Runs build-volume and dimensional checks. |
| **Goal cards** (`goals/`) | A5-landscape SVG+PDF cards for MoveToRegion, MatchRegions, MoveToCorner, MakeLine, plus a calibration grid. |
| **Markers** (`markers/`) | ArUco marker PNGs + printable sheets for objects, arena corners, and goal-card IDs (`generate_markers.py` can also emit an optional documentation QR sheet). |
| **Perception** (`miracle/real_world/`) | Detect markers → homography → physical mm → MIRACLE normalized state → JSON / `.npz` / dict. |
| **Configs** (`configs/`) | Single source of truth for all dimensions, marker IDs, entities, and goals. |

### Regenerate everything

```bash
pip install cadquery opencv-contrib-python svgwrite reportlab qrcode pyyaml numpy
cd real_world/arena_55cm
python cad/generate_cad.py          # -> stl/ , step/  (+ quality checks)
python cad/make_plates.py           # -> stl/plate_*.stl  (Creality K1C plates)
python goals/generate_print_pack.py # -> print_pack.pdf + print_pack_brother.pdf
python markers/generate_markers.py  # -> markers/*.pdf , markers/png/  (optional)
python ../../miracle/real_world/tests/selftest_perception.py  # validates the coordinate math
```

## Why a 55 cm arena?

- **550 × 550 mm** is a comfortable, reachable tabletop workspace for a Franka
  (and similar arms) while staying small enough to image cleanly with one
  camera.
- It maps to MIRACLE's `[-1, 1]` workspace with a clean **half-size = 275 mm**
  scale factor, so `physical_mm / 275` is the normalized coordinate.
- The frame decomposes into pieces (≤ 190 mm) that fit a common
  **250 × 250 × 250 mm** printer build volume — reproducible in most labs
  without a large-format printer.

## Bill of materials & print settings

See [docs/print_settings.md](docs/print_settings.md). In short: 4 corners + 8
straight walls (integral dovetail joints, no pins) for the frame, 4 objects, 2
pusher tips, on a ~620 × 800 mm board, black PLA/PETG recommended, support-free.

## Assembly & keeping the active area exact

Full step-by-step (with an ASCII board layout) is in
[docs/assembly.md](docs/assembly.md). Key idea: **geometry guarantees the
arena**, not careful alignment —

```
each side = corner 85 + wall 190 + wall 190 + corner 85 = 550 mm
```

- Place the **4 L-corners** first (they enforce 90°), check equal diagonals
  (√2 × 550 ≈ 777.8 mm) for a true square.
- Drop in the **8 straight walls**, lowering each so its **dovetail tongue
  slides into the next piece's groove** (tongues all point the same way round).
- The base is **flat** (no tape channel) — leave the frame loose (the acrylic's
  weight holds it) or stick it down with putty / tape on the flat bottom.
- No connector or protrusion enters the active arena.

## Goals & overlay (the single recommended setup — no tape)

1. Print `goals/goal_<task>.pdf` **at 100 % / actual size**. Region cards
   (MoveToRegion, MatchRegions) print on **A4 at true 1:1 board scale** and are
   **simulator-matched** (geometry read from the task, so the printed region
   equals `score_on_end_of_traj()`). Verify with the **100 mm scale-check line**.
2. Laminate, then lay the card(s) **loose** on the white board — place each
   card's center crosshair on the board mark at the printed `board_center_mm`.
3. **Drop** the **3 mm acrylic, 559 × 559 mm** overlay (no re-cut) into the frame;
   it rests on the border **ledges** and is held by its own weight (no groove to
   slide into, nothing on top). Objects slide ONLY on the overlay. To swap goals:
   use the **lift features at a wall centre** (a top notch, plus a thin slot
   through the wall to poke a flat stick in from outside under the overlay) to
   lift it out, change
   the card, replace. **No tape touches the goals or the play surface.**

## Avoiding objects catching

- **One uniform surface** — objects slide only on the flat acrylic overlay; there
  is no exposed laminate/tape edge to catch on (the overlay rests on the border
  ledges, ~1 mm inside the walls, below the play surface).
- **Rounded/chamfered object bottoms** — every object has a 1.8 mm bottom
  chamfer and a broken lower edge; print **flat side down** and keep the first
  layer smooth (see [docs/print_settings.md](docs/print_settings.md)).
- **Smooth flat bottoms** — all shapes share one bottom-contact strategy so
  friction is comparable (matches the simulator's uniform-contact assumption).
  Do not add felt/tape to one object unless you add the same to all.

## Perception pipeline

```
photo ─▶ ArUco detect ─▶ homography (reference tags 0-3 → mm)
      ─▶ object tags → physical mm ─▶ MIRACLE normalized ─▶ state JSON/.npz/dict
```

Details in the package readme [../../miracle/real_world/README.md](../../miracle/real_world/README.md)
(perception has no CLI — it streams from a camera). Validate the coordinate math
with no hardware via `python miracle/real_world/tests/selftest_perception.py`.

### Marker setup — one print pack

`python goals/generate_print_pack.py` writes **two** A4 PDFs, each with **one
markers page** (4 corner + 10 object cut-out tags), a **guidance page** (arena
diagram + coordinate table), a **1:1 placement map** (arena + goal-region
outlines, **6 butt-join A4 sheets**), and the **goal-region prints** (coloured
rectangle + centred tag, A4-tiled). Tiled sheets are **cut on their solid trim
box and butted (no overlap)** — the assembled board measures exactly 550 × 550 mm.
The robot is located by the **wrist-camera calibration** (corner tags), so there
are no base tags here.

- **`print_pack.pdf`** — exact size. Print at **100 % / Actual size** (turn off
  "fit to page" / "shrink oversized pages").
- **`print_pack_brother.pdf`** — content pre-enlarged ~6 % for printers/apps
  that *only* fit-to-page and offer no scale control (e.g. **Brother
  iPrint&Scan**). Print it with the app's **default** (fit-to-page) settings.

**Either way, verify the 50 mm scale bar (top-right of each page) measures 50 mm
on the paper.** If the Brother copy is off, regenerate with a corrected factor =
`current × 50 / measured` (the default is `1.046`); e.g. if the bar prints 51 mm,
use `python goals/generate_print_pack.py --brother-scale 1.026`.

- Default: **OpenCV ArUco**, `DICT_5X5_100`. ID ranges (disjoint): corners
  `0–9`, objects `10–19`, robot base `20–29`, goals `30–39`.
- **Corner tags (0–3)** go INSIDE the play area at the four corners (board
  ±245 mm), under the overlay; labelled **NEAR / FAR from robot**. They define
  the image→arena homography (compute it once at setup, corners clear).
- **Object tags (10–13, 20 mm)** stick on each object top.
- **Robot-base tags (20, 21)** fix to the Franka base a known distance apart →
  perception locates the base in the arena frame (with FK, the EE too).
- **Goal tags (30–33: red/green/blue/yellow)** are printed **centred inside the
  coloured goal-region prints** — placed by laying each print at its centre mark.
- AprilTag is a documented alternative (see
  [docs/camera_calibration.md](docs/camera_calibration.md)); the
  id→entity mapping is unchanged.
- **QR codes are for documentation/asset IDs only — never used for pose.**

## Coordinate conversion & relationship to MIRACLE state

Physical arena: origin at the active-area center, `+x` right, `+y` away from
operator, range `[-275, 275]` mm. MIRACLE's normalized frame applies a
**swap + flip** (not just a scale), matching
`miracle/entities/base.py::to_normalized_coords`:

```
miracle_x = -physical_y_mm / 275
miracle_y =  physical_x_mm / 275      (POSITION = +90 swap+flip)
state rotation = physical/world yaw    (NOT +90; verified vs sim)
quaternion = [qw, qx, qy, qz]          (scalar-first, MIRACLE)
```

A `raw` convention (`physical/275`, no swap) is also available but does **not**
match the simulator. Full discussion and worked examples in
[docs/coordinate_frames.md](docs/coordinate_frames.md).

Each detected entity is emitted in the simulator's per-entity layout
(`miracle/entities/shape.py::_get_raw_state`):

```
[x, y, 0.05, R(9 row-major), h, w]     (z fixed at 0.05; h=w=(nominal/2)/275)
```

wrapped in a MIRACLE-style observation dict (`observation`, `task_embedding`,
`robot_embedding`, optional `qpos`/`qvel`). Optional 16-d semantic embeddings
are filled from MIRACLE's `SemanticEmbedding` when the package is importable.

## Real Franka control (optional)

The kit provides a **real-world planar-pusher execution adapter** with
**MIRACLE-compatible state extraction** and **task-scoring reuse** for two
tasks (**MoveToRegion**, **FixColour**, **MoveToCorner**), with autonomous
reset. Policies are trained in simulation on the `pointmass` proxy body, whose
action interface (a per-step delta on a persistent arena target) and pusher
geometry match the physical tool; other simulated bodies use different action
spaces and are not deployed directly. A self-contained `FrankaInterface`
(`miracle/real_world/control/franka_control.py`) maps MIRACLE-normalized arena
targets to Cartesian commands through the `franky` libfranka bindings (a
`_MockArm` backend runs the whole loop offline) and bundles the arena↔robot calibration (via the automated wrist
hand-eye calibration, `scripts/real_world/calibrate_rig.py`). The shared
**pusher-pin tool** both pushes objects and socket-drags them to reset poses —
a tactile 3-way classification (on the object / seated in a socket / free air)
plus a compliant jitter-in on a near miss, detailed in
[`../../miracle/real_world/README.md`](../../miracle/real_world/README.md).
Full build/run guide: [docs/franka_integration.md](docs/franka_integration.md).
Validate with no hardware: `python miracle/real_world/tests/selftest_franka.py`.

## Limitations

- 2D in-plane pose only (x, y, yaw); z is fixed at 0.05, no tilt/3D.
- Goal regions are **printed static targets**, not tracked objects (their tag
  only identifies which card is present).
- The pusher mount is **generic** — gripper fit is not guaranteed.
- Color/shape segmentation (secondary perception mode) is not implemented in
  v0.1; fiducials are the default for reproducibility.
- Accuracy depends on camera placement and lens distortion (calibrate
  wide-angle lenses).

## ⚠ Safety warning (Franka use)

- **Verify the pusher-tip mount against your actual gripper before use.** The
  provided mounting holes/back face are generic; a loose or wrong-fitting tool
  can be flung during motion.
- Keep arm speeds and force limits low for tabletop pushing. The objects and
  frame are light PLA/PETG — collisions can launch them.
- Ensure the workspace is clear of people and the e-stop is reachable. The TPU
  pusher variant is compliant and safer for first bring-up.
- This kit is a research/educational artifact; you are responsible for safe
  operation of your robot.

## License

Same license as the MIRACLE repository (MIT). Designed to be easy to reproduce
and modify in another lab.
