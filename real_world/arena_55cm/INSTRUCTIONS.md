# MIRACLE Real Arena 55 cm — Full Build & Run Guide (v0.1)

A single, self-contained walkthrough: **3D printing → assembly → calibration →
running experiments**, for the simulated MIRACLE tabletop reproduced in the real
world. You do not need any other file to follow this; the other docs only go
deeper on specific topics.

The kit works for **all MIRACLE tasks** (state extraction is task-agnostic), and
optionally drives a **real Franka** for closed-loop episodes with autonomous
reset.

---

## 0. What you are building

```
  overhead camera  ───────────────┐
                                   ▼
   ┌─────────────────────────────────────────┐   550 x 550 mm active area
   │  ◹ corner ArUco 0–3 INSIDE at corners  ◸ │   (3D-printed frame on a board)
   │     ┌───────────────────────────────┐    │
   │     │  clear overlay sheet           │    │   objects slide on the overlay;
   │     │   • goal prints UNDER it        │    │   goal prints swap underneath
   │     │   • objects (top ArUco) on top │    │   with no tape/residue
   │     └───────────────────────────────┘    │
   │  ◺                                     ◿  │
   └─────────────────────────────────────────┘
        Franka with the pusher-pin tool (wrist camera calibrates it)
```

Two ways to use it:
- **State-only** (any camera, no robot): reconstruct a MIRACLE-compatible
  object-centric state from a photo.
- **Closed-loop** (with a Franka): a real-world planar-pusher execution adapter
  reusing the same tasks, scoring, and observation layout; the arm pushes and
  resets. (Not a universal drop-in for sim-trained policies — action space and
  robot embedding differ.)

---

## 1. Bill of materials

**3D printed** (all parts fit a 250×250×250 mm printer; black PLA/PETG):

| Part | File (`stl/`) | Qty |
|------|---------------|-----|
| Corner piece (L) | `frame_corner.stl` | 4 |
| Straight wall | `frame_straight_wall.stl` | 8 |
| Objects (circle/square/pentagon/star) | `object_*.stl` | ≥1 each |
| Pusher-pin tool (Franka EE) | `pusher_pin_tool.stl` | 1 |
| Pusher tip (alt., gripper) | `pusher_tip_pla.stl` / `pusher_tip_tpu.stl` | optional |

No alignment pins: corners and walls join with an **integral dovetail** (a tongue
printed on one end, a groove on the other) — see §3.

**Bought:**
- Flat board ≈ **620 × 800 mm** (MDF / melamine / acrylic), rigid and flat.
- **Transparent overlay: 3 mm extruded acrylic (PMMA XT)**, **559 × 559 mm
  (no re-cut — keep your existing sheet)**. The frame opening is **560 mm** so the
  559 sheet **drops in** and rests on the border ledges (it is no longer slid into
  a groove). This is THE recommended surface — see §4. (2–3 mm PETG also works.)
- A laminator + pouches for the goal prints (A4; A3 if you keep big regions untiled).
- An overhead camera (≥1080p), mounted as close to top-down as practical.
- (Robot path only) a Franka with FCI enabled; M-bolts to mount the pin tool to
  your flange.
- **No permanent double-sided tape needed** (see §4).

---

## 2. 3D printing

Install the toolchain and generate the meshes (from the repo root):

```bash
uv sync --extra realworld          # installs cadquery, opencv, svg/pdf, yaml…
cd real_world/arena_55cm
python cad/generate_cad.py         # writes stl/ and step/  + runs quality checks
```

You should see `All checks passed` (bounding boxes, 550 mm side, wall/object
dims, dovetail joint, overlay ledge, flange). Print:

| What | Settings |
|------|----------|
| Frame, objects | black PLA/PETG, 0.2 mm layers, 3 perimeters, 20–30% infill, **no supports** |
| Objects | print **flat side down**; the 1.8 mm bottom chamfer + two top reset sockets print as-is |
| Pin tool | PLA/PETG, 0.2 mm, 3–4 perimeters; the conical tip prints tip-up cleanly |

Notes:
- Objects have a **central ArUco pad** and **two off-center reset sockets** on
  top. The sockets are where the robot's pin engages to drag-place them during
  reset; off-center keeps the marker clear.
- The pin tool's flange is the Franka **ISO 9409-1-50-4-M6** pattern (4×M6 on
  Ø50 PCD, Ø31.6 spigot recess, Ø6 dowel). VERIFY against your flange drawing
  (spigot Ø, hole orientation, dowel position) before printing for the robot.

---

## 3. Assembly

The frame's inner opening just **holds the acrylic** (560 mm); the 550 × 550 mm
play area and all coordinates come from the **background ArUco markers**, not the
frame — so the frame size is not safety-critical.

```
each side (inner opening) = corner 85 + wall 195 + wall 195 + corner 85 = 560 mm
```

1. Mark a **560 × 560 mm** square on the board (large set square).
2. Place the **4 L-corners** on the square's corners (they enforce 90°), each
   oriented so its dovetail **tongue points the same way around the frame** (e.g.
   clockwise) — then every tongue meets a groove. Check the **diagonals are
   equal**: √2 × 560 ≈ **791.9 mm** ⇒ a true square.
3. Drop in the **8 straight walls** (two per side): lower each one between its
   neighbours so its **dovetail tongue slides down into the next piece's groove**.
   The flare locks the joint in-plane and the faces butt to 560 with no gaps — no
   pins, no glue. Lift a piece straight up to remove it.
4. Re-measure all four sides (560 mm) and both diagonals.
5. Fix the frame to the board (optional). The base is **flat** — leave the frame
   loose (the acrylic's weight holds the setup) or add a few dabs of **removable
   mounting putty** / **microsuction tape** under the walls. *Not* permanent tape.

---

## 4. Goals & the play surface (residue-free, swappable) — IMPORTANT

**The problem:** taping laminated goal cards down leaves adhesive residue that
raises friction and stops you from swapping goals cleanly between tasks.

**Goals are printed coloured rectangles with the tag in the centre, laid under a
PETG overlay:**

1. Print the **print pack** (two A4 PDFs are written):
   ```bash
   python goals/generate_print_pack.py    # -> print_pack.pdf + print_pack_brother.pdf
   ```
   Use **`print_pack.pdf`** at **100% / Actual size**, OR
   **`print_pack_brother.pdf`** (content pre-enlarged ~6%) for apps that only
   fit-to-page and have no scale control (e.g. **Brother iPrint&Scan**) — print
   that one with the app's **default** settings. Either way, **the 50 mm scale
   bar must measure 50 mm on the paper** (if not, see step below).
   In order: **one markers page** with all cut-out tags (4 corner + the object
   tags); a **placement-guidance page** (small arena diagram with corner spots +
   goal **outlines**, plus a coordinate table); a **1:1 placement map** (arena
   outline + corner-tag squares + goal-region **outlines** — a board template to
   assemble and lay down for marking spots, **6 A4 sheets, butt-joined**); and
   the **goal-region prints** — each a clean **coloured rectangle with its ArUco
   centred in it**, true 1:1, tiled across A4 for large regions (solid trim box,
   50 mm scale check on single pages). Nothing is written on the goals
   themselves. (Robot calibration uses the wrist camera + corner tags — §7 — so
   there are no base tags/jig here.)
2. Lay each goal print on the white board so its **centre (the ArUco)** sits on
   the listed board-mm point (guidance page). The centred tag also lets
   perception locate the region. No tape on the goals.
3. **Drop** the **3 mm acrylic, 559 × 559 mm** overlay into the frame — it rests
   on the border **ledges** (5 mm above the board) and is held by its own weight;
   nothing slides into a groove and nothing clamps it on top. Objects slide ONLY
   on the overlay. To swap goals: slide a finger or a **flat screwdriver into the
   lift features** at a wall centre — a top notch to reach the overlay edge, plus
   a thin slot through the wall so a flat stick poked in from **outside** gets
   under the overlay — and **lift the overlay out**, change the goal print, drop
   the overlay back — **no tape touches the goals or play surface.**

**Printing a 550 mm arena on A4 (tiling):** anything larger than A4 (the placement
map, and the biggest goal region ~209 × 206 mm) is split into **butt-join** tiles.
Print all tiles, **cut each sheet on its solid trim box**, trim the outer sheets
to the bold arena/region outline, then **butt the edges (no overlap) and tape**.
The map is 6 sheets; the assembled square must measure **550 × 550 mm** (each grid
cell = 50 mm). Most goal regions are 1–2 tiles. (Earlier versions used a 15 mm
overlap, which — if sheets were butted instead of overlapped — inflated the board
by one overlap per seam; butt-join removes that ambiguity.)

Why this is the right answer:
- **Zero adhesive on the play surface** → no residue, ever; swap in seconds.
- **One uniform low-friction surface**; the overlay edge sits ~1 mm inside the
  walls, resting on the ledges below the play surface.
- Scoring uses goal **coordinates from the configs**, and the centred tag marks
  the region — so perception can also locate it.

**Fallback materials** (only if acrylic is unavailable): cast acrylic or anti-glare
PET of the same ~3 mm thickness drop in the same way. Floppy cling/stretch film
does NOT (it wrinkles and objects catch).

> Arrangement tasks (MakeLine, Cluster, FindDupe) need no goal print — just the
> objects.

---

## 5. Markers (ArUco) — all in the print pack

All tags are in the print pack (from §4) — `print_pack.pdf` at **100%**, or
`print_pack_brother.pdf` for fit-to-page-only apps. Attach:
- **Arena-corner tags (ids 0–3, 35 mm)** — place INSIDE the play area at the
  **four corners** (board ±245 mm), under the overlay. Labelled **NEAR robot −
  left/right** (the +y pair, robot-base side) and **FAR from robot − left/right**
  (the −y pair). They define the camera→arena homography and bracket the play
  area tightly. An object can briefly cover a corner during play — that's fine:
  fix the camera/board and compute the homography **once at setup** (corners
  clear), then reuse it (§7).
- **Object tags (ids 10–19, 20 mm)** — stick on each object's central top pad.
  Ten objects are defined (4 shapes across several colours) so the other tasks
  (MatchRegions, MakeLine, Cluster, FindDupe) have enough pieces; print each
  object in its colour and stick its tag.
- **Goal tags (ids 30–33, one per colour)** are already **centred in the printed
  goal regions** — you don't place these separately.

There is no separate robot tag: the robot is calibrated/located with the
**wrist camera + corner tags** (§7). Defaults: dictionary `DICT_5X5_100`,
**35 mm** corner/goal tags, 20 mm object tags (configurable in
`configs/markers.yaml` / `arena_55cm.yaml`). QR codes are documentation-only.

### 5.1 Locating the robot — wrist camera, not a base jig

The robot's arena↔base transform comes from the **automated wrist-camera
calibration** (§7): the wrist camera views the corner tags from several poses
and `cv2.calibrateRobotWorldHandEye` solves the transform (and the camera mount)
in one shot. The Franka base is round, so there is **no mechanical base
alignment** — nothing to align to a face, and no base tags or jigs are
needed.

---

## 6. Camera setup

- Mount the camera near **nadir** (top-down). Oblique still works via the
  homography but adds corner-localization error.
- Even, diffuse lighting; avoid glare on the overlay (anti-glare finish helps).
- Confirm all four corner tags + your object tags are detected by streaming from
  the camera and watching the annotated view:
  ```bash
  python ../../scripts/real_world/test_perception.py --source 0
  ```
- Wide-angle lens? Calibrate intrinsics and undistort first (see
  `docs/camera_calibration.md`).

---

## 7. Calibration

### 7.1 Object perception (always)

Validate the coordinate math with no hardware, then on a live camera stream:

```bash
python miracle/real_world/tests/selftest_perception.py     # asserts the math
python ../../scripts/real_world/test_perception.py --source zed --preview   # live stream
```

`--preview` shows a live annotated view (detected tags + a HUD) before it
calibrates — use it to aim/focus the camera. `Perception`
(`miracle/real_world/perception/perception.py`) then opens the camera stream
(USB index / `'zed[:serial]'` / `'realsense[:serial]'` / `'ros:<topic>'`),
calibrates the **image→arena homography** once against the four corner tags,
and yields MIRACLE state on a background thread. Call `initialize()` while the
goals are visible (before objects) to freeze the goals, then `observe()`
returns `(state_dict, obs)` each frame with every detected object's physical mm
and MIRACLE-normalized (x, y).

### 7.2 Arena ↔ robot (only for the Franka path) — automated wrist calibration

**One command, recommended:**

```bash
python ../../scripts/real_world/calibrate_rig.py \
    --robot franka --wrist realsense --external zed
```

This is `cv2.calibrateRobotWorldHandEye`-based hand-eye calibration, not
touch-the-grid — nothing to jog to known points. It:

1. **Wrist hand-eye.** Shows a live preview of the wrist camera; move the
   wrist by hand under gravity-comp **freedrive** (or with `--jog` for a
   keyboard fallback) until 1–2+ corner tags are in frame, press `c` to
   collect a view, `ENTER` once you have ≥4 views with ≥2 at a **tilted**
   angle — pure top-down views are degenerate for the hand-eye solve; vary
   the wrist *angle*, not just its position. Solves the arena↔robot transform
   *and* the wrist-camera mount in one shot.
2. **Residual refinement.** Using that first solve, the arm autonomously
   revisits each of the four corners with a straight-down view plus tilted
   views, folding every successful one back into a joint re-solve — kept only
   if it's at least as good as the first solve. This is what actually
   conditions the table-height (Z) part of the solve, which planar/top-down
   views alone can't touch.
3. **External camera bring-up** — verifies all four corner tags, freezes the
   goal cards, lists detected goals/objects.

The result (arena↔robot transform, table height, wrist-camera mount) is saved
to `calibration.file` in `robot.yaml` and reused by every later run. Rig
unchanged since last session? Skip straight to the external check:

```bash
python ../../scripts/real_world/calibrate_rig.py --skip_wrist --external zed
```

If the reported table height (`table_z`) still looks noisy across runs and
you've measured it independently, pin it in `robot.yaml`:

```yaml
control:
  known_table_z_m: 0.005   # measured base-frame height of the arena surface
```

`../../scripts/real_world/check_ee_load.py` diagnoses a *different* symptom —
the arm drifting/floating during freedrive — almost always Desk's
Settings→End-Effector mass double-counting `interface.load.mass_kg` in
`robot.yaml` (they add together, not replace one another).

**Manual fallback (touch-the-grid).** Only needed if the automated hand-eye
can't run (no wrist camera): the tabletop is planar, so arena↔robot is a 2D
rigid transform + a fixed table height, fit from correspondences you collect
by jogging the pin tip to known points.

1. Slide the **calibration card** (`goals/goal_calibration.pdf`) under the
   overlay.
2. Jog the pin tip to ≥ 4 grid intersections; record `get_ee_pose()` at each.
3. Fit and save:
   ```python
   from miracle.real_world import FrankaInterface
   arena_mm = [[-200,-200],[200,-200],[200,200],[-200,200],[0,0]]   # known points
   robot_m  = [...]   # measured robot-base xy at each (api.get_end_effector_pose()[:2])
   itf = FrankaInterface()
   calib = itf.initialize(correspondences=(arena_mm, robot_m),
                          push_z_m=0.030, hover_z_m=0.080)   # builds + returns a Calib
   print("RMS (m):", calib.rms_m)              # expect a few mm
   calib.save("configs/arena_robot_calib.npz")
   ```
   Set `push_z_m` by touching the pin to the table at the pushing height (or
   let the autonomous reset's tactile probe measure it — see §9.C).

---

## 8. Software install (recap)

From the repo root:
```bash
uv sync --extra realworld          # or:  pip install -e ".[realworld]"
```
This adds the CAD/perception/rendering dependencies and `franky` (libfranka
bindings) for the arm — see `franky`'s own install docs and enable FCI on the
Desk. The ZED SDK (`pyzed`) is installed separately from Stereolabs.

---

## 9. Running experiments

### 9.A State-only (no robot, any task)

Stream the arena and read a live MIRACLE state:
```python
from miracle.real_world.perception import Perception

perc = Perception(source=0)             # USB index / 'zed' / 'ros:<topic>'
perc.initialize()                       # calibrate + freeze goals (goals visible, no objects yet)
state_dict, obs = perc.observe()        # place objects, then read each frame
```
`state_dict` holds per-entity `[x, y, 0.05, rotation, size]` in the simulator's
layout and `obs` is a MIRACLE-style observation dict (with the full state and
semantic embeddings from MIRACLE's `SemanticEmbedding`). For a quick annotated
view, run `python ../../scripts/real_world/test_perception.py --source 0`.

### 9.B Simulator state/scoring stand-in (any task, observe-only)

`RealWorldMiracleEnv` reuses the **unmodified** MIRACLE tasks, scoring, and
observation format — it just sources poses from the perception stream instead of
physics (no robot):

```python
from miracle.real_world import RealWorldMiracleEnv
from miracle.real_world.perception import Perception
from miracle.tasks.make_line import MakeLine      # ANY task works

env = RealWorldMiracleEnv(perception=Perception(source=0))   # no robot
env.register_task(MakeLine(max_episode_steps=60), "continuous")
obs, info = env.reset()                            # calibrate, freeze goals
while True:
    obs, reward, term, trunc, info = env.step()    # observe + re-score
    if trunc: break
print("score:", info["eval_score"])
```

For tests/replay with explicit poses (no camera), pass a `DictPoseProvider`
instead of a live `Perception`.

### 9.C Closed-loop with the Franka (autonomous reset)

```python
from miracle.real_world import RealWorldMiracleEnv, FrankaInterface
from miracle.real_world.perception import Perception, open_camera
from miracle.tasks.move_to_region import MoveToRegion   # or FixColour, etc.

robot = FrankaInterface()             # self-contained calibration + control
robot.attach_wrist(open_camera("realsense"))   # optional but recommended: re-measures
                                                # each block through FK right before
                                                # engaging it, cancelling the arena<->
                                                # robot calibration's bias at the socket
env = RealWorldMiracleEnv(
    perception=Perception(source="zed"),  # overhead camera stream (objects)
    robot=robot)
env.register_task(MoveToRegion(max_episode_steps=40), "continuous")

obs, info = env.reset()              # calibrate, freeze goals; homes the EE (FixColour also drags blocks)
for _ in range(env.max_episode_steps):
    target_xy = policy(obs)          # MIRACLE-normalized (x, y) target
    obs, reward, term, trunc, info = env.step(target_xy)
    if trunc: break
print("final score:", info["eval_score"])
```

Or from the CLI (`--wrist` does the `attach_wrist` above; `--config` points at
YOUR rig's `robot.yaml` — default is the packaged one):
```bash
python ../../scripts/real_world/test_real_world_env.py --task FixColour --config robot.yaml \
    --robot franka --source zed --wrist realsense --steps 30
```

**What the reset actually does** (FixColour-style tasks, socket-drag every
block to its target): a one-time tactile probe measures the object's true top
height (so the pin's push/engage heights are derived from measurement, not
just the calibration + config estimate); each engagement tries the object's
two independent reset sockets in turn, aligning close then inserting slowly
and classifying by how far *below the object's top* the pin actually stopped
(on the object / seated in a socket / free air beside it — not just "did it
reach a target depth", which can't tell those apart); a near miss gets a
gentle jitter-in rather than a retry from scratch; and a "successful" drag is
only trusted once the object's *measured* displacement confirms it actually
moved. Full detail (and why each piece is there) is in
[`../../miracle/real_world/README.md`](../../miracle/real_world/README.md#how-the-autonomous-reset-works-end-effector-geometry--process).

Validate the full robot loop offline first (no ROS/camera):
```bash
python miracle/real_world/tests/selftest_franka.py     # MoveToRegion + FixColour, mocked
python miracle/real_world/tests/selftest_env_clean.py  # object loop
python miracle/real_world/tests/selftest_wrist_calib.py  # hand-eye solve + drift check, mocked
```

---

## 10. Making it suitable for *all* tasks

- **Software is already task-agnostic** — `RealWorldMiracleEnv` accepts any
  MIRACLE task; objects map to task entities by shape (color when ambiguous).
- **Object inventory:** the base kit is one of each shape (ids 10–13). Tasks
  that need more objects (e.g. MakeLine, MatchRegions, Cluster) just need more
  prints: print duplicates, assign new ids in the `10–19` range, and add them to
  `configs/entities.yaml`. For duplicate shape+color objects, set the provider
  to `match_by="name"`.
- **Regions:** region tasks read goal coordinates from the configs; slide the
  matching laminated card under the overlay as a visual aid. Arrangement tasks
  need no card.
- **Robot scoring** for the benchmark tasks depends on object/robot positions
  (not orientation), so the planar pusher + socket reset covers them.

---

## 11. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `need >=4 arena-corner markers` | A corner tag is occluded/glared; re-aim camera/lighting; check all of ids 0–3 detected with `scripts/real_world/test_perception.py --preview`. |
| Objects rotated/mirrored vs. a MIRACLE render | You mixed coordinate conventions — use `convention="miracle"` (default), not `raw`. |
| Object not detected | Marker too small/blurry/glared; increase tag size in `markers.yaml`, improve lighting, use the anti-glare overlay. |
| Object catches while sliding | Use the **clear overlay** (§4); ensure objects printed with the bottom chamfer; thin/anti-glare surface. |
| Pusher doesn't touch objects at all (eval_score stuck at 0) | `push_height_m` is an absolute EE height that must sit *below* the object's top — it doesn't follow `table_z`. Let the reset's tactile probe measure the real top (`reset.probe_object_top: true`, the default), or lower it manually. |
| Pin misses the socket / seats but the object doesn't move | The reset already retries the object's other socket and jitters in on a near miss (§9.C) — if it's still missing, re-run `calibrate_rig.py` (don't skip the wrist sweep), attach the wrist camera (`--wrist`) to cancel the calibration bias at the socket, and check the log's tactile verdict (`on_top` = position roughly right, offset/yaw is off; `free_air` = the position estimate itself is wrong). |
| Wrist camera reports "no tag found" every time | Check `markers.yaml`'s `object_marker_size_mm` matches what's actually printed on the objects — solvePnP needs the true physical tag size, and using the corner tags' (larger) size produces a large, consistent position error. If tags ARE detected but far from the expected spot, the wrist-camera mount calibration (`flange_T_cam`) is off — recalibrate. |
| `table_z` swings between calibration runs | Top-down/planar views don't constrain height at all — re-run `calibrate_rig.py` (its residual step specifically adds tilted views for this), or pin `control.known_table_z_m` in `robot.yaml` if you've measured it independently. |
| Arm drifts/floats during freedrive | Gravity-comp double-counting: Desk's Settings→End-Effector mass adds to `robot.yaml`'s `interface.load.mass_kg`. Run `scripts/real_world/check_ee_load.py` and zero Desk's End-Effector setting. |
| An object's position looks wrong right after a reset, especially the 2nd+ one in a session | Fixed as of the current release (`park_for_observation()` homes the arm out of the external camera's view before every reset reads positions) — if you still see it, check the arm actually reaches `home()` cleanly (a persistent reflex there is recovered, but check the printed warning). |
| A reflex/`ControlException` interrupts a run | Transient controller-timing faults are retried automatically; a genuine reflex is recovered and the episode continues (the arm stays wherever it stopped) rather than crashing — check the printed message for which one it was. |
| RealSense `RuntimeError: Frame didn't arrive within 5000` | Recovered automatically (a software `hardware_reset()` — the equivalent of unplug/replug — then the pipeline is rebuilt and the read retried); if it still fails after that, it's a genuinely wedged USB link — try a shorter/direct cable or a different port. |
| Goal swap leaves residue | You taped the card — switch to the **overlay** or **microsuction**; never permanent double-sided tape. |

---

## 12. Safety (Franka)

- **Verify the pin-tool flange bolt pattern** against your real flange before
  printing/mounting — a loose tool can be flung.
- Set `control.workspace_clip_m` in `robot.yaml` to your reachable, safe box;
  every Cartesian target is clamped to it.
- Start with high `hover_height_m` and lower `push_height_m` carefully.
- Low speed/force for pushing; keep the e-stop reachable; clear the workspace.
- This is a research artifact — you are responsible for safe robot operation.

---

## 13. Quick command reference

```bash
uv sync --extra realworld                              # install
cd real_world/arena_55cm
python cad/generate_cad.py                             # STL/STEP + checks
python cad/make_plates.py                              # print plates for the K1C
python goals/generate_print_pack.py                    # print_pack.pdf + print_pack_brother.pdf
python markers/generate_markers.py                     # (optional) individual sheets
python goals/generate_goals.py                         # (legacy) true-scale region cards

# offline self-tests (no hardware)
python ../../miracle/real_world/tests/selftest_perception.py  # coordinate math + perception
python ../../miracle/real_world/tests/selftest_env_clean.py   # object loop (mocked)
python ../../miracle/real_world/tests/selftest_franka.py      # robot loop (mocked)
python ../../miracle/real_world/tests/selftest_wrist_calib.py # hand-eye solve + drift check (mocked)

# one-time rig calibration: wrist hand-eye (arena<->robot) + external camera bring-up
python ../../scripts/real_world/calibrate_rig.py --robot franka --wrist realsense --external zed
python ../../scripts/real_world/calibrate_rig.py --skip_wrist --external zed   # rig unchanged: skip the sweep
python ../../scripts/real_world/check_ee_load.py --robot_config robot.yaml    # diagnose freedrive drift

# live hardware checks (--config points at YOUR rig's robot.yaml, default: packaged)
python ../../scripts/real_world/test_perception.py --source zed --preview        # live perception stream
python ../../scripts/real_world/test_perception_franka.py --source zed --show --config robot.yaml  # perception + robot
python ../../scripts/real_world/test_franka_control.py --config robot.yaml      # keyboard-jog the EE

# gym-style env run: real robot + external camera + wrist re-measurement at reset
python ../../scripts/real_world/test_real_world_env.py --task FixColour --config robot.yaml \
    --robot franka --source zed --wrist realsense --steps 30
```

Deeper references (optional): `README.md`, `docs/coordinate_frames.md`,
`docs/assembly.md`, `docs/print_settings.md`, `docs/franka_integration.md`,
`docs/camera_calibration.md`, and
[`../../miracle/real_world/README.md`](../../miracle/real_world/README.md) —
which also covers the end-effector geometry/math behind the autonomous reset.
