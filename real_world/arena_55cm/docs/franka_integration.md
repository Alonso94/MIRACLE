# Franka Robot Integration

How the real Franka becomes the "robot" in MIRACLE for the two reproducible
tasks (**MoveToRegion** and **FixColour**), with autonomous reset. Nothing in
the core simulator is modified; everything lives under `miracle/real_world/`.

## The big picture

```
MIRACLE task  ──reads──▶  robot entity pose ──set from──▶  Franka FK (get_ee_pose)
   ▲                                                            ▲
   │ score_on_end_of_traj()                                     │ arena↔robot calib
   │                                                            │
env.step((x,y))  ──▶  FrankaInterface.goto_norm  ──▶  arm backend move_to_cartesian
objects:  overhead ArUco ──homography──▶ arena mm ──▶ MIRACLE state
```

- The robot is modeled in the MIRACLE state as the **`continuous` mobile
  robot** (a planar free-joint body), so its pose is written into the state
  with the same mechanism as objects. The Franka is the *actuator*; the sim
  scene is the *state container*.
- **Object** poses come from the overhead ArUco pipeline; the **robot** pose
  comes from **Franka FK** mapped through the arena↔robot calibration.

## Components

| File | Role |
|------|------|
| `miracle/real_world/control/franka_control.py` | Self-contained `FrankaInterface`: calibration + control. Arena targets → Cartesian commands, FK→arena state, socket-drag reset. Arm backends `_MockArm` (offline) / `_FrankyArm` (`franky` libfranka bindings, incl. gravity-comp freedrive + transient-fault retry), optionally hosted in a torch-free robot-server process (`interface.kind: franky_server`); calibration type `Calib` (planar rigid arena↔robot transform, save/load npz); `initialize()` connects + calibrates. |
| `miracle/real_world/real_world_env.py` | `RealWorldMiracleEnv` takes a `robot`: reset homes/positions the EE; `step((x,y))` commands the arm. |
| `miracle/real_world/tests/selftest_franka.py` | End-to-end MoveToRegion + FixColour against the mock arm (no hardware). |

## 1. Connect the Franka

The kit drives the arm through [`franky`](https://github.com/TimSchneider42/franky)
(libfranka Python bindings): set `interface.franka_ip` in `robot.yaml` and enable
FCI on the Desk. For training and evaluation runs use `interface.kind:
franky_server`, which hosts franky in a dedicated torch-free process so the 1 kHz
control loop never competes with training compute.

A different arm stack only needs a new `BaseArm` backend with the same small set
of methods (`connect`, `get_ee_pose`, `move_cartesian`, `move_joints`, `home`,
`joints`, `healthy`, `recover`, `default_quat`); the rest of the kit is unchanged.

## 2. Calibrate the arena↔robot transform — automated, wrist camera

The tabletop is planar, so arena↔robot is a 2-D rigid transform + a fixed table
height. **Recommended (automated, no mechanical alignment, no code):**

```bash
python ../../scripts/real_world/calibrate_rig.py \
    --robot franka --wrist realsense --external zed
```

A wrist camera (RealSense or ZED) views the four arena-corner tags from several
robot poses; `cv2.calibrateRobotWorldHandEye` solves **arena↔base AND the
camera mount in one shot**. There's no manual `view_poses` list to write: the
script's `guided_collection` shows a live annotated preview and drives the
whole thing interactively —

1. Move the wrist by hand under gravity-comp **freedrive** (or `--jog` for a
   keyboard fallback) until 1–2+ corner tags are in frame, press `c` to
   collect a view; `ENTER` once you have ≥4 views with ≥2 at a **tilted**
   angle (pure top-down views are degenerate for the hand-eye solve — vary
   the wrist *angle*, not just its position).
2. Using that first solve, the arm then autonomously revisits each of the
   four corners with a straight-down view plus several tilted ones, folding
   every successful view into one joint re-solve — kept only if it's at
   least as good as the first solve. This residual step is what actually
   conditions the table-height (Z) part of the solve; planar views alone
   never touch it.

Result (arena↔robot transform, table height, wrist-camera mount) is saved to
`calibration.file` and reused by every later run — `--skip_wrist` re-checks
only the external camera on an unchanged rig. If `table_z` still looks noisy
run to run, pin it directly: `control.known_table_z_m` in `robot.yaml`.
Verified offline by `miracle/real_world/tests/selftest_wrist_calib.py`.

To do it from Python instead of the CLI:

```python
from miracle.real_world.control import FrankaInterface
from miracle.real_world.perception import open_camera

robot = FrankaInterface()
robot.calibrate_wrist(open_camera("realsense"), view_poses=[])  # [] -> guided_collection
```

**Fallback (manual, no camera) — touch the grid:** jog the pin tip to ≥4 known
calibration-card grid points, read `get_ee_pose()`, and pass the correspondences
to `FrankaInterface.initialize()` (which builds a `Calib` from them). Set
`push_z_m` by touching the surface, or let the autonomous reset's tactile probe
measure it (§3).

Live robot pose always comes from **FK** (the ground truth when the external
overhead camera is occluded by the arm). A *second*, independent camera role —
the wrist, once calibrated — is reused during reset to re-measure an object's
pose right before engaging it (`--wrist` / `attach_wrist()`), cancelling the
arena↔robot calibration's own bias at the contact point; see §3.

## 3. End-effector & object reset design

- **One tool, two jobs.** The tapered pusher-pin (`stl/pusher_pin_tool.stl`,
  the flanged tool in the build photo) pushes objects on their side during the
  task and drops into a top **reset socket** to drag them during reset.
- **Two off-center sockets per object** (added by `cad/generate_cad.py`): they
  keep the central ArUco pad clear and give a fallback if one is occluded — the
  reset tries the second socket before giving up on an engagement. The
  *object's* final yaw is not scored (neither MoveToRegion nor FixColour cares),
  but the **wrist is forced flange-down** on every move — see §6 (real safety)
  and §7 (matching sim success criterion).
- **The conical pin/socket self-centring has a small capture radius (~1.5 mm)**
  — smaller than typical calibration + detection error, so the reset does not
  rely on it alone. It probes tactilely (by how far *below the object's top*
  the pin actually stops — on the object / seated in a socket / free air beside
  it), jitters a couple of mm into a near miss rather than retracting and
  re-measuring from scratch, and verifies a "successful" drag by the object's
  measured displacement, not just a depth check. Full detail (and the math
  behind the wrist-camera-aiming and tactile-height calibration) is in
  [`../../miracle/real_world/README.md`](../../miracle/real_world/README.md).
- The flange is the Franka **ISO 9409-1-50-4-M6** pattern (4×M6 on a Ø50 bolt
  circle, Ø31.6 centering-spigot recess, Ø6 dowel). Mount it directly to the arm
  flange (hand removed). **Verify against your Franka flange drawing** (spigot Ø,
  hole orientation, dowel position) before printing in quantity (safety note).

## 4. Reset behaviour per task

- **MoveToRegion** has **no movable object** — reset is just *IK the EE to the
  task's robot start pose*. Fully autonomous, the simplest milestone.
- **FixColour** needs blocks placed: reset **socket-drags** each block to its
  task-defined init (read from the freshly built scene), optionally
  closed-loop-corrected with the block's ArUco read, then homes the EE. Use the
  `fixcolour_real` instance in `configs/robot.yaml` (matched to your one-of-each
  object inventory; `star_yellow` in the red region is the odd-one-out).
- A **manual fallback** (`reset.mode: manual`) lets a human place blocks on
  printed marks while the robot only runs the task.

## 5. Run it

```python
from miracle.real_world import RealWorldMiracleEnv, FrankaInterface
from miracle.real_world.perception import Perception
from miracle.tasks.move_to_region import MoveToRegion

env = RealWorldMiracleEnv(
    perception=Perception(source=0),    # overhead camera stream (objects)
    robot=FrankaInterface())            # self-contained calibration + control
env.register_task(MoveToRegion(max_episode_steps=40), "continuous")

obs, info = env.reset()                 # calibrate, freeze goals; homes EE (FixColour also drags blocks)
for _ in range(env.max_episode_steps):
    target_xy = policy(obs)             # MIRACLE-normalized (x, y) target
    obs, reward, term, trunc, info = env.step(target_xy)
    if trunc: break
print("final score:", info["eval_score"])
```

Validate the whole loop offline first: `python miracle/real_world/tests/selftest_franka.py`.

## 6. Safety (read before powering the arm)

- **Verify the tool mount.** The flange is ISO 9409-1-50-4-M6 (Franka); a wrong or
  loose mount can be flung during motion.
- **Workspace clamp.** `control.workspace_clip_m` in `robot.yaml` bounds every
  Cartesian target in the robot base frame — set it to your reachable, safe box.
- **Heights.** `push_height_m` / `hover_height_m` must match your table; start
  high and lower carefully. The action adapter also floors z (`max(z, 0.025)`).
- **Low speed/force** for tabletop pushing; keep the e-stop reachable; clear the
  workspace of people. Bring up with the **TPU** tool first if unsure.
- **Flange-down enforcement.** `control.enforce_tool_down: true` (default) keeps
  the wrist pointing straight down: the fixed top-down quat is commanded on every
  move, and after each move the *achieved* orientation is re-checked — if the
  tool axis tilts more than `control.max_tool_tilt_deg` (default 15°) from down,
  the move is aborted and `recover()` is called. Construction also refuses a
  `control.ee_orientation_xyzw` that is not itself within tolerance of down.
  This stops the pin from being driven in sideways/tilted ("weird") poses.
- **Avoiding weird arm postures (elbow/joints).** Flange-down fixes the *EE*
  orientation, but a 7-DOF arm can still reach one EE pose in awkward elbow/joint
  configurations. Moves are commanded as Cartesian targets from the home
  posture, so keep the arena inside a region the arm reaches without approaching
  joint limits or singularities.
- **Play-surface floor (no table penetration).** With the raised overlay the
  play surface sits **8 mm** above the board (ledge 5 + thickness 3). The
  controller hard-floors every commanded EE z to
  `table_z (from calibration) + play_surface_above_board_m +
  min_tip_clearance_above_surface_m (+ tool_tip_offset_m)`, so a too-low
  `push_height_m` can never drive the pin into the overlay. Keep
  `control.play_surface_above_board_m` matched to `arena_55cm.yaml` (ledge +
  thickness), and set `tool_tip_offset_m` if your TCP is the flange, not the pin
  tip. (Floor is active only once the calibration has measured the board plane.)
- This is a research artifact — you are responsible for safe robot operation.

## 7. Flange-down as a sim success criterion (matching real)

So the **simulation** rewards only poses the real arm will actually allow,
`MoveToRegion`/`FixColour` (any task) take an optional, default-off success gate:

```python
# Panda arm in sim: a reached region only counts if the EE points down.
env.register_task(MoveToRegion(max_episode_steps=40,
                               require_ee_down=True,   # off by default
                               ee_down_tol_deg=20.0),  # match max_tool_tilt_deg
                  "panda")
```

When enabled, `success_indicator()` additionally requires the end-effector tool
axis (EE-local **+Z**, verified against the panda/fr3 EE site) to be within
`ee_down_tol_deg` of world **−Z**. It is a no-op for non-arm robots (the planar
mobile robot has no flange) and when off, so existing tasks/training are
unchanged. Mirror the tolerance to the real `max_tool_tilt_deg` so sim success
and real safety agree. Verify offline: `python miracle/real_world/tests/selftest_env_clean.py`.

## 8. Matching the real arm placement in sim (sim2real)

The **real** arm stays put (mounted just outside the **+y** wall, reaching in).
To make the sim see the same arm-relative geometry, `RobotArm` now mounts the
base to mirror that: just beyond the **+y** wall, centred, **facing into the
arena (−y)** — instead of standing at the arena centre. +y is the robot side
(physical +y → normalized x = −1), consistent with the perception frame. Verified
in sim: base at world ≈ `(0.5, 0.52, 0)`, EE reaching inward, flange 5.7° from
down. Override per experiment with `RobotArm(..., base_pos_norm=[...],
base_euler=[...])` (normalized coords; the env converts to world).

**Scale caveat for faithful transfer.** The sim arena world size is **0.8 m**
(half-extent 0.4 m), while the real arena is **0.55 m**. The edge-mounted panda
reaches most — but not the farthest ~0.1 m — of the 0.8 m sim arena, whereas it
covers the whole 0.55 m real one. For exact reach parity, scale the sim arena to
0.55 m (an `ARENA_SIZE` change for arm robots) — ask if you want that wired in.
