# Real-world MIRACLE (perception + control)

Self-contained runtime for the physical arena: it reuses the **unmodified**
MIRACLE tasks (same observations, scoring, embeddings) but sources poses from a
camera + Franka instead of MuJoCo physics. Everything the runtime needs — source
and configs — lives here; the hardware kit (`real_world/arena_55cm/`) is only for
fabrication (CAD, markers, goals, STL, print packs, instructions).

| Module | Purpose |
|--------|---------|
| `perception/perception.py` | `Perception`: camera stream (USB / ZED / RealSense) → MIRACLE state on a background thread. Calibrates once against the four corner tags, freezes goals, then streams object + robot poses. |
| `perception/{opencv,realsense,zed}_camera.py` | One `BaseCamera` subclass per source; `perception.open_camera(spec)` (`'0'` / `'zed[:serial]'` / `'realsense[:serial]'`) picks one. |
| `control/base_arm_control.py` | `BaseArmInterface`: arena↔robot calibration (`Calib`), Cartesian/joint motion, flange-down + play-surface safety, and the **autonomous reset** (tactile socket engagement, jitter-in insertion, movement verification — see below). Driver-agnostic; subclassed per arm. |
| `control/franka_control.py` | `FrankaInterface` — the Franka driver (`franky`), incl. gravity-comp freedrive and transient-fault retry. |
| `control/attractor.py` | `AttractorServo`: the **attractor control regime** — the policy moves a persistent position target, the servo chases it with velocity commands (smooth like velocity control, decisive like position control, holds at target naturally, Idle on disengage). |
| `control/robot_server.py` | **Dedicated torch-free robot-server process** (`interface.kind: franky_server`): owns franky + the servo on its own (optionally pinned, SCHED_FIFO) cores so the 1 kHz FCI loop never shares an interpreter/CPU with training compute |
| `control/remote_arm.py` | `_RemoteArm`: the client-side `BaseArm` proxy over an AF_UNIX socket; auto-spawns/attaches to the server, pauses the run with an operator prompt if it dies. |
| `control/wrist_calibration.py` | Automated wrist hand-eye arena↔robot calibration (`cv2.calibrateRobotWorldHandEye`) → a `Calib` + the camera-mount transform; also `WristRefine`, used during reset to re-measure an object through the wrist camera. Reached via `FrankaInterface.calibrate_wrist(...)` / `scripts/real_world/calibrate_rig.py`. |
| `real_world_env.py` | `RealWorldMiracleEnv`: a `BaseEnv` subclass that drives the real arena — objects/robot from `Perception`/FK, goals fixed. |
| `configs/` | Runtime configs: `markers.yaml`, `entities.yaml`, `arena_55cm.yaml`, `robot.yaml`. |
| `tests/` | Offline self-tests (no hardware): `selftest_perception`, `selftest_franka`, `selftest_env_clean`, `selftest_wrist_calib`, `selftest_pose_calib` (run all with `python -m miracle.real_world.tests.run_all`). |

Interactive/hardware test scripts live in [`../../scripts/real_world/`](../../scripts/real_world/).

## Quick start

```bash
# offline self-tests (no hardware)
python miracle/real_world/tests/selftest_perception.py
python miracle/real_world/tests/selftest_franka.py
python miracle/real_world/tests/selftest_env_clean.py
python miracle/real_world/tests/selftest_wrist_calib.py

# one-time rig calibration: wrist hand-eye (arena<->robot) + external camera bring-up
python scripts/real_world/calibrate_rig.py --robot franka --wrist realsense --external zed

# camera -> MIRACLE state, with a live annotated preview to help aim the camera
python scripts/real_world/test_perception.py --source zed --preview

# gym-style env with the real Franka (same tasks/scoring as sim); --wrist attaches the
# wrist camera for closed-loop object re-measurement during reset (recommended);
# --config points at YOUR rig's robot.yaml (default: the packaged one)
python scripts/real_world/test_real_world_env.py --task FixColour --config robot.yaml \
    --robot franka --source zed --wrist realsense --steps 30
```

As a library:

```python
from miracle.real_world import RealWorldMiracleEnv, FrankaInterface
from miracle.real_world.perception import Perception
from miracle.tasks.fix_colour import FixColour

env = RealWorldMiracleEnv(perception=Perception(source="zed"), robot=FrankaInterface())
env.register_task(FixColour(max_episode_steps=40), "continuous")
obs, info = env.reset()                              # calibrate, freeze goals, place objects
obs, reward, term, trunc, info = env.step(action)   # action = arena target (x, y), normalized
```

Attach the wrist camera (same effect as `--wrist` above) so resets re-measure
each object through FK before dragging it:

```python
from miracle.real_world.perception import open_camera
robot = FrankaInterface()
robot.attach_wrist(open_camera("realsense"))
```

## Robot server & control regimes (long training runs)

libfranka runs a **1 kHz** UDP loop; every missed 1 ms deadline is a
`communication_constraints_violation`, and repeated misses wedge the link.
Running franky in the same Python process as PyTorch/perception is what made
multi-hour training runs die: gradient updates saturate the CPU exactly while a
control stream is active, and the 20 Hz command thread shares the GIL with
everything else, so its ticks jitter past the hardware backstop (discontinuity
faults). Two mechanisms fix this:

1. **`interface.kind: franky_server`** — franky lives in a dedicated,
   torch-free **robot-server process** (`control/robot_server.py`) with its own
   cores (`interface.server.cpu_affinity`) and optional `SCHED_FIFO` priority
   (grant once: `sudo setcap cap_sys_nice+ep $(readlink -f $(which python))` in
   the rig venv). The training process talks to it through
   `control/remote_arm.py` (auto-spawned on first use, or attach to one you
   started yourself). **libfranka allows a single FCI connection**: stop the
   server (`python miracle/real_world/control/robot_server.py --config
   robot.yaml --shutdown`) before running `calibrate_rig.py` or any
   `kind: franky` script, and vice versa.
2. **`interface.control_regime: attractor`** (production) — the policy action
   is a per-step *delta* on a persistent position target
   (`attractor.step_scale_norm`); the server-side `AttractorServo` chases it
   with velocity commands (`v = kp·err`, capped at `attractor.max_speed_mps`).
   Smooth like the `velocity` regime, explores decisively like `position`,
   holds at the target naturally, and `disengage()`/`env.pause()` drops the
   controller to **Idle** — zero real-time deadline pressure while the trainer
   runs its gradient epochs. `velocity` and `position` remain selectable.

Verification ladder (in order):

```bash
# 1. hardware-free: full RPC + servo + crash-recovery selftest (mock backend)
python -m miracle.real_world.tests.selftest_robot_server
# 2. rig, EMPTY arena: 2000 attractor steps under saturating CPU stress --
#    reproduces the old failure profile; PASS = 0 faults
python scripts/real_world/soak_attractor.py --config robot.yaml --steps 2000 --stress 8
# 3. rig, full env incl. autoreset + pause/re-engage cycles
python scripts/real_world/test_real_world_env.py --task MoveToRegion \
    --robot-type realrobot --config robot.yaml --source zed --steps 50 --pause-every 20
```

## Rig calibration

`scripts/real_world/calibrate_rig.py` is the one-command entry point at the
start of a session:

1. **Wrist hand-eye (arena↔robot)** — `guided_collection()` shows a live
   annotated preview of the wrist camera; move the wrist by hand (gravity-comp
   **freedrive**, or the **keyboard** jog with `--jog`) until 1–2+ corner tags
   are in frame, press `c` to collect a view, `ENTER` to solve once you have
   ≥4 views with ≥2 at a tilted angle (pure top-down views are degenerate for
   the hand-eye solve — vary the wrist *angle*, not just position).
   `cv2.calibrateRobotWorldHandEye` then solves the arena↔robot transform *and*
   the wrist-camera mount (`flange_T_cam`) in one shot.
2. **Residual calibration** — using that first solve, the arm autonomously
   drives to each of the four corners, takes a straight-down view plus four
   tilted views per corner (rotation diversity is what conditions the
   *Z*-translation part of the hand-eye solve — planar/top-down-only views
   never touch it), and folds every successful view back into one joint
   re-solve. The improved calibration is kept only if it's at least as good as
   the first solve.
3. **External camera bring-up** — verifies all four corner tags, confirms the
   parallax-correct (solvePnP) path is active, freezes the goal cards, and
   lists detected goals/objects.

Table height is often the noisiest part of the solve (rotation-poor views
condition it weakly). If you've measured it independently, override it in
`robot.yaml`:

```yaml
control:
  known_table_z_m: 0.005   # measured base-frame height of the arena surface
```

`scripts/real_world/check_ee_load.py` diagnoses a different symptom — the arm
drifting/floating during freedrive — which is almost always Desk's
Settings→End-Effector mass double-counting `interface.load.mass_kg` in
`robot.yaml` (they add, not replace).

## How the autonomous reset works (end-effector geometry & process)

The reset socket-drags each movable object from its detected position to its
task target. The whole design follows from one hardware fact: **the pin can
only sense contact by tracking error**, there's no F/T sensor in the loop, so
every step below is built to make "where did the pin actually stop" tell you
something.

**1. Tactile object-top calibration** (`probe_object_top`), done **per object,
every pass** — not once per session. `push_z`/the socket-engage depth are
*absolute* EE heights, so they don't follow `table_z` automatically —
inferring the object's top from `table_z + object_top_above_board_m` stacks
the calibration error, the `known_table_z_m` override, and print tolerance
into one number that's routinely a few mm off (enough to fly the pin clean
over every object). The probe instead **feels down** in ~1mm steps at the
object's centre (guaranteed clear of both sockets by design) and reads back
the true top from FK. Objects on this rig are not all exactly the same
height — confirmed directly: two sockets 35mm apart on one object reported
penetrations 5mm apart against a single shared reference, which a flat rigid
top cannot do — so a *session-wide* single measurement silently misjudges
every object other than the one it was taken on (a genuinely seated pin can
read as `on_top`). `_drag()` re-measures fresh at the start of every pass and
uses that reading for its own object's classification; `push_z` (which only
needs a coarse, session-wide value, since it's for pushing against an
object's *side*, not a precision top-surface tolerance) piggybacks on
whichever object gets dragged first, rather than a separate dedicated touch.

**2. Two independent sockets, tried in order.** Each object has two symmetric
reset sockets 35mm apart on its local x-axis (`_socket_offsets`); a miss on one
(a yaw estimate error, a local bias, a chipped rim) says very little about the
other, so a failed engagement tries the second socket before giving up on the
whole pass — one extra gentle descent instead of a whole re-measure.

**3. Align, then insert slowly.** The pin drops fast only to a small standoff
*above* the object's top (contact is physically impossible there), then feels
down in sub-millimetre steps. A single long move from hover straight to
engagement depth is a plunge that's still travelling on arrival — that's what
trips `cartesian_reflex` on the socket's tapered lead-in.

**4. Tactile 3-way classification**, by how far *below the object's top* the
pin actually stopped (not by "did it reach a target depth", which can't tell a
seated pin from one drifting in free air beside the object — both can reach
the same absolute height):

| depth below top | verdict |
|---|---|
| < ~1.5mm | `on_top` — resting on the object, missed the hole |
| within the socket's depth (±tolerance) | `seated` — the only success |
| deeper than the socket | `free_air` — nothing under the pin at all; the *position estimate* is wrong, not just the offset |

**5. Jitter-in on a near miss.** `on_top` means the tag placed us within a
couple of mm of the hole — close enough that the pin's conical lead-in can
still find the socket's tapered rim. Rather than retract and re-measure, the
pin presses a couple of mm below the *local* surface (not the single globally
probed height — objects aren't all exactly the same height) and walks a small
outward spiral, looking for the moment it drops in. This is the position-
control equivalent of a compliant remote-centre-compliance insertion: light
downward preload plus a small lateral wiggle lets the taper do the centring
that a stiff straight push jams on instead.

**6. Movement verification.** Reaching `seated` only proves the pin is *in a*
hole — not that the subsequent drag actually relocated the object (a shallow
socket can let the pin pop loose partway through a long pull with the final
move still reporting success). The drag to target is split into a few
waypoints, re-checking the achieved depth at each; and after any drag that
claims success, the object's *measured* displacement is compared against
`reset.min_object_move_mm` before it's trusted. A drag that "succeeded" but
didn't move the object is downgraded to a miss, not accepted.

That movement check needs an unoccluded read to mean anything, though: a
3-pass reset was seen reading back the *exact same* frozen position after
each of 3 separate drags — the signature of the arm/pin still sitting in the
external camera's sightline right at hover, not of 3 genuinely unhelpful
drags. So before trusting `read()`'s result, the EE lifts to a dedicated
readback height (`reset.readback_height_m`, default `hover_height_m + 0.10m`)
— a smaller, quicker version of `clear_camera_view()`'s full workspace-ceiling
lift, since this one runs after every pass rather than once per reset.

**7. Wrist re-measurement cancels calibration bias, not sensor noise.**
`_wrist_object_norm` measures the object as `FK @ flange_T_cam @ solvePnP` —
entirely in the robot's own frame, never through the arena↔robot calibration
— so commanding the result back cancels that calibration's bias at the
contact point (`--wrist` / `attach_wrist()`). Two things have to be right for
this to help: the object tag's *physical size* must match
`markers.yaml`'s `object_marker_size_mm` (object tags are printed smaller than
the corner tags to fit their recess — feeding solvePnP the wrong size scales
the recovered distance and produces a large, *consistent* offset), and if the
wrist camera sits on a tilted handle, the flange has to be offset so the
*camera* — not the flange — ends up over the object (`_wrist_view_xy` traces
the camera's actual optical ray through `flange_T_cam` to the board plane and
solves for that).

**8. The arm parks clear before every reset reads positions**, not just the
first. `_setup()` already sent the arm to `clear_camera_view()` once before
the *first* reset's `Perception.initialize()`, but nothing did that again for
later resets in the same run — `_robot_reset()` now calls
`park_for_observation()` (home the arm out of the external camera's view)
immediately before reading object poses, every time. Without it the arm, left
wherever the previous episode ended, can occlude an object and read a garbage
position for it — this showed up as an object being read at a totally wrong
spot specifically on the *second* reset of a run.

Every one of the above is defensive: a transient controller-timing fault
(`_FrankyArm._move`, e.g. "motion finished commanded, but the robot is still
moving") is recovered and retried once automatically, but a genuine reflex is
allowed to propagate so the tactile probes can read where the pin actually
stopped — and every entry point that can hit one (`act()`, `reset()`'s
`home()`/`goto_start()`, the wrist look) catches it and recovers rather than
crashing the episode.

## Coordinate convention (read this!)

MIRACLE's normalized frame is a **swap + flip** of the world frame, not a plain
scale (`miracle/entities/base.py::to_normalized_coords`). With the arena centered
at (0,0) and `half_size = 275 mm`:

```
position:   miracle_x = -physical_y_mm / 275
            miracle_y =  physical_x_mm / 275      # a +90° rotation (POSITION only)
rotation:   state_yaw = physical_yaw              # WORLD yaw (NOT +90), verified vs sim
```

The robot control stack (`goto_norm`/`act`/`read_ee_norm`, `Calib.to_robot`/
`to_norm`) works in its own **RAW** normalized convention (no axis swap) — see
`real_world_env.py::_miracle_to_raw`. Every (x, y) crossing that boundary is
converted; yaw is not (perception's yaw already comes from the un-swapped
arena-mm tag edge vector).

## State layout (matches the simulator)

Per entity, mirroring `_get_raw_state`:

```
[x, y, 0.05, R(9 row-major), h, w] (14) + 16-D semantics (8 shape + 8 color) = 30
```

- `z` is fixed at **0.05**; `h, w` are normalized half-sizes.
- Semantics use `SemanticEmbedding` (`shape ⧺ color`), identical to sim.

## Occluded goals

A movable object on a goal card covers its ArUco tag, and ArUco needs the whole
tag to decode — no detector parameter recovers a partially covered tag. Since
goals are **static**, `Perception.initialize()` reads them once while they are
visible (before objects are placed) and freezes them; `observe()` then updates
only objects + robot each frame. Goals are not matched to sim goals — the task is
registered on the env to keep the base-environment interface and load demos.

## Occluded-object tracking: camera first, FK-tip proxy second

`_match_perception` never guesses a same-shape sibling's tag for an object
whose own tag isn't in the current frame (that used to misattribute a green
pentagon's pose to the blue one when only one pentagon was visible in a frame
— e.g. the arm briefly occluding the other).

When the missing object's last camera pose was close to the Franka tip,
`observe_real()` temporarily estimates its centre as `FK tip + the last
camera-measured object-to-tip offset`. This bridges the common case where the
arm is moving an object while covering its marker. It is intentionally
conservative: only one object can be proxied, activation requires recent tip
proximity, yaw is held at its last perceived value, and the proxy expires after
a bounded time. As soon as either stereo view detects the tag again, perception
immediately replaces the estimate. A missing object that was not near the tip
simply holds its last known position.

Optional top-level `robot.yaml` tuning (defaults shown):

```yaml
occlusion_tracking:
  enabled: true
  activation_radius_norm: 0.24  # 0.24 * 275 mm = 66 mm tip/object-centre gate
  max_proxy_steps: 12
  max_proxy_age_s: 3.0
```

## Notes & limitations

- 2D in-plane pose only (x, y, yaw); z fixed, no tilt. Goals are fixed: build the
  task with the physical goal layout.
- Runtime configs here are the authoritative copies the code reads; the hardware
  kit keeps its own generation copies for printing — keep the marker/entity IDs
  consistent between them.
- Camera placement + accuracy notes: `real_world/arena_55cm/docs/camera_calibration.md`.
