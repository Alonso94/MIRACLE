# Real-world test scripts

Checks and one-time setup for the physical arena stack. These target the **real
Franka + camera**; robot scripts default to the real arm and take `--mock` for an
offline dry run of the control/observe loop.

| Script | What it does |
|--------|--------------|
| `calibrate_rig.py` | **One-command session setup.** Aim the external camera first (annotated preview by default), close it, run wrist hand-eye (arena↔robot, `guided_collection` + residual refinement), park the arm, then reopen the fixed external camera to verify tags, freeze goals, and list objects. `--robot`, `--wrist`, `--external`, `--stereo`, `--preview`/`--no-preview`, `--jog`, `--skip_wrist`. |
| `check_ee_load.py` | Diagnose "arm drifts/floats in freedrive": prints Desk's `m_ee` vs `robot.yaml`'s `interface.load.mass_kg` (`m_load`) — they *add*, so a nonzero Desk value double-counts the tool. `--robot_config`. |
| `test_perception.py` | Stream MIRACLE state from the arena camera and print it (goals detected + frozen once, objects + robot online). `--source`, `--preview` (live annotated view — tag detections + a HUD — to aim/focus the camera before calibrating). |
| `test_franka_control.py` | Keyboard-jog the Franka EE over the arena in x/y and along **z** (closer/further to the board); FK read-back each loop; clipped to the configured workspace/safety limits. `--mock` for offline, `--config` for a rig-specific `robot.yaml`. |
| `test_perception_franka.py` | Joint camera + control: keyboard-drive the EE while streaming the camera and the MIRACLE state extracted from the **same** frames. `--source`, `--show`, `--mock`, `--config`. |
| `test_real_world_env.py` | Gym-like **random-action** run of `RealWorldMiracleEnv` (reset/step/sample_action, same as sim); prints `eval_score` and verifies the wrist stays flange-**down**. `--task`, `--robot`, `--source`, `--wrist` (attach the wrist camera so reset re-measures each block before engaging — recommended once the rig is calibrated), `--stereo`, `--mock`, `--config`, `--steps`. |
| `calibrate_marker_yaw.py` | One-off: measure an object's `marker_yaw_offset_deg` (glue-angle rescue) by placing it with its sockets aligned to the reference axis and averaging the detected raw tag yaw. `--source`, `--samples`. |

## Keys (interactive scripts)
```
arrows : jog / set target  (up/down -> +y/-y, right/left -> +x/-x)
w / s  : z further from / closer to the arena
r      : reset             q / esc : quit
```
`calibrate_rig.py`'s guided collection uses its own keys in the preview window:
`c`/`SPACE` = collect a view, `ENTER` = solve, `q` = abort; with `--jog`, the
keyboard also jogs the wrist (arrows/w/s + i/k/j/l/u/o for pitch/roll/yaw).

## Examples
```bash
# one-time rig calibration: wrist hand-eye + external camera bring-up
python scripts/real_world/calibrate_rig.py --robot franka --wrist realsense --external zed

# arena/robot unchanged since last session? skip the wrist sweep
python scripts/real_world/calibrate_rig.py --skip_wrist --external zed

# diagnose gravity-comp drift in freedrive
python scripts/real_world/check_ee_load.py --robot_config robot.yaml

# camera -> MIRACLE state, with a live preview to position the camera
python scripts/real_world/test_perception.py --source zed --preview

# jog the real EE in x/y/z -- --config points at YOUR rig's robot.yaml (default: packaged)
python scripts/real_world/test_franka_control.py --config robot.yaml

# keyboard control + live camera + perceived state
python scripts/real_world/test_perception_franka.py --source zed --show --config robot.yaml

# gym random-action env run: real robot + external camera + wrist re-measurement at reset
python scripts/real_world/test_real_world_env.py --task FixColour --config robot.yaml \
    --robot franka --source zed --wrist realsense --steps 30

# offline dry run of the whole env loop (no robot / no camera)
python scripts/real_world/test_real_world_env.py --task FixColour --mock
```

Coordinates are MIRACLE-normalized `[-1, 1]`; z is in metres. The task is
registered on the env (`register_task`) to keep the base-environment interface
and to load its demonstrations — detected goals are **not** matched to sim goals.
The mock arm uses an identity-ish arena<->robot calibration so `--mock` runs
exercise the full loop without hardware.

Camera specs are one of: a USB index (`0`), `'zed[:serial]'`, `'realsense[:serial]'`,
or `'ros:<topic>'`; give a serial when more than one unit of the same type is
attached. `--wrist` and `--source`/`--external` are independent and typically
different cameras (a RealSense on the tool for the wrist, a ZED overhead for the
external view) — see [`../../miracle/real_world/README.md`](../../miracle/real_world/README.md)
for what each camera is actually used for and the geometry behind the reset.
