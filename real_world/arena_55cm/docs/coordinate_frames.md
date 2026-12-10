# Coordinate Frames: Physical → MIRACLE

This note pins down exactly how a real measurement on the board maps to a
MIRACLE normalized state, and why there is a 90° rotation involved.

## The three frames

1. **Image frame** — pixels in the camera photo.
2. **Physical arena frame** — millimetres, origin at the **center of the
   550 × 550 mm active area**. `+x` to the operator's right, `+y` away from the
   operator. Active area spans `[-275, 275]` mm on both axes.
3. **MIRACLE normalized frame** — the simulator's `[-1, 1] × [-1, 1]` task space.

Image → physical is recovered by a homography from the four arena-corner
markers (`configs/markers.yaml`). Physical → MIRACLE is the interesting part.

## Why MIRACLE is not a plain scaling

`miracle/entities/base.py::to_normalized_coords` does:

```python
norm = (arena_xy - arena_center) / arena_size          # scale
norm[:2] = [-norm[1], norm[0]]                          # swap + flip (+90°)
```

So with the real arena centered at `(0, 0)` and `arena_size = half_size_mm = 275`:

```
miracle_x = -physical_y_mm / 275
miracle_y =  physical_x_mm / 275
```

This is a **+90° rotation** of the physical frame for **position only**. The
forward simulator map `to_arena_coords` does the inverse:
`arena = [norm_y, -norm_x] * size + center`.

### Headings / yaw — DO NOT add +90 to the rotation

This is the subtle part (verified empirically in
`miracle/real_world/tests/selftest_perception.py`): MIRACLE stores the **world rotation
matrix** (`state.xmat`) in its state vector, NOT a rotation expressed in the
swapped normalized frame. The physical-arena axes are identical to MuJoCo's
world axes (the swap+flip + scale that maps position does **not** apply to the
stored rotation). Therefore:

```
state rotation yaw = physical_yaw          # WORLD yaw, unchanged (NOT +90)
```

A 35° object in the world reads back as a 35° rotation in the state — not 125°.
So the MIRACLE-compatible state uses `physical_yaw_to_world_yaw()` (identity).
The +90° "normalized-frame yaw" (`physical_yaw_to_normalized_frame_yaw()`)
exists only for visualization and is **never** put into the state vector.

### Quaternion order

When the state uses a quaternion, MIRACLE uses SciPy `as_quat(scalar_first=True)`
→ **`[qw, qx, qy, qz]`**. Use `yaw_to_quat_wxyz()` for the state;
`yaw_to_quat_xyzw()` (`[qx,qy,qz,qw]`) is for ROS/Franka only.

## Sanity checks (worked examples)

| Physical (mm) | MIRACLE (`miracle` convention) |
|---------------|--------------------------------|
| (0, 0)        | (0.00, 0.00)                   |
| (275, 0)      | (0.00, +1.00)  — right edge → +y |
| (0, 275)      | (−1.00, 0.00)  — far edge → −x |
| (100, 50)     | (−0.182, 0.364)                |

The perception self-test (`miracle/real_world/tests/selftest_perception.py`) asserts the
(100, 50) and (−150, −100) cases automatically.

## The "raw" convention

If you only need a metric top-down plot and do **not** care about matching the
simulator, the `raw` convention uses `miracle_x = physical_x/275`,
`miracle_y = physical_y/275` (no swap/flip). Do **not** feed `raw` states into a
model trained in simulation — they will be rotated 90° relative to what the
policy expects.

## Practical advice

- Pick `miracle` (default) for anything that interoperates with MIRACLE
  observations, renderers, or trained policies.
- If a real overlay on a MIRACLE render looks mirrored or rotated, you are
  almost certainly mixing conventions or have the camera mirrored — verify with
  the calibration card and the table above.
