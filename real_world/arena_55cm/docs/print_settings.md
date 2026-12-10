# Print Settings & Bill of Materials

All parts fit inside a **250 × 250 × 250 mm** build volume (verified by the CAD
generator's quality checks).

## Bill of materials (3D printed)

| Part | File (stl/) | Qty | Notes |
|------|-------------|-----|-------|
| Corner piece (L) | `frame_corner.stl` | 4 | one per arena corner |
| Straight wall | `frame_straight_wall.stl` | 8 | two per side |
| Circle puck | `object_circle.stl` | 1+ | movable object |
| Square block | `object_square.stl` | 1+ | movable object |
| Pentagon | `object_pentagon.stl` | 1+ | movable object |
| Star | `object_star.stl` | 1+ | movable object |
| Pusher tip (PLA/PETG) | `pusher_tip_pla.stl` | 1 | rigid, has mounting holes |
| Pusher tip (TPU) | `pusher_tip_tpu.stl` | 1 | compliant, strap slot |

Corners and walls join with an **integral dovetail** (printed-in tongue + groove)
— no loose pins. Each piece drops in vertically; the tongue slides into the
neighbour's groove.

## Non-printed materials

- Physical board ~**620 × 800 mm** (MDF, plywood, or acrylic), flat.
- A5 laminating pouches + A5 laminator (for goal cards).
- **3 mm extruded acrylic** overlay, **559 × 559 mm (no re-cut)** — drops into the
  560 mm frame opening and rests on the border ledges (the play surface; lift out
  via the lift features at each wall centre — a top notch + a thin slot through
  the wall so a flat stick poked in from outside gets under the overlay).
- Printed & laminated goal cards (placed loose under the overlay) (`goals/*.pdf`) and marker sheets
  (`markers/*.pdf`).

## Recommended print settings

| Setting | Frame / objects (PLA or PETG) | Pusher (TPU variant) |
|---------|-------------------------------|----------------------|
| Material | **black PLA or black PETG** | TPU 95A |
| Layer height | 0.2 mm | 0.2 mm |
| Walls/perimeters | 3 | 3–4 |
| Infill | 20–30 % | 30–40 % |
| Top/bottom layers | 4 | 4 |
| Supports | none (parts are support-free) | none |
| Brim | optional for tall walls | recommended |

Notes:
- **Black** frame/objects reduce glare and improve marker contrast under most
  lighting.
- Print objects **flat side down**; the chamfered bottom edge prints cleanly on
  a smooth bed (a textured/PEI sheet gives consistent friction).
- The pusher PLA variant has two M5-clearance (5.5 mm) holes in the flat back
  face. **The mount is generic — verify it against your actual Franka gripper
  before printing in quantity** (see safety warning in the main README).
- Alignment pins are loose (0.35 mm clearance) — they only keep pieces in line,
  they are not a structural snap fit.

## Object bottoms — sliding on the PETG overlay

Objects slide **only on the 2 mm PETG overlay** (never on paper, laminate, tape,
or the bare board). For consistent, low-catch motion:

- **Print flat side down.** The flat bottom is the contact surface; the 1.8 mm
  bottom chamfer + rounded lower edge let an object ride over any tiny seam.
- **Keep the first layer smooth.** Print the bottom on a **smooth/PEI** bed (not
  a textured sheet) so the contact face is flat and uniform. A rough or
  elephant-foot first layer drags and snags — slow the first layer and tune
  Z-offset so it isn't squished.
- **Optional light sanding.** A few passes with fine sandpaper (≥400 grit) on a
  flat surface removes high spots and evens friction across all objects.
- **Same bottom for every object.** All shapes share one bottom-contact strategy
  so friction is comparable (the simulator assumes uniform contact). **Do not**
  add felt/PTFE/tape to one object unless you add the identical material to
  **all** of them — mismatched bottoms bias the dynamics.
- The chamfer/rounded edge already prevents catching on the border lip; combined
  with the overlay there is no exposed paper/tape edge in the play area.
