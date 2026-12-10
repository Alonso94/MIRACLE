# Camera Calibration & Perception Notes

The MIRACLE Real Arena 55 cm perception pipeline recovers 2D, in-plane object
poses from a single camera looking at the tabletop. Because the arena is
planar, a **homography** from the four arena-corner ArUco markers to known
physical millimetre coordinates is enough to obtain metric arena coordinates —
no full 3D camera-pose solve is required.

## 1. Do I need to calibrate the camera?

- **For the default homography pipeline: not strictly.** The four corner
  markers (ids 0–3, positions in `configs/markers.yaml`) define the
  image→arena mapping directly.
- **Recommended anyway for wide-angle / fisheye lenses:** lens distortion bends
  straight lines, which biases the homography near the image edges. Undistort
  the frame first using intrinsics, then run detection.

## 2. Intrinsic calibration (optional but recommended)

Standard OpenCV checkerboard procedure:

```python
import cv2, numpy as np, glob
# print a (e.g.) 9x6 checkerboard, 25 mm squares; take ~20 photos
objp = np.zeros((9*6, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 25.0  # mm
objpoints, imgpoints = [], []
for f in glob.glob("calib/*.jpg"):
    img = cv2.imread(f); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, (9, 6))
    if ok:
        objpoints.append(objp); imgpoints.append(corners)
ret, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
np.savez("intrinsics.npz", camera_matrix=K, dist_coeffs=dist)
```

Then undistort before detection:

```python
img = cv2.undistort(img, K, dist)
```

## 3. Camera placement tips

- Mount the camera as close to top-down (nadir) as practical. Oblique angles
  still work via the homography but increase corner-localisation error.
- Ensure all four arena-corner markers are fully visible and unoccluded.
- Diffuse, even lighting; avoid specular glare on the laminated goal cards —
  glare destroys marker contrast.
- Use the largest marker size you can (35 mm default) and enable sub-pixel
  corner refinement (already on in `perception.py`).

## 4. Accuracy expectations

With a 1080p+ camera, near-top-down view, and 35 mm markers, in-plane position
error is typically a few millimetres — well under MIRACLE's 0.354 normalized
success threshold for corner tasks. Re-fit the homography whenever the camera
or board moves.

## 5. ArUco vs AprilTag

The reproducible v0.1 default is **OpenCV ArUco** (`DICT_5X5_100`), because it
ships with `opencv-contrib-python` and needs no extra dependency.

If you prefer **AprilTag**:

- Use the `tagStandard41h12` or `tag36h11` family.
- Generate tags with the upstream `apriltag-imgs` repo or the `pupil-apriltags`
  / `apriltag` Python packages.
- Keep the **same id→entity mapping** in `configs/markers.yaml` and
  `configs/entities.yaml`; only the detector changes. The homography,
  coordinate conversion, and state assembly in `perception.py` (the `Perception`
  class) are detector-agnostic — swap the call in `Perception._detector` for an
  AprilTag detector that returns the same `(id, corners)` structure.

## 6. Secondary perception mode (optional)

A color/shape segmentation fallback (HSV thresholding on the MIRACLE palette +
contour shape classification) can be added later as a secondary mode. The
first reproducible version intentionally relies on fiducials for robustness.
QR codes on the cards are for documentation/asset IDs only and are never used
for pose.
