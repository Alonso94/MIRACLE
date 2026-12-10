"""Camera contract for Perception + the `open_camera` factory.

`BaseCamera` mirrors control's `BaseArm`: a tiny per-backend driver. Only `grab()`
is required; `stereo()` and `intrinsics()` are optional and return None when the
backend does not provide them, so Perception can feature-detect uniformly:

  * grab()       -> BGR image (H, W, 3)                      [required]
  * stereo()     -> (left_bgr, right_bgr) for anti-occlusion [optional]
  * intrinsics() -> {"K": 3x3, "dist": [...]} for the pose calibration [optional]

`open_camera(source)` returns the right BaseCamera for a source spec, and also
adapts a plain grab() callable (tests/replay) or an already-built BaseCamera.
Each real backend is lazily imported so importing this module needs none of the
camera SDKs.
"""
from __future__ import annotations


class BaseCamera:
    """Per-backend camera driver. Subclass and override grab() (+ optionally
    stereo()/intrinsics()); all images are BGR."""

    def grab(self):        # -> np.ndarray (H, W, 3), BGR
        raise NotImplementedError

    def stereo(self):      # -> (left_bgr, right_bgr) or None if unsupported
        return None

    def intrinsics(self):  # -> {"K": 3x3, "dist": [...]} or None if unknown
        return None

    def close(self):
        pass


class _CallableCamera(BaseCamera):
    """Adapts a plain grab() callable into a BaseCamera. The callable may carry
    `.stereo` / `.intrinsics` attributes (also callables); used for tests, replay,
    and custom frame sources."""

    def __init__(self, fn):
        self._fn = fn

    def grab(self):
        return self._fn()

    def stereo(self):
        s = getattr(self._fn, "stereo", None)
        return s() if s else None

    def intrinsics(self):
        i = getattr(self._fn, "intrinsics", None)
        return i() if i else None


def open_camera(source=0):
    """A `BaseCamera` for `source`:
      * a BaseCamera            -> returned as-is
      * a grab() callable       -> wrapped (_CallableCamera; keeps .stereo/.intrinsics)
      * an int / device string  -> OpenCVCamera (any UVC/USB camera; the int selects it)
      * 'zed' / 'zed:<serial>'  -> ZEDCamera (ZED SDK; serial picks a specific unit)
      * 'realsense' / 'realsense:<serial>' -> RealSenseCamera (serial picks a unit)

    The `:<serial>` forms exist so a two-camera rig (a wrist camera AND an external
    camera of the SAME type) can address each device unambiguously.
    """
    if isinstance(source, BaseCamera):
        return source
    if callable(source):
        return _CallableCamera(source)
    if isinstance(source, str):
        head, _, rest = source.partition(":")
        if head == "zed":
            from .zed_camera import ZEDCamera
            return ZEDCamera(serial=int(rest) if rest else None)
        if head == "realsense":
            from .realsense_camera import RealSenseCamera
            return RealSenseCamera(serial=rest or None)
    from .opencv_camera import OpenCVCamera
    return OpenCVCamera(source)
