"""Stereolabs ZED camera backend (ZED SDK / pyzed)."""
from __future__ import annotations

import numpy as np

from .base_camera import BaseCamera


class ZEDCamera(BaseCamera):
    """ZED-X-Mini / ZED 2 / ZED Mini via the ZED SDK. grab() -> left BGR;
    stereo() -> (left, right) for anti-occlusion; intrinsics() -> {K, dist} from
    the left (rectified) lens. Depth is disabled -- EE safety comes from FK +
    calibration, not the camera -- so the SDK runs in DEPTH_MODE.NONE."""

    def __init__(self, serial=None):
        import pyzed.sl as sl
        self._sl = sl
        self._cam = sl.Camera()
        init = sl.InitParameters(depth_mode=sl.DEPTH_MODE.NONE)
        init.camera_resolution = sl.RESOLUTION.HD1080
        init.camera_fps = 30
        if serial is not None:                          # pick a specific unit
            init.set_from_serial_number(int(serial))
        if self._cam.open(init) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"cannot open ZED camera (serial={serial})")
        self._L, self._R = sl.Mat(), sl.Mat()

    def _snap(self):
        if self._cam.grab() != self._sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("ZED grab failed")

    def grab(self):
        self._snap()
        self._cam.retrieve_image(self._L, self._sl.VIEW.LEFT)
        return np.ascontiguousarray(self._L.get_data()[:, :, :3])

    def stereo(self):
        self._snap()
        self._cam.retrieve_image(self._L, self._sl.VIEW.LEFT)
        self._cam.retrieve_image(self._R, self._sl.VIEW.RIGHT)
        return (np.ascontiguousarray(self._L.get_data()[:, :, :3]),
                np.ascontiguousarray(self._R.get_data()[:, :, :3]))

    def intrinsics(self):
        p = self._cam.get_camera_information().camera_configuration \
                .calibration_parameters.left_cam
        return {"K": [[p.fx, 0.0, p.cx], [0.0, p.fy, p.cy], [0.0, 0.0, 1.0]],
                "dist": list(p.disto)}                 # left is rectified -> ~0

    def close(self):
        self._cam.close()
