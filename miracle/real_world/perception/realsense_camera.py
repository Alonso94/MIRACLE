"""Intel RealSense camera backend (pyrealsense2)."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .base_camera import BaseCamera


class RealSenseCamera(BaseCamera):
    """Intel RealSense via pyrealsense2. grab() -> BGR colour; stereo() -> the two
    IR views (anti-occlusion); intrinsics() -> {K, dist} of the colour stream.
    Depth is disabled -- EE safety comes from FK + calibration, not the camera.

    Colour defaults to the sensor's max 1920x1080: fewer pixels across the same
    FOV means each pixel covers more real-world mm, so a LOWER resolution directly
    inflates the hand-eye calibration's metric error even at the same pixel-level
    reprojection error. If "Frame didn't arrive" timeouts recur, pass a lower
    width/height as an explicit trade against calibration accuracy (or fix the
    USB link -- a short, direct cable/port beats any resolution change)."""

    def __init__(self, serial=None, width=1920, height=1080):
        import pyrealsense2 as rs
        self._rs = rs
        self._serial = serial
        self._width, self._height = width, height
        self._open()

    def _open(self):
        rs = self._rs
        self._pipe = rs.pipeline()
        cfg = rs.config()
        if self._serial is not None:                     # pick a specific unit
            cfg.enable_device(str(self._serial))
        cfg.enable_stream(rs.stream.color, self._width, self._height, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.infrared, 1, rs.format.y8, 30)
        cfg.enable_stream(rs.stream.infrared, 2, rs.format.y8, 30)
        self._prof = self._pipe.start(cfg)
        if self._serial is None:                         # pin the reset to THIS device
            self._serial = self._prof.get_device().get_info(rs.camera_info.serial_number)

    def _recover(self):
        """"Frame didn't arrive within 5000" means the USB link is wedged -- this
        is what physically unplugging/replugging fixes. hardware_reset() issues
        that same reset over USB in software (a real bus reset: the device drops
        off and re-enumerates), so give the OS a few seconds before rebuilding the
        pipeline from scratch."""
        print("RealSenseCamera: frame timeout -- attempting a hardware reset "
              "(the software equivalent of unplug/replug) ...")
        try:
            self._prof.get_device().hardware_reset()
        except Exception:
            pass
        try:
            self._pipe.stop()
        except Exception:
            pass
        time.sleep(3.0)                                  # let the device re-enumerate
        self._open()
        print("RealSenseCamera: recovered.")

    def _wait_for_frames(self, retries=2):
        for attempt in range(retries + 1):
            try:
                return self._pipe.wait_for_frames()
            except RuntimeError:
                if attempt >= retries:
                    raise RuntimeError(
                        "RealSense frame timeout persisted after "
                        f"{retries} hardware reset(s) -- check the USB cable/port "
                        "(a long/thin cable or a hub is the usual cause) and "
                        "physically replug if needed.")
                self._recover()

    def grab(self):
        return np.ascontiguousarray(
            self._wait_for_frames().get_color_frame().get_data())

    def stereo(self):
        f = self._wait_for_frames()
        l = np.asanyarray(f.get_infrared_frame(1).get_data())
        r = np.asanyarray(f.get_infrared_frame(2).get_data())
        return cv2.cvtColor(l, cv2.COLOR_GRAY2BGR), cv2.cvtColor(r, cv2.COLOR_GRAY2BGR)

    def intrinsics(self):
        i = self._prof.get_stream(self._rs.stream.color) \
                .as_video_stream_profile().get_intrinsics()
        return {"K": [[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]],
                "dist": list(i.coeffs)}

    def close(self):
        self._pipe.stop()
