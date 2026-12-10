"""OpenCV (UVC/USB) camera backend."""
from __future__ import annotations

import cv2

from .base_camera import BaseCamera


class OpenCVCamera(BaseCamera):
    """Any UVC/USB webcam via OpenCV `VideoCapture` (mono; no stereo/intrinsics)."""

    def __init__(self, source=0):
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {source!r}")

    def grab(self):
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return frame

    def close(self):
        self._cap.release()
