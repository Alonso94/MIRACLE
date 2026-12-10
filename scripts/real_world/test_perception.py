"""Stream MIRACLE state from the real arena camera and print it.

Opens a Perception on a camera (USB index, 'zed', or 'realsense'), freezes the
goals once (place them, no objects, hit Enter), then prints the online MIRACLE
state (goals frozen; objects + robot updating) on its background thread. Goals
are detected and indexed (goal_<color>_<i>); they are NOT matched to a sim task.

    python scripts/real_world/test_perception.py --source 0
    python scripts/real_world/test_perception.py --source zed --preview   # position the camera first
"""
import argparse
import time

from miracle.real_world.perception import Perception


def _preview(p):
    """Live window of the raw feed with detected ArUco markers overlaid, so the
    corner/goal tags' visibility can be checked while the camera is repositioned.
    Press 'q' to close and continue to calibration."""
    import cv2
    import numpy as np

    from miracle.real_world.perception.perception import _detect

    print("Preview: reposition the camera, check marker visibility. Press 'q' when ready.")
    while True:
        frame = p.grab()
        dets = _detect(p._detector, frame)
        if dets:
            corners = [c.reshape(1, 4, 2).astype("float32") for c in dets.values()]
            ids = np.array(list(dets.keys()))
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        cv2.imshow("camera preview", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyWindow("camera preview")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="USB index, 'zed', or 'realsense'")
    ap.add_argument("--preview", action="store_true", help="live view to position the camera before calibrating")
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source

    p = Perception(source=src)
    if args.preview:
        _preview(p)
    p.initialize()
    input("Place the objects and press Enter to stream (Ctrl-C to stop)...")
    p.start()
    try:
        while True:
            state, obs = p.observe()
            line = " | ".join(f"{n}=({e.xy[0]:+.2f},{e.xy[1]:+.2f})" for n, e in state.items())
            print(f"obs{obs['observation'].shape}  {line}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        p.stop()
        print("\nstopped.")


if __name__ == "__main__":
    main()
