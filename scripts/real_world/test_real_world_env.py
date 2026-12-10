"""Random-action smoke test of RealWorldMiracleEnv with a gym-like interface that
mirrors the simulator (BaseEnv.reset/step/sample_action).

Registers a task, then runs the same reset/step/sample_action loop used in sim,
feeding random actions and printing the task's eval_score. Each step it also
checks the wrist stays flange-DOWN (the pin tip points straight down at the
arena) via the achieved EE orientation, so a mis-oriented ("tip up") pose is
caught. Goals are fixed; only the robot (and objects, with --source) move.

    python scripts/real_world/test_real_world_env.py --task MoveToRegion
    python scripts/real_world/test_real_world_env.py --task FixColour --mock --steps 30
    python scripts/real_world/test_real_world_env.py --task FixColour --config robot.yaml --steps 30
"""
import argparse
import time

from miracle.real_world import RealWorldMiracleEnv
from miracle.real_world.control import _tilt_deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="MoveToRegion")
    ap.add_argument("--robot-type", default="continuous")
    ap.add_argument("--source", default=None, help="camera for Perception (USB idx/'zed'/'realsense')")
    ap.add_argument("--camera", default=None,
                    help="camera type for the SCRIPTED offset: zed_x_mini | realsense | zed2")
    ap.add_argument("--intrinsics", default=None,
                    help=".npz/.yaml with K (+dist) for an EXTERNAL/oblique camera -> "
                         "parallax-correct object poses (ZED/RealSense supply theirs)")
    ap.add_argument("--stereo", action="store_true", help="fuse both stereo views (see past the pin)")
    ap.add_argument("--wrist", default=None,
                    help="mounted wrist camera spec ('realsense[:serial]' | 'zed[:serial]' | "
                         "USB idx): reset re-measures each block right before engaging "
                         "(cancels calibration bias) + first-reset calib drift check")
    ap.add_argument("--robot", default="franka", choices=("franka",), help="arm interface")
    ap.add_argument("--mock", action="store_true", help="offline mock arm (default: real robot)")
    ap.add_argument("--config", default=None,
                    help="path to robot.yaml (default: the packaged one); use this to "
                         "point at a rig-specific config, e.g. one with interface.kind: franky")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--action", nargs=2, type=float, metavar=("VX", "VY"),
                    help="use one fixed normalized velocity/target instead of random actions")
    ap.add_argument("--action-duration", type=float, default=None,
                    help="override realrobot velocity hold time in seconds")
    ap.add_argument("--pause-every", type=int, default=0,
                    help="call env.pause() every N steps (simulates the training "
                         "loop's Idle-during-updates phase) and verify stepping "
                         "auto-re-engages; 0 disables")
    args = ap.parse_args()

    # The environment owns all hardware construction. In particular, do not
    # create Perception here as well: a ZED device can only be opened once.
    env = RealWorldMiracleEnv(
        config=args.config,
        task=args.task,
        robot_type=args.robot_type,
        max_episode_steps=args.steps,
        source=args.source,
        camera=args.camera,
        intrinsics=args.intrinsics,
        stereo=args.stereo,
        robot=args.robot,
        wrist=args.wrist,
        mock=args.mock,
        dense_reward=True,  # for eval_score to be meaningful
    )
    robot = env.robot
    if args.action_duration is not None:
        if args.action_duration < 0:
            ap.error("--action-duration must be >= 0")
        robot.velocity_action_duration_s = args.action_duration
    obs, info = env.reset()                                # gym-like, imitates sim
    print(f"task={info['task']} robot={info['robot']} obs={obs['observation'].shape}")

    max_tilt = robot.max_tilt
    for t in range(args.steps):
        action = env.sample_action() if args.action is None else args.action
        obs, reward, terminated, truncated, info = env.step(action)
        tilt = _tilt_deg(robot._arm.get_ee_pose()[1])     # tool axis vs straight-down
        ee_xy = env._robot.get_position(d=2)              # MIRACLE-normalized frame
        ok = "down" if tilt <= max_tilt else "TIP-UP!"
        print(f"[{t:03d}] action=({action[0]:+.2f},{action[1]:+.2f}) "
              f"ee=({ee_xy[0]:+.3f},{ee_xy[1]:+.3f}) "
              f"eval_score={info['eval_score']:.3f} reward={reward:.3f} "
              f"tip_tilt={tilt:5.1f}deg ({ok})")
        assert tilt <= max_tilt, f"wrist tilted {tilt:.1f}deg from down (> {max_tilt})"
        # Do not start a complete hardware reset after the final requested step;
        # close() below stops/reaps the velocity stream.  Reset only when this
        # script actually has another episode step to run.
        if args.pause_every and (t + 1) % args.pause_every == 0 and t + 1 < args.steps:
            print(f"[{t:03d}] pause() -> controller Idle (simulated update phase)")
            env.pause()
            time.sleep(1.0)
        if (terminated or truncated) and t + 1 < args.steps:
            obs, info = env.reset()
    state = robot.servo_state() if hasattr(robot, "servo_state") else {}
    if state:
        print(f"servo: {state}")
    env.close()
    print("done: tip stayed flange-down for all steps.")


if __name__ == "__main__":
    main()
