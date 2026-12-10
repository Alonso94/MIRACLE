"""Soak test: attractor control under a training-like load (the fix-prover).

The failure that killed long training runs was libfranka
communication_constraints_violation / discontinuity faults accumulating when
gradient updates saturated the CPU while a control stream was active in the SAME
process. This reproduces that load profile against the isolated architecture
(robot server + attractor regime + verified pause) and counts faults:

  * drives --steps random attractor actions through the real interface
    (FrankaInterface, kind franky_server), while
  * --stress N subprocesses run a real workload the WHOLE time (strictly harsher
    than training, where updates pause the stream): torch gradient steps
    (--stress-mode torch, closest to PPO) or dense numpy matmuls,
  * --camera streams perception frames (extra load + realism), and
  * pauses exercise the collect/update rhythm through the canonical
    pause_and_verify: regular pauses (--pause-every, held --long-pause-s), plus
    an occasional --rapid-pause burst of quick pause/re-engage transitions.

SUCCESS = 0 raised control errors and 0 servo faults, and every pause reaching a
VERIFIED idle. Telemetry (servo late ticks / max tick / RPC latency /
control_command_success_rate) is printed each report and logged to W&B (--wandb).

    # rig, 2000 steps, 8 torch stress workers, camera + W&B
    python scripts/real_world/soak_attractor.py --config robot.yaml \
        --steps 2000 --stress 8 --stress-mode torch --camera zed --wandb

    # hardware-free self-check of the soak logic (mock arm, no server/hardware)
    python scripts/real_world/soak_attractor.py --mock --steps 200 --stress 0

Keep the arena EMPTY (no objects): random targets sweep the whole safe box.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np

from miracle.real_world.control import FrankaInterface, Calib, _MockArm

_NUMPY_STRESS = (
    "import numpy as np\n"
    "a = np.random.rand(1200, 1200).astype('float32')\n"
    "while True:\n"
    "    a = np.tanh(a @ a.T / 1200.0)\n"
)
_TORCH_STRESS = (
    "import torch\n"
    "torch.set_num_threads(1)\n"
    "net = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.ReLU(),\n"
    "                          torch.nn.Linear(1024, 1024), torch.nn.ReLU(),\n"
    "                          torch.nn.Linear(1024, 1))\n"
    "opt = torch.optim.Adam(net.parameters())\n"
    "x = torch.randn(256, 1024)\n"
    "while True:\n"
    "    opt.zero_grad(); net(x).sum().backward(); opt.step()\n"
)


def _build_interface(args):
    """The real franky_server interface from the rig config, or a mock arm that
    runs the same attractor/pause path offline (--mock, for a hardware-free
    self-check of this script)."""
    if args.mock:
        cfg = {"interface": {"kind": "mock", "control_regime": "attractor",
                             "attractor": {"action_duration_s": 0.02, "servo_hz": 50.0}}}
        return FrankaInterface(cfg=cfg, arm=_MockArm(),
                               calib=Calib(np.eye(2), np.array([0.4, 0.0])))
    return FrankaInterface(cfg=args.config)


def _start_camera(args):
    if not args.camera or args.mock:
        return None
    from miracle.real_world.perception import Perception
    p = Perception(source=args.camera)
    p.start()
    print(f"perception streaming from {args.camera!r}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="robot.yaml",
                    help="rig robot.yaml (interface.kind: franky_server)")
    ap.add_argument("--mock", action="store_true",
                    help="run offline against a mock arm (self-check, no hardware)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--stress", type=int, default=8, help="CPU stress workers (0 disables)")
    ap.add_argument("--stress-mode", choices=["torch", "numpy"], default="torch",
                    help="torch gradient steps (closest to PPO) or numpy matmuls")
    ap.add_argument("--camera", default=None, help="stream perception (e.g. zed); rig only")
    ap.add_argument("--pause-every", type=int, default=100,
                    help="pause_and_verify cycle period in steps (0 disables)")
    ap.add_argument("--long-pause-s", type=float, default=2.0,
                    help="how long each regular pause holds Idle (an update phase)")
    ap.add_argument("--rapid-pause-every", type=int, default=500,
                    help="period of a burst of quick pause/re-engage cycles (0 disables)")
    ap.add_argument("--wandb", action="store_true", help="log telemetry to W&B")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="miracle-soak", config=vars(args))

    fi = _build_interface(args)
    fi.initialize()                      # connect + arena<->robot calibration
    fi.goto_norm(0.0, 0.0, hover=True)   # start clear ABOVE the board (servo moves x/y only)
    hold = max(0.02, float(fi.attractor_action_duration_s))
    camera = _start_camera(args)
    snippet = _TORCH_STRESS if args.stress_mode == "torch" else _NUMPY_STRESS
    print(f"regime={fi.control_regime} hold={hold:.2f}s arm={type(fi._arm).__name__} "
          f"steps={args.steps} stress={args.stress}x{args.stress_mode} camera={args.camera}")

    stress = [subprocess.Popen([sys.executable, "-c", snippet]) for _ in range(args.stress)]
    errors = bad_pauses = 0
    t0 = time.monotonic()

    def do_pause(reason):
        nonlocal errors, bad_pauses
        status = fi.pause_and_verify()
        if not status.get("ok", True):
            bad_pauses += 1
            print(f"  pause_and_verify did NOT reach verified idle ({reason}): {status}")
        return status

    try:
        for t in range(args.steps):
            try:
                fi.act_attractor(rng.uniform(-1.0, 1.0, 2))
            except Exception as e:
                errors += 1
                print(f"[{t:04d}] act_attractor raised {type(e).__name__}: {e}")
            time.sleep(hold)

            if t % 100 == 0:
                tel = {}
                try:
                    tel = fi.telemetry()
                except Exception:
                    pass
                st = fi.servo_state()
                print(f"[{t:04d}] faults={st.get('faults')} "
                      f"late={st.get('late_ticks')}/{st.get('ticks')} "
                      f"max_tick={st.get('max_tick_s', 0):.4f}s "
                      f"rpc={tel.get('rpc_latency_ms')}ms "
                      f"ccsr={tel.get('driver', {}).get('control_command_success_rate')}")
                if run is not None:
                    run.log({"step": t, "servo_faults": st.get("faults", 0),
                             "late_ticks": st.get("late_ticks", 0),
                             "max_tick_s": st.get("max_tick_s", 0.0),
                             "rpc_latency_ms": tel.get("rpc_latency_ms"),
                             "raised_errors": errors, "bad_pauses": bad_pauses})

            if args.pause_every and (t + 1) % args.pause_every == 0:
                do_pause("regular")                       # the Idle window of an update phase
                time.sleep(args.long_pause_s)
            if args.rapid_pause_every and (t + 1) % args.rapid_pause_every == 0:
                for _ in range(5):                        # stress the transition itself
                    do_pause("rapid")
                    fi.act_attractor(rng.uniform(-1.0, 1.0, 2))
    finally:
        for p in stress:
            p.kill()
        if camera is not None:
            camera.close()
        state = fi.servo_state()
        do_pause("shutdown")

    dt = time.monotonic() - t0
    faults = int(state.get("faults", 0) or 0)
    ok = errors == 0 and faults == 0 and bad_pauses == 0
    print(f"\n==== soak result ====\n"
          f"steps={args.steps} wall={dt / 60:.1f} min ({dt / max(args.steps, 1):.2f} s/step)\n"
          f"raised control errors: {errors}   unverified pauses: {bad_pauses}\n"
          f"servo faults: {faults}  late ticks: {state.get('late_ticks')}"
          f"/{state.get('ticks')}  max tick: {state.get('max_tick_s', 0):.4f}s\n"
          f"{'PASS' if ok else 'FAIL'}: target is 0 errors / 0 faults / 0 unverified "
          f"pauses under full load")
    if run is not None:
        run.summary.update({"pass": ok, "servo_faults": faults,
                            "raised_errors": errors, "bad_pauses": bad_pauses})
        run.finish()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
