#!/usr/bin/env python3
"""Diagnose the "arm drifts/floats up in freedrive" symptom: print the robot's
EFFECTIVE gravity-compensation mass, split into its two contributions.

libfranka computes gravity compensation from m_total = m_ee + m_load:
  * m_ee   -- set in Desk (Settings > End-Effector), persists on the robot
  * m_load -- set by OUR code's Robot.set_load(), from interface.load in
              robot.yaml (see franka_control.py::_FrankyArm._set_load)
These are ADDED, not one-replaces-the-other. If Desk's End-Effector mass is
still set to the tool's weight from an earlier fix, and robot.yaml ALSO
configures interface.load.mass_kg, the tool's mass is counted TWICE -> the
controller compensates for gravity as if the tool were much heavier than it
is -> excess upward force -> the arm floats/drifts up in freedrive.

The fix is almost always: open Desk > Settings > End-Effector and set it to
"None" (0 kg), so m_ee = 0 and m_total = m_load = exactly what robot.yaml says.

    python scripts/real_world/check_ee_load.py --robot_config robot.yaml
"""
import argparse

from miracle.real_world.control import FrankaInterface, _load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot_config", default=None, help="robot YAML (default: packaged robot.yaml)")
    args = ap.parse_args()

    cfg = _load_config(args.robot_config)
    itf = FrankaInterface(cfg=cfg)
    itf._arm.connect()                      # this is what calls set_load() from config

    st = itf._arm._robot.state
    print(f"m_ee    (Desk End-Effector setting) = {st.m_ee:.4f} kg")
    print(f"m_load  (robot.yaml interface.load)  = {st.m_load:.4f} kg")
    print(f"m_total (ACTUAL gravity-comp mass)   = {st.m_total:.4f} kg")
    print()
    configured = (cfg.get("interface", {}).get("load") or {}).get("mass_kg")
    if configured is not None:
        print(f"robot.yaml says the tool is {configured} kg.")
    if st.m_ee > 1e-3:
        print(f"\nPROBLEM: Desk's End-Effector mass is {st.m_ee:.3f} kg, not zero.")
        print("This STACKS with interface.load.mass_kg, double-counting the tool's")
        print("weight -> the controller over-compensates gravity -> drift/float in")
        print("freedrive. Fix: Desk > Settings > End-Effector -> set to \"None\" (0 kg),")
        print("then rerun this script to confirm m_ee reads ~0 and m_total matches")
        print("robot.yaml's configured mass_kg.")
    elif configured is not None and abs(st.m_total - float(configured)) > 1e-3:
        print(f"\nm_total ({st.m_total:.3f} kg) does not match robot.yaml's mass_kg "
              f"({configured} kg) -- check interface.load in the config.")
    else:
        print("\nOK: Desk's End-Effector mass is zero, so m_total is exactly what "
              "robot.yaml configures.")


if __name__ == "__main__":
    main()
