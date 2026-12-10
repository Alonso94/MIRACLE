"""Fatal preflight for a production Franka training run (stdlib-only)."""
from __future__ import annotations

from .config_schema import validate_robot_config


class PreflightError(RuntimeError):
    pass


#: Control regimes a production Franka run may use. ``velocity`` is excluded: it
#: streams open-loop commands with no persistent target and is kept for rig
#: bring-up only. ``attractor`` is the default deployment regime; ``position``
#: issues one blocking absolute move per step and is used for the control-regime
#: comparison, whose policies are trained against that same semantics.
PRODUCTION_REGIMES = ("attractor", "position")


def preflight_hardware_training(cfg, *, robot_type, external_camera=None,
                                wrist=None, train_affinity_cores=None,
                                expected_regime=None):
    """Raise PreflightError if cfg + run params are not a valid production Franka
    setup (realrobot + franky_server + a production control regime + franky
    backend, distinct cameras, non-overlapping trainer/server cores). Server-only
    conditions (torch-in-server, config drift, RT priority, FCI ownership) are
    checked at the RPC handshake.

    ``expected_regime`` is the regime the CALLER intends to run, normally derived
    from the policy being deployed. Passing it turns the regime check from "is
    this a production regime" into "does the rig match this policy" -- the
    mismatch worth catching, because a policy trained under one regime driving the
    other produces plausible-looking motion and a silently meaningless score
    rather than an error. Left as None, any production regime is accepted."""
    problems = list(validate_robot_config(cfg))
    itf = cfg.get("interface", {}) or {}
    srv = itf.get("server", {}) or {}

    if robot_type != "realrobot":
        problems.append(f"robot_type must be 'realrobot', got {robot_type!r}")
    if itf.get("kind") != "franky_server":
        problems.append(f"interface.kind must be 'franky_server', got {itf.get('kind')!r}")
    regime = itf.get("control_regime")
    if expected_regime is not None:
        if regime != expected_regime:
            problems.append(
                f"interface.control_regime must be {expected_regime!r} for this run, "
                f"got {regime!r} -- the rig config and the policy disagree")
    elif regime not in PRODUCTION_REGIMES:
        problems.append(
            f"interface.control_regime must be one of {list(PRODUCTION_REGIMES)}, "
            f"got {regime!r}")
    if srv.get("backend", "franky") != "franky":
        problems.append(f"interface.server.backend must be 'franky', got {srv.get('backend')!r}")
    if wrist and external_camera and str(wrist) == str(external_camera):
        problems.append(f"wrist and external camera are the same device {wrist!r}")
    overlap = set(srv.get("cpu_affinity") or []) & set(train_affinity_cores or [])
    if overlap:
        problems.append(f"trainer and server share CPU cores {sorted(overlap)}")

    if problems:
        raise PreflightError("hardware-training preflight failed:\n  - "
                             + "\n  - ".join(problems))
