"""Validation for the real-world robot config (stdlib-only)."""
from __future__ import annotations

SCHEMA_VERSION = 1
VALID_KINDS = {"franky_server", "franky", "mock"}
VALID_REGIMES = {"attractor", "velocity", "position"}
VALID_BACKENDS = {"franky", "mock"}


class ConfigError(ValueError):
    pass


def _num(name, value, issues):
    if value is not None and not isinstance(value, (int, float)):
        issues.append(f"{name}: expected a number, got {type(value).__name__}")


def validate_robot_config(cfg, *, strict=False):
    """Return a list of config issues (empty == clean); raise ConfigError if strict."""
    issues = []
    if not isinstance(cfg, dict):
        issues = ["config: not a mapping"]
    else:
        sv = cfg.get("schema_version")
        if sv is not None and sv != SCHEMA_VERSION:
            issues.append(f"schema_version {sv!r} unsupported (expected {SCHEMA_VERSION})")
        itf = cfg.get("interface")
        if not isinstance(itf, dict):
            issues.append("interface: missing or not a mapping")
        else:
            kind = itf.get("kind")
            if kind not in VALID_KINDS:
                issues.append(f"interface.kind {kind!r} invalid")
            regime = itf.get("control_regime", "position")
            if regime not in VALID_REGIMES:
                issues.append(f"interface.control_regime {regime!r} invalid")
            if kind == "franky_server":
                srv = itf.get("server") or {}
                if srv.get("backend", "franky") not in VALID_BACKENDS:
                    issues.append(f"interface.server.backend {srv.get('backend')!r} invalid")
                cores = srv.get("cpu_affinity")
                if cores is not None and not (isinstance(cores, list)
                                              and all(isinstance(c, int) for c in cores)):
                    issues.append("interface.server.cpu_affinity: expected a list of ints")
                _num("interface.server.rt_priority", srv.get("rt_priority"), issues)
            if regime == "attractor":
                att = itf.get("attractor") or {}
                for key in ("step_scale_norm", "kp_per_s", "max_speed_mps",
                            "deadband_m", "servo_hz"):
                    _num(f"interface.attractor.{key}", att.get(key), issues)
    if strict and issues:
        raise ConfigError("; ".join(issues))
    return issues
