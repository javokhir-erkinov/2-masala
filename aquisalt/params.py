"""Configuration loading and validated field expansion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .grid import Grid


FloatArray = NDArray[np.float64]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 JSON model configuration."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = ("domain", "fields", "initial", "boundaries", "forcing", "time")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(missing)}")
    grid = Grid.from_config(config)
    if not config["time"]["output_days"]:
        raise ValueError("time.output_days must contain at least one time")
    outputs = np.asarray(config["time"]["output_days"], dtype=float)
    if np.any(~np.isfinite(outputs)) or np.any(outputs <= 0) or np.any(np.diff(outputs) <= 0):
        raise ValueError("Output times must be finite, positive, and strictly increasing")
    if config["time"]["max_step_day"] <= 0:
        raise ValueError("time.max_step_day must be positive")
    schedule = config["time"].get("step_schedule")
    if schedule is not None:
        if schedule.get("type") != "geometric":
            raise ValueError("time.step_schedule.type must be 'geometric'")
        first = float(schedule["first_step_day"])
        growth = float(schedule["growth_ratio"])
        if not (np.isfinite(first) and first > 0):
            raise ValueError("time.step_schedule.first_step_day must be positive")
        if not (np.isfinite(growth) and growth >= 1.0):
            raise ValueError("time.step_schedule.growth_ratio must be at least 1")
    for name in ("K1_m_per_day", "T2_m2_per_day", "Kprime_m_per_day", "bprime_m"):
        field(config["fields"][name], grid.shape, name, minimum=0.0)
    for name in ("z1_m", "zs_m"):
        field(config["fields"][name], grid.shape, name)
    for name in ("Sy", "S2"):
        field(config["fields"][name], grid.shape, name, minimum=0.0)
    if np.any(field(config["fields"]["bprime_m"], grid.shape, "bprime_m") <= 0):
        raise ValueError("bprime_m must be positive in every cell")
    if config["forcing"]["recharge_m_per_day"] < 0:
        raise ValueError("recharge_m_per_day cannot be negative")
    evap = config["forcing"]["evaporation"]
    if evap["E0_m_per_day"] < 0 or evap["delta_critical_m"] <= 0 or evap["nu"] <= 0:
        raise ValueError("Evaporation parameters must be nonnegative with positive delta_critical_m and nu")


def field(value: Any, shape: tuple[int, int], name: str, minimum: float | None = None) -> FloatArray:
    """Expand a scalar or validate a cell-centred numeric field."""
    result = np.asarray(value, dtype=float)
    if result.ndim == 0:
        result = np.full(shape, float(result), dtype=float)
    elif result.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite values")
    if minimum is not None and np.any(result < minimum):
        raise ValueError(f"{name} must be at least {minimum}")
    return result
