"""Shared helpers of the experiments: configuration, time steps, output."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from aquisalt.coupling import metadata


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
JSON_DIR = ROOT / "results" / "json"
LOG_DIR = ROOT / "results" / "log"


def load(name: str) -> dict[str, Any]:
    with (CONFIGS / name).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def logger_for(name: str, path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"experiments.{name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def note(logger: logging.Logger | None, message: str) -> None:
    print(message, flush=True)
    if logger is not None:
        logger.info(message)


def save(path: Path, result: dict[str, Any], config: dict[str, Any], started: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    result = dict(result)
    result["metadata"] = metadata(config)
    result["metadata"]["wall_time_s"] = time.perf_counter() - started
    with path.open("w", encoding="utf-8") as stream:
        json.dump(_plain(result), stream, indent=2, ensure_ascii=False, allow_nan=False)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def step_sequence(
    outputs: Iterable[float],
    first_step: float,
    growth: float,
    max_step: float | list[list[float]],
    refinement: int = 0,
) -> list[tuple[float, float, bool]]:
    """Geometric steps that land exactly on every output time; each step is then split
    into 2**refinement equal parts. Returns (dt, t_end, is_output) per step.

    ``max_step`` is a number or a list of [t_until, max_step] pairs (the last pair
    applies to all later times)."""

    def limit(t: float) -> float:
        if isinstance(max_step, (int, float)):
            return float(max_step)
        for until, value in max_step:
            if t < float(until):
                return float(value)
        return float(max_step[-1][1])

    base: list[tuple[float, float, bool]] = []
    t = 0.0
    dt = float(first_step)
    for target in outputs:
        target = float(target)
        while t < target:
            step = min(dt, limit(t))
            if t + step >= target * (1.0 - 1e-12) or target - (t + step) < 1e-9 * target:
                step = target - t
                end = target
            else:
                end = t + step
            base.append((step, end, end == target))
            t = end
            dt = min(step * growth, limit(t)) if step < dt else min(dt * growth, limit(t))
    parts = 2 ** int(refinement)
    result: list[tuple[float, float, bool]] = []
    start = 0.0
    for step, end, is_output in base:
        previous = start
        for k in range(1, parts + 1):
            sub_end = end if k == parts else start + step * k / parts
            result.append((sub_end - previous, sub_end, is_output and k == parts))
            previous = sub_end
        start = end
    return result


def observed_orders(errors: list[float | None], floor: float = 1e-13) -> list[float | None]:
    """p = log2(e_{2h} / e_h) between consecutive entries (None below ``floor``)."""
    orders: list[float | None] = [None]
    for coarse, fine in zip(errors[:-1], errors[1:]):
        if coarse is None or fine is None or coarse <= floor or fine <= floor:
            orders.append(None)
        else:
            orders.append(math.log2(coarse / fine))
    return orders


def richardson_orders(values: list[float], floor: float = 1e-13, ratio: float = 2.0) -> list[float | None]:
    """p = log(|u_{r^2 h} - u_{r h}| / |u_{r h} - u_h|) / log(r) from three consecutive grids
    with refinement ratio r (default 2; first two entries None)."""
    orders: list[float | None] = [None, None]
    for a, b, c in zip(values[:-2], values[1:-1], values[2:]):
        d1, d2 = abs(a - b), abs(b - c)
        if not (d1 > floor and d2 > floor):
            orders.append(None)
        elif ratio == 2.0:
            orders.append(math.log2(d1 / d2))  # same rounding as the stored results
        else:
            orders.append(math.log(d1 / d2) / math.log(ratio))
    return orders


def cached_call(cache_dir: str | None, name: str, fn, *args):
    """Run fn(*args) once per input: with cache_dir the result is pickled there under
    <name>_<sha256 of the JSON-dumped inputs>.pkl and read back on a later start (restart after
    an interruption). The inputs fully define the run, so a cached result is the same run's
    output; without cache_dir this is a plain call."""
    if not cache_dir:
        return fn(*args)
    import hashlib
    import pickle

    digest = hashlib.sha256(json.dumps([name, args], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    path = Path(cache_dir) / f"{name}_{digest}.pkl"
    if path.exists():
        with path.open("rb") as stream:
            return pickle.load(stream)
    result = fn(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        pickle.dump(result, stream)
    tmp.replace(path)
    return result
