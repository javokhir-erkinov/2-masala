"""T12: Picard iteration of the upper layer under hard conditions.

The package is not changed. ``PicardRecorder`` is a FlowModel subclass that only observes:
after every Picard solve the package assembles the system again at the new heads (to test
convergence); the recorder takes that matrix and right-hand side and computes, with the
package's own formulas,

- ||dh||_inf = max(|h^(r) - h^(r-1)|, |H^(r) - H^(r-1)|), m;
- the normalized residual of the package's stopping criterion, ||A(h^(r)) x^(r) - b(h^(r))||_2 divided by
  max(||b||_2, ||external cell sources||_2, gross boundary flow), and the legacy value divided by ||b||_2 only
  (b_1 and E at h^(r); x = head increments of the step, as in the package);
- the water balance of the iterate (m3 and relative to the well volume of the step,
  aquisalt.balance.water_balance with the same arguments as the package);
- the number of cells whose evaporation regime (depth below delta_c or not) differs between
  h^(r-1) and h^(r).

After each step the salt balance of that step (the package's transport) is recorded. A step
whose Picard iteration does not converge stops the run (package RuntimeError); it is
recorded with its time.

Cases and z_s (zs_rule): configs/t12_picard.json. Output: results/json/t12_picard.json.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import aquisalt.coupling as coupling
from aquisalt.balance import boundary_rate, water_balance
from aquisalt.evaporation import evaporation_rate
from aquisalt.flow import FlowModel

from ._common import JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save
from ._scenario import build


class PicardRecorder(FlowModel):
    """FlowModel that records every Picard iterate (observation only)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.iterations: list[dict[str, Any]] = []
        self._pending: dict[str, Any] | None = None
        self._last: dict[str, Any] | None = None
        self._guess_H: np.ndarray | None = None

    def _regime(self, h: np.ndarray) -> np.ndarray:
        delta_c = float(self.config["forcing"]["evaporation"]["delta_critical_m"])
        return (self.zs - h) < delta_c

    def _assemble(self, old_h, old_H, head_for_conductance, dt_day, recharge, evaporation):
        matrix, rhs = super()._assemble(old_h, old_H, head_for_conductance, dt_day, recharge, evaporation)
        p = self._pending
        if p is not None and np.array_equal(head_for_conductance, p["new_h"]):
            x = p["x"]
            residual = matrix @ x - rhs
            residual_norm = float(np.linalg.norm(residual))
            normalized = residual_norm / max(float(np.linalg.norm(rhs)), 1e-300)
            new_h, new_H = p["new_h"], p["new_H"]
            change = max(float(np.max(np.abs(new_h - p["guess_h"]))), float(np.max(np.abs(new_H - p["guess_H"]))))
            top_t = self.K1 * (new_h - self.z1)
            inflow = boundary_rate(new_h, self.config["boundaries"]["upper"], self.grid, top_t) + boundary_rate(
                new_H, self.config["boundaries"]["lower"], self.grid, self.T2)
            n = self.grid.size
            balance = water_balance(
                old_h, old_H, new_h, new_H, self.Sy, self.S2, self.grid, dt_day, recharge, evaporation,
                float(np.sum(self.well_upper) + np.sum(self.well_lower)), inflow,
                x[:n].reshape(self.grid.shape), x[n:].reshape(self.grid.shape), self._boundary_gross(new_h, new_H, top_t))
            self.iterations.append({
                "max_head_change_m": change,
                "normalized_algebraic_residual": normalized,
                "normalized_residual_package": residual_norm / max(
                    float(np.linalg.norm(rhs)), self._source_norm(recharge, evaporation),
                    float(sum(self._boundary_gross(new_h, new_H, top_t))), 1e-300),
                "water_balance_residual_m3": float(balance["residual_m3"]),
                "water_relative_residual_to_wells": float(balance["relative_residual"]),
                "regime_switched_cells": int(np.sum(self._regime(p["guess_h"]) != self._regime(new_h))),
            })
            self._guess_H = new_H
            self._pending = None
        elif np.array_equal(head_for_conductance, old_h):
            # first system of a step: the Picard guess is the old head
            self._guess_H = old_H
        self._last = {"old_h": old_h, "old_H": old_H, "head": head_for_conductance}
        return matrix, rhs

    def _linear_solve(self, matrix, rhs, dt_day):
        x = super()._linear_solve(matrix, rhs, dt_day)
        last = self._last
        n = self.grid.size
        self._pending = {
            "x": x.copy(),
            "guess_h": last["head"],
            "guess_H": self._guess_H if self._guess_H is not None else last["old_H"],
            "new_h": last["old_h"] + x[:n].reshape(self.grid.shape),
            "new_H": last["old_H"] + x[n:].reshape(self.grid.shape),
        }
        return x


def case_config(settings: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    scenario = load(settings["scenario_config"])
    config = build(scenario)
    config["name"] = f"t12_{case['label']}"
    ev = config["forcing"]["evaporation"]
    ev["E0_m_per_day"] = float(case["E0_m_per_day"])
    ev["nu"] = float(case["nu"])
    delta_c = float(ev["delta_critical_m"])
    h0 = float(config["initial"]["h_m"])
    # no evaporation at the start: depth = delta_c + initial_extra_depth_m (zs_rule in the config)
    config["fields"]["zs_m"] = h0 + delta_c + float(settings["initial_extra_depth_m"])
    config["time"] = {"output_days": list(settings["output_days"]), "max_step_day": float(case["max_step_day"]),
                      "step_schedule": {"type": "geometric", "first_step_day": float(settings["first_step_day"]),
                                        "growth_ratio": float(settings["growth_ratio"])},
                      "max_picard_iterations": int(config["time"].get("max_picard_iterations", 100))}
    config["transport"]["t_min_report_days"] = float(settings["output_days"][0])
    return config


def run_case(config: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    coupling.FlowModel = PicardRecorder  # the recorder replaces the class only in this process
    steps: list[dict[str, Any]] = []
    holder: dict[str, Any] = {}

    def callback(step, salt, transport) -> None:
        flow = holder.get("flow")
        its = flow.iterations if flow is not None else []
        delta_c = float(config["forcing"]["evaporation"]["delta_critical_m"])
        zs = float(config["fields"]["zs_m"])
        old_reg = (zs - step["old_h"]) < delta_c
        new_reg = (zs - step["h"]) < delta_c
        steps.append({
            "time_day": float(step["time_day"]), "dt_day": float(step["dt_day"]),
            "picard_iterations": int(step["log"]["picard_iterations"]),
            "iterations": list(its),
            "step_regime_switched_cells": int(np.sum(old_reg != new_reg)),
            "evaporating_cells_end": int(np.sum(new_reg)),
            "wells_volume_m3": float(step["log"]["water_balance"]["wells_extracted_m3"]),
            "salt_relative_residual": float(salt["salt_balance"]["relative_residual"]),
            "salt_residual_kg": float(salt["salt_balance"]["residual_kg"]),
        })
        its.clear()

    original_init = PicardRecorder.__init__

    def init(self, cfg):
        original_init(self, cfg)
        holder["flow"] = self

    PicardRecorder.__init__ = init
    failure = None
    try:
        coupling.run_coupled(config, step_callback=callback)
    except RuntimeError as error:
        failure = {"message": str(error), "after_time_day": steps[-1]["time_day"] if steps else 0.0}
    finally:
        PicardRecorder.__init__ = original_init
    return {"steps": steps, "failure": failure, "zs_m": float(config["fields"]["zs_m"]),
            "wall_time_s": time.perf_counter() - started}


def summary(run: dict[str, Any]) -> dict[str, Any]:
    steps = run["steps"]
    counts = np.array([s["picard_iterations"] for s in steps])
    last = [s["iterations"][-1] for s in steps if s["iterations"]]
    all_its = [it for s in steps for it in s["iterations"]]
    assert all(len(s["iterations"]) == s["picard_iterations"] for s in steps), "recorder missed an iteration"
    return {
        "steps": len(steps),
        "picard_max": int(counts.max()), "picard_mean": float(counts.mean()),
        "stop_max_normalized_algebraic_residual": max(it["normalized_algebraic_residual"] for it in last),
        "stop_max_normalized_residual_package": max(it["normalized_residual_package"] for it in last),
        "stop_max_head_change_m": max(it["max_head_change_m"] for it in last),
        "stop_max_abs_water_residual_m3": max(abs(it["water_balance_residual_m3"]) for it in last),
        "stop_max_water_relative_residual_to_wells": max(abs(it["water_relative_residual_to_wells"]) for it in last),
        "max_regime_switched_cells_per_iteration": max(it["regime_switched_cells"] for it in all_its),
        "max_regime_switched_cells_per_step": max(s["step_regime_switched_cells"] for s in steps),
        "total_regime_switches_over_steps": int(sum(s["step_regime_switched_cells"] for s in steps)),
        "max_abs_salt_relative_residual": max(abs(s["salt_relative_residual"]) for s in steps),
        "failure": run["failure"],
    }


def recorder_check(item: dict[str, Any]) -> dict[str, Any]:
    config = load(item["water_config"])
    counts = {}
    for name, cls in (("plain", FlowModel), ("recorder", PicardRecorder)):
        model = cls(config)
        counts[name] = [int(s["log"]["picard_iterations"]) for s in model.iterate_steps(transport_fluxes=False)]
    stored = load_json(item["stored_json"])
    if item["stored_case"]:
        stored_counts = None
        stored_max = int(stored["cases"][item["stored_case"]]["max_picard_iterations"])
    else:
        stored_counts = [int(s["picard_iterations"]) for s in stored["steps"]]
        stored_max = max(stored_counts)
    return {
        **item,
        "steps": len(counts["plain"]),
        "recorder_equals_plain": counts["plain"] == counts["recorder"],
        "max_plain": max(counts["plain"]), "max_recorder": max(counts["recorder"]),
        "stored_max": stored_max,
        "stored_counts_equal": (counts["plain"] == stored_counts) if stored_counts is not None else None,
        "counts_plain": counts["plain"],
    }


def load_json(name: str) -> dict[str, Any]:
    import json

    with (JSON_DIR / name).open(encoding="utf-8") as stream:
        return json.load(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description="T12: Picard iteration under hard conditions.")
    parser.add_argument("--config", default="t12_picard.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t12_picard.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t12_picard.log")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t12", args.log)
    try:
        settings = load(args.config)
        checks = [recorder_check(item) for item in settings["recorder_checks"]]
        for c in checks:
            note(logger, f"recorder check {c['water_config']}: equal={c['recorder_equals_plain']} max={c['max_plain']} "
                         f"stored max={c['stored_max']} stored equal={c['stored_counts_equal']}")
        configs = {c["label"]: case_config(settings, c) for c in settings["cases"]}
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {k: pool.submit(cached_call, args.cache_dir, "t12_v2", run_case, cfg) for k, cfg in configs.items()}
            runs = {k: f.result() for k, f in futures.items()}
        cases = {}
        for c in settings["cases"]:
            run = runs[c["label"]]
            s = summary(run)
            cases[c["label"]] = {"case": c, "zs_m": run["zs_m"], "summary": s, "wall_time_s": run["wall_time_s"],
                                 "steps": [{k: v for k, v in st.items()} for st in run["steps"]]}
            note(logger, f"T12 {c['label']}: {s}")
        result = {"description": settings["description"], "recorder_checks": checks, "cases": cases,
                  "definitions": {
                      "normalized_algebraic_residual": "||A(h^(r)) x^(r) - b(h^(r))||_2 / ||b(h^(r))||_2, x = head increments (the package's legacy value, normalized_linear_residual_legacy; ||b|| -> 0 near steady state)",
                      "normalized_residual_package": "||A(h^(r)) x^(r) - b(h^(r))||_2 / max(||b||_2, ||external cell sources||_2, gross boundary flow) - the quantity of the package's stopping criterion (< 1e-10)",
                      "water_relative_residual_to_wells": "water balance residual / well volume of the step (aquisalt.balance)",
                      "regime": "evaporating if z_s - h < delta_c",
                      "stop": "values of the last Picard iterate of each step"}}
        save(args.json, result, settings, started)
        note(logger, f"written {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
