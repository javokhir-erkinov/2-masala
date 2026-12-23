"""Series 18: salt balance of the aquitard in the base scenario (M0, 20 years).

Gross salt through the upper and the lower face of the aquitard in both directions, summed over cells
and steps, against the change of the salt mass held in the sublayers. The run is the one of
t14a_base_models (t5_reduced_models.json, first output at 10 days); its stored sums do not separate the
two directions at the lower face. The result is compared with the stored well concentration and masses.

Output: results/json/t18_aquitard_balance.json, results/csv/t18_aquitard_balance.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.flow import FlowModel
from aquisalt.transport import TransportModel

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from ._scenario import build, run_scenario


def initial_aquitard_mass(config: dict[str, Any]) -> float:
    flow = FlowModel(config)
    return float(TransportModel(config, flow.grid).masses(flow.h0, flow.H0)["aquitard_kg"])


def aquitard_balance(config: dict[str, Any], half: float) -> dict[str, Any]:
    """Rows (i)-(vi) of the balance at every output time; the run with the split of the lower face."""
    start = initial_aquitard_mass(config)
    parts = {k: 0.0 for k in ("bottom_in_upward_leakage_kg", "bottom_in_downward_leakage_kg", "bottom_out_upward_leakage_kg", "bottom_out_downward_leakage_kg",
                              "advective_bottom_in_kg")}
    cells = {"top_out": 0, "bottom_out_upward_leakage": 0}
    stored: list[dict[str, float]] = []

    def split(step, salt, transport) -> None:
        dt, area, bottom = salt["dt_day"], transport.area, salt["J_bottom_g_per_m2_day"].ravel()      # (g/l)(m/day) = kg/(m2 day)
        qL = np.asarray(step["fluxes"]["qL_m_per_day"]).ravel()
        up = qL < 0.0
        into, out = np.maximum(-bottom, 0.0) * area * dt, np.maximum(bottom, 0.0) * area * dt
        parts["bottom_in_upward_leakage_kg"] += float(into[up].sum())
        parts["bottom_in_downward_leakage_kg"] += float(into[~up].sum())
        parts["bottom_out_upward_leakage_kg"] += float(out[up].sum())
        parts["bottom_out_downward_leakage_kg"] += float(out[~up].sum())
        parts["advective_bottom_in_kg"] += float((np.maximum(-qL, 0.0) * transport.c2.ravel() * area).sum() * dt)
        cells["top_out"] += int((salt["J_top_g_per_m2_day"] < 0.0).sum())
        cells["bottom_out_upward_leakage"] += int((up & (bottom > 0.0)).sum())
        if step["is_output"]:
            stored.append({"cells_upward_leakage": int(up.sum()), "cells_downward_leakage": int((qL > 0.0).sum()), **parts, **{f"cell_steps_{k}": v for k, v in cells.items()}})

    run = run_scenario(config, half, extra_callback=split)
    rows = []
    for out, extra in zip(run["outputs"], stored):
        i, ii, iii, iv = (out[k] for k in ("cum_J_plus_in_kg", "cum_J_plus_out_kg", "cum_J_minus_up_kg", "cum_J_minus_down_kg"))
        v = out["aquitard_mass_kg"] - start
        residual = i - ii + iii - iv - v
        rows.append({"time_day": out["time_day"], "top_in_kg": i, "top_out_kg": ii, "bottom_in_kg": iii, "bottom_out_kg": iv, "mass_change_kg": v,
                     "residual_kg": residual, "relative_residual": abs(residual) / (i + ii + iii + iv), "net_top_kg": i - ii, "net_bottom_in_kg": iii - iv,
                     "share_of_change_from_top": (i - ii) / v, "share_of_change_from_below": (iii - iv) / v, "c2_well_g_per_l": out["c2_well_g_per_l"], **extra})
    return {"initial_mass_kg": start, "rows": rows, "sublayers": run["aquitard_M_rule"]["M_used"], "steps": len(run["series"]["time_day"]), "balance_summary": run["balance_summary"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 18: salt balance of the aquitard in the base scenario.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results" / "csv")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t18_figures_balance.json")
    q = settings["aquitard_balance"]
    logger = logger_for(q["output"], args.log_dir / f"{q['output']}.log")
    try:
        result = aquitard_balance(build(load(q["source_config"])), float(q["central_half_width_m"]))
        last = result["rows"][-1]
        old = json.loads((JSON_DIR / q["compare_c2_well"]["file"]).read_text(encoding="utf-8"))["well"]["M0"]["c2_end_g_per_l"]
        difference = abs(last["c2_well_g_per_l"] - old)
        table = json.loads((JSON_DIR / q["compare_masses"]["file"]).read_text(encoding="utf-8"))["rows"]
        row = next(r for r in table if r["region"] == "whole" and r["model"] == "M0" and r["time_day"] == last["time_day"])
        pairs = {"gross_upper_kg": last["top_in_kg"], "net_upper_kg": last["net_top_kg"], "net_lower_kg": -last["net_bottom_in_kg"], "gross_lower_kg": last["bottom_out_downward_leakage_kg"],
                 "aquitard_change_kg": last["mass_change_kg"]}
        check = {"c2_well": {"new": last["c2_well_g_per_l"], "stored": old, "difference": difference, "within_tolerance": difference <= float(q["compare_c2_well"]["tolerance"])},
                 "masses": {k: {"new": v, "stored": row[k], "relative_difference": v / row[k] - 1.0} for k, v in pairs.items()}}
        save(args.out_dir / f"{q['output']}.json", {"description": settings["description"], "quantities": q["quantities"], "bottom_parts": q["bottom_parts"], **result, "comparison": check}, settings, started)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / f"{q['output']}.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(last))
            w.writeheader()
            w.writerows(result["rows"])
        for k, v in last.items():
            note(logger, f"{k}: {v!r}")
        note(logger, f"comparison {check}")
        note(logger, f"M {result['sublayers']}, {result['steps']} steps, {time.perf_counter() - started:.0f} s")
        if not check["c2_well"]["within_tolerance"]:
            raise SystemExit("the well concentration differs from the stored run")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
