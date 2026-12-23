"""Series 18: mean and standard deviation of ln K1 on the grid for the ten seeds of the ensemble.

The fields come from t9_window.lognormal_field, unchanged; no flow or transport is computed. Statistics
over all cells and over the central 2025 x 2025 m, every cell with weight 1.

Output: results/json/t18_k1_stats.json, results/csv/t18_k1_stats.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from ._scenario import build, central_mask
from .t9_window import lognormal_field

COLUMNS = ("mean_grid", "std_grid", "mean_central", "std_central")


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 18: statistics of the ln K1 fields.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results" / "csv")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t18_figures_balance.json")
    q = settings["k1_stats"]
    logger = logger_for(q["output"], args.log_dir / f"{q['output']}.log")
    try:
        field = load(q["field_config"])
        config, spec = build(field), field["random_field"]
        grid, well = Grid.from_config(config), config["forcing"]["wells"][0]
        central = central_mask(grid, well["x_m"], well["y_m"], float(q["central_half_width_m"]))
        rows = []
        for seed in load(q["seeds_config"])["seeds"]:
            y = np.log(lognormal_field(grid, spec | {"seed": seed}))
            rows.append({"seed": seed, "mean_grid": float(np.mean(y)), "std_grid": float(np.std(y)), "mean_central": float(np.mean(y[central])), "std_central": float(np.std(y[central]))})
        c = q["compare"]
        stored = json.loads((JSON_DIR / c["file"]).read_text(encoding="utf-8"))["runs"][c["run"]]
        own = next(r for r in rows if r["seed"] == c["seed"])
        check = {k: {"new": own[name], "stored": stored[k], "difference": own[name] - stored[k]} for k, name in zip(c["keys"], ("mean_grid", "std_grid"))}
        spread = {k: {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows), "mean": float(np.mean([r[k] for r in rows]))} for k in COLUMNS}
        result = {"description": settings["description"], "statistics": q["statistics"], "target": {"mean": float(np.log(spec["geometric_mean_K1_m_per_day"])), "std": spec["sigma_lnK"]},
                  "cells": {"grid": int(central.size), "central": int(central.sum())}, "rows": rows, "spread": spread, "comparison": check}
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / f"{q['output']}.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=("seed", *COLUMNS))
            w.writeheader()
            w.writerows(rows)
        for r in (*rows, spread, check, result["cells"], result["target"]):
            note(logger, str(r))
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
