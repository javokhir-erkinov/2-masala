"""T15b: density-effect bound from the T7-T9 results (estimate only).

For every column and output time of every T7, T8 and T9 run:
    r = eps |c1 - c2| b' / |h - H|
(eps from configs/t15b_density.json). Reported per run and time: share of columns with
r > threshold, the largest r, and the share with |h - H| = 0 (r infinite, counted as
above the threshold). b' is read from the configuration stored in each experiment's JSON.
The maps come from results/json/<experiment>_maps.npz.

Output: results/json/t15b_density.json, results/log/t15b_density.log, results/csv/t15b_density.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save


def main() -> None:
    parser = argparse.ArgumentParser(description="T15b: density-effect bound.")
    parser.add_argument("--config", default="t15b_density.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t15b_density.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t15b_density.log")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t15b_density.csv")
    parser.add_argument("--source-dir", type=Path, default=JSON_DIR, help="folder with the T7-T9 JSON and *_maps.npz files")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t15b", args.log)
    try:
        settings = load(args.config)
        eps = float(settings["epsilon_l_per_g"])
        threshold = float(settings["threshold"])
        rows: list[dict[str, Any]] = []
        for experiment, name in settings["sources"].items():
            with (args.source_dir / name).open(encoding="utf-8") as stream:
                meta = json.load(stream)["metadata"]
            base = load(meta["configuration"]["base_config"])
            bprime = float(base["fields"]["bprime_m"])
            maps = np.load(args.source_dir / (Path(name).stem + "_maps.npz"))
            keys = sorted({k.rsplit("|", 1)[0] for k in maps.files}, key=lambda s: (s.split("|")[0], float(s.split("|")[1])))
            for key in keys:
                label, t = key.split("|")
                c1 = maps[f"{key}|c1_map_g_per_l"]
                c2 = maps[f"{key}|c2_map_g_per_l"]
                dh = np.abs(maps[f"{key}|head_difference_map_m"])
                numerator = eps * np.abs(c1 - c2) * bprime
                zero = dh == 0.0
                ratio = np.where(zero, np.inf, numerator / np.where(zero, 1.0, dh))
                finite = ratio[np.isfinite(ratio)]
                rows.append({
                    "experiment": experiment, "run": label, "time_day": float(t), "bprime_m": bprime,
                    "share_above_threshold": float(np.mean(ratio > threshold)),
                    "share_head_difference_zero": float(np.mean(zero)),
                    "max_finite_ratio": float(finite.max()) if finite.size else None,
                    "median_ratio": float(np.median(finite)) if finite.size else None,
                    "min_abs_head_difference_m": float(dh.min()),
                })
        worst = max(rows, key=lambda r: r["share_above_threshold"])
        note(logger, f"T15b: {len(rows)} (run, time) pairs; largest share above {threshold}: {worst['share_above_threshold']:.4g} "
             f"({worst['experiment']} {worst['run']} t={worst['time_day']})")
        save(args.json, {
            "description": settings["description"],
            "ratio_definition": "r = eps |c1 - c2| b' / |h - H|",
            "epsilon_l_per_g": eps, "epsilon_note": settings["epsilon_note"], "threshold": threshold,
            "rows": rows,
            "largest_share": worst,
            "runs_with_any_column_above_threshold": sorted({f"{r['experiment']}:{r['run']}" for r in rows if r["share_above_threshold"] > 0}),
        }, settings, started)
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            fields = ["experiment", "run", "time_day", "share_above_threshold", "share_head_difference_zero", "max_finite_ratio", "median_ratio"]
            writer.writerow(fields)
            for r in rows:
                writer.writerow([r[f] if isinstance(r[f], str) else repr(r[f]) for f in fields])
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
