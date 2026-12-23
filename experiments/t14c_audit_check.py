"""Series 14c: table (iii) of the earlier check for both values of R1.

Grid and criterion as in t14c_audit_repro; only the pairs (R1, Phi1) differ.

Output: results/json/t14c_audit_check.json.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14c_audit_repro import table_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: table (iii) for both R1.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14c_audit_check.log")
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_audit_check.json")
    criterion = load(settings["criterion_config"])
    q = criterion["audit"]
    logger = logger_for("t14c_audit_check", args.log)
    try:
        P = np.array([0.0] + [s * p for s in q["signs"] for p in q["Pe_prime"]])
        R, Phi, T = logspace(q["R"]), np.asarray(q["Phi"]), logspace(q["T"])
        rows = []
        for r, f in settings["R1_Phi1"]:
            row = {"R1": r, "Phi1": f} | table_row(criterion, (P, np.array([r]), np.array([f]), R, Phi, T), settings["gamma"], settings["sigma"])
            rows.append(row)
            note(logger, f"R1 {r:g} Phi1 {f:g}: nodes {row['nodes']} undefined {row['undefined']} | " + " | ".join(
                f"{m} violations {row[m]['violations']} max {100 * row[m]['max_abs_eps']:.3f} %" for m in criterion["models"]))
        save(args.out_dir / "t14c_audit_check.json", {"description": settings["description"], "quoted": q["quoted"]["iii"], "rows": rows}, settings, started)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
