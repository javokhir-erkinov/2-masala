"""Series 14c: the tables of an earlier check computed again.

Criterion C0 (e = 5 %) on the grid of the earlier check; its numbers stand beside the new ones
as quoted in it. The earlier check treats a node without a source excess as the rest: errors
are counted where u2 of M0 is defined; the nodes without a defined error are counted separately,
and the share is given over all nodes of the criterion and over the defined ones.

Output: results/json/t14c_audit_repro.json.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np


from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace


def table_row(settings, axes, gamma: float, sigma: float) -> dict[str, Any]:
    """Nodes of C0 and errors of both models on P x R1 x Phi1 x R x Phi x T."""
    q, e = settings["audit"], float(settings["audit"]["level"])
    grid = dict(zip(("P", "R1", "Phi1", "R", "Phi", "T"), np.meshgrid(*axes, indexing="ij", sparse=True)))
    x = {**grid, "gamma": gamma, "sigma": sigma}
    shape = np.broadcast_shapes(*(np.shape(v) for v in grid.values()))
    met = np.broadcast_to(C.estimates(settings, grid["P"], grid["T"], grid["R1"], grid["Phi1"], gamma, sigma)["C0"] < e, shape)
    base, eps = C.direct_errors(settings, x)
    row: dict[str, Any] = {"gamma": gamma, "sigma": sigma, "u_s": float(C.excess_share(gamma, sigma)), "nodes": int(met.sum()),
                           "undefined": int((met & ~np.isfinite(eps["M1"])).sum()), "grid_nodes": int(np.prod(shape))}
    for m, v in eps.items():
        size = np.where(met & np.isfinite(v), np.abs(v), -1.0)
        bad = size >= e
        k = np.unravel_index(int(np.argmax(size)), shape)
        defined = row["nodes"] - row["undefined"]
        row[m] = {"violations": int(bad.sum()), "share_of_nodes": float(bad.sum() / row["nodes"]) if row["nodes"] else None,
                  "share_of_defined": float(bad.sum() / defined) if defined else None, "max_abs_eps": float(size[k]) if defined else None,
                  "at": {n: float(np.broadcast_to(g, shape)[k]) for n, g in grid.items()} | {"u2_M0": float(base[k])} if defined else None}
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: tables of the earlier check.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14c_audit_repro.log")
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_criterion.json")
    q = settings["audit"]
    logger = logger_for("t14c_audit", args.log)
    try:
        signed = np.array([s * p for s in q["signs"] for p in q["Pe_prime"]])
        R1, Phi1, R, Phi, T = np.asarray(q["R1"]), np.asarray(q["Phi1"]), logspace(q["R"]), np.asarray(q["Phi"]), logspace(q["T"])
        result: dict[str, Any] = {"description": "tables of the earlier check with the exact solution of aquisalt.column_two_reservoir", "quoted": q["quoted"]}
        result["table_i"] = [table_row(settings, (signed, R1, Phi1, R, Phi, T), g, s) for g, s in q["table_i"]]
        result["table_ii"] = [table_row(settings, (np.array([0.0]), R1, Phi1, R, Phi, T), 0.0, u) for u in q["table_ii_u_s"]]
        result["table_iii"] = [table_row(settings, (np.concatenate(([0.0], signed)), np.array([r]), np.array([f]), R, Phi, T), 0.0, 1.0) for r, f in q["table_iii"]]
        for row, (r, f) in zip(result["table_iii"], q["table_iii"]):
            row |= {"R1": r, "Phi1": f}
        save(args.out_dir / "t14c_audit_repro.json", result, settings, started)
        for part in ("table_i", "table_ii", "table_iii"):
            for r in result[part]:
                note(logger, f"{part} gamma {r['gamma']:g} sigma {r['sigma']:g} R1 {r.get('R1')} Phi1 {r.get('Phi1')}: nodes {r['nodes']} undefined {r['undefined']} | " + " | ".join(
                    f"{m} viol {r[m]['violations']} ({100 * (r[m]['share_of_nodes'] or 0):.2f} % / {100 * (r[m]['share_of_defined'] or 0):.2f} %) max {100 * (r[m]['max_abs_eps'] or 0):.3f} %" for m in settings["models"]))
                note(logger, f"    M2 at {r['M2']['at']}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
