"""Series 14c: largest error of M1 and M2 inside the narrowed criterion on (u_s, Phi1 T).

For every cell of the plane the maximum is taken over Pe' in both directions, R1, R, Phi and T;
grid in configs/t14c_applicability.json. Output: results/json/t14c_applicability.json and .npz.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14c_factorial import grid_axes


def u_axis(settings) -> np.ndarray:
    q = settings["u_s"]
    return np.round(np.arange(int(round((q["stop"] - q["start"]) / q["step"])) + 1) * q["step"] + q["start"], 10)


def block(job):
    """(nodes met and defined, undefined, largest |eps| per model) on gamma x u_s x Phi1 T for one (P, R1)."""
    settings, criteria, P, R1, T, R, Phi = job
    product, us = logspace(settings["Phi1_T"]), u_axis(settings)
    t, r, f = T[:, None, None, None], R[:, :, None, None], Phi[None, None, :, None]
    Phi1 = product[None, None, None, :] / t
    solution = {m: C.parts(m, P, t, r, f, R1, Phi1) for m in ("M0", *criteria["models"])}
    name, level = f"C{settings['share_f']:g}", float(settings["level"])
    shape = (len(settings["gamma"]), us.size, product.size)
    met, undefined = np.zeros(shape, int), np.zeros(shape, int)
    largest = np.zeros((len(criteria["models"]), *shape))
    for i, g in enumerate(settings["gamma"]):
        for j, u in enumerate(us):
            sigma = g + u * (1.0 - g)
            base = C.combine(solution["M0"], g, sigma)
            ok = base >= float(criteria["undefined_fraction"])
            inside = np.broadcast_to(C.estimates(criteria, P, t, R1, Phi1, g, sigma)[name] < level, base.shape)
            met[i, j], undefined[i, j] = (inside & ok).sum(axis=(0, 1, 2)), (inside & ~ok).sum(axis=(0, 1, 2))
            for m, model in enumerate(criteria["models"]):
                e = np.abs(C.combine(solution[model], g, sigma) / np.where(ok, base, 1.0) - 1.0)
                largest[m, i, j] = np.where(inside & ok, e, 0.0).max(axis=(0, 1, 2))
    return met, undefined, largest


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: map of the narrowed criterion.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14c_applicability.log")
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_applicability.json")
    criteria = load(settings["criterion_config"])
    logger = logger_for("t14c_applicability", args.log)
    try:
        axes = grid_axes(criteria)
        pick = np.unique(np.append(np.arange(0, axes["T"].size, 2), axes["T"].size - 1))
        jobs = [(settings, criteria, float(P), float(R1), axes["T"][pick], axes["R"][pick], axes["Phi"]) for P in axes["P"] for R1 in axes["R1"]]
        met = undefined = largest = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for a, b, c in pool.map(block, jobs):
                met, undefined, largest = (a, b, c) if met is None else (met + a, undefined + b, np.maximum(largest, c))
        us, product, level = u_axis(settings), logspace(settings["Phi1_T"]), float(settings["level"])
        rows = []
        for i, g in enumerate(settings["gamma"]):
            for m, model in enumerate(criteria["models"]):
                bad = largest[m, i] >= level
                j, k = np.unravel_index(int(np.argmax(largest[m, i])), bad.shape)
                rows.append({"gamma": g, "model": model, "cells": int(bad.size), "cells_met": int((met[i] > 0).sum()), "cells_violated": int(bad.sum()), "max_abs_eps": float(largest[m, i, j, k]),
                             "at": {"u_s": float(us[j]), "Phi1_T": float(product[k])},
                             "violated_u_s": [float(v) for v in us[bad.any(axis=1)]], "violated_Phi1_T": [float(v) for v in product[bad.any(axis=0)]],
                             "smallest_u_s_met": float(us[(met[i] > 0).any(axis=1)].min())})
        save(args.out_dir / "t14c_applicability.json", {"description": settings["description"], "nodes_per_cell": int(len(jobs) * pick.size * axes["R"].shape[1] * axes["Phi"].size), "T": axes["T"][pick], "rows": rows}, settings, started)
        np.savez_compressed(args.out_dir / "t14c_applicability.npz", gamma=np.asarray(settings["gamma"]), u_s=us, Phi1_T=product, met=met, undefined=undefined, max_abs_eps=largest)
        for r in rows:
            note(logger, str(r))
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
