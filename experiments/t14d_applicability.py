"""Series 14d: largest error of M1 and M2 where Df is met, on the plane of u_s and Phi1 T.

For every cell the maximum is taken over Pe' in both directions, R1, R, Phi and T of the new product
grid (configs/t14d_applicability.json). f comes from t14d_selection.json (0.7 if none was selected).
Cells with u_s > 1 show the formula without the condition u_s <= 1, outside the domain.

Output: results/json/t14d_applicability.json and .npz.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import t14c_criteria as C
from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14d_bracket import linear
from .t14d_factorial import grid_axes


def block(job):
    """(nodes met and defined, undefined, largest |eps| per model) on gamma x u_s x Phi1 T for one (P, R1)."""
    settings, confirm, source, share, P, R1, T, R, Phi = job
    product, us = logspace(settings["Phi1_T"]), linear(settings["u_s"])
    t, r, f = T[:, None, None, None], R[:, :, None, None], Phi[None, None, :, None]
    Phi1 = product[None, None, None, :] / t
    solution = {m: C.parts(m, P, t, r, f, R1, Phi1) for m in ("M0", *confirm["models"])}
    shape = (len(settings["gamma"]), us.size, product.size)
    met, undefined = np.zeros(shape, int), np.zeros(shape, int)
    largest = np.zeros((len(confirm["models"]), *shape))
    for i, g in enumerate(settings["gamma"]):
        for j, u in enumerate(us):
            sigma = g + u * (1.0 - g)
            base = C.combine(solution["M0"], g, sigma)
            ok = base >= float(confirm["undefined_fraction"])
            estimate = D.df_estimates(confirm, source, P, t, R1, Phi1, g, sigma, domain=False)[share]
            inside = np.broadcast_to((u > 0.0) & (estimate < float(settings["level"])), base.shape)
            met[i, j], undefined[i, j] = (inside & ok).sum(axis=(0, 1, 2)), (inside & ~ok).sum(axis=(0, 1, 2))
            for m, model in enumerate(confirm["models"]):
                e = np.abs(C.combine(solution[model], g, sigma) / np.where(ok, base, 1.0) - 1.0)
                largest[m, i, j] = np.where(inside & ok, e, 0.0).max(axis=(0, 1, 2))
    return met, undefined, largest


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14d: map of the criterion Df.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14d_applicability.json")
    confirm = load(settings["confirm_config"])
    source, hashes = D.settings_of(confirm), D.check_hashes(confirm)
    logger = logger_for("t14d_applicability", args.log_dir / "t14d_applicability.log")
    try:
        chosen = json.loads((JSON_DIR / "t14d_selection.json").read_text(encoding="utf-8"))["selected_f"]
        share = float(settings["share_if_none_selected"] if chosen is None else chosen)
        axes = grid_axes(confirm)
        pick = np.unique(np.append(np.arange(0, axes["T"].size, 2), axes["T"].size - 1))
        jobs = [(settings, confirm, source, share, float(P), float(R1), axes["T"][pick], axes["R"][pick], axes["Phi"]) for P in axes["P"] for R1 in axes["R1"]]
        met = undefined = largest = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for a, b, c in pool.map(block, jobs):
                met, undefined, largest = (a, b, c) if met is None else (met + a, undefined + b, np.maximum(largest, c))
        us, product, level = linear(settings["u_s"]), logspace(settings["Phi1_T"]), float(settings["level"])
        inside, rows = D.in_domain(confirm, us), []
        for i, g in enumerate(settings["gamma"]):
            for m, model in enumerate(confirm["models"]):
                for part, cut in (("domain", inside), ("above", us > 1.0)):
                    e, some = largest[m, i][cut], met[i][cut] > 0
                    j, k = np.unravel_index(int(np.argmax(e)), e.shape)
                    rows.append({"gamma": g, "model": model, "part": part, "cells": int(e.size), "cells_met": int(some.sum()), "cells_violated": int((e >= level).sum()), "max_abs_eps": float(e[j, k]),
                                 "at": {"u_s": float(us[cut][j]), "Phi1_T": float(product[k])}, "smallest_u_s_met": float(us[cut][some.any(axis=1)].min()) if some.any() else None,
                                 "violated_u_s": [float(v) for v in us[cut][(e >= level).any(axis=1)]]})
        save(args.out_dir / "t14d_applicability.json", {"description": settings["description"], "hashes": hashes, "selected_f": chosen, "share_f": share,
                                                         "nodes_per_cell": int(len(jobs) * pick.size * axes["R"].shape[1] * axes["Phi"].size), "T": axes["T"][pick], "rows": rows}, settings, started)
        np.savez_compressed(args.out_dir / "t14d_applicability.npz", gamma=np.asarray(settings["gamma"]), u_s=us, Phi1_T=product, met=met, undefined=undefined, max_abs_eps=largest)
        for r in rows:
            note(logger, str(r))
        note(logger, f"f = {share}, {time.perf_counter() - started:.0f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
