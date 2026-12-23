"""Series 18: the map of t14d_applicability with the ratio |eps|/estimate (data of Fig. 4).

Same grid, criterion and configuration as t14d_applicability; its file does not hold the estimate at the
nodes. Added per cell: largest and mean |eps|/estimate over the nodes where the criterion is met and eps
is defined, the node of the largest ratio, the number of nodes with |eps| >= estimate, and the share of
nodes where the criterion is met. The arrays shared with t14d_applicability.npz must be bit-identical.

Output: results/json/t18_applicability.json and .npz.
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

PLACE = ("P", "tau", "R", "Phi", "R1", "Phi1", "abs_eps", "estimate")


def block(job):
    """Counts and largest values on gamma x u_s x Phi1 tau for one (P, R1); see t14d_applicability.block."""
    settings, confirm, source, share, P, R1, T, R, Phi = job
    product, us, models = logspace(settings["Phi1_T"]), linear(settings["u_s"]), confirm["models"]
    t, r, f = T[:, None, None, None], R[:, :, None, None], Phi[None, None, :, None]
    Phi1 = product[None, None, None, :] / t
    solution = {m: C.parts(m, P, t, r, f, R1, Phi1) for m in ("M0", *models)}
    shape = (len(settings["gamma"]), us.size, product.size)
    out = {k: np.zeros(shape, int) for k in ("met", "undefined")}
    out |= {k: np.zeros((len(models), *shape)) for k in ("max_abs_eps", "max_ratio", "sum_ratio")}
    out["above_estimate"], out["ratio_at"] = np.zeros((len(models), *shape), int), np.zeros((len(models), *shape, len(PLACE)))
    for i, g in enumerate(settings["gamma"]):
        for j, u in enumerate(us):
            sigma = g + u * (1.0 - g)
            base = C.combine(solution["M0"], g, sigma)
            ok = base >= float(confirm["undefined_fraction"])
            estimate = np.broadcast_to(D.df_estimates(confirm, source, P, t, R1, Phi1, g, sigma, domain=False)[share], base.shape)
            inside = (u > 0.0) & (estimate < float(settings["level"]))
            used = inside & ok
            out["met"][i, j], out["undefined"][i, j] = used.sum(axis=(0, 1, 2)), (inside & ~ok).sum(axis=(0, 1, 2))
            if not used.any():
                continue
            for m, model in enumerate(models):
                e = np.where(used, np.abs(C.combine(solution[model], g, sigma) / np.where(ok, base, 1.0) - 1.0), 0.0)
                out["max_abs_eps"][m, i, j] = e.max(axis=(0, 1, 2))
                ratio = e / np.where(used, estimate, 1.0)
                out["sum_ratio"][m, i, j] = ratio.sum(axis=(0, 1, 2))
                out["above_estimate"][m, i, j] = (used & (ratio >= 1.0)).sum(axis=(0, 1, 2))
                flat = ratio.reshape(-1, product.size)
                k = flat.argmax(axis=0)
                out["max_ratio"][m, i, j] = flat[k, np.arange(product.size)]
                a, b, c = np.unravel_index(k, base.shape[:3])
                n = np.arange(product.size)
                out["ratio_at"][m, i, j] = np.column_stack((np.full(n.size, P), T[a], R[a, b], Phi[c], np.full(n.size, R1), product / T[a], e[a, b, c, n], estimate[a, b, c, n]))
    return out


def merge(total, new):
    if total is None:
        return new
    larger = new["max_ratio"] > total["max_ratio"]
    total["ratio_at"] = np.where(larger[..., None], new["ratio_at"], total["ratio_at"])
    for k in ("max_abs_eps", "max_ratio"):
        total[k] = np.maximum(total[k], new[k])
    for k in ("met", "undefined", "sum_ratio", "above_estimate"):
        total[k] = total[k] + new[k]
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 18: ratio of error to estimate where the criterion is met.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, own = time.perf_counter(), load("t18_figures_balance.json")
    q = own["applicability"]
    settings = load(q["source_config"])
    confirm = load(settings["confirm_config"])
    source, hashes = D.settings_of(confirm), D.check_hashes(confirm)
    logger = logger_for(q["output"], args.log_dir / f"{q['output']}.log")
    try:
        share = float(json.loads((JSON_DIR / "t14d_selection.json").read_text(encoding="utf-8"))["selected_f"])
        axes = grid_axes(confirm)
        pick = np.unique(np.append(np.arange(0, axes["T"].size, 2), axes["T"].size - 1))
        jobs = [(settings, confirm, source, share, float(P), float(R1), axes["T"][pick], axes["R"][pick], axes["Phi"]) for P in axes["P"] for R1 in axes["R1"]]
        total = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for done, part in enumerate(pool.map(block, jobs), 1):
                total = merge(total, part)
                if done % 20 == 0:
                    note(logger, f"{done} of {len(jobs)} blocks, {time.perf_counter() - started:.0f} s")
        us, product = linear(settings["u_s"]), logspace(settings["Phi1_T"])
        nodes = int(len(jobs) * pick.size * axes["R"].shape[1] * axes["Phi"].size)
        arrays = {"gamma": np.asarray(settings["gamma"]), "u_s": us, "Phi1_T": product, **{k: total[k] for k in ("met", "undefined", "max_abs_eps")}}
        stored = np.load(JSON_DIR / q["compare_with"][1])
        identical = {k: bool(np.array_equal(arrays[k], stored[k])) for k in stored.files}
        defined = np.maximum(total["met"], 1)
        arrays |= {"max_ratio": total["max_ratio"], "ratio_at": total["ratio_at"], "above_estimate": total["above_estimate"], "mean_ratio": total["sum_ratio"] / defined,
                   "met_share": (total["met"] + total["undefined"]) / nodes}
        inside, rows = D.in_domain(confirm, us), []
        for i, g in enumerate(settings["gamma"]):
            for part, cut in (("domain", inside), ("above", us > 1.0)):
                for m, model in enumerate(confirm["models"]):
                    ratio, some = total["max_ratio"][m, i][cut], total["met"][i][cut] > 0
                    j, k = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
                    rows.append({"gamma": g, "part": part, "model": model, "cells_met": int(some.sum()), "cells_ratio_ge_1": int((ratio >= 1.0).sum()),
                                 "nodes_met_defined": int(total["met"][i][cut].sum()), "nodes_above_estimate": int(total["above_estimate"][m, i][cut].sum()),
                                 "max_ratio": float(ratio[j, k]), "smallest_cell_maximum": float(ratio[some].min()), "mean_ratio_over_nodes": float(total["sum_ratio"][m, i][cut].sum() / total["met"][i][cut].sum()),
                                 "at": {"u_s": float(us[cut][j]), "Phi1_tau": float(product[k]), **dict(zip(PLACE, (float(v) for v in total["ratio_at"][m, i][cut][j, k])))}})
        result = {"description": own["description"], "hashes": hashes, "share_f": share, "level": settings["level"], "models": confirm["models"], "nodes_per_cell": nodes, "T": axes["T"][pick],
                  "ratio_at_columns": PLACE, "identical_to_t14d_applicability": identical, "rows": rows}
        save(args.out_dir / f"{q['output']}.json", result, own, started)
        np.savez_compressed(args.out_dir / f"{q['output']}.npz", **arrays)
        for r in rows:
            note(logger, str(r))
        note(logger, f"shared arrays identical: {identical}; {time.perf_counter() - started:.0f} s")
        if not all(identical.values()):
            raise SystemExit("the arrays shared with t14d_applicability.npz differ")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
