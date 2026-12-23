"""Series 14d: dense grids around the smallest margins, limits of violations, and u_s near 1.

Dense grids   for every f, model and level the 200 nodes of the product grid and the 200 random or edge
              points with the smallest margins; one parameter at a time is moved over its dense axis
              (u_s at fixed gamma, gamma at fixed u_s). If a group has violations, violating nodes of the
              product grid are added and the last passed and first violated values are reported.
              Every f, model and level is counted on every dense grid (selection rule).
Near u_s = 1  every node of the product grid with u_s replaced by 0.9 .. 1.3, step 0.005, and every random
              and edge point: where the formula without the condition u_s <= 1 is first violated. This is
              a limitation of the domain and is not used by the selection rule.

Definitions: configs/t14d_confirm.json (committed before the results).
Output: results/json/t14d_bracket.json, t14d_near_one.npz, results/csv/t14d_bracket.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import t14c_criteria as C
from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14c_bracket import bracket_row
from .t14d_factorial import COORDINATES, evaluate, grid_axes, load_rows, point_rows, random_sets

MOVED = ("u_s", "gamma", "P", "R1", "Phi1", "T", "R", "Phi")


def linear(q) -> np.ndarray:
    return np.round(np.arange(int(round((q["stop"] - q["start"]) / q["step"])) + 1) * q["step"] + q["start"], 10)


def dense_axes(confirm) -> dict[str, np.ndarray]:
    a = confirm["dense"]["axes"]
    R1 = np.unique(np.concatenate(([0.0], logspace(a["R1"]["log"]), linear(a["R1"]["linear"]))))
    return {"u_s": linear(a["u_s"]), "gamma": linear(a["gamma"]), "P": linear(a["P"]), "R1": R1, **{k: logspace(a[k]) for k in ("Phi1", "T", "R", "Phi")}}


def move(x: dict[str, np.ndarray], moved: str, values: np.ndarray) -> dict[str, np.ndarray]:
    """Points x dense values; sigma follows from gamma and u_s."""
    out = {k: np.repeat(x[k][:, None], values.size, axis=1) for k in COORDINATES}
    out[moved] = np.broadcast_to(values[None, :], out["P"].shape)
    out["sigma"] = out["gamma"] + out["u_s"] * (1.0 - out["gamma"])
    return out


def dense_job(job):
    """Own counts per dense value, counts of every group, and the smallest margin of the group with its place."""
    confirm, source, group, moved, x, values = job
    grid = move(x, moved, values)
    size, estimate = evaluate(confirm, source, grid)
    counts, own = {}, None
    for c, m, n in D.groups(confirm):
        e, level = size[m], confirm["levels"][n]
        met = estimate[c] < level
        ok = met & np.isfinite(e)
        used = np.where(ok, e, -1.0)
        bad = used >= level
        k = np.unravel_index(int(np.argmax(used)), used.shape)
        place = {a: float(grid[a][k]) for a in COORDINATES} if ok.any() else None
        counts[c, m, n] = (int(met.sum()), int((met & ~ok).sum()), int(bad.sum()), float(used[k]) if ok.any() else None, place)
        if (c, m, n) == group:
            own = (met.sum(axis=0), bad.sum(axis=0), np.maximum(used, 0.0).max(axis=0))
    return own, counts, int(size[0].size)


def near_one_block(job):
    """(met, undefined, violations, largest |eps|) on (share, model, level, gamma, u_s) of one (P, R1) and the place of the first violation."""
    confirm, source, P, R1, axes, us = job
    T, R = axes["T"][:, None, None, None], axes["R"][:, :, None, None]
    Phi, Phi1 = axes["Phi"][None, None, :, None], axes["Phi1"][None, None, None, :]
    solution = {m: C.parts(m, P, T, R, Phi, R1, Phi1) for m in ("M0", *confirm["models"])}
    groups, size = D.groups(confirm), solution["M0"][0].shape
    shape = (len(confirm["criterion"]["shares_f"]), len(confirm["models"]), len(confirm["levels"]), axes["gamma"].size, us.size)
    counts, largest, first = np.zeros((3, *shape), dtype=np.int64), np.zeros(shape), {}
    for i, g in enumerate(axes["gamma"]):
        for j, u in enumerate(us):
            sigma = g + u * (1.0 - g)
            base = C.combine(solution["M0"], g, sigma)
            ok = base >= float(confirm["undefined_fraction"])
            safe = np.where(ok, base, 1.0)
            errors = [np.where(ok, np.abs(C.combine(solution[m], g, sigma) / safe - 1.0), 0.0) for m in confirm["models"]]
            estimate = [np.broadcast_to(v, size) for v in D.df_estimates(confirm, source, P, T, R1, Phi1, g, sigma, domain=False).values()]
            for c, m, n in groups:
                met = estimate[c] < confirm["levels"][n]
                if not met.any():
                    continue
                used = np.where(met & ok, errors[m], 0.0)
                bad = used >= confirm["levels"][n]
                at = (c, m, n, i, j)
                counts[(0, *at)], counts[(1, *at)], counts[(2, *at)] = met.sum(), (met & ~ok).sum(), bad.sum()
                largest[at] = used.max()
                if bad.any() and (c, m, n) not in first or bad.any() and u < first[c, m, n]["u_s"]:
                    a = np.unravel_index(int(np.argmax(used)), size)
                    first[c, m, n] = {"P": P, "T": float(axes["T"][a[0]]), "R": float(axes["R"][a[0], a[1]]), "Phi": float(axes["Phi"][a[2]]), "R1": R1, "Phi1": float(axes["Phi1"][a[3]]),
                                      "gamma": float(g), "u_s": float(u), "abs_eps": float(used[a])}
    return counts, largest, first


def near_one(confirm, source, axes, pool) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    us = linear(confirm["beyond_the_domain"]["u_s"])
    jobs = [(confirm, source, float(P), float(R1), axes, us) for P in axes["P"] for R1 in axes["R1"]]
    counts = largest = None
    first: dict[tuple[int, int, int], dict[str, float]] = {}
    for a, b, c in pool.map(near_one_block, jobs):
        counts, largest = (a, b) if counts is None else (counts + a, np.maximum(largest, b))
        for group, place in c.items():
            if group not in first or (place["u_s"], -place["abs_eps"]) < (first[group]["u_s"], -first[group]["abs_eps"]):
                first[group] = place
    sets = random_sets(confirm)
    pooled = {k: np.concatenate([x[k] for x in sets.values()]) for k in COORDINATES}
    size, estimate = evaluate(confirm, source, move(pooled, "u_s", us), domain=False)
    inside = D.in_domain(confirm, us)
    rows = []
    for group in D.groups(confirm):
        c, m, n = group
        level, bad = confirm["levels"][n], counts[2][group].sum(axis=0)
        e = np.where((estimate[c] < level) & np.isfinite(size[m]), size[m], 0.0)
        points_bad = (e >= level).sum(axis=0)

        def limits(violations, met):
            k = np.flatnonzero(violations)
            return {"violations_up_to_1": int(violations[inside].sum()), "violations_above_1": int(violations[~inside].sum()), "first_violated_u_s": float(us[k[0]]) if k.size else None,  # noqa: B023
                    "last_passed_u_s": float(us[k[0] - 1]) if k.size and k[0] else None, "met": int(met)}                                                                                         # noqa: B023

        by_gamma = [{"gamma": float(g), "first_violated_u_s": float(us[np.flatnonzero(counts[2][group][i])[0]]) if counts[2][group][i].any() else None, "max_abs_eps": float(largest[group][i].max())}
                    for i, g in enumerate(axes["gamma"])]
        rows.append(D.head(confirm, group) | {"grid": limits(bad, counts[0][group].sum()) | {"max_abs_eps_up_to_1": float(largest[group][:, inside].max()), "max_abs_eps": float(largest[group].max()), "first_violation": first.get(group), "by_gamma": by_gamma},
                                              "random_and_edges": limits(points_bad, (estimate[c] < level).sum()) | {"max_abs_eps_up_to_1": float(e[:, inside].max()), "max_abs_eps": float(e.max())}})
    nodes = int(len(jobs) * axes["T"].size * axes["R"].shape[1] * axes["Phi"].size * axes["Phi1"].size * axes["gamma"].size * us.size)
    info = {"u_s": us, "met": counts[0], "undefined": counts[1], "violations": counts[2], "max_abs_eps": largest, "gamma": axes["gamma"]}
    return [{"grid_nodes": nodes, "random_and_edge_nodes": int(size[0].size)}, *rows], info


def combinations(confirm, axes, directory: Path, source, rng) -> dict[tuple[int, int, int], dict[str, Any]]:
    """Points of every group: smallest margins of the grid and of the random sets, and violating nodes."""
    q = confirm["dense"]
    grid, bad = load_rows(axes, directory, "smallest"), load_rows(axes, directory, "nodes")
    best = np.concatenate([point_rows(confirm, source, x)[1] for x in random_sets(confirm).values()])
    out = {}
    for group in D.groups(confirm):
        chosen, counts = [], {}
        for name, rows in (("grid", grid), ("random", best)):
            own = rows[np.all(rows[:, :3] == group, axis=1)]
            own = own[np.argsort(-own[:, -1], kind="stable")][: int(q["points_per_source"])]
            counts[name] = int(own.shape[0])
            chosen.append(own)
        own = bad[np.all(bad[:, :3] == group, axis=1)]
        counts["violating"] = int(min(own.shape[0], int(q["violating_nodes"])))
        if own.size:
            chosen.append(own[rng.permutation(own.shape[0])[: counts["violating"]]])
        rows = np.concatenate(chosen)
        out[group] = {"counts": counts, "x": {k: rows[:, 3 + i] for i, k in enumerate(COORDINATES)}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14d: dense grids and the limit near u_s = 1.")
    parser.add_argument("--chunk-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, confirm = time.perf_counter(), load("t14d_confirm.json")
    source, hashes, axes, dense = D.settings_of(confirm), D.check_hashes(confirm), grid_axes(confirm), dense_axes(confirm)
    logger = logger_for("t14d_bracket", args.log_dir / "t14d_bracket.log")
    try:
        points = combinations(confirm, axes, args.chunk_dir, source, np.random.default_rng(int(confirm["dense"]["seed"])))
        jobs = [(confirm, source, g, moved, p["x"], dense[moved]) for g, p in points.items() if p["x"]["P"].size for moved in MOVED]
        rows, total, nodes = [], {}, 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for (_, _, group, moved, x, values), (own, counts, size) in zip(jobs, pool.map(dense_job, jobs)):
                level, worst = confirm["levels"][group[2]], counts[group]
                rows.append(D.head(confirm, group) | {"moved": moved, "combinations": int(x["P"].size), "dense_values": int(values.size), "met": worst[0], "violations": worst[2],
                                                      "smallest_margin": None if worst[3] is None else level - worst[3], "at": worst[4], "bracket": bracket_row(values, *own)})
                nodes += size
                for g, (met, undefined, bad, e, place) in counts.items():
                    t = total.setdefault(g, {"met": 0, "undefined": 0, "violations": 0, "max_abs_eps": -1.0, "at": None})
                    t["met"] += met
                    t["undefined"] += undefined
                    t["violations"] += bad
                    if e is not None and e > t["max_abs_eps"]:
                        t["max_abs_eps"], t["at"] = e, place
            note(logger, f"dense grids finished, {nodes} points, {time.perf_counter() - started:.0f} s")
            beyond, curves = near_one(confirm, source, axes, pool)
        on_dense = [D.head(confirm, g) | t | {"smallest_margin": confirm["levels"][g[2]] - t["max_abs_eps"], "combinations": points[g]["counts"]} for g, t in total.items()]
        result = {"description": "dense grids around the smallest margins and the limit near u_s = 1", "hashes": hashes, "dense_points": nodes, "criteria_on_dense_grids": on_dense, "moved": rows,
                  "near_u_s_1": {"size": beyond[0], "rows": beyond[1:]}}
        save(args.out_dir / "t14d_bracket.json", result, confirm, started)
        np.savez_compressed(args.out_dir / "t14d_near_one.npz", **curves)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        flat = [{k: v for k, v in r.items() if k not in ("at", "bracket")} | {f"at_{k}": (r["at"] or {}).get(k) for k in COORDINATES}
                | {k: r["bracket"].get(k) for k in ("first_violated", "passed_below", "last_violated", "passed_above")} for r in rows]
        with (args.csv_dir / "t14d_bracket.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)
        for r in [*on_dense, *beyond]:
            note(logger, str({k: v for k, v in r.items()}))
        note(logger, f"{time.perf_counter() - started:.0f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
