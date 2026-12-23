"""Series 14c: every criterion on the full product grid and at random points.

u2 is linear in u_s and g, so one block (signed Pe', R1) needs three solutions per model and node for
all (gamma, sigma); the linearity is checked against direct solutions at random nodes. A finished
block is written to --chunk-dir and is not computed again. Definitions and grids:
configs/t14c_criterion.json (committed before the results).

--measure     time of one block and the estimate for the whole grid; nothing else
--repeat      the blocks are not read: a random share of them is computed again and compared

Output: results/json/t14c_factorial.json, results/csv/t14c_factorial_tables.csv, and in
--chunk-dir the violating nodes of every block (input of t14c_bracket).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import column_two_reservoir as W

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace

BLOCK = ("T", "R", "Phi", "Phi1", "gamma", "sigma")       # axes inside one block
KEYS = ("met", "undefined", "violations", "max_abs_eps")
TABLE_AXES = ("gamma", "sigma", "u_s", "R1", "Phi1", "direction")


def grid_axes(settings: dict[str, Any], reduced: bool = False) -> dict[str, np.ndarray]:
    q = settings["factorial"]
    T, R = dict(q["T"]), dict(q["R"])
    if reduced:
        T["points"], R["points"] = q["reduced"]["T_points"], q["reduced"]["R_points"]
    T = logspace(T)
    plain = logspace(R)
    table = np.concatenate((np.repeat(plain[None, :], T.size, axis=0), float(q["R_times_T_extra"]) / T[:, None]), axis=1)
    P = np.array([s * p for p in q["Pe_prime"] for s in (q["signs"] if p > 0 else (1.0,))])
    return {"P": P, "R1": np.asarray(q["R1"], float), "T": T, "R": table, "Phi": np.asarray(q["Phi"], float), "Phi1": np.asarray(q["Phi1"], float),
            "gamma": np.asarray(q["gamma"], float), "sigma": np.asarray(q["sigma"], float)}


def block(job):
    """Counts on (criterion, model, level, gamma, sigma, Phi1), violating nodes and checks of one (P, R1)."""
    settings, P, R1, axes = job
    T, R = axes["T"][:, None, None, None], axes["R"][:, :, None, None]
    Phi, Phi1 = axes["Phi"][None, None, :, None], axes["Phi1"][None, None, None, :]
    solution = {m: C.parts(m, P, T, R, Phi, R1, Phi1) for m in ("M0", *settings["models"])}
    a = W.upper_concentration("M0", P, T, R, Phi, R1, Phi1, 0.0, 0.0)
    upper = (a, W.upper_concentration("M0", P, T, R, Phi, R1, Phi1, 0.0, 1.0) - a, np.zeros_like(a))
    names, levels, models = C.names(settings), settings["levels"], settings["models"]
    shape = (len(names), len(models), len(levels), axes["gamma"].size, axes["sigma"].size, axes["Phi1"].size)
    out = {k: np.zeros(shape, dtype=np.int64) for k in KEYS[:3]} | {"max_abs_eps": np.zeros(shape)}
    nodes: list[np.ndarray] = []
    share = {"nodes": 0, "below": 0, "largest_shortfall": 0.0}
    size_full = solution["M0"][0].shape
    for i, g in enumerate(axes["gamma"]):
        for j, s in enumerate(axes["sigma"]):
            base = C.combine(solution["M0"], g, s)
            ok = base >= float(settings["undefined_fraction"])
            safe = np.where(ok, base, 1.0)
            errors = [np.where(ok, np.abs(C.combine(solution[m], g, s) / safe - 1.0), 0.0) for m in models]
            estimate = C.estimates(settings, P, T, R1, Phi1, g, s)
            us = float(C.excess_share(g, s))
            low = np.broadcast_to(C.lower_share(abs(P), T, R1, Phi1, us), size_full)
            if us > 0.0:                                                           # u_lb against u1 of M0
                gap = low - C.combine(upper, g, s)
                used = low > 0.0
                share["nodes"] += int(used.sum())
                share["below"] += int((used & (gap > 1e-9)).sum())
                share["largest_shortfall"] = max(share["largest_shortfall"], float(np.where(used, gap, 0.0).max()))
            for c, name in enumerate(names):
                value = np.broadcast_to(estimate[name], size_full)
                for l, level in enumerate(levels):
                    met = value < level
                    if not met.any():
                        continue
                    for m in range(len(models)):
                        bad = met & ok & (errors[m] >= level)
                        at = (c, m, l, i, j)
                        out["met"][at] = met.sum(axis=(0, 1, 2))
                        out["undefined"][at] = (met & ~ok).sum(axis=(0, 1, 2))
                        out["violations"][at] = bad.sum(axis=(0, 1, 2))
                        out["max_abs_eps"][at] = np.where(met & ok, errors[m], 0.0).max(axis=(0, 1, 2))
                        if bad.any():
                            k = np.argwhere(bad)
                            rows = np.empty((k.shape[0], 10), dtype=np.float32)
                            rows[:, :5] = (c, m, l, i, j)
                            rows[:, 5:9] = k
                            rows[:, 9] = errors[m][bad]
                            nodes.append(rows)
    out["nodes"] = np.concatenate(nodes) if nodes else np.empty((0, 10), dtype=np.float32)
    out["u_lb_check"] = np.array([share["nodes"], share["below"], share["largest_shortfall"]])
    return out


def chunk_path(directory: Path, p: int, r: int) -> Path:
    return directory / f"block_P{p:02d}_R{r:02d}.npz"


def stored_block(job):
    settings, axes, p, r, directory = job
    path = chunk_path(directory, p, r)
    if path.exists():
        return p, r, 0.0
    started = time.perf_counter()
    result = block((settings, float(axes["P"][p]), float(axes["R1"][r]), axes))
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    os.replace(temporary, path)
    return p, r, time.perf_counter() - started


def direction_of(P: np.ndarray) -> np.ndarray:
    return np.where(P > 0, "down", np.where(P < 0, "up", "zero"))


def tables(settings, axes, counts) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Totals per criterion, model and level, and the distribution over every axis of TABLE_AXES."""
    names = C.names(settings)
    us = np.round(C.excess_share(axes["gamma"][:, None], axes["sigma"][None, :]), 6)
    direction = direction_of(axes["P"])
    totals, rows = [], []
    for c, name in enumerate(names):
        for m, model in enumerate(settings["models"]):
            for l, level in enumerate(settings["levels"]):
                x = {k: counts[k][:, :, c, m, l] for k in KEYS}                     # P, R1, gamma, sigma, Phi1
                head = {"criterion": name, "model": model, "level": level}

                def row(pick):
                    met = int(x["met"][pick].sum())                                 # noqa: B023
                    return {"met": met, "undefined": int(x["undefined"][pick].sum()), "violations": int(x["violations"][pick].sum()),  # noqa: B023
                            "max_abs_eps": float(x["max_abs_eps"][pick].max()) if met else None}                      # noqa: B023

                totals.append(head | row(np.ones(x["met"].shape, bool)))
                mesh = np.meshgrid(direction, axes["R1"], axes["gamma"], axes["sigma"], axes["Phi1"], indexing="ij")
                mesh_us = np.broadcast_to(us[None, None, :, :, None], x["met"].shape)
                for axis, field in (("direction", mesh[0]), ("R1", mesh[1]), ("gamma", mesh[2]), ("sigma", mesh[3]), ("Phi1", mesh[4]), ("u_s", mesh_us)):
                    for v in np.unique(field):
                        r = row(field == v)
                        if r["met"]:
                            rows.append(head | {"axis": axis, "value": v.item(), "value_2": None} | r)
                for i, g in enumerate(axes["gamma"]):
                    for j, s in enumerate(axes["sigma"]):
                        r = row(np.s_[:, :, i, j, :])
                        if r["met"]:
                            rows.append(head | {"axis": "gamma, sigma", "value": float(g), "value_2": float(s)} | r)
    return totals, rows


def article_rows(settings, axes, counts) -> list[dict[str, Any]]:
    """The article values: (gamma, sigma) = (0.1, 0.2) over every R1 <= 0.2, with R1 = 0.77, and R1 = 0.77 over every (gamma, sigma)."""
    q = settings["factorial"]["article_values"]
    i, j = (int(np.flatnonzero(axes[k] == q[k])[0]) for k in ("gamma", "sigma"))
    r = int(np.flatnonzero(axes["R1"] == q["R1"])[0])
    every = np.arange(axes["R1"].size)
    cases = {"gamma 0.1, sigma 0.2, all R1": (every, [i], [j]), "gamma 0.1, sigma 0.2, R1 0.77": ([r], [i], [j]),
             "R1 0.77, all gamma and sigma": ([r], np.arange(axes["gamma"].size), np.arange(axes["sigma"].size))}
    rows = []
    for label, (a, b, d) in cases.items():
        for c, name in enumerate(C.names(settings)):
            for m, model in enumerate(settings["models"]):
                for l, level in enumerate(settings["levels"]):
                    x = {k: counts[k][:, :, c, m, l][np.ix_(np.arange(axes["P"].size), a, b, d, np.arange(axes["Phi1"].size))] for k in KEYS}
                    met = int(x["met"].sum())
                    rows.append({"case": label, "criterion": name, "model": model, "level": level, "met": met, "undefined": int(x["undefined"].sum()),
                                 "violations": int(x["violations"].sum()), "max_abs_eps": float(x["max_abs_eps"].max()) if met else None})
    return rows


def linearity(settings, axes) -> dict[str, Any]:
    q = settings["factorial"]["linearity_check"]
    rng, n = np.random.default_rng(int(q["seed"])), int(q["points"])
    t = rng.integers(0, axes["T"].size, n)
    x = {"P": rng.choice(axes["P"], n), "T": axes["T"][t], "R": axes["R"][t, rng.integers(0, axes["R"].shape[1], n)], "Phi": rng.choice(axes["Phi"], n), "R1": rng.choice(axes["R1"], n),
         "Phi1": rng.choice(axes["Phi1"], n), "gamma": rng.choice(axes["gamma"], n), "sigma": rng.choice(axes["sigma"], n)}
    base, direct = C.direct_errors(settings, x)
    first = [x[k] for k in C.COORDINATES[:6]]
    b = C.combine(C.parts("M0", *first), x["gamma"], x["sigma"])
    ok = np.isfinite(direct["M1"])
    out = {"points": n, "defined": int(ok.sum()), "max_abs_difference_u2_M0": float(np.abs(b - base).max())}
    for m in settings["models"]:
        e = C.combine(C.parts(m, *first), x["gamma"], x["sigma"]) / np.where(ok, b, 1.0) - 1.0
        out[f"max_abs_difference_eps_{m}"] = float(np.abs(e - direct[m])[ok].max())
    return out


def random_points(settings) -> dict[str, np.ndarray]:
    q = settings["random"]
    rng, n = np.random.default_rng(int(q["seed"])), int(q["points"])

    def log_uniform(limits):
        return limits[0] * (limits[1] / limits[0]) ** rng.random(n)

    x = {"P": log_uniform(q["Pe_prime"]) * np.where(rng.random(n) < 0.5, 1.0, -1.0)}
    for k in ("T", "R", "Phi", "R1", "Phi1"):
        x[k] = log_uniform(q[k])
    for k in ("gamma", "sigma"):
        x[k] = q[k][0] + (q[k][1] - q[k][0]) * rng.random(n)
    return x


def point_rows(settings, x) -> list[dict[str, Any]]:
    """Every criterion, model and level at a list of points."""
    base, eps = C.direct_errors(settings, x)
    estimate = C.estimates(settings, *(x[k] for k in ("P", "T", "R1", "Phi1", "gamma", "sigma")))
    rows = []
    for name in C.names(settings):
        for model in settings["models"]:
            size = np.abs(eps[model])
            for level in settings["levels"]:
                met = estimate[name] < level
                ok = met & np.isfinite(size)
                bad = ok & (np.where(ok, size, 0.0) >= level)
                k = int(np.argmax(np.where(ok, size, -1.0)))
                rows.append({"criterion": name, "model": model, "level": level, "met": int(met.sum()), "undefined": int((met & ~ok).sum()), "violations": int(bad.sum()),
                             "max_abs_eps": float(size[k]) if ok.any() else None, "at": {c: float(x[c][k]) for c in C.COORDINATES} if ok.any() else None})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: product grid and random points.")
    parser.add_argument("--chunk-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--reduced", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_criterion.json")
    axes = grid_axes(settings, args.reduced)
    mode = "measure" if args.measure else "repeat" if args.repeat else "main"
    logger = logger_for(f"t14c_factorial_{mode}", args.log_dir / f"t14c_factorial_{mode}.log")
    args.chunk_dir.mkdir(parents=True, exist_ok=True)
    blocks = [(p, r) for p in range(axes["P"].size) for r in range(axes["R1"].size)]
    inner = int(axes["T"].size * axes["R"].shape[1] * axes["Phi"].size * axes["Phi1"].size)
    total = inner * len(blocks) * axes["gamma"].size * axes["sigma"].size
    try:
        if args.measure:
            t0 = time.perf_counter()
            block((settings, 0.02, 0.01, axes))
            one = time.perf_counter() - t0
            result = {"nodes": total, "blocks": len(blocks), "one_block_s": one, "estimate_hours": one * len(blocks) / args.workers / 3600.0, "workers": args.workers}
            save(args.out_dir / "t14c_factorial_volume.json", result, settings, started)
            note(logger, str(result))
            return
        if args.repeat:
            q = settings["factorial"]
            count = max(1, int(np.ceil(float(q["repeat_share"]) * len(blocks))))
            chosen = np.random.default_rng(int(q["repeat_seed"])).choice(len(blocks), count, replace=False)
            rows = []
            for n in chosen:
                p, r = blocks[int(n)]
                fresh = block((settings, float(axes["P"][p]), float(axes["R1"][r]), axes))
                with np.load(chunk_path(args.chunk_dir, p, r)) as old:
                    rows.append({"P": float(axes["P"][p]), "R1": float(axes["R1"][r]), "bitwise": {k: bool(np.array_equal(old[k], fresh[k])) for k in fresh}})
            save(args.out_dir / "t14c_factorial_repeat.json", {"blocks_repeated": count, "blocks": len(blocks), "nodes_repeated": total // len(blocks) * count, "rows": rows}, settings, started)
            note(logger, str(rows))
            return
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n, (p, r, wall) in enumerate(pool.map(stored_block, [(settings, axes, p, r, args.chunk_dir) for p, r in blocks]), 1):
                if n % 20 == 0:
                    note(logger, f"{n}/{len(blocks)} blocks, last {wall:.1f} s, {time.perf_counter() - started:.0f} s")
        data = [np.load(chunk_path(args.chunk_dir, p, r)) for p, r in blocks]
        counts = {k: np.stack([d[k] for d in data]).reshape(axes["P"].size, axes["R1"].size, *data[0][k].shape) for k in KEYS}
        check = np.stack([d["u_lb_check"] for d in data])
        totals, rows = tables(settings, axes, counts)
        x = random_points(settings)
        result = {"description": "criteria on the product grid and at random points", "reduced": args.reduced, "nodes": total, "blocks": len(blocks), "criteria": C.names(settings),
                  "axes": {k: v for k, v in axes.items() if k != "R"} | {"R_without_extra": axes["R"][0, :-1], "R_extra": "1.2/T"}, "linearity": linearity(settings, axes),
                  "u_lb_against_u1_of_M0": {"nodes": int(check[:, 0].sum()), "below_u_lb": int(check[:, 1].sum()), "largest_shortfall": float(check[:, 2].max()), "tolerance": 1e-9},
                  "totals": totals, "article_values": article_rows(settings, axes, counts), "random": point_rows(settings, x),
                  "random_u_s_range": [float(v) for v in (C.excess_share(x["gamma"], x["sigma"]).min(), C.excess_share(x["gamma"], x["sigma"]).max())]}
        save(args.out_dir / "t14c_factorial.json", result, settings, started)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / "t14c_factorial_tables.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        note(logger, json.dumps({k: result[k] for k in ("nodes", "linearity", "u_lb_against_u1_of_M0")}))
        for part in ("totals", "random", "article_values"):
            for r in result[part]:
                note(logger, f"{part} {r.get('case', '')} {r['criterion']} {r['model']} {r['level']:g}: met {r['met']} undefined {r['undefined']} violations {r['violations']} max {r['max_abs_eps']}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
