"""Series 14d: Df on a new product grid and at random and edge points.

Grid, domain and selection rule: configs/t14d_confirm.json, committed before the results. The grid has
no node in common with the product grid of series 14c; this is checked first. u2 is linear in u_s and g,
so one block (signed Pe', R1) needs three solutions per model and node; the linearity is checked against
direct solutions at random nodes. A finished block is stored in --chunk-dir and not computed again.

--measure     time of one block and the estimate for the whole grid; nothing else
--repeat      a random share of the blocks is computed again and compared with the stored ones

Output: results/json/t14d_factorial.json, results/csv/t14d_factorial_tables.csv; the violating nodes
and the nodes with the smallest margins stay in --chunk-dir (input of t14d_bracket).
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

from . import t14c_criteria as C
from . import t14c_factorial as F
from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace

KEYS = ("met", "undefined", "violations", "max_abs_eps")
COLUMNS = ("share", "model", "level", "gamma", "u_s", "T", "R", "Phi", "Phi1", "eps")     # indices, then |eps|
COORDINATES = (*C.COORDINATES, "u_s")


def grid_axes(confirm: dict[str, Any], reduced: bool = False) -> dict[str, np.ndarray]:
    q = confirm["factorial"]
    T, R = dict(q["T"]), dict(q["R"])
    if reduced:
        T["points"], R["points"] = q["reduced"]["T_points"], q["reduced"]["R_points"]
    T, plain = logspace(T), logspace(R)
    extra = np.asarray(q["R_times_T_extra"], float)[None, :] / T[:, None]
    P = np.array([s * p for p in q["Pe_prime"] for s in (q["signs"] if p > 0 else (1.0,))])
    return {"P": P, "T": T, "R": np.concatenate((np.repeat(plain[None, :], T.size, axis=0), extra), axis=1), "R_plain": plain,
            **{k: np.asarray(q[k], float) for k in ("R1", "Phi", "Phi1", "gamma", "u_s")}}


def overlap(confirm, axes, source) -> dict[str, Any]:
    """Values shared with the product grid of series 14c, axis by axis, and the shared nodes."""
    tolerance = float(confirm["factorial"]["overlap_relative_tolerance"])
    old = F.grid_axes(source)

    def shared(a, b):
        a, b = np.unique(a), np.unique(b)
        near = np.abs(a[:, None] - b[None, :]) <= tolerance * np.maximum(np.abs(a[:, None]), np.abs(b[None, :]))
        return [float(v) for v in a[near.any(axis=1)]]

    old_us = C.excess_share(old["gamma"][:, None], old["sigma"][None, :]).ravel()
    rows = {k: shared(axes[k], old[k]) for k in ("P", "T", "R1", "Phi", "Phi1", "gamma")}
    rows["R_plain"], rows["u_s"] = shared(axes["R_plain"], old["R"][0, :-1]), shared(axes["u_s"], old_us)
    ratio = np.abs(np.log(axes["T"][:, None] / old["T"][None, :])).min()
    common = int(np.prod([len(rows[k]) for k in ("P", "T", "R1", "Phi", "Phi1", "gamma", "u_s")]))      # upper bound; zero if an axis shares nothing
    return {"shared_values": rows, "axes_without_shared_values": [k for k, v in rows.items() if not v], "common_nodes": common,
            "smallest_ratio_of_T_values": float(np.exp(ratio)), "relative_tolerance": tolerance}


def smallest(rows: np.ndarray, keep: int) -> np.ndarray:
    """Rows with the largest |eps|; ties in the order of the indices."""
    return rows[np.lexsort((*(rows[:, k] for k in range(rows.shape[1] - 2, -1, -1)), -rows[:, -1]))][:keep]


def index_rows(at, mask, e) -> np.ndarray:
    k = np.argwhere(mask)
    return np.column_stack((np.tile(np.array(at, float), (k.shape[0], 1)), k, e[mask]))


def block(job):
    """Counts on (share, model, level, gamma, u_s, Phi1), violating nodes and smallest margins of one (P, R1)."""
    confirm, source, P, R1, axes = job
    T, R = axes["T"][:, None, None, None], axes["R"][:, :, None, None]
    Phi, Phi1 = axes["Phi"][None, None, :, None], axes["Phi1"][None, None, None, :]
    solution = {m: C.parts(m, P, T, R, Phi, R1, Phi1) for m in ("M0", *confirm["models"])}
    groups, keep = D.groups(confirm), int(confirm["factorial"]["smallest_margins_kept"])
    shape = (len(confirm["criterion"]["shares_f"]), len(confirm["models"]), len(confirm["levels"]), axes["gamma"].size, axes["u_s"].size, axes["Phi1"].size)
    out = {k: np.zeros(shape, dtype=np.int64) for k in KEYS[:3]} | {"max_abs_eps": np.zeros(shape)}
    nodes: list[np.ndarray] = []
    best = {g: np.empty((0, len(COLUMNS))) for g in groups}
    size = solution["M0"][0].shape
    for i, g in enumerate(axes["gamma"]):
        for j, u in enumerate(axes["u_s"]):
            sigma = g + u * (1.0 - g)
            base = C.combine(solution["M0"], g, sigma)
            ok = base >= float(confirm["undefined_fraction"])
            safe = np.where(ok, base, 1.0)
            errors = [np.where(ok, np.abs(C.combine(solution[m], g, sigma) / safe - 1.0), 0.0) for m in confirm["models"]]
            estimate = [np.broadcast_to(v, size) for v in D.df_estimates(confirm, source, P, T, R1, Phi1, g, sigma).values()]
            for c, m, n in groups:
                level = confirm["levels"][n]
                met = estimate[c] < level
                if not met.any():
                    continue
                at, used, e = (c, m, n, i, j), met & ok, errors[m]
                bad = used & (e >= level)
                out["met"][at] = met.sum(axis=(0, 1, 2))
                out["undefined"][at] = (met & ~ok).sum(axis=(0, 1, 2))
                out["violations"][at] = bad.sum(axis=(0, 1, 2))
                out["max_abs_eps"][at] = np.where(used, e, 0.0).max(axis=(0, 1, 2))
                if bad.any():
                    nodes.append(index_rows(at, bad, e))
                old = best[c, m, n]
                candidates = used if old.shape[0] < keep else used & (e > old[-1, -1])
                x = e[candidates]
                if x.size > keep:
                    candidates = candidates & (e >= np.partition(x, x.size - keep)[x.size - keep])
                if x.size:
                    best[c, m, n] = smallest(np.concatenate((old, index_rows(at, candidates, e))), keep)
    out["nodes"] = np.concatenate(nodes) if nodes else np.empty((0, len(COLUMNS)))
    out["smallest"] = np.concatenate(list(best.values()))
    return out


def stored_block(job):
    confirm, source, axes, p, r, directory = job
    path = F.chunk_path(directory, p, r)
    if path.exists():
        return 0.0
    started = time.perf_counter()
    result = block((confirm, source, float(axes["P"][p]), float(axes["R1"][r]), axes))
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    os.replace(temporary, path)
    return time.perf_counter() - started


def physical(axes, p: int, r: int, rows: np.ndarray) -> np.ndarray:
    """(share, model, level, P, T, R, Phi, R1, Phi1, gamma, sigma, u_s, |eps|) of index rows of a block."""
    k = rows[:, :9].astype(int)
    g, u, n = axes["gamma"][k[:, 3]], axes["u_s"][k[:, 4]], k.shape[0]
    return np.column_stack((k[:, :3], np.full(n, axes["P"][p]), axes["T"][k[:, 5]], axes["R"][k[:, 5], k[:, 6]], axes["Phi"][k[:, 7]], np.full(n, axes["R1"][r]),
                            axes["Phi1"][k[:, 8]], g, g + u * (1.0 - g), u, rows[:, 9]))


def load_rows(axes, directory: Path, name: str) -> np.ndarray:
    """The stored rows of every block (nodes or smallest) with physical coordinates."""
    parts = []
    for p in range(axes["P"].size):
        for r in range(axes["R1"].size):
            with np.load(F.chunk_path(directory, p, r)) as d:
                rows = d[name]
            if rows.size:
                parts.append(physical(axes, p, r, rows))
    return np.concatenate(parts) if parts else np.empty((0, 13))


def place(row: np.ndarray) -> dict[str, float]:
    return dict(zip(COORDINATES, (float(v) for v in row[3:12])))


def summary(x, pick, level: float) -> dict[str, Any]:
    met, undefined = int(x["met"][pick].sum()), int(x["undefined"][pick].sum())
    largest = float(x["max_abs_eps"][pick].max()) if met > undefined else None
    return {"met": met, "undefined": undefined, "violations": int(x["violations"][pick].sum()), "max_abs_eps": largest, "smallest_margin": None if largest is None else level - largest}


def tables(confirm, axes, counts, smallest_rows) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Totals with the smallest margin and its place, and the distribution over the axes."""
    totals, rows = [], []
    mesh = dict(zip(("P", "R1", "gamma", "u_s", "Phi1"), np.meshgrid(axes["P"], axes["R1"], axes["gamma"], axes["u_s"], axes["Phi1"], indexing="ij")))
    mesh["direction"] = np.broadcast_to(F.direction_of(axes["P"])[:, None, None, None, None], mesh["P"].shape)
    for group in D.groups(confirm):
        head, level = D.head(confirm, group), confirm["levels"][group[2]]
        x = {k: counts[k][(slice(None), slice(None), *group)] for k in KEYS}                  # P, R1, gamma, u_s, Phi1
        total = head | summary(x, np.ones(x["met"].shape, bool), level)
        own = smallest_rows[np.all(smallest_rows[:, :3] == group, axis=1)]
        if own.size:
            first = own[int(np.argmax(own[:, -1]))]
            if first[-1] != total["max_abs_eps"]:
                raise ValueError("the stored smallest margin is not the one of the counts")
            total["at"] = place(first)
        totals.append(total)
        for axis, field in mesh.items():
            for v in np.unique(field):
                r = summary(x, field == v, level)
                if r["met"]:
                    rows.append(head | {"axis": axis, "value": v.item()} | r)
    return totals, rows


def linearity(confirm, axes) -> dict[str, Any]:
    q = confirm["factorial"]["linearity_check"]
    rng, n = np.random.default_rng(int(q["seed"])), int(q["points"])
    t = rng.integers(0, axes["T"].size, n)
    x = {"P": rng.choice(axes["P"], n), "T": axes["T"][t], "R": axes["R"][t, rng.integers(0, axes["R"].shape[1], n)],
         **{k: rng.choice(axes[k], n) for k in ("Phi", "R1", "Phi1", "gamma")}}
    x["sigma"] = x["gamma"] + rng.choice(axes["u_s"], n) * (1.0 - x["gamma"])
    base, direct = C.direct_errors(confirm, x)
    first = [x[k] for k in C.COORDINATES[:6]]
    b = C.combine(C.parts("M0", *first), x["gamma"], x["sigma"])
    ok = np.isfinite(direct["M1"])
    out = {"points": n, "defined": int(ok.sum()), "max_abs_difference_u2_M0": float(np.abs(b - base).max())}
    for m in confirm["models"]:
        e = C.combine(C.parts(m, *first), x["gamma"], x["sigma"]) / np.where(ok, b, 1.0) - 1.0
        out[f"max_abs_difference_eps_{m}"] = float(np.abs(e - direct[m])[ok].max())
    return out


def random_sets(confirm) -> dict[str, dict[str, np.ndarray]]:
    """The random points and the three edges P = 0, Phi1 = 0, Phi = 0."""
    q = confirm["random"]

    def draw(seed, n):
        rng = np.random.default_rng(int(seed))
        log = lambda k: q[k][0] * (q[k][1] / q[k][0]) ** rng.random(n)  # noqa: E731
        x = {"P": log("Pe_prime") * np.where(rng.random(n) < 0.5, 1.0, -1.0)}
        x |= {k: log(k) for k in ("T", "R", "Phi", "R1", "Phi1")}
        x |= {k: q[k][0] + (q[k][1] - q[k][0]) * rng.random(n) for k in ("gamma", "u_s")}
        return x | {"sigma": x["gamma"] + x["u_s"] * (1.0 - x["gamma"])}

    out = {"random": draw(q["seed"], int(q["points"]))}
    for k, seed in q["edge_seeds"].items():
        x = draw(seed, int(q["edge_points"]))
        out[f"{k} = 0"] = x | {k: np.zeros(x[k].size)}
    return out


def evaluate(confirm, source, x, domain: bool = True) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """|eps| per model (nan where undefined) and the estimate per f at arrays of points."""
    _, eps = C.direct_errors(confirm, x)
    shape = np.broadcast_shapes(*(np.shape(x[k]) for k in C.COORDINATES))
    estimate = D.df_estimates(confirm, source, *(x[k] for k in ("P", "T", "R1", "Phi1", "gamma", "sigma")), domain=domain)
    return [np.abs(eps[m]) for m in confirm["models"]], [np.broadcast_to(v, shape) for v in estimate.values()]


def point_rows(confirm, source, x) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Every f, model and level at a list of points, and the points with the smallest margins."""
    size, estimate = evaluate(confirm, source, x)
    rows, best, keep = [], [], int(confirm["factorial"]["smallest_margins_kept"])
    for c, m, n in D.groups(confirm):
        level, e = confirm["levels"][n], size[m]
        met = estimate[c] < level
        ok = met & np.isfinite(e)
        used = np.where(ok, e, -1.0)
        order = np.argsort(-used, kind="stable")[: min(keep, int(ok.sum()))]
        row = D.head(confirm, (c, m, n)) | {"met": int(met.sum()), "undefined": int((met & ~ok).sum()), "violations": int((used >= level).sum())}
        if order.size:
            row |= {"max_abs_eps": float(e[order[0]]), "smallest_margin": float(level - e[order[0]]), "at": {k: float(x[k][order[0]]) for k in COORDINATES}}
        rows.append(row)
        best.append(np.column_stack((np.tile((float(c), float(m), float(n)), (order.size, 1)), *(x[k][order] for k in COORDINATES), e[order])))
    return rows, np.concatenate(best)


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14d: Df on the new product grid and at random points.")
    parser.add_argument("--chunk-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--reduced", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, confirm = time.perf_counter(), load("t14d_confirm.json")
    source, hashes, axes = D.settings_of(confirm), D.check_hashes(confirm), grid_axes(confirm, args.reduced)
    mode = "measure" if args.measure else "repeat" if args.repeat else "main"
    logger = logger_for(f"t14d_factorial_{mode}", args.log_dir / f"t14d_factorial_{mode}.log")
    args.chunk_dir.mkdir(parents=True, exist_ok=True)
    blocks = [(p, r) for p in range(axes["P"].size) for r in range(axes["R1"].size)]
    inner = int(axes["T"].size * axes["R"].shape[1] * axes["Phi"].size * axes["Phi1"].size)
    total = inner * len(blocks) * axes["gamma"].size * axes["u_s"].size
    try:
        common = overlap(confirm, axes, source)
        note(logger, f"overlap with series 14c {common}")
        if common["common_nodes"]:
            raise SystemExit("the new grid has nodes of the grid of series 14c")
        if args.measure:
            t0 = time.perf_counter()
            block((confirm, source, 0.025, 0.015, axes))
            one = time.perf_counter() - t0
            result = {"nodes": total, "blocks": len(blocks), "one_block_s": one, "estimate_hours": one * len(blocks) / args.workers / 3600.0, "workers": args.workers, "overlap": common}
            save(args.out_dir / "t14d_factorial_volume.json", result, confirm, started)
            note(logger, str({k: v for k, v in result.items() if k != "overlap"}))
            return
        if args.repeat:
            q = confirm["factorial"]
            count = max(1, int(np.ceil(float(q["repeat_share"]) * len(blocks))))
            rows = []
            for n in np.random.default_rng(int(q["repeat_seed"])).choice(len(blocks), count, replace=False):
                p, r = blocks[int(n)]
                fresh = block((confirm, source, float(axes["P"][p]), float(axes["R1"][r]), axes))
                with np.load(F.chunk_path(args.chunk_dir, p, r)) as old:
                    rows.append({"P": float(axes["P"][p]), "R1": float(axes["R1"][r]), "bitwise": {k: bool(np.array_equal(old[k], fresh[k])) for k in fresh}})
            save(args.out_dir / "t14d_factorial_repeat.json", {"blocks_repeated": count, "blocks": len(blocks), "nodes_repeated": total // len(blocks) * count, "rows": rows}, confirm, started)
            note(logger, str(rows))
            return
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n, wall in enumerate(pool.map(stored_block, [(confirm, source, axes, p, r, args.chunk_dir) for p, r in blocks]), 1):
                if n % 20 == 0:
                    note(logger, f"{n}/{len(blocks)} blocks, last {wall:.1f} s, {time.perf_counter() - started:.0f} s")
        stored: dict[str, list[np.ndarray]] = {k: [] for k in KEYS}
        for p, r in blocks:
            with np.load(F.chunk_path(args.chunk_dir, p, r)) as d:
                for k in KEYS:
                    stored[k].append(d[k])
        counts = {k: np.stack(v).reshape(axes["P"].size, axes["R1"].size, *v[0].shape) for k, v in stored.items()}
        totals, rows = tables(confirm, axes, counts, load_rows(axes, args.chunk_dir, "smallest"))
        sets = random_sets(confirm)
        points = {name: point_rows(confirm, source, x)[0] for name, x in sets.items()}
        result = {"description": "Df on the new product grid and at random and edge points", "reduced": args.reduced, "nodes": total, "blocks": len(blocks), "hashes": hashes, "overlap": common,
                  "axes": {k: v for k, v in axes.items() if k != "R"}, "linearity": linearity(confirm, axes), "totals": totals,
                  "random_points": {name: x["P"].size for name, x in sets.items()}, "random": points, "distribution": rows}
        save(args.out_dir / "t14d_factorial.json", result, confirm, started)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / "t14d_factorial_tables.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        note(logger, json.dumps({k: result[k] for k in ("nodes", "linearity")}))
        for name, part in {"grid": totals, **points}.items():
            for r in part:
                note(logger, f"{name}: {r}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
