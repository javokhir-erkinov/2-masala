"""Series 14c: limits of every region of violations on grids at least three times denser.

The violating nodes of t14c_factorial (--chunk-dir) give the combinations of the other parameters;
one parameter at a time is moved over its dense axis (configs/t14c_criterion.json, bracket). A region
is one criterion, model and level; it is also split by the sign of the change of the source excess:
u_s >= 1, 0 <= u_s < 1 and u_s < 0. Every criterion is evaluated on every dense grid, because the
selection rule of f needs these grids too.

The last part shows how the error grows where the source excess falls to zero.

Output: results/json/t14c_bracket.json, t14c_growth.npz, results/csv/t14c_bracket.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import column_two_reservoir as W

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14c_factorial import chunk_path, grid_axes

PARTS = ("u_s >= 1", "0 <= u_s < 1", "u_s < 0")
MOVED = ("u_s", "gamma", "Pe_prime up", "Pe_prime down", "Phi1", "R1", "T")


def dense_axes(settings: dict[str, Any]) -> dict[str, np.ndarray]:
    a = settings["bracket"]["axes"]

    def linear(q):
        return np.round(np.arange(int(round((q["stop"] - q["start"]) / q["step"])) + 1) * q["step"] + q["start"], 10)

    R1 = np.unique(np.concatenate(([0.0], logspace(a["R1"]["log"]), linear(a["R1"]["linear"]))))
    pe = linear(a["Pe_prime"])
    return {"u_s": linear(a["u_s"]), "gamma": linear(a["gamma"]), "Pe_prime up": pe, "Pe_prime down": pe, "Phi1": logspace(a["Phi1"]), "R1": R1, "T": logspace(a["T"])}


def load_nodes(settings, axes, directory: Path) -> dict[str, np.ndarray]:
    """All violating nodes with physical coordinates."""
    parts = []
    for p, P in enumerate(axes["P"]):
        for r, R1 in enumerate(axes["R1"]):
            with np.load(chunk_path(directory, p, r)) as d:
                n = d["nodes"]
            if not n.size:
                continue
            k = n[:, :9].astype(int)
            parts.append(np.column_stack((k[:, :3], np.full(k.shape[0], P), axes["T"][k[:, 5]], axes["R"][k[:, 5], k[:, 6]], axes["Phi"][k[:, 7]],
                                          np.full(k.shape[0], R1), axes["Phi1"][k[:, 8]], axes["gamma"][k[:, 3]], axes["sigma"][k[:, 4]], n[:, 9])))
    x = np.concatenate(parts) if parts else np.empty((0, 12))
    out = {"criterion": x[:, 0].astype(int), "model": x[:, 1].astype(int), "level": x[:, 2].astype(int)}
    out |= {k: x[:, 3 + n] for n, k in enumerate(C.COORDINATES)}
    out["eps"] = x[:, 11]
    out["u_s"] = C.excess_share(out["gamma"], out["sigma"])
    return out


def part_masks(us: np.ndarray) -> dict[str, np.ndarray]:
    top, low = us >= 1.0 - 1e-12, us < -1e-12
    return {PARTS[0]: top, PARTS[1]: ~top & ~low, PARTS[2]: low}


def choose(settings, nodes, pick: np.ndarray, moved: str, rng) -> np.ndarray:
    """Indices of the combinations for one region and one moved parameter."""
    q = settings["bracket"]["combinations"]
    if moved.startswith("Pe_prime"):
        sign = -1.0 if moved.endswith("up") else 1.0
        pick = pick[nodes["P"][pick] * sign >= 0.0]
    if not pick.size:
        return pick
    value = np.abs(nodes["P"][pick]) if moved.startswith("Pe_prime") else nodes[moved][pick]
    groups = [pick[np.argsort(-nodes["eps"][pick], kind="stable")[: int(q["largest_error"])]], rng.permutation(pick)[: int(q["random"])]]
    for end, key in ((value.min(), "at_smallest_violated_value"), (value.max(), "at_largest_violated_value")):
        groups.append(rng.permutation(pick[value == end])[: int(q[key])])
    return np.unique(np.concatenate(groups))


def move(x: dict[str, np.ndarray], moved: str, values: np.ndarray) -> dict[str, np.ndarray]:
    """Combinations x dense values; u_s moves sigma at fixed gamma, gamma moves at fixed u_s."""
    out = {k: np.repeat(x[k][:, None], values.size, axis=1) for k in C.COORDINATES}
    v = np.broadcast_to(values[None, :], out["P"].shape)
    if moved == "u_s":
        out["sigma"] = out["gamma"] + v * (1.0 - out["gamma"])
    elif moved == "gamma":
        out["gamma"], out["sigma"] = v, v + x["u_s"][:, None] * (1.0 - v)
    elif moved.startswith("Pe_prime"):
        out["P"] = v * (-1.0 if moved.endswith("up") else 1.0)
    else:
        out[moved] = v
    return out


def region_job(job):
    settings, head, moved, x, values = job
    grid = move(x, moved, values)
    real = grid["sigma"] >= 0.0                                                   # c_s >= 0
    base, eps = C.direct_errors(settings, grid | {"sigma": np.maximum(grid["sigma"], 0.0)})
    estimate = C.estimates(settings, grid["P"], grid["T"], grid["R1"], grid["Phi1"], grid["gamma"], np.maximum(grid["sigma"], 0.0))
    counts, own = {}, None
    for c, name in enumerate(C.names(settings)):
        for m, model in enumerate(settings["models"]):
            size = np.abs(eps[model])
            for l, level in enumerate(settings["levels"]):
                met = real & (np.broadcast_to(estimate[name], size.shape) < level)
                bad = met & np.isfinite(size) & (np.where(np.isfinite(size), size, 0.0) >= level)
                counts[f"{name}|{model}|{level:g}"] = (int(met.sum()), int(bad.sum()))
                if (c, m, l) == head:
                    own = (met.sum(axis=0), bad.sum(axis=0), np.where(met & np.isfinite(size), size, 0.0).max(axis=0))
    return head, moved, own, counts, int(base.size)


def bracket_row(values, met, bad, largest) -> dict[str, Any]:
    k = np.flatnonzero(bad)
    if not k.size:
        return {"violated": False}
    a, b = int(k[0]), int(k[-1])
    inside = np.flatnonzero(bad[a:b + 1] == 0) + a
    return {"violated": True, "first_violated": float(values[a]), "passed_below": float(values[a - 1]) if a else None, "met_at_passed_below": int(met[a - 1]) if a else None,
            "last_violated": float(values[b]), "passed_above": float(values[b + 1]) if b + 1 < values.size else None, "met_at_passed_above": int(met[b + 1]) if b + 1 < values.size else None,
            "max_abs_eps_at_passed_below": float(largest[a - 1]) if a and met[a - 1] else None, "max_abs_eps_at_passed_above": float(largest[b + 1]) if b + 1 < values.size and met[b + 1] else None,
            "values_passed_between": [float(values[i]) for i in inside], "dense_from": float(values[0]), "dense_to": float(values[-1]), "dense_points": int(values.size)}


def growth(settings) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    q = settings["bracket"]["unbounded_growth"]
    T, gamma = logspace(q["T"]), float(q["gamma"])
    curves, rows = {"T": T, "u_s": np.asarray(q["u_s"], float)}, []
    for n, us in enumerate(q["u_s"]):
        a = (float(q["Pe_prime"]), T, q["R"], q["Phi"], q["R1"], q["Phi1"], gamma, gamma + us * (1.0 - gamma))
        base = W.lower_concentration("M0", *a)
        curves[f"u2_M0_{n}"], curves[f"u1_M0_{n}"] = base, W.upper_concentration("M0", *a)
        row = {"u_s": us, "undefined_from_T": float(T[base < settings["undefined_fraction"]][0]) if (base < settings["undefined_fraction"]).any() else None}
        for m in settings["models"]:
            e = W.lower_concentration(m, *a) / base - 1.0
            curves[f"eps_{m}_{n}"] = e
            ok = base >= float(settings["undefined_fraction"])
            row[m] = {"abs_eps_at_T_5": float(abs(e[0])), "abs_eps_at_last_defined": float(abs(e[ok][-1])), "last_defined_T": float(T[ok][-1]), "still_growing": bool(abs(e[ok][-1]) >= np.abs(e[ok]).max() * (1 - 1e-12))}
        rows.append(row)
    return {"setting": q, "rows": rows}, curves


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: brackets of the violations.")
    parser.add_argument("--chunk-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14c_bracket.log")
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_criterion.json")
    logger = logger_for("t14c_bracket", args.log)
    try:
        axes, dense = grid_axes(settings), dense_axes(settings)
        nodes = load_nodes(settings, axes, args.chunk_dir)
        note(logger, f"violating entries {nodes['P'].size}")
        rng, names = np.random.default_rng(int(settings["bracket"]["seed"])), C.names(settings)
        masks = part_masks(nodes["u_s"])
        jobs, regions = [], []
        for c, name in enumerate(names):
            for m, model in enumerate(settings["models"]):
                for l, level in enumerate(settings["levels"]):
                    own = (nodes["criterion"] == c) & (nodes["model"] == m) & (nodes["level"] == l)
                    for part in PARTS:
                        pick = np.flatnonzero(own & masks[part])
                        if not pick.size:
                            continue
                        head = {"criterion": name, "model": model, "level": level, "part": part}
                        regions.append(head | {"violations": int(pick.size), "grid_values": {k: [float(v) for v in np.unique(np.round(nodes[k][pick], 10))] for k in ("P", "R1", "Phi1", "gamma", "u_s", "Phi")},
                                               "grid_range": {k: [float(nodes[k][pick].min()), float(nodes[k][pick].max())] for k in ("T", "R", "eps")}})
                        for moved in MOVED:
                            k = choose(settings, nodes, pick, moved, rng)
                            if k.size:
                                jobs.append((head, (settings, (c, m, l), moved, {a: nodes[a][k] for a in (*C.COORDINATES, "u_s")}, dense[moved])))
        rows, total, points = [], {}, 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for (head, job), (_, moved, own, counts, size) in zip(jobs, pool.map(region_job, [j for _, j in jobs])):
                rows.append(head | {"moved": moved, "combinations": int(job[3]["P"].size)} | bracket_row(dense[moved], *own))
                points += size
                for k, (met, bad) in counts.items():
                    a = total.setdefault(k, [0, 0])
                    a[0] += met
                    a[1] += bad
        on_dense = [dict(zip(("criterion", "model", "level"), k.split("|"))) | {"met": v[0], "violations": v[1]} for k, v in total.items()]
        grown, curves = growth(settings)
        result = {"description": "limits of the regions of violations", "dense_points": points, "regions": regions, "brackets": rows, "criteria_on_dense_grids": on_dense, "unbounded_growth": grown}
        save(args.out_dir / "t14c_bracket.json", result, settings, started)
        np.savez_compressed(args.out_dir / "t14c_growth.npz", **curves)
        fields = ["criterion", "model", "level", "part", "moved", "combinations", "violated", "passed_below", "first_violated", "last_violated", "passed_above", "met_at_passed_below", "met_at_passed_above",
                  "max_abs_eps_at_passed_below", "max_abs_eps_at_passed_above", "values_passed_between", "dense_from", "dense_to", "dense_points"]
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / "t14c_bracket.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        for r in on_dense:
            note(logger, f"dense {r}")
        for r in rows:
            note(logger, f"{r['criterion']} {r['model']} {r['level']:g} [{r['part']}] {r['moved']} n={r['combinations']}: " + (f"passed {r['passed_below']} | violated {r['first_violated']} .. {r['last_violated']} | passed {r['passed_above']} (between passed {len(r['values_passed_between'])})" if r["violated"] else "no violation"))
        note(logger, str(grown["rows"]))
        note(logger, f"dense points {points}, {time.perf_counter() - started:.0f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
