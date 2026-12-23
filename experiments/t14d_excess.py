"""Series 14d, added after the selection rule was applied: errors above the estimate of Df.

The rule counts violations on fixed grids. This script looks between the nodes: first it counts the
nodes of the product grid and the random and edge points where |eps| is larger than the estimate, then
it searches for the largest error under the condition that the estimate stays just below the level.
Formula, domain and selected f are not changed (configs/t14d_excess.json).

Output: results/json/t14d_excess.json.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import column_two_reservoir as W

from . import t14c_criteria as C
from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14d_factorial import COORDINATES, evaluate, grid_axes, random_sets

LOGS = ("T", "R", "Phi", "R1", "Phi1")


def grid_block(job):
    """(nodes compared, nodes above the estimate, largest excess, its place) per share and model of one (P, R1)."""
    settings, confirm, source, P, R1, axes = job
    T, R = axes["T"][:, None, None, None], axes["R"][:, :, None, None]
    Phi, Phi1 = axes["Phi"][None, None, :, None], axes["Phi1"][None, None, None, :]
    solution = {m: C.parts(m, P, T, R, Phi, R1, Phi1) for m in ("M0", *confirm["models"])}
    limit, size, out = float(settings["grid"]["estimate_below"]), solution["M0"][0].shape, {}
    for g in axes["gamma"]:
        for u in axes["u_s"]:
            sigma = g + u * (1.0 - g)
            base = C.combine(solution["M0"], g, sigma)
            ok = base >= float(confirm["undefined_fraction"])
            safe = np.where(ok, base, 1.0)
            estimate = [np.broadcast_to(v, size) for v in D.df_estimates(confirm, source, P, T, R1, Phi1, g, sigma).values()]
            for m, model in enumerate(confirm["models"]):
                e = np.abs(C.combine(solution[model], g, sigma) / safe - 1.0)
                for c, value in enumerate(estimate):
                    use = ok & (value < limit)
                    if not use.any():
                        continue
                    gap = np.where(use, e - np.where(use, value, 0.0), -np.inf)
                    k = np.unravel_index(int(np.argmax(gap)), size)
                    row = out.setdefault((c, m), [0, 0, -np.inf, None])
                    row[0] += int(use.sum())
                    row[1] += int((gap > 0.0).sum())
                    if gap[k] > row[2]:
                        row[2] = float(gap[k])
                        row[3] = {"P": P, "T": float(axes["T"][k[0]]), "R": float(axes["R"][k[0], k[1]]), "Phi": float(axes["Phi"][k[2]]), "R1": R1, "Phi1": float(axes["Phi1"][k[3]]),
                                  "gamma": float(g), "u_s": float(u), "abs_eps": float(e[k]), "estimate": float(value[k])}
    return out


def merge(total, part) -> None:
    for key, (compared, above, gap, place) in part.items():
        row = total.setdefault(key, [0, 0, -np.inf, None])
        row[0] += compared
        row[1] += above
        if gap > row[2]:
            row[2], row[3] = gap, place


def point_part(settings, confirm, source, x):
    size, estimate = evaluate(confirm, source, x)
    out = {}
    for m in range(len(confirm["models"])):
        for c, value in enumerate(estimate):
            use = np.isfinite(size[m]) & (value < float(settings["grid"]["estimate_below"]))
            gap = np.where(use, np.where(use, size[m], 0.0) - np.where(use, value, 0.0), -np.inf)
            k = int(np.argmax(gap))
            place = {a: float(x[a][k]) for a in COORDINATES if a != "sigma"} | {"abs_eps": float(size[m][k]), "estimate": float(value[k])} if use.any() else None
            out[c, m] = [int(use.sum()), int((gap > 0.0).sum()), float(gap[k]), place]
    return out


def decode(confirm, z: np.ndarray, zero: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Unit-cube coordinates to parameters; columns T, R, Phi, R1, Phi1, gamma, u_s."""
    q, x = confirm["random"], {}
    for n, k in enumerate(LOGS):
        x[k] = q[k][0] * (q[k][1] / q[k][0]) ** z[:, n]
    for n, k in enumerate(("gamma", "u_s"), len(LOGS)):
        x[k] = q[k][0] + (q[k][1] - q[k][0]) * z[:, n]
    for k, off in zero.items():
        x[k] = np.where(off, 0.0, x[k])
    return x | {"sigma": x["gamma"] + x["u_s"] * (1.0 - x["gamma"])}


def largest_velocity(confirm, source, x, sign, share: float, target: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """|P| in the range of the random set at which the estimate reaches the target, and where it exists."""
    low, high = np.zeros(sign.size), np.full(sign.size, float(confirm["random"]["Pe_prime"][1]))

    def value(Pe):
        return D.df_estimates(confirm, source, sign * Pe, x["T"], x["R1"], x["Phi1"], x["gamma"], x["sigma"])[share]

    possible, free = value(low) < target, value(high) < target
    for _ in range(steps):
        middle = 0.5 * (low + high)
        below = value(middle) < target
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return np.where(free, float(confirm["random"]["Pe_prime"][1]), low), possible


def search(job) -> dict[str, Any]:
    settings, confirm, source, group = job
    c, m, n = group
    q, share, level = settings["search"], float(confirm["criterion"]["shares_f"][c]), float(confirm["levels"][n])
    rng = np.random.default_rng([int(q["seed"]), c, m, n])
    count, kept, width = int(q["population"]), int(q["kept"]), np.geomspace(q["first_width"], q["last_width"], int(q["iterations"]))
    z, sign = rng.random((count, 7)), np.where(rng.random(count) < 0.5, 1.0, -1.0)
    zero = {k: rng.random(count) < float(v) for k, v in q["zero_share"].items()}
    best, evaluated, history = None, 0, []
    for w in (None, *width):
        if w is not None:
            parent = rng.integers(0, best[0].size, count)
            z = np.clip(best[1][parent] + w * rng.normal(size=(count, 7)), 0.0, 1.0)
            sign, zero = best[2][parent], {k: v[parent] for k, v in best[3].items()}
        x = decode(confirm, z, zero)
        Pe, possible = largest_velocity(confirm, source, x, sign, share, float(q["level_fraction"]) * level, int(q["bisection_steps"]))
        x["P"] = sign * Pe
        size, estimate = evaluate(confirm, source, x)
        met = possible & (estimate[c] < level) & np.isfinite(size[m])
        e = np.where(met, size[m], -1.0)
        evaluated += int(met.sum())
        if best is not None:
            e, z, sign = np.concatenate((best[0], e)), np.concatenate((best[1], z)), np.concatenate((best[2], sign))
            zero = {k: np.concatenate((best[3][k], v)) for k, v in zero.items()}
            old, estimate_c = best[4], np.concatenate((best[5], estimate[c]))
            x = {k: np.concatenate((old[k], x[k])) for k in old}
        else:
            estimate_c = estimate[c]
        order = np.argsort(-e, kind="stable")[:kept]
        best = (e[order], z[order], sign[order], {k: v[order] for k, v in zero.items()}, {k: x[k][order] for k in COORDINATES}, estimate_c[order])
        history.append(float(best[0][0]))
    place = {k: float(v[0]) for k, v in best[4].items()}
    again = {}
    for method in ("saddle", "talbot"):
        values = [place[k] for k in C.COORDINATES]
        base = float(W.lower_concentration("M0", *values, method=method))
        again[method] = abs(float(W.lower_concentration(confirm["models"][m], *values, method=method if confirm["models"][m] == "M1" else "auto")) / base - 1.0)
    return D.head(confirm, group) | {"points_met_and_defined": evaluated, "largest_error_found": float(best[0][0]), "estimate_there": float(best[5][0]), "violated": bool(best[0][0] >= level),
                                     "excess_over_level": float(best[0][0] - level), "at": place, "error_by_inversion": again, "largest_error_by_iteration": history}


def crossed(confirm, source, found) -> list[dict[str, Any]]:
    """Every f, model and level at all points returned by the searches: a point found for one model may be worse for the other."""
    x = {k: np.array([r["at"][k] for r in found]) for k in COORDINATES}
    size, estimate = evaluate(confirm, source, x)
    rows = []
    for c, m, n in D.groups(confirm):
        level = confirm["levels"][n]
        met = (estimate[c] < level) & np.isfinite(size[m])
        k = int(np.argmax(np.where(met, size[m], -1.0)))
        rows.append(D.head(confirm, (c, m, n)) | {"points": int(met.sum()), "largest_error_found": float(size[m][k]), "estimate_there": float(estimate[c][k]), "violated": bool(size[m][k] >= level),
                                                  "excess_over_level": float(size[m][k] - level), "at": {a: float(x[a][k]) for a in COORDINATES}})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14d: errors above the estimate of Df (post hoc).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14d_excess.json")
    confirm = load(settings["confirm_config"])
    source, hashes, axes = D.settings_of(confirm), D.check_hashes(confirm), grid_axes(confirm)
    logger = logger_for("t14d_excess", args.log_dir / "t14d_excess.log")
    try:
        shares, models, rows = confirm["criterion"]["shares_f"], confirm["models"], {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            found = list(pool.map(search, [(settings, confirm, source, g) for g in D.groups(confirm)]))
            for r in found:
                note(logger, str({k: v for k, v in r.items() if k != "largest_error_by_iteration"}))
            total: dict[Any, list] = {}
            for part in pool.map(grid_block, [(settings, confirm, source, float(P), float(R1), axes) for P in axes["P"] for R1 in axes["R1"]]):
                merge(total, part)
        rows["product grid"] = total
        for name, x in random_sets(confirm).items():
            rows[name] = point_part(settings, confirm, source, x)
        table = [{"source": name, "f": shares[c], "model": models[m], "compared": r[0], "above_estimate": r[1], "largest_excess": r[2] if r[0] else None, "at": r[3]}
                 for name, part in rows.items() for (c, m), r in sorted(part.items())]
        save(args.out_dir / "t14d_excess.json", {"description": settings["description"], "status": settings["status"], "hashes": hashes, "search": found, "search_both_models": crossed(confirm, source, found), "error_above_estimate": table}, settings, started)
        for r in [*crossed(confirm, source, found), *table]:
            note(logger, str(r))
        note(logger, f"{time.perf_counter() - started:.0f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
