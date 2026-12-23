"""Series 19: the lower estimate u_lb of Eq. (27) up to tau = 5000.

The existing check (experiments/t14c_factorial.py, u_lb_against_u1_of_M0) compared u_lb(T) with u1 of M0 at
the node time on the grid used to construct the criterion (T = 5-1000). Here: random points inside the
domain of criterion (29) with u_lb(T) >= 0.7, u1 of M0 (aquisalt.column_two_reservoir.upper_concentration)
at times t in (0, T], and u_lb from t14c_criteria.lower_share (called, not written again).

Output: results/json/t19_ulb_check.json.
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
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace

KEYS = ("P", "T", "R", "Phi", "R1", "Phi1", "gamma", "u_s")


def draw(q: dict[str, Any], rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    d = q["draw"]
    log = lambda r: r[0] * (r[1] / r[0]) ** rng.random(n)  # noqa: E731
    x = {"P": np.where(rng.random(n) < d["P_zero_share"], 0.0, log(d["Pe_prime"]) * np.where(rng.random(n) < 0.5, 1.0, -1.0))}
    x["T"] = np.where(rng.random(n) < d["T_late_share"], log(d["T_late"]), log(d["T"]))
    x["R"] = log(d["R"])
    for k in ("Phi", "R1", "Phi1"):
        x[k] = np.where(rng.random(n) < d[f"{k}_zero_share"], 0.0, log(d[k]))
    for k in ("gamma", "u_s"):
        x[k] = d[k][0] + (d[k][1] - d[k][0]) * rng.random(n)
    return x


def points(q: dict[str, Any]) -> tuple[dict[str, np.ndarray], int]:
    """Points with u_lb(T) >= u_lb_min, drawn in batches until the count is reached."""
    rng, want, kept, drawn = np.random.default_rng(int(q["seed"])), int(q["points"]), [], 0
    while sum(k["T"].size for k in kept) < want:
        x = draw(q, rng, int(q["batch"]))
        drawn += x["T"].size
        ok = C.lower_share(np.abs(x["P"]), x["T"], x["R1"], x["Phi1"], x["u_s"]) >= float(q["domain"]["u_lb_min"])
        kept.append({k: v[ok] for k, v in x.items()})
    return {k: np.concatenate([b[k] for b in kept])[:want] for k in KEYS}, drawn


def block(job) -> dict[str, np.ndarray]:
    x, fractions = job
    sigma = x["gamma"] + x["u_s"] * (1.0 - x["gamma"])
    t = x["T"][:, None] * fractions[None, :]
    u1 = W.upper_concentration("M0", x["P"][:, None], t, x["R"][:, None], x["Phi"][:, None], x["R1"][:, None], x["Phi1"][:, None], x["gamma"][:, None], sigma[:, None])
    low_T = C.lower_share(np.abs(x["P"]), x["T"], x["R1"], x["Phi1"], x["u_s"])
    low_t = C.lower_share(np.abs(x["P"])[:, None], t, x["R1"][:, None], x["Phi1"][:, None], x["u_s"][:, None])
    return {"at_T": u1[:, -1] - low_T, "minimum_over_time": u1.min(axis=1) - low_T, "pointwise": (u1 - low_t).min(axis=1), "u_lb": low_T}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 19: lower estimate of Eq. (27) up to tau = 5000.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t19_audit_v08.json")
    q = settings["ulb_check"]
    logger = logger_for("t19_ulb", args.log_dir / f"{q['output']}.log")
    try:
        x, drawn = points(q)
        fractions = logspace(q["times"]["fractions_of_T"])
        size = -(-x["T"].size // 100)
        jobs = [({k: v[i:i + size] for k, v in x.items()}, fractions) for i in range(0, x["T"].size, size)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            parts = list(pool.map(block, jobs))
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        tol, tests = float(q["tolerance"]), {}
        for name in q["tests"]:
            margin = out[name]
            k = int(np.argmin(margin))
            tests[name] = {"definition": q["tests"][name], "violations": int((margin < -tol).sum()), "smallest_margin": float(margin[k]),
                           "at": {a: float(x[a][k]) for a in KEYS} | {"u_lb": float(out["u_lb"][k])}}
            leaky = x["R1"] > 0.0
            k = int(np.flatnonzero(leaky)[np.argmin(margin[leaky])])
            tests[name]["R1_positive"] = {"note": "with R1 = 0 the estimate is u_lb = u_s, which u1 of M0 reaches from above, so the smallest margin there is a rounding level",
                                          "smallest_margin": float(margin[k]), "at": {a: float(x[a][k]) for a in KEYS} | {"u_lb": float(out["u_lb"][k])}}
        late, flushed = x["T"] > 1000.0, x["Phi1"] == 0.0
        result = {"description": "u1 of M0 against the lower estimate u_lb of Eq. (27)", "existing_check": q["existing_check"],
                  "points": int(x["T"].size), "drawn": drawn, "points_T_above_1000": int(late.sum()), "points_Phi1_zero": int(flushed.sum()), "points_R1_zero": int((x["R1"] == 0.0).sum()),
                  "points_P_zero": int((x["P"] == 0.0).sum()), "times_per_point": int(fractions.size), "tolerance": tol, "tests": tests,
                  "smallest_margin_T_above_1000": float(out["pointwise"][late].min()), "smallest_margin_Phi1_zero": float(out["pointwise"][flushed].min()),
                  "ranges": {a: [float(x[a].min()), float(x[a].max())] for a in KEYS} | {"u_lb": [float(out["u_lb"].min()), float(out["u_lb"].max())]}}
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        note(logger, str({k: v for k, v in result.items() if k != "tests"}))
        for name, r in tests.items():
            note(logger, f"{name} {r}")
        note(logger, f"{time.perf_counter() - started:.0f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
