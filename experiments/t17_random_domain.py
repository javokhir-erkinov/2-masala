"""Series 17: criterion (29) at random points with u_s in 0.7 .. 1.

Two sets of points (ranges, seeds and sizes in configs/t17_audit_checks.json); the direction alternates,
so each has half of the points. Where a violation is found, the limit formula of t17_overshoot_limit is
evaluated at the same x = R T, y = Phi1 T. The counts of Table 3 are read from the files of series 14d.

Output: results/json/t17_random_domain.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14d_factorial import COORDINATES, evaluate
from .t17_overshoot_limit import limit_error

LOGS = ("T", "R", "Phi", "R1", "Phi1")


def draw(q: dict[str, Any], points: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(q["seed"]))
    log = lambda k: q[k][0] * (q[k][1] / q[k][0]) ** rng.random(points)  # noqa: E731
    x = {"P": log("Pe_prime") * np.where(np.arange(points) % 2 == 0, 1.0, -1.0)}
    x |= {k: log(k) for k in LOGS}
    x |= {k: q[k][0] + (q[k][1] - q[k][0]) * rng.random(points) for k in ("gamma", "u_s")}
    return x | {"sigma": x["gamma"] + x["u_s"] * (1.0 - x["gamma"])}


def place(x, k: int) -> dict[str, float]:
    return {a: float(x[a][k]) for a in COORDINATES}


def counts(settings, x, size, estimate, level: float) -> list[dict[str, Any]]:
    """Met, undefined, violations and the largest error of both models, also by direction."""
    rows, met = [], estimate < level
    for m, model in enumerate(settings["models"]):
        e = size[m]
        ok = met & np.isfinite(e)
        used = np.where(ok, e, -1.0)
        bad = np.flatnonzero(used >= level)
        k = int(np.argmax(used))
        row = {"model": model, "level": level, "met": int(met.sum()), "undefined": int((met & ~ok).sum()), "defined": int(ok.sum()), "violations": int(bad.size),
               "above_estimate": int((used > np.where(ok, estimate, np.inf)).sum()), "max_abs_eps": float(used[k]), "smallest_margin": level - float(used[k]), "estimate_there": float(estimate[k]), "at": place(x, k)}
        row["by_direction"] = {name: {"met": int((met & s).sum()), "undefined": int((met & ~ok & s).sum()), "violations": int((used[s] >= level).sum()), "max_abs_eps": float(used[s].max())}
                               for name, s in (("downward", x["P"] > 0.0), ("upward", x["P"] < 0.0))}
        row["violating_points"] = [{"at": place(x, int(i)), "abs_eps": float(e[i]), "estimate": float(estimate[i]),
                                    "limit_error": float(limit_error(abs(x["P"][i]), x["u_s"][i], x["R"][i] * x["T"][i], x["Phi1"][i] * x["T"][i], x["gamma"][i] / (1.0 - x["gamma"][i])))} for i in bad]
        rows.append(row)
    return rows


def table_3(settings, quoted) -> list[dict[str, Any]]:
    """Met and undefined counts of D0.7 from the result files of series 14d, beside the quoted table."""
    share, rows = float(settings["share_f"]), []
    factorial = json.loads((JSON_DIR / "t14d_factorial.json").read_text(encoding="utf-8"))
    dense = json.loads((JSON_DIR / "t14d_bracket.json").read_text(encoding="utf-8"))["criteria_on_dense_grids"]
    sources = {"factorial": ("t14d_factorial.json: totals", factorial["totals"]), **{k: (f"t14d_factorial.json: random/{k}", v) for k, v in factorial["random"].items()}, "dense": ("t14d_bracket.json: criteria_on_dense_grids", dense)}
    for name, (key, table) in sources.items():
        for level in settings["random_domain"]["levels"]:
            own = {r["model"]: r for r in table if r["f"] == share and r["level"] == level}
            pair = {m: [own[m]["met"], own[m]["undefined"]] for m in settings["models"]}
            rows.append({"set": name, "source": key, "level": level, "met": pair["M2"][0], "undefined": pair["M2"][1], "defined": pair["M2"][0] - pair["M2"][1], "same_for_M1_and_M2": pair["M1"] == pair["M2"],
                         "audit": quoted[name][f"{level:g}"], "equal": pair["M2"] == quoted[name][f"{level:g}"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 17: random points with u_s in 0.7 .. 1.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t17_audit_checks.json")
    confirm, q, share = load(settings["criterion_config"]), settings["random_domain"], float(settings["share_f"])
    source, hashes = D.settings_of(confirm), D.check_hashes(confirm)
    logger = logger_for("t17_random", args.log_dir / "t17_random_domain.log")
    try:
        index, result = confirm["criterion"]["shares_f"].index(share), {}
        for name, ranges in q["sets"].items():
            x = draw(ranges, int(q["points"]))
            size, estimate = evaluate(confirm, source, x)
            rows = [r for level in q["levels"] for r in counts(settings, x, size, estimate[index], float(level))]
            result[name] = {"points": int(q["points"]), "downward": int((x["P"] > 0.0).sum()), "undefined_points": int((~np.isfinite(size[0])).sum()), "rows": rows}
            note(logger, f"{name}: {time.perf_counter() - started:.0f} s")
        table = table_3(settings, q["audit"]["table_3"])
        save(args.out_dir / "t17_random_domain.json", {"description": "criterion (29), f = 0.7, at random points with u_s in 0.7 .. 1", "hashes": hashes, "sets": result, "table_3": table, "audit": q["audit"]}, settings, started)
        for name, r in result.items():
            for row in r["rows"]:
                note(logger, f"{name} {row}")
        for r in table:
            note(logger, str(r))
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
