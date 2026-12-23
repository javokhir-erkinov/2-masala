"""Series 17: errors around the first violation for u_s > 1.

The point of the task (rounded) and the grid node stored in t14d_bracket.json are both computed. The
estimate of Eq. (29) is taken without the condition u_s <= 1, as in that file. The table by gamma is
read from the file.

Output: results/json/t17_first_violation.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import t14c_criteria as C
from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def sweep(settings, confirm, source, point: dict[str, float], u_s, level: float) -> list[dict[str, Any]]:
    """Errors of M1 and M2 and the estimate at one point for several u_s."""
    u = np.asarray(u_s, float)
    x = {k: np.full(u.size, float(point[k])) for k in ("P", "T", "R", "Phi", "R1", "Phi1", "gamma")}
    x["sigma"] = x["gamma"] + u * (1.0 - x["gamma"])
    base, eps = C.direct_errors(settings, x)
    estimate = D.df_estimates(confirm, source, *(x[k] for k in ("P", "T", "R1", "Phi1", "gamma", "sigma")), domain=False)[float(settings["share_f"])]
    return [{"u_s": float(v), "u2_M0": float(base[k]), "estimate": float(estimate[k]), **{m: float(eps[m][k]) for m in settings["models"]},
             "violated": {m: bool(estimate[k] < level <= abs(eps[m][k])) for m in settings["models"]}} for k, v in enumerate(u)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 17: first violation for u_s > 1.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t17_audit_checks.json")
    confirm, q = load(settings["criterion_config"]), settings["first_violation"]
    source, hashes, level = D.settings_of(confirm), D.check_hashes(confirm), float(q["level"])
    logger = logger_for("t17_first_violation", args.log_dir / "t17_first_violation.log")
    try:
        rows = [r for r in json.loads((JSON_DIR / "t14d_bracket.json").read_text(encoding="utf-8"))["near_u_s_1"]["rows"] if r["f"] == settings["share_f"]]
        stored = next(r["grid"] for r in rows if r["model"] == "M2" and r["level"] == level)
        node = stored["first_violation"]
        own = {"rounded_point": sweep(settings, confirm, source, q["point"], q["u_s"], level), "grid_node": sweep(settings, confirm, source, node, q["u_s"], level)}
        by_us = {r["u_s"]: r for r in own["grid_node"]}
        agreement = {"first_violation": {"u_s": node["u_s"], "stored": node["abs_eps"], "computed": by_us[node["u_s"]]["M2"], "difference": by_us[node["u_s"]]["M2"] - node["abs_eps"]},
                     "largest_up_to_1.3": {"u_s": 1.3, "stored": stored["max_abs_eps"], "computed": by_us[1.3]["M2"], "difference": by_us[1.3]["M2"] - stored["max_abs_eps"]}}
        by_gamma = [{"model": r["model"], "level": r["level"], **{f"{g['gamma']:g}": {k: g[k] for k in ("first_violated_u_s", "max_abs_eps")} for g in r["grid"]["by_gamma"]}} for r in rows]
        audit = [{"item": f"M2, u_s {u}, {name}", "computed_percent": 100.0 * next(r["M2"] for r in table if r["u_s"] == float(u)), "audit_percent": v, "digits": 3} for name, table in own.items() for u, v in q["audit"]["M2_percent"].items()]
        for r in audit:
            r["equal"] = round(r["computed_percent"], 3) == r["audit_percent"]
        result = {"description": "errors around the first violation for u_s > 1", "hashes": hashes, "points": {"rounded_point": q["point"], "grid_node": node}, "sweep": own, "agreement_with_t14d_bracket": agreement,
                  "by_gamma_from_t14d_bracket": by_gamma, "audit": audit}
        save(args.out_dir / "t17_first_violation.json", result, settings, started)
        for r in [*own["rounded_point"], *own["grid_node"], agreement, *by_gamma, *audit]:
            note(logger, str(r))
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
