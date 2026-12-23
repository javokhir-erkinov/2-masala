"""Series 19: the limit formulas with the background term at the search points.

Limit R -> 0 at fixed x = R tau and y = Phi1 tau, R1 = 0, Phi = 0, upward leakage. The formulas are those
of t17_overshoot_limit (called, not written again):

    u2(M2) = (u_s + Pe' g)(1 - e^-x) + (1 - u_s) x (e^-y - e^-x)/(x - y),            g = gamma/(1 - gamma)
    u2(M0) = e^-Pe' [u_s (1 - e^-bx) + (1 - u_s) bx (e^-y - e^-bx)/(bx - y)],      b = B(-Pe') = Pe'/(1 - e^-Pe')

Points: t14d_excess.json, search_both_models, f = 0.7. Output: results/json/t19_limit_background.json.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq

from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t17_overshoot_limit import limit_concentrations, limit_error, maximum


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 19: limit formulas with the background term.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t19_audit_v08.json")
    q, share = settings["limit_background"], float(settings["share_f"])
    confirm = load(settings["criterion_config"])
    source, hashes = D.settings_of(confirm), D.check_hashes(confirm)
    grid = load("t17_audit_checks.json")["overshoot_limit"]
    logger = logger_for("t19_limit", args.log_dir / f"{q['output']}.log")
    try:
        excess = json.loads((JSON_DIR / "t14d_excess.json").read_text(encoding="utf-8"))
        points = []
        for r in excess["search_both_models"]:
            if r["f"] != share:
                continue
            a = r["at"]
            Pe, g = -a["P"], a["gamma"] / (1.0 - a["gamma"])
            x, y = a["R"] * a["T"], a["Phi1"] * a["T"]
            with_g = float(limit_error(Pe, a["u_s"], x, y, g))
            without_g = float(limit_error(Pe, a["u_s"], x, y, 0.0))
            m2, m0 = (float(v) for v in limit_concentrations(Pe, a["u_s"], x, y, g))
            points.append({"model": r["model"], "level": r["level"], "exact_error": r["largest_error_found"], "at": a, "Pe_prime": Pe, "g": g, "x": x, "y": y,
                           "u2_M2_limit": m2, "u2_M0_limit": m0, "background_term_in_u2_M2": Pe * g * float(-np.expm1(-x)),
                           "limit_error_with_background": with_g, "limit_error_without_background": without_g,
                           "difference_exact_minus_limit": r["largest_error_found"] - with_g})
        tau, u_s = float(q["tau_for_storage_term"]), float(q["u_s_ratio"])
        storage = float(source["criterion"]["A_storage"]) / tau
        level_rows = []
        for level in q["levels"]:
            plain = float(np.log1p(level))
            reduced = float(np.log1p(level - storage))
            by_estimate = float(brentq(lambda P: float(D.df_estimates(confirm, source, -P, tau, 0.0, 0.0, 0.0, u_s)[share]) - level, 1e-8, 0.2, xtol=1e-16))
            m_plain, m_reduced = maximum(grid, plain, u_s), maximum(grid, reduced, u_s)
            level_rows.append({"level": level, "storage_term_0.31_over_tau": storage, "Pe_prime_plain_ln_1_plus_level": plain, "Pe_prime_with_storage_term": reduced,
                               "Pe_prime_where_estimate_of_eq29_equals_level": by_estimate, "maximum_plain": m_plain, "maximum_with_storage_term": m_reduced,
                               "overshoot_over_level_plain": m_plain["max_error"] / level, "overshoot_over_level_with_storage_term": m_reduced["max_error"] / level})
        stored = json.loads((JSON_DIR / "t17_overshoot_limit.json").read_text(encoding="utf-8"))["limit_maximum"]
        ratio = [{"level": r["level"], "u_s": r["u_s"], "max_error": r["max_error"], "max_over_level": r["max_error"] / r["level"]} for r in stored if r["u_s"] == u_s]
        code = {"limit_concentrations": inspect.getsource(limit_concentrations), "source_file": "experiments/t17_overshoot_limit.py"}
        audit = [{"item": f"limit error at the search point, level {p['level']}, {p['model']}", "computed_percent": 100.0 * p["limit_error_with_background"],
                  "audit_percent": q["audit_percent"][f"{p['level']:g}"], "equal": round(100.0 * p["limit_error_with_background"], 4 if p["level"] < 0.05 else 3) == q["audit_percent"][f"{p['level']:g}"]} for p in points]
        result = {"description": "limit formulas with the background term at the points of the targeted search", "hashes": hashes, "formula_code": code,
                  "formula_text": {"M2": "u2 = (u_s + Pe' g)(1 - e^-x) + (1 - u_s) x (e^-y - e^-x)/(x - y)", "M0": "u2 = e^-Pe' [u_s (1 - e^-bx) + (1 - u_s) bx (e^-y - e^-bx)/(bx - y)], b = B(-Pe') = Pe'/(1 - e^-Pe')",
                                   "g": "gamma/(1 - gamma)", "x": "R tau", "y": "Phi1 tau"},
                  "points": points, "levels": level_rows, "ratio_to_level_u_s_0.7": ratio, "audit": audit}
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        for key in ("points", "levels", "ratio_to_level_u_s_0.7", "audit"):
            for r in result[key]:
                note(logger, f"{key} {r}")
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
