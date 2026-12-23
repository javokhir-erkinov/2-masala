"""Series 20: inflow at the background (u_s = 0) with R1 = 0.

Calls t19_growth_cases.rows_of (exact two-reservoir solution, flag defined = u2 of M0 >= 0.01, slowest
decay rates of M0 and M2) for P = 0, gamma = 0, R1 = 0. If the rate scan fails at R1 = 0 the error is
written and the values are computed the same way without the rates. The closed form quoted in the check for
the constant limit is evaluated beside the values as a check only.

Output: results/json/t20_constant_limit.json. Settings: configs/t20_audit_v09.json, configs/t19_audit_v08.json.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t19_growth_cases import rows_of


def closed_form(R: float, Phi: float, Phi1: float) -> float:
    """eps_inf quoted in the check (P = 0, gamma = 0, R1 = 0); meaningful only where the source decays more slowly."""
    s = math.sqrt(Phi1)
    g1, g2 = s / math.sin(s), s / math.tan(s)
    return (Phi + R * g2 - Phi1) / (g1 * (Phi + R - Phi1)) - 1.0


def values_only(t19: dict[str, Any], case: dict[str, Any], R: float, Phi: float) -> list[dict[str, Any]]:
    tau = np.asarray(case["tau"], float)
    a = {"P": 0.0, "R": R, "Phi": Phi, "R1": 0.0, "Phi1": float(case["Phi1"])}
    free = {"undefined_fraction": -np.inf, "models": t19["models"]}
    base, eps = C.direct_errors(free, {**{k: np.full(tau.size, v) for k, v in a.items()}, "T": tau, "gamma": 0.0, "sigma": 0.0})
    limit = float(t19["undefined_fraction"])
    return [{"tau": float(t), "u2_M0": float(base[k]), "defined": bool(base[k] >= limit), **{m: float(eps[m][k]) for m in t19["models"]}}
            for k, t in enumerate(tau)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 20: u_s = 0 with R1 = 0.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t20_audit_v09.json")
    q, t19 = settings["constant_limit"], load("t19_audit_v08.json")
    base_settings = {"growth_cases": {"rate_scan": t19["growth_cases"]["rate_scan"], "brent_xtol": t19["growth_cases"]["brent_xtol"]},
                     "models": t19["models"], "undefined_fraction": t19["undefined_fraction"]}
    logger = logger_for("t20_constant", args.log_dir / f"{q['output']}.log")
    try:
        common = q["common"]
        result: dict[str, Any] = {"description": "u_s = 0, P = 0, gamma = 0, R1 = 0", "function": q["function"], "cases": {}}
        for name, c in q["cases"].items():
            tau = sorted({*map(float, c["tau"]), *map(float, q["late_tau_for_limit"])})
            case = {"gamma": common["gamma"], "u_s": common["u_s"], "R1": common["R1"], "Phi1": c["Phi1"], "tau": tau}
            R, Phi = float(c["R"]), float(c["Phi"])
            entry: dict[str, Any] = {"asked_tau": c["tau"], "expected_M2_percent": c["expected_M2_percent"]}
            try:
                row = rows_of(base_settings, case, float(common["P"]), R, Phi)
                entry |= {"parameters": row["parameters"], "values": row["values"], "rates": row["rates"], "rate_error": None}
            except Exception as error:  # noqa: BLE001 - written into the result, values computed without the rates
                entry |= {"parameters": case | {"R": R, "Phi": Phi}, "values": values_only(t19, case, R, Phi), "rates": None,
                          "rate_error": f"{type(error).__name__}: {error}"}
            entry["closed_form_check_percent"] = 100.0 * closed_form(R, Phi, float(c["Phi1"]))
            entry["M2_percent"] = {f"{v['tau']:g}": 100.0 * v["M2"] for v in entry["values"]}
            result["cases"][name] = entry
            note(logger, f"{name}: {entry['M2_percent']} rates {entry['rates']} closed form {entry['closed_form_check_percent']:.4f} error {entry['rate_error']}")
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
