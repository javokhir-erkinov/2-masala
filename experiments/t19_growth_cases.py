"""Series 19: sign and limit of the error while the source declines.

Exact two-reservoir solution (t14c_criteria.direct_errors) with the threshold switched off; every value
carries the flag defined = (u2 of M0 >= 0.01). Slowest decay rates as in t17_growth_sign; steady error
of Eq. (25) from aquisalt.column_two_reservoir.steady_error_two_reservoir. Cases: configs/t19_audit_v08.json.

Output: results/json/t19_growth_cases.json.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import column_two_reservoir as W

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t17_growth_sign import quadratic_rate, scanned_rate


def rows_of(settings: dict[str, Any], case: dict[str, Any], P: float, R: float, Phi: float) -> dict[str, Any]:
    q, models = settings["growth_cases"], settings["models"]
    gamma, u_s = float(case["gamma"]), float(case["u_s"])
    sigma = gamma + u_s * (1.0 - gamma)
    tau = np.asarray(case["tau"], float)
    a = {"P": P, "R": R, "Phi": Phi, "R1": float(case["R1"]), "Phi1": float(case["Phi1"])}
    free = {"undefined_fraction": -np.inf, "models": models}
    base, eps = C.direct_errors(free, {**{k: np.full(tau.size, v) for k, v in a.items()}, "T": tau, "gamma": gamma, "sigma": sigma})
    limit = float(settings["undefined_fraction"])
    values = [{"tau": float(t), "u2_M0": float(base[k]), "defined": bool(base[k] >= limit), **{m: float(eps[m][k]) for m in models}} for k, t in enumerate(tau)]
    v = (P, R, Phi, a["R1"], a["Phi1"])
    rate_settings = {"rate_scan": q["rate_scan"], "brent_xtol": q["brent_xtol"]}
    rates = {"M0": scanned_rate(rate_settings, "M0", *v), "M1": scanned_rate(rate_settings, "M1", *v), "M2": quadratic_rate(*v)}
    rates["M2_minus_M0"] = rates["M2"] - rates["M0"]
    steady = float(W.steady_error_two_reservoir(P, R, Phi, a["R1"], a["Phi1"], gamma, u_s)) if u_s > 0.0 else None
    return {"parameters": a | {"gamma": gamma, "u_s": u_s, "sigma": sigma}, "values": values, "rates": rates, "steady_error_eq25": steady}


def compared(rows: list[dict[str, Any]], quoted: list[float]) -> list[dict[str, Any]]:
    out = []
    for r, v in zip(rows, quoted):
        text = f"{v:g}"
        digits = len(text.split(".")[1]) if "." in text else 0
        computed = 100.0 * r["M2"]
        out.append({"tau": r["tau"], "computed_percent": computed, "audit_percent": v, "digits": digits, "equal": round(computed, digits) == round(v, digits), "defined": r["defined"]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 19: signed error for a declining source.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t19_audit_v08.json")
    q = settings["growth_cases"]
    logger = logger_for("t19_growth", args.log_dir / f"{q['output']}.log")
    try:
        result: dict[str, Any] = {"description": "signed error of M1 and M2 while the source declines", "method": q["method"], "cases": {}}
        for name, case in q["cases"].items():
            variants = [("given", float(case["R"]), float(case["Phi"]))]
            if "alternative" in case:
                variants.append(("alternative", float(case["alternative"]["R"]), float(case["alternative"]["Phi"])))
            entry = {}
            for label, R, Phi in variants:
                by_P = {}
                for P in case["P"]:
                    row = rows_of(settings, case, float(P), R, Phi)
                    row["audit"] = compared(row["values"], case["audit_M2_percent"][f"{float(P):g}" if f"{float(P):g}" in case["audit_M2_percent"] else f"{float(P)}"])
                    by_P[f"P={float(P):g}"] = row
                entry[label] = by_P
            result["cases"][name] = entry
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        for name, entry in result["cases"].items():
            for label, by_P in entry.items():
                for key, row in by_P.items():
                    note(logger, f"{name} {label} {key} rates {row['rates']} steady {row['steady_error_eq25']}")
                    for v, a in zip(row["values"], row["audit"]):
                        note(logger, f"   tau {v['tau']:g} u2 {v['u2_M0']:.3e} defined {v['defined']} M1 {100 * v['M1']:.4f}% M2 {100 * v['M2']:.4f}% quoted {a['audit_percent']} equal {a['equal']}")
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
