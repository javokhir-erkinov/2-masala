"""Series 17: error of M2 for a constant source without leakage.

Constant source c1 = c1(0) means R1 = Phi1 = 0 in the two-reservoir solution. Eq. (20) is
aquisalt.asymptotics.storage_error; it is compared, not used for the errors.

Output: results/json/t17_storage_table.json.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from aquisalt.asymptotics import storage_error

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace


def errors(settings, T, R, Phi) -> dict[str, np.ndarray]:
    T, R, Phi = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (T, R, Phi)))
    x = {"P": 0.0, "T": T, "R": R, "Phi": Phi, "R1": 0.0, "Phi1": 0.0, "gamma": 0.0, "sigma": 1.0}
    return C.direct_errors(settings, x)[1]


def supremum(settings, q, tau: float) -> dict[str, float]:
    """Largest |error of M2| over R and Phi at one time."""
    s = q["supremum"]
    R, Phi = logspace(s["R"]), np.concatenate(([0.0], logspace(s["Phi"])))
    field = np.abs(errors(settings, tau, R[:, None], Phi[None, :])["M2"])
    defined = np.where(np.isfinite(field), field, -1.0)
    i, j = np.unravel_index(int(np.argmax(defined)), field.shape)
    low, high = np.log(R[max(i - 1, 0)]), np.log(R[min(i + 1, R.size - 1)])
    found = minimize_scalar(lambda z: -abs(float(errors(settings, tau, np.exp(z), Phi[j])["M2"])), bounds=(low, high), method="bounded", options={"xatol": s["xatol"]})
    value, at = (-found.fun, np.exp(found.x)) if -found.fun >= field[i, j] else (field[i, j], R[i])
    return {"tau": tau, "supremum": float(value), "R": float(at), "Phi": float(Phi[j]), "undefined_nodes": int((~np.isfinite(field)).sum()), "eq_20_there": float(storage_error(tau, at, Phi[j]))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 17: storage error for a constant source.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t17_audit_checks.json")
    q, tau = settings["storage_table"], np.asarray(settings["storage_table"]["tau"], float)
    logger = logger_for("t17_storage", args.log_dir / "t17_storage_table.log")
    try:
        rows, audit = [], []
        for (R, Phi), quoted, digits in zip(q["R_Phi"], q["audit"]["error_percent"], q["audit"]["digits"]):
            e = errors(settings, tau, R, Phi)
            rows.append({"R": R, "Phi": Phi, "tau": tau, "M1": e["M1"], "M2": e["M2"], "eq_20": storage_error(tau, R, Phi), "storage_0.31_over_tau": 0.31 / tau})
            audit += [{"item": f"M2, R {R:g}, Phi {Phi:g}, tau {t:g}", "computed_percent": 100.0 * float(v), "audit_percent": a, "digits": d, "equal": round(100.0 * float(v), d) == a}
                      for t, v, a, d in zip(tau, e["M2"], quoted, digits)]
        worst = [supremum(settings, q, float(t)) for t in tau]
        level = float(q["level"])
        crossing = float(brentq(lambda t: supremum(settings, q, t)["supremum"] - level, *q["crossing_between"], xtol=1e-10))
        audit.append({"item": "time at which the supremum falls below 5 %", "computed": crossing, "audit": q["audit"]["crossing_tau"], "digits": 1, "equal": round(crossing, 1) == q["audit"]["crossing_tau"]})
        result = {"description": "error of M2 for a constant source and P = 0", "table": rows, "supremum": worst, "supremum_below_level": {"level": level, "tau": crossing, **{k: v for k, v in supremum(settings, q, crossing).items() if k != "tau"}}, "audit": audit}
        save(args.out_dir / "t17_storage_table.json", result, settings, started)
        for r in [*rows, *worst, result["supremum_below_level"], *audit]:
            note(logger, str(r))
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
