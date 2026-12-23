"""Series 17: sign of the growing error and the slowest decay rates.

Case of Fig. 3 with the inflow at the background concentration (t14c_bracket.growth, t14c_growth.npz).
The rates are the roots of the determinant (B2) at s = -rate, for M2 the smaller root of its quadratic.
At late time u2 is far below the rounding of a direct inversion; there U2(s - rate) is inverted, which
gives u2 e^(rate tau). Both models use the same shift, so their ratio is not changed.

Output: results/json/t17_growth_sign.json.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq

from aquisalt import column_two_reservoir as W
from aquisalt.column_background import _talbot_sum

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def determinant(model: str, rate, P, R, Phi, R1, Phi1) -> np.ndarray:
    """D(s) of Eq. (B2) at s = -rate (real there)."""
    s = -np.asarray(rate, dtype=complex)
    H1, _, _, G2, product = W.face_coefficients(model, s, P)
    e1, e2, _, _ = W._system(model, P, R, Phi, R1, Phi1, 0.0, 0.0)
    return np.real((s + e1) * (s + e2) + (s + e1) * R * G2 + (s + e2) * R1 * H1 + R1 * R * product)


def quadratic_rate(P, R, Phi, R1, Phi1) -> float:
    """Smaller root of (e1 - z)(e2 - z) + (e1 - z) R + (e2 - z) R1 = 0 (M2), without subtraction."""
    e1, e2, _, _ = W._system("M2", P, R, Phi, R1, Phi1, 0.0, 0.0)
    a, b = e1 + R1, e2 + R
    larger = 0.5 * (a + b) + np.sqrt(0.25 * (a - b) ** 2 + R1 * R)
    return float((e1 * e2 + e1 * R + e2 * R1) / larger)


def scanned_rate(q, model: str, P, R, Phi, R1, Phi1) -> float:
    """Smallest zero of the determinant between 0 and the first pole of the coefficients of M0."""
    edge = np.pi**2 + 0.25 * P * P
    z = np.linspace(0.0, edge, int(q["rate_scan"]["points"]) + 1)[1:-1]
    values = determinant(model, z, P, R, Phi, R1, Phi1)
    k = int(np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0])
    return float(brentq(lambda v: float(determinant(model, v, P, R, Phi, R1, Phi1)), z[k], z[k + 1], xtol=q["brent_xtol"], rtol=1e-15))


def shifted(model: str, shift: float, tau, a: dict[str, float], gamma: float, sigma: float) -> np.ndarray:
    """u2 e^(shift tau): Talbot inversion of U2(s - shift)."""
    tau = np.asarray(tau, dtype=float)
    _, arrays = W._prepare(a["P"], tau, a["R"], a["Phi"], a["R1"], a["Phi1"], gamma, sigma)
    P, T, rest = arrays[0], arrays[1], arrays[2:]
    return _talbot_sum(lambda s: W.transforms(model, s - shift, P, *rest)[1], T)


def rates(q) -> list[dict[str, Any]]:
    rows = []
    for c in q["combinations"]:
        v = (c["P"], c["R"], c["Phi"], c["R1"], c["Phi1"])
        row = dict(c) | {"M0": scanned_rate(q, "M0", *v), "M1": scanned_rate(q, "M1", *v), "M2": quadratic_rate(*v), "M2_scan": scanned_rate(q, "M2", *v)}
        e1, e2, _, _ = W._system("M2", *v, 0.0, 0.0)
        row |= {"M2_minus_M0": row["M2"] - row["M0"], "source_rate_e1": float(e1), "receiver_rate_e2_plus_R": float(e2 + c["R"]), "slower_balance": "source" if e1 < e2 + c["R"] else "receiver"}
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 17: signed error and decay rates.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t17_audit_checks.json")
    q, models = settings["growth"], settings["models"]
    case = load(q["source_config"])["bracket"]["unbounded_growth"]
    logger = logger_for("t17_growth", args.log_dir / "t17_growth_sign.log")
    try:
        a = {"P": float(case["Pe_prime"]), "R": case["R"], "Phi": case["Phi"], "R1": case["R1"], "Phi1": case["Phi1"]}
        gamma, u_s = float(case["gamma"]), float(q["u_s"])
        sigma = gamma + u_s * (1.0 - gamma)
        table = rates(q)
        own = next(r for r in table if all(r[k] == a[k] for k in a))
        free = {"undefined_fraction": -np.inf, "models": models}                                          # threshold switched off
        tau = np.asarray(q["tau"], float)
        base, eps = C.direct_errors(free, {**{k: np.full(tau.size, a[k]) for k in a}, "T": tau, "gamma": gamma, "sigma": sigma})
        limit = float(load(q["source_config"])["undefined_fraction"])
        scaled = {m: shifted(m, own["M0"], tau, a, gamma, sigma) for m in ("M0", *models)}
        early = [{"tau": float(t), "u2_M0": float(base[k]), "defined_with_threshold": bool(base[k] >= limit), **{m: float(eps[m][k]) for m in models},
                  "by_shifted_inversion": {m: float(scaled[m][k] / scaled["M0"][k] - 1.0) for m in models}} for k, t in enumerate(tau)]
        late_tau = np.asarray(q["tau_late"], float)
        late = {m: shifted(m, own["M0"], late_tau, a, gamma, sigma) for m in ("M0", "M2")}
        ratio, difference = late["M2"] / late["M0"], own["M2"] - own["M0"]
        amplitude = ratio * np.exp(difference * late_tau)
        late_rows = [{"tau": float(t), "ratio_M2_M0": float(ratio[k]), "error_M2": float(ratio[k] - 1.0), "amplitude": float(amplitude[k]),
                      "rate_difference_from_ratio": float(-np.log(ratio[k] / ratio[k - 1]) / (t - late_tau[k - 1])) if k else None} for k, t in enumerate(late_tau)]
        stored = np.load(JSON_DIR / "t14c_growth.npz")
        n = int(np.flatnonzero(stored["u_s"] == u_s)[0])
        ok = stored[f"u2_M0_{n}"] >= limit
        last = int(np.flatnonzero(ok)[-1])
        figure = {"file": str(Path("results") / "json" / "t14c_growth.npz"), "made_by": "experiments/t14c_bracket.py, function growth", "read_by": ["experiments/fig03_growth.py"],
                  "key": f"eps_M2_{n}", "first": {"tau": float(stored["T"][0]), "eps_M2": float(stored[f"eps_M2_{n}"][0])}, "last_defined": {"tau": float(stored["T"][last]), "eps_M2": float(stored[f"eps_M2_{n}"][last])}}
        quoted = q["audit"]
        audit = [{"item": f"signed error of M2, tau {r['tau']:g}", "computed_percent": 100.0 * r["M2"], "audit_percent": v, "digits": 1 if abs(v) > 10.0 else 2, "equal": round(100.0 * r["M2"], 1 if abs(v) > 10.0 else 2) == v}
                 for r, v in zip(early, quoted["error_percent"])]
        audit += [{"item": f"slowest rate of {m}", "computed": own[m], "audit": v, "digits": 6, "equal": round(own[m], 6) == v} for m, v in quoted["rate"].items()]
        audit += [{"item": f"Fig. 3, modulus, tau {t}", "computed_percent": 100.0 * abs(r["eps_M2"]), "audit_percent": v, "digits": 3, "equal": round(100.0 * abs(r["eps_M2"]), 3) == v, "sign": "negative" if r["eps_M2"] < 0 else "positive"}
                  for (t, v), r in zip(quoted["fig4_percent"].items(), (figure["first"], figure["last_defined"]))]
        result = {"description": "signed error of M1 and M2 and the slowest decay rates", "case": a | {"gamma": gamma, "u_s": u_s}, "signed_error": early, "late": late_rows,
                  "rates": table, "figure_4": figure, "audit": audit}
        save(args.out_dir / "t17_growth_sign.json", result, settings, started)
        for key in ("signed_error", "late", "rates", "audit"):
            for r in result[key]:
                note(logger, f"{key} {r}")
        note(logger, f"figure_4 {figure}")
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
