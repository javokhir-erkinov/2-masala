"""Series 14a: the aquitard column of the 2D model with the settings of the 20-year base run.

One column (q_L and c1 = 1 constant, mixed lower layer, alpha'_z = 0) is advanced with the exchange
function of the 2D model (aquisalt.reduced.exchange, exponential scheme), the M rule and the time
steps of the base run, and compared with the exact solution (aquisalt.column_exact,
aquisalt.column_background): J+, J- and dm2 at the output times. Relative differences with two
denominators: the exact value itself, and the exact salt that entered from above, integral of J+
(fluxes are multiplied by t first). The worst point of the T6 map is repeated with the settings of T6
and with those of the 2D run. The exact fluxes are controlled with mpmath (de Hoog, 30 digits).

Output: results/json/t14a_column_settings.json. Settings: configs/t14a_column_settings.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import column_background as B
from aquisalt.column_exact import log_c2_exact
from aquisalt.flow import step_plan
from aquisalt.reduced import column_problem, exchange
from aquisalt.transport import initial_sublayer_rule

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t5_reduced_models import model_config


def sublayers_2d(config: dict[str, Any], peclet: float) -> dict[str, Any]:
    """M of the 2D run: the initial rule, then the Peclet term ceil(Pe'/4)."""
    t = config["transport"]
    rule = initial_sublayer_rule(int(t["aquitard"]["M_min"]), t["aquitard"]["M_rule"], "exponential", float(t["t_min_report_days"]),
                                 np.array([float(config["fields"]["bprime_m"])]), np.array([float(t["fields"]["Dprime_star_m2_per_day"])]))
    M = int(rule["M_initial"])
    need = math.ceil(peclet / 4.0)
    return {"M": M * (-(-need // M)) if need > M else M, "rule": rule}


def advance(P: np.ndarray, R: np.ndarray, Phi: np.ndarray, nprime: float, bprime: float, dstar: float, M: int,
            plan: list[tuple[float, float]], outputs: list[float]) -> list[dict[str, np.ndarray]]:
    """Time stepping of the column with the given plan; dimensionless results at the output times."""
    n = P.size
    a = [np.full(n, v) for v in (nprime, bprime, 0.0, dstar)]
    qL, water = P * nprime * dstar / bprime, nprime * bprime / R
    td = bprime**2 / dstar
    outflow = Phi * water / td + np.maximum(qL, 0.0)
    profiles, c2, c1, entered = np.zeros((n, M)), np.zeros(n), np.ones(n), np.zeros(n)
    unit = nprime * dstar / bprime
    result = []
    for dt, end in plan:
        c, fluxes = exchange("M0", qL, *a, M, dt, profiles, "exponential")
        c2 = (water / dt * c2 + c.bottom_c1 * c1 + c.bottom_constant) / (water / dt + outflow - c.bottom_c2)
        profiles = c.a * c1[:, None] + c.b * c2[:, None] + c.g
        top, bottom = fluxes(c1, c2, profiles)
        entered = entered + dt * top
        if end in outputs:
            result.append({"time_day": end, "dt_day": dt, "J_top": top / unit, "J_bottom": bottom / unit, "c2": c2.copy(),
                           "entered": entered / (nprime * bprime)})
    if len(result) != len(outputs):
        raise ValueError("an output time is not the end of a time step")
    return result


def _mp_fluxes(P: float, T: float, R: float, Phi: float) -> tuple[float, float, float]:
    import mpmath as mp

    with mp.workdps(30):
        p, t, r, f = (mp.mpf(v) for v in (P, T, R, Phi))
        out = max(p, mp.mpf(0))

        def parts(s):
            b = mp.sqrt(p * p / 4 + s)
            c2 = b * mp.exp(p / 2) / mp.sinh(b) / s / ((s + f) / r + out - p / 2 + b * mp.coth(b))
            return (b * mp.coth(b) + p / 2) / s - b * mp.exp(-p / 2) / mp.sinh(b) * c2, (s + f + out * r) / r * c2

        inverse = lambda F: float(mp.re(mp.invertlaplace(F, t, method="dehoog")))   # noqa: E731
        return inverse(lambda s: parts(s)[0]), inverse(lambda s: parts(s)[1]), inverse(lambda s: parts(s)[0] / s)


def base_table(settings: dict[str, Any], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    f = config["transport"]["fields"]
    nprime, bprime, dstar = float(f["nprime"]), float(config["fields"]["bprime_m"]), float(f["Dprime_star_m2_per_day"])
    td = bprime**2 / dstar
    cases = list(itertools.product(settings["signs"], settings["Pe_prime"], settings["Phi"]))
    P = np.array([s * p for s, p, _ in cases])
    Phi = np.array([x for _, _, x in cases])
    R = np.full(P.size, float(settings["R"]))
    r_config = nprime * bprime / (float(f["n2"]) * float(f["b2_m"]))
    if abs(r_config / float(settings["R"]) - 1.0) > 1e-12:
        raise ValueError("R differs from the base configuration")
    M = sublayers_2d(config, float(np.abs(P).max()))
    outputs = [float(x) for x in settings["output_days"]]
    # an output day that is not in the base list (730 d) is added; only the steps next to it change
    added = sorted(set(outputs) - {float(x) for x in config["time"]["output_days"]})
    plan = step_plan(config["time"] | {"output_days": sorted({float(x) for x in config["time"]["output_days"]} | set(outputs))})
    run = advance(P, R, Phi, nprime, bprime, dstar, M["M"], plan, outputs)
    rows, control = [], {"J_top": 0.0, "J_bottom": 0.0, "entered": 0.0}
    for out in run:
        T = out["time_day"] / td
        top, bottom, entered = B.top_flux(P, T, R, Phi), B.bottom_flux(P, T, R, Phi), B.entered_salt(P, T, R, Phi)
        ln2 = log_c2_exact("M0", P, T, R, Phi)
        delivered = np.exp(ln2) / R                                             # dm2 in units of n' b' c1
        for k in range(P.size):
            reference = _mp_fluxes(float(P[k]), T, float(R[k]), float(Phi[k]))
            for name, ours, ref in zip(control, (top[k], bottom[k], entered[k]), reference):
                control[name] = max(control[name], abs(ours - ref))
            rows.append({"time_day": out["time_day"], "T": T, "Pe_prime": float(abs(P[k])), "sign": int(np.sign(P[k])), "Phi": float(Phi[k]),
                         "exact": {"J_top": float(top[k]), "J_bottom": float(bottom[k]), "entered": float(entered[k]), "dm2": float(delivered[k]),
                                   "log10_c2": float(ln2[k] / np.log(10.0))},
                         "relative_to_own_value": {"J_top": float(out["J_top"][k] / top[k] - 1.0),
                                                   "J_bottom": float(out["J_bottom"][k] / bottom[k] - 1.0) if abs(bottom[k]) > 1e-12 else None,
                                                   "dm2": float(np.expm1(np.log(out["c2"][k]) - ln2[k]))},
                         "relative_to_entered_salt": {"J_top": float((out["J_top"][k] - top[k]) * T / entered[k]),
                                                      "J_bottom": float((out["J_bottom"][k] - bottom[k]) * T / entered[k]),
                                                      "dm2": float((out["c2"][k] / R[k] - delivered[k]) / entered[k]),
                                                      "entered": float(out["entered"][k] / entered[k] - 1.0)}})
    info = {"M": M["M"], "M_rule": M["rule"], "time_steps": len(plan), "time_steps_of_the_base_run": len(step_plan(config["time"])), "output_days_added": added, "dt_last_day": plan[-1][0], "t_d_years": td / 365.0,
            "exact_flux_control": {"reference": "mpmath de Hoog, 30 digits; largest absolute difference", "points": len(rows), **control}}
    return rows, info


def largest(rows: list[dict[str, Any]], denominator: str, name: str) -> dict[str, Any]:
    use = [r for r in rows if r[denominator][name] is not None]
    w = max(use, key=lambda r: abs(r[denominator][name]))
    return {"value": abs(w[denominator][name]), "signed": w[denominator][name]} | {k: w[k] for k in ("time_day", "T", "Pe_prime", "sign", "Phi")} | {
        "exact": w["exact"][name]}


def t6_point(settings: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    q = settings["T6_point"]
    t6 = json.loads((JSON_DIR / q["T_index_source"]).read_text(encoding="utf-8"))
    aq = load("t6_error_map.json")["aquitard"]
    nodes = np.asarray(t6["t_over_td"], dtype=float)
    k = int(np.argmin(np.abs(np.log(nodes / float(q["T_near"])))))
    T = float(nodes[k])
    nprime, bprime, dstar = float(aq["nprime"]), float(aq["bprime_m"]), float(aq["Dprime_star_m2_per_day"])
    td = bprime**2 / dstar
    P, R, Phi = (np.array([float(v)]) for v in (q["sign"] * q["Pe_prime"], q["R"], q["Phi"]))
    water = nprime * bprime / R
    ln = float(log_c2_exact("M0", P, T, R, Phi)[0])
    substeps, M6 = int(load("t6_error_map.json")["substeps_per_output_interval"]), int(t6["M"]) if "M" in t6 else None
    if M6 is None:
        from aquisalt.reduced import column_sublayers
        M6 = int(column_sublayers(float(np.max(t6["peclet"])), float(nodes[0]))["M_initial"])
    run = column_problem("M0", P * nprime * dstar / bprime, nprime, bprime, dstar, water, Phi * water / td, nodes[: k + 1] * td, substeps, M6)
    c2_t6 = float(run["lower_mass_g_per_m2"][k, 0] / water[0])
    time_config = dict(config["time"]) | {"output_days": [T * td]}
    plan = step_plan(time_config)
    M2 = sublayers_2d(config, float(q["Pe_prime"]))["M"]
    out = advance(P, R, Phi, nprime, bprime, dstar, M2, plan, [plan[-1][1]])[0]
    entered = float(B.entered_salt(P, T, R, Phi)[0])
    rows = []
    for name, M, dt, n, c2 in (("T6", M6, float((nodes[k] - nodes[k - 1]) * td / substeps), 40 + substeps * k, c2_t6),
                               ("2D base run", M2, max(d for d, _ in plan), len(plan), float(out["c2"][0]))):
        rows.append({"settings": name, "M": M, "dt_day": dt, "dt_over_t_d": dt / td, "time_steps": n, "cell_peclet": float(abs(P[0]) / M), "c2": c2,
                     "relative_error_of_dm2": float(np.expm1(np.log(c2) - ln)),
                     "error_over_entered_salt": float((c2 - np.exp(ln)) / R[0] / entered)})
    return {"Pe_prime": float(q["Pe_prime"]), "sign": int(q["sign"]), "R": float(R[0]), "Phi": float(Phi[0]), "T": T, "time_day": T * td,
            "exact_c2": float(np.exp(ln)), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14a: the 2D aquitard column against the exact solution.")
    parser.add_argument("--config", default="t14a_column_settings.json")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14a_column_settings.log")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    logger = logger_for("t14a_column", args.log)
    try:
        config = model_config(load(settings["base_salt_config"]))
        rows, info = base_table(settings, config)
        names = {"relative_to_own_value": ("J_top", "J_bottom", "dm2"), "relative_to_entered_salt": ("J_top", "J_bottom", "dm2", "entered")}
        worst = {d: {n: largest(rows, d, n) for n in v} for d, v in names.items()}
        limit = float(settings["limit"])
        main_denominator = worst["relative_to_entered_salt"]
        result = {"description": settings["description"], "denominators": settings["denominators"], "settings_of_the_2D_run": info,
                  "largest": worst, "limit": limit,
                  "within_limit": bool(max(main_denominator["J_top"]["value"], main_denominator["dm2"]["value"]) <= limit),
                  "T6_point": t6_point(settings, config), "rows": rows}
        for d, v in worst.items():
            note(logger, f"{d}: " + ", ".join(f"{n} {100 * x['value']:.4f} % (Pe' {x['Pe_prime']:g}, sign {x['sign']}, {x['time_day']:g} d)" for n, x in v.items()))
        note(logger, f"T6 point: " + ", ".join(f"{r['settings']} M {r['M']} dt {r['dt_day']:.3g} d: {100 * r['relative_error_of_dm2']:.2f} %" for r in result["T6_point"]["rows"]))
        save(args.out_dir / "t14a_column_settings.json", result, settings, started)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
