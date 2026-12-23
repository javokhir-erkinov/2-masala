"""Series 14a: the constant A and the rows of the rule table on dense grids (gamma = 0).

4.1  S_exact(T) = sup over R, Phi of |eps_M2| against M0 at very small Pe'; T S_exact(T) beside A.
4.2  grid on which the rows were tested in series 14, and every row again on a dense R x Phi x T grid.

Output: results/json/t14a_constants.json. Settings: configs/t14a_constants.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import asymptotics as A

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import errors, logspace, where_max


def supremum(settings: dict[str, Any]) -> dict[str, Any]:
    q, floor = settings["supremum"], float(settings["undefined_fraction"])
    R, Phi = logspace(q["R"]), np.asarray(q["Phi"], dtype=float)
    r, f = R[:, None], Phi[None, :]
    const, t_min = float(settings["A"]), float(settings["T_min"])
    out: dict[str, Any] = {}
    for P in q["P"]:
        rows = []
        for T in q["T"]:
            ln0, e = errors(P, float(T), r, f, ("M2",))
            e = np.where(ln0 >= np.log(floor), np.abs(e["M2"]), np.nan)
            w = where_max(e, {"R": R, "Phi": Phi})
            w4 = where_max(A.storage_error(float(T), r, f), {"R": R, "Phi": Phi})
            rows.append({"T": float(T), "S_exact": w["value"], "T_S_exact": float(T) * w["value"], "R": w["R"], "Phi": w["Phi"],
                         "S_F4": w4["value"], "T_S_F4": float(T) * w4["value"], "exact_minus_F4_pp": 100.0 * (w["value"] - w4["value"])})
        late = [x for x in rows if x["T"] >= t_min]
        top = max(late, key=lambda x: x["T_S_exact"])
        out[f"P={P:g}"] = {"rows": rows, "max_T_S_exact": top["T_S_exact"], "at_T": top["T"], "A": const, "above_A": bool(top["T_S_exact"] > const),
                           "max_T_S_exact_T_5_to_20": max(x["T_S_exact"] for x in late if x["T"] <= 20.0)}
    return out


def table(settings: dict[str, Any]) -> dict[str, Any]:
    q, floor = settings["table"], float(settings["undefined_fraction"])
    old = json.loads((JSON_DIR / q["source"]).read_text(encoding="utf-8"))
    previous = old["settings"] if "settings" in old else load("t14_formula_map.json")
    d, g = previous["rules"]["dense_search"], previous["grid"]
    tested = {"R": f"{d['R_points']} log nodes {g['R'][0]:g} to {g['R'][-1]:g} and the {len(g['R'])} grid nodes",
              "Phi": f"0, {d['Phi_points']} log nodes {g['Phi'][1]:g} to {g['Phi'][-1]:g} and the {len(g['Phi'])} grid nodes",
              "Pe_prime": "the limit of the row and the dense-search values below it: " + ", ".join(f"{p:g}" for p in d["Pe_prime"]),
              "T": f"the limit of the row and the later nodes of the map to {g['T_extension']['max']:g}", "source": "t14_formula_map.py, rules"}
    R, Phi = logspace(q["R"]), logspace(q["Phi"])
    sg = np.array([1.0, -1.0])
    rows = []
    for level in ("0.05", "0.01"):
        for pe, t0 in q[level]:
            T = np.geomspace(t0, float(q["T_max"]), int(q["T_points"]))
            best = None
            above = defined = 0
            for s in sg:
                for t in T:
                    ln0, e = errors(s * pe, float(t), R[:, None], Phi[None, :], ("M2",))
                    ok = ln0 >= np.log(floor)
                    e = np.where(ok, np.abs(e["M2"]), np.nan)
                    w = where_max(e, {"R": R, "Phi": Phi}) | {"T": float(t), "sign": int(s)}
                    above, defined = above + int((e >= float(level)).sum()), defined + int(ok.sum())
                    if best is None or w["value"] > best["value"]:
                        best = w
            before = [x for x in old["rules"]["table"] if x["model"] == "M2" and x["range"] == "all" and x["Pe_max"] == pe and x["T_min"] == t0 and x["level"] == float(level)]
            rows.append({"level": float(level), "Pe_prime": pe, "T_min": t0, "max_error": best, "nodes_at_or_above_level": above, "defined_nodes": defined,
                         "holds": above == 0, "max_error_series_14": before[0]["max_error"] if before else None})
    return {"tested_in_series_14": tested, "dense_grid": {"R": R.size, "Phi": Phi.size, "T": int(q["T_points"]), "directions": 2}, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14a: constant of the criterion and rule table.")
    parser.add_argument("--config", default="t14a_constants.json")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14a_constants.log")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    logger = logger_for("t14a_constants", args.log)
    try:
        result = {"description": settings["description"], "supremum": supremum(settings)}
        for k, v in result["supremum"].items():
            note(logger, f"{k}: max T S = {v['max_T_S_exact']:.4f} at T = {v['at_T']:g}")
        result["table"] = table(settings)
        for x in result["table"]["rows"]:
            note(logger, f"Pe' = {x['Pe_prime']:g}, T >= {x['T_min']:g}: {100 * x['max_error']['value']:.3f} %, holds {x['holds']}")
        save(args.out_dir / "t14a_constants.json", result, settings, started)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
