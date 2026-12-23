"""T15a: horizontal dispersion and horizontal flow in the aquitard.

aquisalt has neither (1D vertical aquitard columns). MODFLOW 6 (T10 set-up, N_a layers) is
run with the aquitard horizontal longitudinal dispersivity alpha_h = 0, 1, 10 m and
K_h / K_v = 1, 10, 100 (all nine pairs). Compared at 1, 5, 20 years: J- (aquitard ->
lower horizon, domain and central sums) and salt in the lower horizon, against aquisalt
(M = N_a) and against MF6 with alpha_h = 0, K_h / K_v = 1 (the effect alone).
Qualitative comparison with Rezaei, Zare, Zhan (2016) is written in the report.

Output: results/json/t15a_aquitard_horizontal.json, results/log/t15a_aquitard_horizontal.log.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from ._scenario import central_mask
from .t10_mf6 import model_config, mf6_version, rel, run_mf6, run_ours


def totals(out: dict[str, Any], mask: np.ndarray) -> dict[str, float]:
    return {
        "J_minus_domain_kg_per_day": float(np.sum(out["J_minus_kg_per_day"])),
        "J_minus_central_kg_per_day": float(np.sum(out["J_minus_kg_per_day"][mask])),
        "J_minus_down_domain_kg_per_day": float(np.sum(np.maximum(out["J_minus_kg_per_day"], 0.0))),
        "lower_mass_kg": float(out["lower_mass_kg"]),
        "aquitard_mass_kg": float(out["aquitard_mass_kg"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T15a: aquitard horizontal dispersion and flow.")
    parser.add_argument("--config", default="t15a_aquitard_horizontal.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t15a_aquitard_horizontal.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t15a_aquitard_horizontal.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t15a", args.log)
    try:
        import flopy

        settings = load(args.config)
        t10 = copy.deepcopy(load(settings["t10_config"]))
        t10["workspace"] = settings["workspace"]
        na = int(settings["Na"])
        config = model_config(t10, na)
        cases = []
        for ah in settings["aquitard_alpha_h_values_m"]:
            for ratio in settings["kh_over_kv_values"]:
                cases.append({"label": f"ah{ah:g}_kh{ratio:g}", "Na": na, "advection": "UPSTREAM", "xt3d": False,
                              "kh_factor": float(ratio), "aquitard_alpha_h_m": float(ah),
                              "aquitard_alpha_th_m": float(ah) * float(settings["aquitard_alpha_th_fraction"])})
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            fo = pool.submit(run_ours, config)
            fm = {c["label"]: pool.submit(run_mf6, t10, config, c) for c in cases}
            ours = fo.result()
            mf = {k: v.result() for k, v in fm.items()}
        grid = Grid.from_config(config)
        well = config["forcing"]["wells"][0]
        mask = central_mask(grid, well["x_m"], well["y_m"], t10["central_half_width_m"])
        reference = cases[0]["label"]
        rows = []
        for k, out in enumerate(ours["outputs"]):
            a = totals(out, mask)
            for c in cases:
                b = totals(mf[c["label"]]["outputs"][k], mask)
                r = totals(mf[reference]["outputs"][k], mask)
                rows.append({
                    "time_day": out["time_day"], "case": c["label"], "aquitard_alpha_h_m": c["aquitard_alpha_h_m"],
                    "kh_over_kv": c["kh_factor"], "aquisalt": a, "mf6": b,
                    "relative_aquisalt_vs_mf6": {key: rel(a[key], b[key]) for key in a},
                    "relative_mf6_vs_mf6_reference": {key: rel(b[key], r[key]) for key in b},
                })
        for row in rows[-len(cases):]:
            note(logger, f"T15a {row['case']} 20 yr: vs aquisalt {row['relative_aquisalt_vs_mf6']}, effect {row['relative_mf6_vs_mf6_reference']}")
        result = {
            "description": settings["description"],
            "versions": {"flopy": flopy.__version__, "mf6": mf6_version()},
            "relative_definition": "(x - reference) / |reference|; aquisalt vs MF6 case, and MF6 case vs MF6 alpha_h = 0, K_h/K_v = 1",
            "rows": rows,
            "mf6_max_abs_percent_discrepancy": {k: {"gwf": max(abs(x) for x in v["gwf_percent_discrepancy"]),
                                                    "gwt": max(abs(x) for x in v["gwt_percent_discrepancy"])}
                                                for k, v in mf.items()},
            "aquisalt_M_rule": ours["aquitard_M_rule"],
            "notes": settings["notes"],
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
