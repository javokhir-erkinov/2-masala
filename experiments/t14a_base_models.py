"""Series 14a: M0, M1, M2 and M2a in the base scenario with the single indicator.

Reads the runs of t14a_runs (stage base) from --cache-dir; a missing run stops the script.
eps_Delta = (sum dm2_Mk - sum dm2_M0) / sum dm2_M0, dm2 = n2 b2 (c2 - c2(0)) A, for the whole area and
the central square; as in series 14 it is undefined (null) where dm2 of M0 is below undefined_fraction
of n2 b2 (c1(0) - c2(0)) A, and the difference is then also given relative to that scale and to the salt
that entered the aquitard from above in M0. Gross salt delivered below (columns with q_L > 0) and entered from above; c2 of the
well cell. The earlier T5 numbers are read from t5_reduced_models.json and placed beside the new ones.

Output: results/json/t14a_base_models.json, results/csv/t14a_base_models.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14a_runs import stage_configs
from .t18_2d_check import column_numbers

# indicator of T5 and model of the earlier numbers (all at 20 years, denominator the M0 value)
EARLIER = (("M2", "lower_mass_kg"), ("M2", "J_plus_kg_per_day"), ("M2a", "lower_mass_kg"), ("M1", "lower_mass_kg"), ("M1", "c2_well_cell_g_per_l"))


def stored_run(cache_dir: Path, variant: str, model: str, config: dict[str, Any]) -> dict[str, Any]:
    """The pickled run of t14a_runs; the file name carries the hash of its full input."""
    name = f"t14a_{variant}_{model}"
    digest = hashlib.sha256(json.dumps([name, (config, model)], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"{name}_{digest}.pkl"
    if not path.exists():
        raise SystemExit(f"run not found: {path} (start experiments.t14a_runs first)")
    with path.open("rb") as stream:
        return pickle.load(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14a: base scenario with the single indicator.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14a_base_models.log")
    args = parser.parse_args()
    started = time.perf_counter()
    settings, configs, _ = stage_configs("base")
    logger = logger_for("t14a_base_models", args.log)
    try:
        config, models = configs["base"], settings["models"]
        runs = {m: stored_run(args.cache_dir, "base", m, config) for m in models}
        f, start = config["transport"]["fields"], config["transport"]["initial"]
        W2, c2_0 = float(f["n2"]) * float(f["b2_m"]), float(start["c2_g_per_l"])
        m0 = runs["M0"]
        area = m0["area_m2"]
        X, Y = np.meshgrid(m0["x_m"], m0["y_m"])
        j, i = m0["well_cells"][0]
        half = 0.5 * float(settings["central_width_m"])
        central = (np.abs(X - X[j, i]) <= half) & (np.abs(Y - Y[j, i]) <= half)
        if abs(area[central].sum() / (2.0 * half) ** 2 - 1.0) > 1e-9:
            raise ValueError("the central square does not follow the cell faces")
        regions = {"whole": np.ones(area.shape, bool), "central": central}
        at = {o["time_day"]: k for k, o in enumerate(m0["outputs"])}
        fraction = float(load("t14a_indicator_2d.json")["indicator"]["undefined_fraction"])
        rows = []
        for t in settings["report_days"]:
            k = at[float(t)]
            o0 = m0["outputs"][k]
            for m in models:
                o = runs[m]["outputs"][k]
                if not np.array_equal(o["qL_m_per_day"], o0["qL_m_per_day"]):
                    raise ValueError("the water solution differs between the models")
                for name, mask in regions.items():
                    def delta(x):
                        return float((W2 * (x["c2_g_per_l"] - c2_0) * area)[mask].sum())  # noqa: B023

                    down = mask & (o0["qL_m_per_day"] > 0)
                    pair = {"dm2_kg": (delta(o), delta(o0))}
                    for key, field in (("gross_lower_kg", "cum_J_bottom_positive_down_kg"), ("gross_upper_kg", "cum_J_top_positive_kg"),
                                       ("net_lower_kg", "cum_J_bottom_kg"), ("net_upper_kg", "cum_J_top_kg")):
                        pair[key] = (float(o[field][mask].sum()), float(o0[field][mask].sum()))
                    row: dict[str, Any] = {"time_day": float(t), "model": m, "region": name, "columns": int(mask.sum()), "columns_down": int(down.sum())}
                    for key, (value, reference) in pair.items():
                        row[key] = value
                        row["rel_" + key] = value / reference - 1.0
                    scale = float((W2 * (float(start["c1_g_per_l"]) - c2_0) * area)[mask].sum())
                    row["dm2_M0_over_scale"] = delta(o0) / scale
                    row["eps_Delta_defined"] = bool(delta(o0) >= fraction * scale)
                    if not row["eps_Delta_defined"]:
                        row["rel_dm2_kg"] = None
                    row["dm2_difference_over_scale"] = (delta(o) - delta(o0)) / scale
                    row["dm2_difference_over_gross_upper_M0"] = (delta(o) - delta(o0)) / pair["gross_upper_kg"][1]
                    rows.append(row)
        last = float(settings["report_days"][-1])
        well = {}
        for m in models:
            r, c = runs[m], np.asarray(runs[m]["well_c2_g_per_l"])
            k = int(np.argmin(c))
            well[m] = {"c2_end_g_per_l": float(c[-1]), "c2_min_g_per_l": float(c[k]), "time_of_min_day": float(r["well_time_day"][k])}
        for m in models:
            for key in ("c2_end_g_per_l", "c2_min_g_per_l"):
                well[m]["rel_" + key] = well[m][key] / well["M0"][key] - 1.0
        t5 = json.loads((JSON_DIR / settings["earlier_result"]).read_text(encoding="utf-8"))
        old = {m: [x for x in t5["relative_to_M0"][m] if x["time_day"] == last][0] for m in models if m != "M0"}
        earlier = [{"model": m, "indicator": key, "time_day": last, "relative_difference": old[m][key], "denominator": "M0 value of the same indicator",
                    "source": f"t5_reduced_models.json, relative_to_M0.{m}"} for m, key in EARLIER]
        whole = {m: [x for x in rows if x["model"] == m and x["region"] == "whole" and x["time_day"] == last][0] for m in models}
        lower = {m: runs[m]["outputs"][at[last]]["masses_kg"]["lower_kg"] for m in models}
        check = {m: {"lower_mass_relative_difference": abs(lower[m] / lower["M0"] - 1.0 - old[m]["lower_mass_kg"]),
                     "c2_well_relative_difference": abs(well[m]["rel_c2_end_g_per_l"] - old[m]["c2_well_cell_g_per_l"])} for m in old}
        out_last = m0["outputs"][at[last]]
        number = column_numbers(config, out_last["qL_m_per_day"])
        kp, bp = float(config["fields"]["Kprime_m_per_day"]), float(config["fields"]["bprime_m"])
        validity = {"R": float(f["nprime"]) * bp / W2, "Pe_prime_percentiles_5_50_95": np.percentile(number["Pe"], [5, 50, 95]),
                    "T_percentiles_5_50_95": np.percentile(last / number["td"], [5, 50, 95]),
                    "t_c_day": {f"{s:g}": bp * bp * s / kp for s in load("t14a_indicator_2d.json")["validity"]["specific_storage_1_per_m"]}}
        validity["t_over_t_c"] = {k: last / v for k, v in validity["t_c_day"].items()}
        constant = json.loads((JSON_DIR / "t18_rule.json").read_text(encoding="utf-8"))["self_checks"]["constant_concentration"]
        quality = {m: {k: runs[m][k] for k in ("steps", "M_final", "max_water_relative_residual", "max_salt_relative_residual", "min_confined_margin_m", "min_surface_margin_m")} for m in models}
        result = {"description": settings["description"], "indicators": settings["indicators"], "undefined_fraction": fraction, "rows": rows, "well": well, "earlier_numbers": earlier,
                  "initial_lower_mass_share": {"note": "share of the initial salt in the lower layer mass of M0 at the end; it enters the denominator of the earlier lower_mass_kg numbers",
                                               "value": 1.0 - whole["M0"]["dm2_kg"] / lower["M0"]},
                  "agreement_with_t5": check, "validity": validity, "run_quality": quality,
                  "uniform_concentration": {"source": settings["constant_concentration_source"], **{m: constant["rows"][m] for m in ("M0", "M2")}}}
        save(args.out_dir / "t14a_base_models.json", result, settings, started)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / "t14a_base_models.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for x in rows:
            note(logger, f"{x['time_day']:g} d {x['model']} {x['region']}: eps_Delta {'undefined' if x['rel_dm2_kg'] is None else format(100 * x['rel_dm2_kg'], '.2f')}, difference/scale {100 * x['dm2_difference_over_scale']:.4f} %, difference/entered {100 * x['dm2_difference_over_gross_upper_M0']:.4f} %, gross below {100 * x['rel_gross_lower_kg']:.2f} %, gross above {100 * x['rel_gross_upper_kg']:.2f} %")
        note(logger, f"well {well}")
        note(logger, f"agreement with T5 {check}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
