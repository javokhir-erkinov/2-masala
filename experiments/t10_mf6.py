"""T10: code-to-code comparison of aquisalt with MODFLOW 6 GWF + GWT.

Base scenario on the same horizontal grid (configs/t10_mf6.json, ``base_config``). The
aquitard is N_a MF6 layers; aquisalt uses M = N_a sublayers (M_rule = "peclet_only",
M_min = N_a). Compared at 1, 5 and 20 years: h, H, c1, c2 (domain and central maxima of
the differences), J- (salt from the aquitard into the lower horizon, MF6: GWT
FLOW-JA-FACE of the aquitard bottom layer -> lower horizon connection), salt in the
lower horizon (n2 b2 c2 A) and in the aquitard. Relative differences are
(aquisalt - MF6) / |MF6| ("+": aquisalt gives more), the MF6 value is stored.

Consistency test: c = 2 g/l everywhere (initial, recharge, boundary inflow),
the well on, S2 > 0, evaporation off; MF6 with the FMI flow-imbalance correction on and
off. Reported: the largest |c - 2| of each model.

Output: results/json/t10_mf6.json (+ _maps.npz), results/log/t10_mf6.log; MF6 files in
results/mf6/t10/<case>/.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from ._mf6 import MODEL_NOTES, build_simulation, read_results
from ._scenario import central_mask

EXE = str(ROOT / ".venv" / "Scripts" / "mf6.exe")


def model_config(settings: dict[str, Any], Na: int) -> dict[str, Any]:
    config = copy.deepcopy(load(settings["base_config"]))
    config["name"] = settings["name"]
    config["transport"] = copy.deepcopy(settings["transport"])
    config["transport"]["aquitard"]["M_min"] = int(Na)
    config["transport"]["aquitard"]["M_rule"] = "peclet_only"
    config["time"] = copy.deepcopy(settings["time"])
    return config


def refinement_config(settings: dict[str, Any], dx: float) -> dict[str, Any]:
    spec = settings["refinement"]
    config = copy.deepcopy(load(spec["base_config"]))
    config["name"] = settings["name"]
    config["domain"]["dx_m"] = float(dx)
    config["domain"]["dy_m"] = float(dx)
    config["transport"] = copy.deepcopy(settings["transport"])
    config["transport"]["aquitard"]["M_min"] = int(spec["Na"])
    config["transport"]["aquitard"]["M_rule"] = "peclet_only"
    config["time"] = copy.deepcopy(settings["time"])
    return config


def consistency_config(settings: dict[str, Any]) -> dict[str, Any]:
    c = settings["consistency"]
    config = model_config(settings, int(c["Na"]))
    value = float(c["concentration_g_per_l"])
    tr = config["transport"]
    tr["initial"] = {"c1_g_per_l": value, "c2_g_per_l": value, "cprime_g_per_l": value}
    tr["recharge_concentration_g_per_l"] = value
    tr["boundary_inflow_concentration_g_per_l"] = {"upper": value, "lower": value}
    tr["injection_concentration_g_per_l"] = value
    config["forcing"]["evaporation"]["E0_m_per_day"] = float(c["E0_m_per_day"])
    config["time"]["output_days"] = [float(t) for t in c["output_days"]]
    return config


def run_ours(config: dict[str, Any], track_constant: float | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    grid = Grid.from_config(config)
    worst = {"max_abs_deviation": 0.0}

    def callback(step, salt, transport) -> None:
        if track_constant is not None:
            d = max(float(np.max(np.abs(transport.c1 - track_constant))),
                    float(np.max(np.abs(transport.c2 - track_constant))),
                    float(np.max(np.abs(transport.cprime - track_constant))))
            worst["max_abs_deviation"] = max(worst["max_abs_deviation"], d)

    result = run_coupled(config, step_callback=callback)
    area = grid.area_m2
    w2 = config["transport"]["fields"]["n2"] * config["transport"]["fields"]["b2_m"]
    outputs = []
    for out in result["outputs"]:
        c2 = np.asarray(out["c2_g_per_l"])
        outputs.append({
            "time_day": out["time_day"],
            "h_m": np.asarray(out["h_m"]), "H_m": np.asarray(out["H_m"]),
            "c1_g_per_l": np.asarray(out["c1_g_per_l"]), "c2_g_per_l": c2,
            "J_minus_kg_per_day": area * np.asarray(out["J_bottom_g_per_m2_day"]),
            "J_plus_kg_per_day": area * np.asarray(out["J_top_g_per_m2_day"]),
            "lower_mass_kg": float(np.sum(area * w2 * c2)),
            "lower_mass_with_elastic_kg": float(out["masses_kg"]["lower_kg"]),
            "aquitard_mass_kg": float(out["masses_kg"]["aquitard_kg"]),
        })
    return {"outputs": outputs, "aquitard_M_rule": result["aquitard_M_rule"],
            "max_abs_deviation_from_constant": worst["max_abs_deviation"] if track_constant is not None else None,
            "wall_time_s": time.perf_counter() - started}


def run_mf6(settings: dict[str, Any], config: dict[str, Any], case: dict[str, Any], track_constant: float | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    ws = ROOT / settings["workspace"] / case["label"]
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    sim, info = build_simulation(config, case, settings["mf6"], ws, EXE)
    sim.write_simulation(silent=True)
    ok, buff = sim.run_simulation(silent=True, report=True)
    if not ok:
        raise RuntimeError(f"MF6 failed for {case['label']}: {buff[-20:]}")
    res = read_results(ws, info)
    if track_constant is not None:
        res["max_abs_deviation_from_constant"] = max(
            float(np.max(np.abs(o["c_layers_g_per_l"] - track_constant))) for o in res["outputs"])
        res["steps_checked"] = len(res["outputs"])
    for o in res["outputs"]:
        o.pop("c_layers_g_per_l")
    res["wall_time_s"] = time.perf_counter() - started
    res["case"] = case
    return res


def rel(ours: float, ref: float) -> float | None:
    return (ours - ref) / abs(ref) if ref != 0 else None


def compare(ours: dict[str, Any], mf: dict[str, Any], mask: np.ndarray, well: tuple[int, int]) -> list[dict[str, Any]]:
    rows = []
    j, i = well
    for a, b in zip(ours["outputs"], mf["outputs"]):
        assert a["time_day"] == b["time_day"]
        row: dict[str, Any] = {"time_day": a["time_day"]}
        for key in ("h_m", "H_m", "c1_g_per_l", "c2_g_per_l"):
            d = a[key] - b[key]
            row[key] = {
                "max_abs_diff_domain": float(np.max(np.abs(d))),
                "max_abs_diff_central": float(np.max(np.abs(d[mask]))),
                "aquisalt_central_mean": float(np.mean(a[key][mask])),
                "mf6_central_mean": float(np.mean(b[key][mask])),
            }
        row["c2_well_g_per_l"] = {"aquisalt": float(a["c2_g_per_l"][j, i]), "mf6": float(b["c2_g_per_l"][j, i]),
                                  "relative": rel(float(a["c2_g_per_l"][j, i]), float(b["c2_g_per_l"][j, i]))}
        for key in ("J_minus_kg_per_day", "J_plus_kg_per_day"):
            for region, sel in (("domain", np.ones_like(mask)), ("central", mask)):
                x, y = float(np.sum(a[key][sel])), float(np.sum(b[key][sel]))
                row[f"{key}_{region}"] = {"aquisalt": x, "mf6": y, "relative": rel(x, y)}
        row["J_minus_down_kg_per_day_domain"] = {
            "aquisalt": float(np.sum(np.maximum(a["J_minus_kg_per_day"], 0))),
            "mf6": float(np.sum(np.maximum(b["J_minus_kg_per_day"], 0)))}
        row["J_minus_down_kg_per_day_domain"]["relative"] = rel(*row["J_minus_down_kg_per_day_domain"].values())
        for key in ("lower_mass_kg", "aquitard_mass_kg"):
            row[key] = {"aquisalt": a[key], "mf6": b[key], "relative": rel(a[key], b[key])}
        row["lower_mass_with_elastic_kg_aquisalt"] = a["lower_mass_with_elastic_kg"]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="T10: aquisalt against MODFLOW 6.")
    parser.add_argument("--config", default="t10_mf6.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t10_mf6.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t10_mf6.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t10", args.log)
    try:
        import flopy

        settings = load(args.config)
        cases = settings["cases"]
        nas = sorted({int(c["Na"]) for c in cases})
        cons = settings["consistency"]
        cons_config = consistency_config(settings)
        value = float(cons["concentration_g_per_l"])
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            fo = {na: pool.submit(run_ours, model_config(settings, na)) for na in nas}
            fm = {c["label"]: pool.submit(run_mf6, settings, model_config(settings, int(c["Na"])), c) for c in cases}
            fco = pool.submit(run_ours, cons_config, value)
            fcm = {flag: pool.submit(run_mf6, settings, cons_config,
                                     {"label": f"consistency_fmi_{'on' if flag else 'off'}", "Na": int(cons["Na"]),
                                      "fmi_correction": flag, "save_all_steps": True}, value)
                   for flag in (True, False)}
            ref = settings.get("refinement")
            fro, frm = {}, {}
            for dx in (ref["dx_values_m"] if ref else []):
                rc = refinement_config(settings, dx)
                fro[dx] = pool.submit(run_ours, rc)
                frm[dx] = pool.submit(run_mf6, settings, rc,
                                      {"label": f"refine_dx{dx:g}", "Na": int(ref["Na"]), "advection": "UPSTREAM",
                                       "xt3d": False, "kh_factor": 1.0})
            ours = {na: fo[na].result() for na in nas}
            mf = {k: v.result() for k, v in fm.items()}
            cons_ours = fco.result()
            cons_mf = {("on" if k else "off"): v.result() for k, v in fcm.items()}
            refine_ours = {dx: f.result() for dx, f in fro.items()}
            refine_mf = {dx: f.result() for dx, f in frm.items()}
        refinement = {}
        for dx in refine_ours:
            rc = refinement_config(settings, dx)
            rg = Grid.from_config(rc)
            rw = rc["forcing"]["wells"][0]
            refinement[f"dx{dx:g}"] = {
                "dx_m": dx,
                "grid_shape": list(rg.shape),
                "rows": compare(refine_ours[dx], refine_mf[dx],
                                central_mask(rg, rw["x_m"], rw["y_m"], settings["central_half_width_m"]),
                                rg.well_cell(rw["x_m"], rw["y_m"])),
                "mf6_gwf_max_abs_percent_discrepancy": max(abs(v) for v in refine_mf[dx]["gwf_percent_discrepancy"]),
                "mf6_gwt_max_abs_percent_discrepancy": max(abs(v) for v in refine_mf[dx]["gwt_percent_discrepancy"]),
                "wall_time_s": {"aquisalt": refine_ours[dx]["wall_time_s"], "mf6": refine_mf[dx]["wall_time_s"]},
            }
            note(logger, f"T10 refinement dx={dx:g}: 20 yr {refinement[f'dx{dx:g}']['rows'][-1]}")
        config0 = model_config(settings, nas[0])
        grid = Grid.from_config(config0)
        well = config0["forcing"]["wells"][0]
        jw, iw = grid.well_cell(well["x_m"], well["y_m"])
        mask = central_mask(grid, well["x_m"], well["y_m"], settings["central_half_width_m"])
        comparisons = {}
        maps: dict[str, np.ndarray] = {}
        for c in cases:
            label = c["label"]
            comparisons[label] = {
                "case": c,
                "rows": compare(ours[int(c["Na"])], mf[label], mask, (jw, iw)),
                "mf6_gwf_max_abs_percent_discrepancy": max(abs(v) for v in mf[label]["gwf_percent_discrepancy"]),
                "mf6_gwt_max_abs_percent_discrepancy": max(abs(v) for v in mf[label]["gwt_percent_discrepancy"]),
                "mf6_budget_tables": len(mf[label]["gwf_percent_discrepancy"]),
                "mf6_wall_time_s": mf[label]["wall_time_s"],
            }
            for o in mf[label]["outputs"]:
                for name in ("c2_g_per_l", "c1_g_per_l", "J_minus_kg_per_day", "H_m", "h_m"):
                    maps[f"mf6|{label}|{o['time_day']!r}|{name}"] = o[name]
            note(logger, f"T10 {label}: 20 yr {comparisons[label]['rows'][-1]}")
        for na in nas:
            for o in ours[na]["outputs"]:
                for name in ("c2_g_per_l", "c1_g_per_l", "J_minus_kg_per_day", "H_m", "h_m"):
                    maps[f"aquisalt|Na{na}|{o['time_day']!r}|{name}"] = o[name]
        np.savez_compressed(args.json.with_name(args.json.stem + "_maps.npz"), **maps)
        consistency = {
            "settings": cons,
            "aquisalt_max_abs_deviation_g_per_l": cons_ours["max_abs_deviation_from_constant"],
            "mf6": {k: {"max_abs_deviation_g_per_l": v["max_abs_deviation_from_constant"],
                        "saved_steps_checked": v["steps_checked"],
                        "gwt_max_abs_percent_discrepancy": max(abs(x) for x in v["gwt_percent_discrepancy"]),
                        "gwf_max_abs_percent_discrepancy": max(abs(x) for x in v["gwf_percent_discrepancy"])}
                    for k, v in cons_mf.items()},
            "aquisalt_scope": "every step, c1, c2 and every aquitard sublayer",
            "mf6_scope": "every step (saved), every cell of every layer",
        }
        note(logger, f"T10 consistency: {consistency}")
        result = {
            "description": settings["description"],
            "versions": {"flopy": flopy.__version__, "mf6": mf6_version()},
            "relative_definition": "(aquisalt - MF6) / |MF6|; '+' aquisalt gives more",
            "model_notes": MODEL_NOTES,
            "grid_shape": list(grid.shape),
            "aquisalt_M_rule": {na: ours[na]["aquitard_M_rule"] for na in nas},
            "comparisons": comparisons,
            "consistency": consistency,
            "refinement": {"settings": settings.get("refinement"), "results": refinement},
            "wall_time_aquisalt_s": {na: ours[na]["wall_time_s"] for na in nas},
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


def mf6_version() -> str:
    import subprocess

    out = subprocess.run([EXE, "-v"], capture_output=True, text=True).stdout
    return out.strip().splitlines()[-1] if out.strip() else "unknown"


if __name__ == "__main__":
    main()
