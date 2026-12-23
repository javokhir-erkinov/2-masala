"""T10d: density leakage of aquisalt against MODFLOW 6 BUY.

The T10 model (configs/t10_mf6.json, N_a aquitard layers = M sublayers) for two
concentration contrasts (configs/t10d_density_mf6.json). Runs per contrast:
- aquisalt: density off, on with c_mean = (c1 + c2)/2 ("aquifers"), on with the aquitard
  mean ("aquitard");
- MF6: without BUY and with BUY (drhodc = epsilon rho_0, no HHFORMULATION_RHS), the BUY run
  twice: heads at the layer centres as given (buy_center) and shifted so that h, H are the
  freshwater heads at the aquitard faces (buy_faces).
Compared at 1, 5 and 20 years in two zones of |h - H| (small: a few cm; large: about 1 m;
the zones come from the density-off aquisalt heads at that time): q_L (net and downward,
m3/day; + downward), J- (kg/day, + into the lower horizon), salt in the lower horizon and
c2 at the well. Relative differences (aquisalt - MF6) / |MF6|; the density effect
(on - off) of each program is compared as well, because the density-off programs already
differ (T10: half-cell horizon resistance).

Output: results/json/t10d_density_mf6.json, results/log/t10d_density_mf6.log, MF6 files
in results/mf6/t10d/<case>/.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save
from ._mf6 import MODEL_NOTES, _layers

MF6_VARIANTS = ("off", "buy_center", "buy_faces")


def face_offsets(config: dict[str, Any], case: dict[str, Any], eps: float) -> np.ndarray:
    """Per-layer offsets of the MF6 initial and GHB heads (buy_faces).

    MF6 BUY works with hydraulic heads h_hyd = p/(rho g) + z of the cell fluid (not with
    freshwater heads); in a hydrostatic column of one density h_hyd does not change with z.
    Freshwater head h_f at elevation z: h_f = h_hyd + eps c (h_hyd - z). Taking aquisalt's h
    as h_f at the aquitard top z1 and H as h_f at the aquitard bottom z_b = z1 - b' gives
    upper and aquitard layers: h_hyd = (h + eps c z1)/(1 + eps c) (c = c1 or c'),
    lower layers: H_hyd = (H + eps c2 z_b)/(1 + eps c2),
    with the initial (= boundary inflow) concentration of each layer group. The offset is
    h_hyd - h (or H_hyd - H); the boundary heads must equal the initial heads."""
    lay = _layers(config, case)
    init = config["transport"]["initial"]
    z1 = float(config["fields"]["z1_m"])
    zb = z1 - float(config["fields"]["bprime_m"])
    h0, H0 = float(config["initial"]["h_m"]), float(config["initial"]["H_m"])
    for group, head in (("upper", h0), ("lower", H0)):
        for side in config["boundaries"][group].values():
            if side["type"] == "dirichlet" and float(side["head_m"]) != head:
                raise ValueError("buy_faces offsets assume boundary heads equal to the initial heads")
    c = {"upper": float(init["c1_g_per_l"]), "aquitard": float(init["cprime_g_per_l"]),
         "lower": float(init["c2_g_per_l"])}
    out = []
    for kind in lay["kind"]:
        e = eps * c[kind]
        if kind == "lower":
            out.append((H0 + e * zb) / (1.0 + e) - H0)
        else:
            out.append((h0 + e * z1) / (1.0 + e) - h0)
    return np.array(out)


from . import t10_mf6


def case_config(t10: dict[str, Any], settings: dict[str, Any], dc: dict[str, Any], c_mean: str | None) -> dict[str, Any]:
    config = t10_mf6.model_config(t10, int(settings["Na"]))
    tr = config["transport"]
    tr["initial"] = {"c1_g_per_l": float(dc["c1_g_per_l"]), "c2_g_per_l": float(dc["c2_g_per_l"]),
                     "cprime_g_per_l": float(dc["cprime_g_per_l"])}
    tr["boundary_inflow_concentration_g_per_l"] = {"upper": float(dc["c1_g_per_l"]),
                                                   "lower": float(dc["c2_g_per_l"])}
    if c_mean == "columns":
        # hydrostatic aquifer columns (flow.density_leakage.aquifer_columns)
        config.setdefault("flow", {})["density_leakage"] = {**settings["density_leakage"], "aquifer_columns": True}
    elif c_mean is not None:
        # expression with one mean concentration
        config.setdefault("flow", {})["density_leakage"] = {**settings["density_leakage"], "c_mean": c_mean,
                                                            "aquifer_columns": False}
    return config


def columns_offsets(config: dict[str, Any], case: dict[str, Any], eps: float, where: str) -> np.ndarray:
    """Per-layer offsets for buy_columns: h is the water table, i.e. the hydraulic
    head of the uniform upper horizon (offset 0); H is the freshwater head at z_H of the lower
    horizon, so its hydraulic head is (H + eps c2 z_H)/(1 + eps c2); aquitard layers 0."""
    lay = _layers(config, case)
    z_b = float(config["fields"]["z1_m"]) - float(config["fields"]["bprime_m"])
    b2 = float(config["transport"]["fields"]["b2_m"])
    z_H = {"top": z_b, "mid": z_b - 0.5 * b2, "bottom": z_b - b2}[where]
    c2 = float(config["transport"]["initial"]["c2_g_per_l"])
    H0 = float(config["initial"]["H_m"])
    for group in ("lower",):
        for side, b in config["boundaries"][group].items():
            if b["type"] == "dirichlet" and float(b["head_m"]) != H0:
                raise ValueError("buy_columns offsets assume boundary heads equal to the initial heads")
    lower = (H0 + eps * c2 * z_H) / (1.0 + eps * c2) - H0
    return np.array([lower if k == "lower" else 0.0 for k in lay["kind"]])


def run_ours(config: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    grid = Grid.from_config(config)
    qL: dict[float, np.ndarray] = {}

    def callback(step, salt, transport) -> None:
        if step["is_output"]:
            qL[float(step["time_day"])] = np.asarray(step["qL_m_per_day"]) * grid.area_m2

    result = run_coupled(config, step_callback=callback)
    w2 = config["transport"]["fields"]["n2"] * config["transport"]["fields"]["b2_m"]
    outputs = []
    for out in result["outputs"]:
        c2 = np.asarray(out["c2_g_per_l"])
        outputs.append({
            "time_day": out["time_day"],
            "h_m": np.asarray(out["h_m"]), "H_m": np.asarray(out["H_m"]), "c2_g_per_l": c2,
            "qL_m3_per_day": qL[float(out["time_day"])],
            "J_minus_kg_per_day": grid.area_m2 * np.asarray(out["J_bottom_g_per_m2_day"]),
            "lower_mass_kg": grid.area_m2 * w2 * c2,
        })
    steps = result["steps"]
    return {"outputs": outputs,
            "max_water_cell_consistency_residual": max(s["water_cell_consistency_residual"] for s in steps),
            "max_abs_salt_relative_residual": max(abs(s["salt_balance"]["relative_residual"]) for s in steps),
            "wall_time_s": time.perf_counter() - started}


def run_mf6(t10: dict[str, Any], settings: dict[str, Any], config: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    local = copy.deepcopy(t10)
    local["workspace"] = settings["workspace"]
    res = t10_mf6.run_mf6(local, config, case)
    grid = Grid.from_config(config)
    w2 = config["transport"]["fields"]["n2"] * config["transport"]["fields"]["b2_m"]
    for o in res["outputs"]:
        o["qL_m3_per_day"] = o.pop("q_bottom_m3_per_day")
        o["lower_mass_kg"] = grid.area_m2 * w2 * o["c2_g_per_l"]
    return res


def rel(ours: float, ref: float) -> float | None:
    return (ours - ref) / abs(ref) if ref != 0 else None


def zone_metrics(o: dict[str, Any], sel: np.ndarray, well: tuple[int, int]) -> dict[str, float]:
    q = o["qL_m3_per_day"][sel]
    return {
        "qL_net_m3_per_day": float(np.sum(q)),
        "qL_down_m3_per_day": float(np.sum(np.maximum(q, 0.0))),
        "qL_up_m3_per_day": float(np.sum(np.minimum(q, 0.0))),
        "J_minus_kg_per_day": float(np.sum(o["J_minus_kg_per_day"][sel])),
        "lower_mass_kg": float(np.sum(o["lower_mass_kg"][sel])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T10d: aquisalt density leakage against MF6 BUY.")
    parser.add_argument("--config", default="t10d_density_mf6.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t10d_density_mf6.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t10d_density_mf6.log")
    parser.add_argument("--cache-dir", default=None, help="keep each finished run here (restart after an interruption)")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t10d", args.log)
    try:
        import flopy

        settings = load(args.config)
        t10 = load(settings["t10_config"])
        eps = float(settings["density_leakage"]["epsilon"])
        rho0 = float(settings["rho0_kg_per_m3"])
        buy = {"denseref_kg_per_m3": rho0, "drhodc": eps * rho0, "crhoref_g_per_l": 0.0}
        variants = [None] + list(settings["c_mean_variants"])
        mf6_variants = tuple(settings.get("mf6_variants", MF6_VARIANTS))
        # the 6b variant reuses the 6a MF6 runs: the MF6 inputs (and cache keys) take the settings
        # of the 6a configuration when "mf6_settings_config" is given
        mf6_settings = load(settings["mf6_settings_config"]) if "mf6_settings_config" in settings else settings
        where = str(settings["density_leakage"].get("lower_head_elevation", "mid"))
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            fo, fm = {}, {}
            for dc in settings["delta_c_cases"]:
                for cm in variants:
                    fo[(dc["label"], cm or "off")] = pool.submit(cached_call, args.cache_dir, "t10d_ours", run_ours, case_config(t10, settings, dc, cm))
                base = case_config(t10, settings, dc, None)
                for variant in mf6_variants:
                    case = {"label": f"{dc['label']}_{variant}", "Na": int(settings["Na"]),
                            "advection": "UPSTREAM", "xt3d": False, "kh_factor": 1.0}
                    if variant != "off":
                        case["buy"] = buy
                    if variant == "buy_faces":
                        case["layer_head_offsets_m"] = face_offsets(base, case, eps).tolist()
                    if variant == "buy_columns":
                        case["layer_head_offsets_m"] = columns_offsets(base, case, eps, where).tolist()
                    fm[(dc["label"], variant)] = pool.submit(cached_call, args.cache_dir, "t10d_mf6", run_mf6, t10, mf6_settings, base, case)
            ours = {k: f.result() for k, f in fo.items()}
            mf = {k: f.result() for k, f in fm.items()}
        config0 = case_config(t10, settings, settings["delta_c_cases"][0], None)
        grid = Grid.from_config(config0)
        well_cfg = config0["forcing"]["wells"][0]
        well = grid.well_cell(well_cfg["x_m"], well_cfg["y_m"])
        zones_cfg = settings["head_zones_m"]
        cases_out = {}
        for dc in settings["delta_c_cases"]:
            label = dc["label"]
            rows = []
            for k, t_out in enumerate(ours[(label, "off")]["outputs"]):
                dh = np.abs(t_out["h_m"] - t_out["H_m"])
                zones = {"small": dh <= float(zones_cfg["small_max"]), "large": dh >= float(zones_cfg["large_min"]),
                         "domain": np.ones_like(dh, dtype=bool)}
                row: dict[str, Any] = {"time_day": t_out["time_day"],
                                       "zone_cells": {z: int(np.sum(s)) for z, s in zones.items()},
                                       "zone_abs_h_minus_H_range_m": {
                                           z: [float(np.min(dh[s])), float(np.max(dh[s]))] if np.any(s) else None
                                           for z, s in zones.items()}}
                runs = {f"aquisalt_{v or 'off'}": ours[(label, v or "off")]["outputs"][k] for v in variants}
                for variant in mf6_variants:
                    runs[f"mf6_{variant}"] = mf[(label, variant)]["outputs"][k]
                for o in runs.values():
                    assert o["time_day"] == t_out["time_day"]
                values = {z: {name: zone_metrics(o, s, well) for name, o in runs.items()} for z, s in zones.items()}
                row["values"] = values
                row["c2_well_g_per_l"] = {name: float(o["c2_g_per_l"][well]) for name, o in runs.items()}
                comparison = {}
                for z in zones:
                    comparison[z] = {}
                    for metric in values[z]["mf6_off"]:
                        entry = {}
                        for mv in mf6_variants[1:]:
                            for v in settings["c_mean_variants"]:
                                a_on = values[z][f"aquisalt_{v}"][metric]
                                a_off = values[z]["aquisalt_off"][metric]
                                m_on, m_off = values[z][f"mf6_{mv}"][metric], values[z]["mf6_off"][metric]
                                entry[f"{v}|{mv}"] = {
                                    "relative_on": rel(a_on, m_on),
                                    "density_effect_aquisalt": a_on - a_off,
                                    "density_effect_mf6": m_on - m_off,
                                    "relative_effect": rel(a_on - a_off, m_on - m_off),
                                }
                        comparison[z][metric] = entry
                c2w = row["c2_well_g_per_l"]
                comparison["c2_well"] = {f"{v}|{mv}": {"relative_on": rel(c2w[f"aquisalt_{v}"], c2w[f"mf6_{mv}"]),
                                                       "density_effect_aquisalt": c2w[f"aquisalt_{v}"] - c2w["aquisalt_off"],
                                                       "density_effect_mf6": c2w[f"mf6_{mv}"] - c2w["mf6_off"]}
                                         for mv in mf6_variants[1:] for v in settings["c_mean_variants"]}
                row["comparison"] = comparison
                rows.append(row)
                note(logger, f"T10d {label} t={t_out['time_day']}: small {comparison['small']['qL_net_m3_per_day']} "
                             f"large {comparison['large']['qL_net_m3_per_day']}")
            cases_out[label] = {
                "delta_c_case": dc,
                "rows": rows,
                "aquisalt_checks": {f"{v or 'off'}": {
                    "max_water_cell_consistency_residual": ours[(label, v or "off")]["max_water_cell_consistency_residual"],
                    "max_abs_salt_relative_residual": ours[(label, v or "off")]["max_abs_salt_relative_residual"],
                    "wall_time_s": ours[(label, v or "off")]["wall_time_s"]} for v in variants},
                "mf6_checks": {k: {"gwf_max_abs_percent_discrepancy": max(abs(x) for x in mf[(label, k)]["gwf_percent_discrepancy"]),
                                   "gwt_max_abs_percent_discrepancy": max(abs(x) for x in mf[(label, k)]["gwt_percent_discrepancy"]),
                                   "wall_time_s": mf[(label, k)]["wall_time_s"]} for k in mf6_variants},
            }
        result = {
            "description": settings["description"],
            "versions": {"flopy": flopy.__version__, "mf6": t10_mf6.mf6_version()},
            "leakage_formula": {
                "6a (aquifers, aquitard)": "q_L = delta K' [(h - H)/b' + epsilon c_mean], + downward; c_mean = (c1 + c2)/2 or the aquitard profile mean",
                "6b (columns)": "q_L = delta K'/b' [h - H + epsilon (c1 (h - z1) + c'_m b' + c2 (z_b - z_H))], + downward; h water table, "
                                "H head of the lower horizon at z_H (lower_head_elevation), c'_m aquitard profile mean",
                "common": "delta = 1 (viscosity off); concentrations from the start of the step; the same q_L in the water and salt balances",
            },
            "mf6_settings_config": settings.get("mf6_settings_config"),
            "mf6_columns_offsets_m": {dc["label"]: columns_offsets(case_config(t10, settings, dc, None),
                                                                   {"Na": int(settings["Na"])}, eps, where).tolist()
                                      for dc in settings["delta_c_cases"]},
            "relative_definition": "(aquisalt - MF6) / |MF6|; relative_effect = (effect_aquisalt - effect_MF6) / |effect_MF6|, effect = density on - off",
            "density_settings": settings["density_leakage"],
            "mf6_buy": buy,
            "mf6_face_offsets_m": {dc["label"]: face_offsets(case_config(t10, settings, dc, None),
                                                             {"Na": int(settings["Na"])}, eps).tolist()
                                   for dc in settings["delta_c_cases"]},
            "model_notes": MODEL_NOTES + [
                "MF6 BUY multiplies every conductance by the mean relative density and adds the density term to "
                "vertical connections inside the horizons and the aquitard (density of each layer from its own c); "
                "aquisalt changes only q_L with one c_mean per column",
                "MF6 boundary packages take the cell density (no DENSITY aux)",
                "MF6 BUY (default, no DEV_EFH_FORMULATION) solves for hydraulic heads of the cell fluid, not freshwater "
                "heads. buy_center: the aquisalt initial and boundary heads are given to MF6 as they are (read as hydraulic "
                "heads); buy_faces: they are converted (layer_head_offsets_m, face_offsets) so that h is the freshwater head "
                "at the aquitard top and H at the aquitard bottom (the 6a reading of h and H); buy_columns (6b): h is the "
                "water table = hydraulic head of the uniform upper horizon (offset 0) and H the freshwater head at z_H of the "
                "lower horizon (offset (H + eps c2 z_H)/(1 + eps c2) - H), which is how the 6b formula reads h and H",
            ],
            "grid_shape": list(grid.shape),
            "well_cell": list(well),
            "cases": cases_out,
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
