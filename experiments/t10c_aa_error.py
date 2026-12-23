"""T10c: error of the thickness-averaged (AA) horizon concentration.

aquisalt keeps one concentration per horizon (thickness average) and puts it at the
aquitard faces. MODFLOW 6 is run with each horizon split into layers (the aquitard as N_a
layers, as in T10): N_g equal layers (MF6 with N_g = 1 has one concentration per horizon,
as aquisalt, but adds the dispersive resistance of half of the horizon thickness between
the cell centre and the aquitard face) and graded layers, thinnest next to the aquitard (configs/t10c_aa_error.json,
``horizon_layerings``). Small domain, no wells, recharge or evaporation; the head
difference h - H set at the boundaries gives a steady q_L, down (h > H) or up (h < H),
with Pe' = 0.1, 1, 10; without horizontal flow (i = 0) and with a regional gradient i
along x (south and north faces no flow).

Compared at 1, 5 and 20 years (domain totals/means): J- (aquitard -> lower horizon), J+
(upper horizon -> aquitard), salt in the aquitard, and the concentration at the aquitard
faces: MF6 cell next to the aquitard and MF6 horizon average, separately. Relative error
= (aquisalt - MF6) / |MF6| with the MF6 value stored; also MF6 N_g = 5 against N_g = 10
and the two finest graded layerings against each other (convergence of the reference).

Output: results/json/t10c_aa_error.json, results/log/t10c_aa_error.log.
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
from .t10_mf6 import mf6_version, rel, run_mf6, run_ours


def leakage(settings: dict[str, Any], peclet: float) -> tuple[float, float]:
    tf = settings["transport"]["fields"]
    base = load(settings["base_config"])["fields"]
    b, n, a, d = float(base["bprime_m"]), float(tf["nprime"]), float(tf["alphaprime_z_m"]), float(tf["Dprime_star_m2_per_day"])
    q = peclet * n * d / (b - peclet * a)
    return q, q * b / float(base["Kprime_m_per_day"])


def case_config(settings: dict[str, Any], direction: str, peclet: float, gradient: float = 0.0) -> dict[str, Any]:
    config = copy.deepcopy(load(settings["base_config"]))
    config["name"] = settings["name"]
    config["domain"] = copy.deepcopy(settings["domain"])
    config["forcing"]["recharge_m_per_day"] = float(settings["recharge_m_per_day"])
    config["forcing"]["evaporation"]["E0_m_per_day"] = float(settings["E0_m_per_day"])
    config["forcing"]["wells"] = copy.deepcopy(settings["wells"])
    config["transport"] = copy.deepcopy(settings["transport"])
    config["time"] = copy.deepcopy(settings["time"])
    _, dh = leakage(settings, peclet)
    # Vertical datum shift (all elevations and heads together): the heads are near zero, so
    # the round-off of h and H is far below the small leakage of Pe' = 0.1.
    shift = float(settings.get("vertical_datum_shift_m", 0.0))
    for key in ("z1_m", "zs_m"):
        config["fields"][key] = float(config["fields"][key]) + shift
    config["transport"]["fields"]["H_reference_m"] = float(config["transport"]["fields"]["H_reference_m"]) + shift
    h = float(settings["upper_head_m"]) + shift
    H = h - dh if direction == "down" else h + dh
    config["initial"] = {"h_m": h, "H_m": H}
    for side in ("west", "east", "south", "north"):
        config["boundaries"]["upper"][side] = {"type": "dirichlet", "head_m": h}
        config["boundaries"]["lower"][side] = {"type": "dirichlet", "head_m": H}
    if gradient != 0.0:
        # Regional flow along x: west and east faces at h0 +- i L / 2, south and north no flow.
        half = 0.5 * float(gradient) * float(config["domain"]["length_x_m"])
        for group, value in (("upper", h), ("lower", H)):
            config["boundaries"][group]["west"]["head_m"] = value + half
            config["boundaries"][group]["east"]["head_m"] = value - half
            config["boundaries"][group]["south"] = {"type": "no_flow"}
            config["boundaries"][group]["north"] = {"type": "no_flow"}
    return config


def summary(out: dict[str, Any], area: np.ndarray, Kp: float, bp: float) -> dict[str, float]:
    a = area / area.sum()
    res = {
        "J_minus_kg_per_day": float(np.sum(out["J_minus_kg_per_day"])),
        "J_plus_kg_per_day": float(np.sum(out["J_plus_kg_per_day"])),
        "aquitard_mass_kg": float(out["aquitard_mass_kg"]),
        "c1_mean_g_per_l": float(np.sum(a * out["c1_g_per_l"])),
        "c2_mean_g_per_l": float(np.sum(a * out["c2_g_per_l"])),
        "mean_qL_m_per_day": float(np.sum(a * Kp * (out["h_m"] - out["H_m"]) / bp)),
    }
    if "c1_adjacent_g_per_l" in out:
        res["c1_adjacent_mean_g_per_l"] = float(np.sum(a * out["c1_adjacent_g_per_l"]))
        res["c2_adjacent_mean_g_per_l"] = float(np.sum(a * out["c2_adjacent_g_per_l"]))
    return res


def tag(g: float, d: str, p: float) -> str:
    return f"i{g:g}_{d}_Pe{p:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description="T10c: AA error.")
    parser.add_argument("--config", default="t10c_aa_error.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t10c_aa_error.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t10c_aa_error.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t10c", args.log)
    try:
        import flopy

        settings = load(args.config)
        combos = [(g, d, p) for g in settings["regional_gradients"] for d in settings["directions"]
                  for p in settings["peclet_values"]]
        layerings = {L["label"]: L for L in settings["horizon_layerings"]}
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            fo, fm = {}, {}
            for g, d, p in combos:
                config = case_config(settings, d, p, g)
                fo[(g, d, p)] = pool.submit(run_ours, config)
                for name, L in layerings.items():
                    case = {"label": f"{tag(g, d, p)}_{name}", "Na": int(settings["Na"]), "Ng": int(L["Ng"]),
                            "horizon_ratio": float(L["horizon_ratio"]),
                            "advection": "UPSTREAM", "xt3d": False, "kh_factor": 1.0,
                            "horizon_atv_m": float(settings["horizon_atv_m"])}
                    fm[(g, d, p, name)] = pool.submit(run_mf6, settings, config, case)
            ours = {k: v.result() for k, v in fo.items()}
            mf = {k: v.result() for k, v in fm.items()}
        base = load(settings["base_config"])["fields"]
        Kp, bp = float(base["Kprime_m_per_day"]), float(base["bprime_m"])
        grid = Grid.from_config(case_config(settings, "down", 1.0))
        area = grid.area_m2
        ref = settings["reference_layering"]
        pair = settings["layering_convergence_pair"]
        table = []
        for g, d, p in combos:
            q, dh = leakage(settings, p)
            for t_index, out in enumerate(ours[(g, d, p)]["outputs"]):
                s_ours = summary(out, area, Kp, bp)
                row = {"regional_gradient": g, "direction": d, "peclet_target": p,
                       "qL_target_m_per_day": q if d == "down" else -q, "head_difference_m": dh,
                       "time_day": out["time_day"], "aquisalt": s_ours, "mf6": {}, "relative": {}}
                for name in layerings:
                    s_mf = summary(mf[(g, d, p, name)]["outputs"][t_index], area, Kp, bp)
                    row["mf6"][name] = s_mf
                    row["relative"][name] = {
                        "J_minus": rel(s_ours["J_minus_kg_per_day"], s_mf["J_minus_kg_per_day"]),
                        "J_plus": rel(s_ours["J_plus_kg_per_day"], s_mf["J_plus_kg_per_day"]),
                        "aquitard_mass": rel(s_ours["aquitard_mass_kg"], s_mf["aquitard_mass_kg"]),
                        "c1_face_vs_adjacent": rel(s_ours["c1_mean_g_per_l"], s_mf["c1_adjacent_mean_g_per_l"]),
                        "c1_face_vs_average": rel(s_ours["c1_mean_g_per_l"], s_mf["c1_mean_g_per_l"]),
                        "c2_face_vs_adjacent": rel(s_ours["c2_mean_g_per_l"], s_mf["c2_adjacent_mean_g_per_l"]),
                        "c2_face_vs_average": rel(s_ours["c2_mean_g_per_l"], s_mf["c2_mean_g_per_l"]),
                    }

                def between(a: str, b: str) -> dict[str, Any]:
                    ra, rb = row["mf6"][a], row["mf6"][b]
                    return {
                        "J_minus": rel(ra["J_minus_kg_per_day"], rb["J_minus_kg_per_day"]),
                        "J_plus": rel(ra["J_plus_kg_per_day"], rb["J_plus_kg_per_day"]),
                        "aquitard_mass": rel(ra["aquitard_mass_kg"], rb["aquitard_mass_kg"]),
                        "c1_adjacent": rel(ra["c1_adjacent_mean_g_per_l"], rb["c1_adjacent_mean_g_per_l"]),
                    }

                if "Ng5" in layerings and "Ng10" in layerings:
                    row["mf6_Ng5_vs_Ng10"] = between("Ng5", "Ng10")
                row[f"mf6_{pair[0]}_vs_{pair[1]}"] = between(pair[0], pair[1])
                table.append(row)
                note(logger, f"T10c {tag(g, d, p)} t={out['time_day']:g}: rel({ref}) {row['relative'][ref]}")
        disc = {f"{tag(g, d, p)}_{name}": {"gwf": max(abs(x) for x in v["gwf_percent_discrepancy"]),
                                           "gwt": max(abs(x) for x in v["gwt_percent_discrepancy"])}
                for (g, d, p, name), v in mf.items()}
        result = {
            "description": settings["description"],
            "versions": {"flopy": flopy.__version__, "mf6": mf6_version()},
            "relative_definition": "(aquisalt - MF6) / |MF6|; '+' aquisalt gives more; MF6 values stored",
            "reference_layering": ref,
            "horizon_layerings": settings["horizon_layerings"],
            "table": table,
            "mf6_max_abs_percent_discrepancy": disc,
            "notes": settings["notes"],
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
