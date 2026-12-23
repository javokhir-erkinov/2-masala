"""T15a open question: where does the aquitard salt difference aquisalt - MF6 come from?

T15a / T10: aquisalt keeps 19-102 % more salt in the aquitard than MF6 with N_a = 10 and one
MF6 layer per horizon (Ng = 1). The reference here is MF6 Na10_G10 (10 horizon layers that
thin towards the aquitard). At every T10 output day the difference is split into

- (a) the MF6 vertical grid error: Ng = 1 against Na10_G10;
- (b) the thickness-averaged (AA) horizon of aquisalt: aquisalt (M = 10) against Na10_G10;
- (c) the aquisalt sublayer count: M = 10 against M_rule "auto" and M = 20.

Decisive test: aquisalt with an added horizon half-cell resistance (dz/2)/(theta D_zz) equal
to the one MF6 Ng = 1 puts between the horizon cell centre and the aquitard (patched into
the aquitard column operator in this script only, the package is not changed; the aquitard
side of the link is unchanged). If it reproduces MF6 Ng = 1, the difference is the MF6
vertical grid error.

Per model and output day: salt in the aquitard, J+ (upper horizon -> aquitard) split into
the advective part q c_upwind and the dispersive remainder, J-, the horizon concentration at
the aquitard top and the aquitard c' profile (domain and central means per layer). For MF6
Ng = 1 also the horizon vertical dispersion (alpha_L, alpha_T, D_m, theta, cell-centre
specific discharge, theta D_zz) and the horizon resistance implied by the MF6 fluxes.

Output: results/json/t10_aquitard_diagnosis.json, results/log/t10_aquitard_diagnosis.log.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from ._mf6 import _layers
from ._scenario import central_mask
from .t10_mf6 import model_config, rel


def _region_sums(values: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    return {"domain": float(np.sum(values)), "central": float(np.sum(values[mask]))}


def _region_means(values: np.ndarray, area: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    return {"domain": float(np.sum(values * area) / np.sum(area)),
            "central": float(np.sum((values * area)[mask]) / np.sum(area[mask]))}


def _stats(values: np.ndarray, area: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    out = _region_means(values, area, mask)
    out.update({"min": float(np.min(values)), "median": float(np.median(values)), "max": float(np.max(values))})
    return out


def _profile(layers: np.ndarray, area: np.ndarray, mask: np.ndarray) -> dict[str, list[float]]:
    """layers: (count, ny, nx), top first; area-weighted means per layer."""
    return {"domain": [float(np.sum(c * area) / np.sum(area)) for c in layers],
            "central": [float(np.sum((c * area)[mask]) / np.sum(area[mask])) for c in layers]}


def _summary(q: np.ndarray, c_horizon: np.ndarray, c_top: np.ndarray, J_plus: np.ndarray, J_minus: np.ndarray,
             mask: np.ndarray) -> dict[str, Any]:
    """q, J in m3/day and kg/day per cell (+ downward); advective part with the upwind value."""
    adv = q * np.where(q > 0, c_horizon, c_top)
    return {"q_top_m3_per_day": _region_sums(q, mask),
            "J_plus_kg_per_day": _region_sums(J_plus, mask),
            "J_plus_advective_kg_per_day": _region_sums(adv, mask),
            "J_plus_dispersive_kg_per_day": _region_sums(J_plus - adv, mask),
            "J_minus_kg_per_day": _region_sums(J_minus, mask)}


def _centre_mean(face: np.ndarray, axis: int, shape: tuple[int, int]) -> np.ndarray:
    """Mean of the interior face values adjacent to each cell along ``axis`` (as MF6 SPDIS)."""
    total = np.zeros(shape)
    count = np.zeros(shape)
    if axis == 1:
        total[:, :-1] += face
        total[:, 1:] += face
        count[:, :-1] += 1
        count[:, 1:] += 1
    else:
        total[:-1, :] += face
        total[1:, :] += face
        count[:-1, :] += 1
        count[1:, :] += 1
    return np.divide(total, count, out=np.zeros(shape), where=count > 0)


def horizon_dzz(theta: float, Dm: float, aL: float, aT: float, qx: np.ndarray, qy: np.ndarray,
                qz: np.ndarray) -> np.ndarray:
    """theta D_zz = theta D_m + (alpha_L q_z^2 + alpha_T (q_x^2 + q_y^2)) / |q| (specific discharge)."""
    q = np.sqrt(qx**2 + qy**2 + qz**2)
    mech = np.divide(aL * qz**2 + aT * (qx**2 + qy**2), q, out=np.zeros_like(q), where=q > 0)
    return theta * Dm + mech


def run_ours(config: dict[str, Any], times: list[float], half: float, resistance: dict[str, Any] | None) -> dict[str, Any]:
    """aquisalt run; with ``resistance`` the horizon half-cell resistance is added to the
    top link of every aquitard column (process-local patch of the column operator)."""
    import aquisalt.transport as transport_module
    from aquisalt.coupling import run_coupled

    started = time.perf_counter()
    grid = Grid.from_config(config)
    shape = grid.shape
    area = grid.area_m2
    well = config["forcing"]["wells"][0]
    mask = central_mask(grid, well["x_m"], well["y_m"], half)
    state: dict[str, Any] = {}
    if resistance is not None:
        f = config["fields"]
        tf = config["transport"]["fields"]
        theta, Dm = float(f["Sy"]), float(tf["Dstar1_m2_per_day"])
        aL, aT = float(tf["alpha_L1_m"]), float(tf["alpha_T1_m"])
        z1 = float(f["z1_m"])
        dz_geometric = float(f["zs_m"]) - z1
        original_operator = transport_module.column_operator
        original_advance = transport_module.TransportModel.advance
        dy = np.asarray(grid.dy_m, dtype=float)
        dx = np.asarray(grid.dx_m, dtype=float)

        def advance(self, step, return_system=False):
            fl = step["fluxes"]
            b = np.asarray(fl["system_head_m"]).reshape(shape) - z1
            east = np.asarray(fl["upper_east_face_m3_per_day"])
            north = np.asarray(fl["upper_north_face_m3_per_day"])
            qx = _centre_mean(east / (dy[:, None] * 0.5 * (b[:, :-1] + b[:, 1:])), 1, shape)
            qy = _centre_mean(north / (dx[None, :] * 0.5 * (b[:-1, :] + b[1:, :])), 0, shape)
            qz = np.asarray(fl["qL_m_per_day"]).reshape(shape)
            dzz = horizon_dzz(theta, Dm, aL, aT, qx, qy, qz)
            dz = np.full(shape, dz_geometric) if resistance["half_cell_thickness"] == "geometric" else b
            state["G"] = (dzz / (0.5 * dz)).ravel()
            state["theta_Dzz"] = dzz
            state["dz"] = dz
            return original_advance(self, step, return_system)

        def column_operator(qL, *args, **kwargs):
            op = original_operator(qL, *args, **kwargs)
            G = state["G"]
            f0, b0 = op.top_forward, op.top_backward
            A = G + np.maximum(qL, 0.0)
            Bh = G + np.maximum(-qL, 0.0)
            f1 = f0 * A / (Bh + f0)
            b1 = b0 * Bh / (Bh + f0)
            diagonal = op.diagonal.copy()
            diagonal[:, 0] += b1 - b0
            return dataclasses.replace(op, diagonal=diagonal, top_forward=f1, top_backward=b1)

        transport_module.TransportModel.advance = advance
        transport_module.column_operator = column_operator

    found: dict[str, Any] = {}

    def callback(step, salt, transport) -> None:
        if step["time_day"] not in times:
            return
        qL = np.asarray(step["fluxes"]["qL_m_per_day"]).reshape(shape)
        c1 = np.asarray(transport.c1).reshape(shape)
        cprime = np.asarray(transport.cprime)  # (cells, M), top first
        layers = np.moveaxis(cprime.reshape(shape + (cprime.shape[1],)), -1, 0)
        J_plus = area * np.asarray(salt["J_top_g_per_m2_day"]).reshape(shape)
        J_minus = area * np.asarray(salt["J_bottom_g_per_m2_day"]).reshape(shape)
        r = _summary(qL * area, c1, layers[0], J_plus, J_minus, mask)
        r["aquitard_mass_kg"] = float(transport.masses(step["h"], step["H"])["aquitard_kg"])
        r["aquitard_layers"] = int(cprime.shape[1])
        r["c_horizon_at_aquitard_g_per_l"] = _region_means(c1, area, mask)
        r["cprime_profile_g_per_l"] = _profile(layers, area, mask)
        if resistance is not None:
            r["horizon_theta_Dzz_m2_per_day"] = _stats(state["theta_Dzz"], area, mask)
            r["horizon_resistance_day_per_m"] = _stats(0.5 * state["dz"] / state["theta_Dzz"], area, mask)
        found[repr(float(step["time_day"]))] = r

    result = run_coupled(config, step_callback=callback)
    missing = [t for t in times if repr(float(t)) not in found]
    if missing:
        raise RuntimeError(f"aquisalt never reached {missing}")
    return {"outputs": found, "aquitard_M_rule": result["aquitard_M_rule"], "wall_time_s": time.perf_counter() - started}


def read_mf6(ws: Path, config: dict[str, Any], case: dict[str, Any], times: list[float], half: float,
             threshold: float) -> dict[str, Any]:
    import flopy
    from flopy.mf6.utils import MfGrdFile

    grid = Grid.from_config(config)
    ny, nx = grid.shape
    ncpl = ny * nx
    area = grid.area_m2
    well = config["forcing"]["wells"][0]
    mask = central_mask(grid, well["x_m"], well["y_m"], half)
    lay = _layers(config, case)
    kind, botm, tops = lay["kind"], lay["botm"], lay["tops"]
    upper = [n for n, x in enumerate(kind) if x == "upper"]
    aquitard = [n for n, x in enumerate(kind) if x == "aquitard"]
    lower = [n for n, x in enumerate(kind) if x == "lower"]
    f = config["fields"]
    tf = config["transport"]["fields"]
    hds = flopy.utils.HeadFile(str(ws / "gwf.hds"))
    ucn = flopy.utils.HeadFile(str(ws / "gwt.ucn"), text="CONCENTRATION")
    tcb = flopy.utils.CellBudgetFile(str(ws / "gwt.cbc"), precision="double")
    fcb = flopy.utils.CellBudgetFile(str(ws / "gwf.cbc"), precision="double")
    grb = MfGrdFile(str(ws / "gwf.dis.grb"), verbose=False)
    ia, ja = np.asarray(grb.ia), np.asarray(grb.ja)

    def positions(n_layer: int, m_layer: int) -> np.ndarray:
        pos = np.empty(ncpl, dtype=np.int64)
        for cell in range(ncpl):
            n = n_layer * ncpl + cell
            row = ja[ia[n]:ia[n + 1]]
            pos[cell] = ia[n] + int(np.flatnonzero(row == m_layer * ncpl + cell)[0])
        return pos

    pos_top = positions(aquitard[0], upper[-1])  # into the top aquitard cell from the upper horizon
    pos_bottom = positions(lower[0], aquitard[-1])  # into the lower horizon from the aquitard
    saved = np.asarray(ucn.get_times())
    nnodes = len(kind) * ncpl
    out: dict[str, Any] = {}
    for t in times:
        k = int(np.argmin(np.abs(saved - t)))
        if abs(saved[k] - t) > 1e-6 * t:
            raise RuntimeError(f"{ws.name}: no saved step at {t} day (nearest {saved[k]})")
        key = ucn.get_kstpkper()[k]
        head = hds.get_data(kstpkper=key)[:, ::-1, :]
        conc = ucn.get_data(kstpkper=key)[:, ::-1, :]
        flowja_t = np.asarray(tcb.get_data(text="FLOW-JA-FACE", kstpkper=key)[0]).ravel()
        flowja_f = np.asarray(fcb.get_data(text="FLOW-JA-FACE", kstpkper=key)[0]).ravel()
        J_plus = flowja_t[pos_top].reshape(ny, nx)[::-1, :]
        J_minus = flowja_t[pos_bottom].reshape(ny, nx)[::-1, :]
        q_top = flowja_f[pos_top].reshape(ny, nx)[::-1, :]
        h = head[upper[0]]
        sat = np.array([np.maximum(np.minimum(tops[n], h) - botm[n], 0.0) for n in upper])
        c1_mean = np.sum(sat * conc[upper], axis=0) / np.sum(sat, axis=0)
        c_adj, c_top = conc[upper[-1]], conc[aquitard[0]]
        r = _summary(q_top, c_adj, c_top, J_plus, J_minus, mask)
        nprime = float(tf["nprime"])
        r["aquitard_mass_kg"] = float(sum(np.sum((tops[n] - botm[n]) * conc[n] * area) for n in aquitard) * nprime)
        r["aquitard_layers"] = len(aquitard)
        r["horizon_layers"] = len(upper)
        r["c_horizon_at_aquitard_g_per_l"] = _region_means(c_adj, area, mask)
        r["c1_thickness_mean_g_per_l"] = _region_means(c1_mean, area, mask)
        r["cprime_profile_g_per_l"] = _profile(conc[aquitard], area, mask)
        # Horizon vertical dispersion of the upper cell next to the aquitard (MF6 SPDIS).
        spd = fcb.get_data(text="DATA-SPDIS", kstpkper=key)[0]
        comp = {}
        for name in ("qx", "qy", "qz"):
            full = np.zeros(nnodes)
            full[np.asarray(spd["node"]) - 1] = np.asarray(spd[name])
            comp[name] = full.reshape(len(kind), ny, nx)[:, ::-1, :]
        n_adj, n_aq = upper[-1], aquitard[0]
        qx, qy, qz = (comp[c][n_adj] for c in ("qx", "qy", "qz"))
        theta = float(f["Sy"])
        dzz_h = horizon_dzz(theta, float(tf["Dstar1_m2_per_day"]), float(tf["alpha_L1_m"]), float(tf["alpha_T1_m"]),
                            qx, qy, qz)
        dz_geom = tops[n_adj] - botm[n_adj]
        dz_sat = sat[-1]
        aq_alh = float(case.get("aquitard_alpha_h_m", 0.0))
        qa = {c: comp[c][n_aq] for c in ("qx", "qy", "qz")}
        qa_mag = np.sqrt(qa["qx"] ** 2 + qa["qy"] ** 2 + qa["qz"] ** 2)
        rz = np.divide(qa["qz"] ** 2, qa_mag**2, out=np.ones_like(qa_mag), where=qa_mag > 0)
        al_a = aq_alh * (1.0 - rz) + float(tf["alphaprime_z_m"]) * rz
        dzz_a = nprime * float(tf["Dprime_star_m2_per_day"]) + np.divide(
            al_a * qa["qz"] ** 2, qa_mag, out=np.zeros_like(qa_mag), where=qa_mag > 0)
        delta = tops[n_aq] - botm[n_aq]
        R_a = 0.5 * delta / dzz_a
        adv = q_top * np.where(q_top > 0, c_adj, c_top)
        contrast = c_adj - c_top
        use = np.abs(contrast) > threshold
        C = np.divide((J_plus - adv) / area, contrast, out=np.full_like(contrast, np.nan), where=use)
        R_implied = 1.0 / C - R_a
        R_geom = 0.5 * dz_geom / dzz_h
        R_sat = 0.5 * dz_sat / dzz_h
        r["horizon_vertical_dispersion"] = {
            "alpha_L_vertical_alv_m": float(tf["alpha_L1_m"]),
            "alpha_T_vertical_atv_m": float(tf["alpha_T1_m"]),
            "D_m_m2_per_day": float(tf["Dstar1_m2_per_day"]),
            "theta_Sy": theta,
            "upper_cell_geometric_thickness_m": float(dz_geom),
            "upper_cell_saturated_thickness_m": _stats(dz_sat, area, mask),
            "q_z_cell_centre_m_per_day": _stats(qz, area, mask),
            "abs_q_horizontal_cell_centre_m_per_day": _stats(np.sqrt(qx**2 + qy**2), area, mask),
            "v_z_pore_m_per_day": _stats(qz / theta, area, mask),
            "theta_D_zz_m2_per_day": _stats(dzz_h, area, mask),
            "theta_D_m_m2_per_day": theta * float(tf["Dstar1_m2_per_day"]),
            "R_horizon_geometric_day_per_m": _stats(R_geom, area, mask),
            "R_horizon_saturated_day_per_m": _stats(R_sat, area, mask),
            "R_aquitard_half_cell_day_per_m": _stats(R_a, area, mask),
            "cells_used_for_implied": int(np.sum(use)),
            "R_implied_over_R_geometric_median": float(np.nanmedian((R_implied / R_geom)[use])) if np.any(use) else None,
            "R_implied_over_R_saturated_median": float(np.nanmedian((R_implied / R_sat)[use])) if np.any(use) else None,
            "R_implied_over_R_geometric_p10_p90": [float(v) for v in np.nanpercentile((R_implied / R_geom)[use], [10, 90])] if np.any(use) else None,
        }
        out[repr(float(t))] = r
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Aquitard salt difference aquisalt - MF6.")
    parser.add_argument("--config", default="t10_aquitard_diagnosis.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t10_aquitard_diagnosis.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t10_aquitard_diagnosis.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t10_aquitard_diagnosis", args.log)
    try:
        settings = load(args.config)
        t10 = load(settings["t10_config"])
        times = [float(t) for t in t10["time"]["output_days"]]
        half = float(t10["central_half_width_m"])
        threshold = float(settings["contrast_threshold_g_per_l"])
        cases = {c["label"]: c for c in t10["cases"]}

        def ours_config(run: dict[str, Any]) -> dict[str, Any]:
            config = model_config(t10, int(run["M_min"]))
            config["transport"]["aquitard"] = {"M_min": int(run["M_min"]), "M_rule": run["M_rule"]}
            return config

        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {run["label"]: pool.submit(run_ours, ours_config(run), times, half,
                                                 settings["horizon_resistance"] if run["horizon_resistance"] else None)
                       for run in settings["ours_runs"]}
            mf = {}
            for label in settings["mf6_cases"]:
                case = cases[label]
                mf[label] = read_mf6(ROOT / t10["workspace"] / label, model_config(t10, int(case["Na"])), case,
                                     times, half, threshold)
                note(logger, f"MF6 {label}: aquitard {[mf[label][repr(t)]['aquitard_mass_kg'] for t in times]}")
            ours = {k: f.result() for k, f in futures.items()}
        for label, r in ours.items():
            note(logger, f"aquisalt {label}: aquitard {[r['outputs'][repr(t)]['aquitard_mass_kg'] for t in times]}, "
                         f"M {[r['outputs'][repr(t)]['aquitard_layers'] for t in times]}, {r['wall_time_s']:.0f} s")

        ref, single = settings["reference_case"], settings["single_layer_case"]
        a_ref = settings["aquisalt_reference_run"]
        table = []
        for t in times:
            key = repr(t)
            row: dict[str, Any] = {"time_day": t}
            for quantity, pick in (("aquitard_mass_kg", lambda r: r["aquitard_mass_kg"]),
                                   ("J_plus_domain_kg_per_day", lambda r: r["J_plus_kg_per_day"]["domain"]),
                                   ("J_plus_central_kg_per_day", lambda r: r["J_plus_kg_per_day"]["central"]),
                                   ("J_minus_central_kg_per_day", lambda r: r["J_minus_kg_per_day"]["central"])):
                G = pick(mf[ref][key])
                N1 = pick(mf[single][key])
                A10 = pick(ours[a_ref]["outputs"][key])
                v = {k: pick(r["outputs"][key]) for k, r in ours.items()}
                parts = {
                    "a_mf6_grid_Ng1_minus_reference": N1 - G,
                    "b_AA_aquisalt_M10_minus_reference": A10 - G,
                    "c_M_auto_minus_M10": v["Mauto"] - A10,
                    "c_M20_minus_M10": v["M20"] - A10,
                }
                total = A10 - N1  # the T15a difference (aquisalt M10 - MF6 Ng = 1)
                row[quantity] = {
                    "reference_mf6_G10": G, "mf6_Ng1": N1, "aquisalt": v,
                    "parts_absolute": parts,
                    "parts_relative_to_reference": {k: x / abs(G) for k, x in parts.items()},
                    "total_aquisalt_M10_minus_mf6_Ng1": total,
                    "sum_b_minus_a": parts["b_AA_aquisalt_M10_minus_reference"] - parts["a_mf6_grid_Ng1_minus_reference"],
                    "residual_total_minus_sum": total - (parts["b_AA_aquisalt_M10_minus_reference"]
                                                         - parts["a_mf6_grid_Ng1_minus_reference"]),
                    "decisive_test": {
                        "aquisalt_M10_Rh": v["M10_Rh"],
                        "relative_to_mf6_Ng1": rel(v["M10_Rh"], N1),
                        "aquisalt_M10_relative_to_mf6_Ng1": rel(A10, N1),
                        "share_of_T15a_difference_removed": (A10 - v["M10_Rh"]) / total if total != 0 else None,
                    },
                }
            table.append(row)
        horizontal: dict[str, Any] = {}
        for label in settings["mf6_cases"]:
            if float(cases[label].get("kh_factor", 1.0)) != 1.0:
                horizontal[f"mf6|{label}"] = {repr(t): rel(mf[label][repr(t)]["aquitard_mass_kg"],
                                                           mf[single][repr(t)]["aquitard_mass_kg"]) for t in times}
        t15a_path = ROOT / settings["t15a_json"]
        if t15a_path.exists():
            t15a = json.loads(t15a_path.read_text(encoding="utf-8"))
            for row in t15a["rows"]:
                horizontal.setdefault(f"t15a|{row['case']}", {})[repr(float(row["time_day"]))] = \
                    row["relative_mf6_vs_mf6_reference"]["aquitard_mass_kg"]
        layers = {label: {repr(t): rel(mf[label][repr(t)]["aquitard_mass_kg"], mf[single][repr(t)]["aquitard_mass_kg"])
                          for t in times}
                  for label in settings["mf6_cases"]
                  if int(cases[label].get("Ng", 1)) == 1 and float(cases[label].get("kh_factor", 1.0)) == 1.0}
        for row in table:
            note(logger, f"t={row['time_day']}: {row['aquitard_mass_kg']}")
        result = {
            "description": settings["description"],
            "times_day": times,
            "relative_definition": "(x - reference) / |reference|",
            "sign_convention": "q, J+ and J- positive downward (J+ into the aquitard, J- into the lower horizon)",
            "table": table,
            "mf6_aquitard_layers_effect_relative_to_Na10_Ng1": layers,
            "horizontal_flow_effect_on_aquitard_mass_relative": horizontal,
            "aquisalt": ours,
            "mf6": mf,
            "notes": settings["notes"],
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
