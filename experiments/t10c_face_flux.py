"""T10c self-check: face-flux diagnosis of the J- difference with a regional gradient.

In T10c with i = 0.001 the aquisalt - MF6 difference of J- (5-8 % at Pe' = 0.1) equals
q_L c2 with a q_L difference that does not depend on Pe'. One output step (365 days) of
one case (configs/t10c_aa_error.json, ``face_flux_case``) is taken apart: boundary inflow
and outflow per side and horizon in both models, the leakage through the aquitard, and the
aquisalt boundary flows recomputed with the conductance of the initial saturated
thickness (as the MF6 GHB). Reads the MF6 files written by t10c_aa_error.py.

Output: results/json/t10c_face_flux.json, results/log/t10c_face_flux.log.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.balance import _side_face_rates
from aquisalt.flow import FlowModel
from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t10c_aa_error import case_config

SIDES = ("west", "east", "south", "north")


def ours(config: dict[str, Any], time_day: float) -> dict[str, Any]:
    grid = Grid.from_config(config)
    model = FlowModel(config)
    for step in model.iterate_steps(transport_fluxes=False):
        if step["time_day"] == time_day:
            break
    h = np.asarray(step["h"]).reshape(grid.shape)
    H = np.asarray(step["H"]).reshape(grid.shape)
    f = config["fields"]
    K1, z1 = float(f["K1_m_per_day"]), float(f["z1_m"])
    T_now = K1 * (h - z1)
    T_init = np.full(grid.shape, K1 * (float(config["initial"]["h_m"]) - z1))
    T2 = np.full(grid.shape, float(f["T2_m2_per_day"]))
    res: dict[str, Any] = {"time_day": step["time_day"]}
    for label, heads, T, group in (("upper", h, T_now, "upper"), ("upper_initial_thickness", h, T_init, "upper"),
                                   ("lower", H, T2, "lower")):
        res[label] = {}
        for side in SIDES:
            q = _side_face_rates(heads, config["boundaries"][group][side], side, grid, T)
            res[label][side] = 0.0 if q is None else float(np.sum(q))
    qL = np.asarray(step["qL_m_per_day"]).reshape(grid.shape)
    res["leakage_down_m3_per_day"] = float(np.sum(qL * grid.area_m2))
    res["h_west_column_mean_m"] = float(np.mean(h[:, 0]))
    res["h_east_column_mean_m"] = float(np.mean(h[:, -1]))
    return res


def mf6(ws: Path, config: dict[str, Any], case: dict[str, Any], time_day: float) -> dict[str, Any]:
    import flopy

    from ._mf6 import _layers

    grid = Grid.from_config(config)
    ny, nx = grid.shape
    ncpl = ny * nx
    lay = _layers(config, case)
    kind = lay["kind"]
    cbc = flopy.utils.CellBudgetFile(str(ws / "gwf.cbc"), precision="double")
    times = cbc.get_times()
    k = int(np.argmin(np.abs(np.asarray(times) - time_day)))
    kstpkper = cbc.get_kstpkper()[k]
    ghb = cbc.get_data(text="GHB", kstpkper=kstpkper)[0]
    res: dict[str, Any] = {"time_day": float(times[k]), "upper": {s: 0.0 for s in SIDES}, "lower": {s: 0.0 for s in SIDES}}
    for node, q in zip(ghb["node"], ghb["q"]):
        n = int(node) - 1
        layer, cell = divmod(n, ncpl)
        row, col = divmod(cell, nx)
        group = "upper" if kind[layer] == "upper" else "lower"
        side = "west" if col == 0 else "east" if col == nx - 1 else "north" if row == 0 else "south"
        res[group][side] += float(q)
    from flopy.mf6.utils import MfGrdFile

    grb = MfGrdFile(str(ws / "gwf.dis.grb"), verbose=False)
    ia, ja = np.asarray(grb.ia), np.asarray(grb.ja)
    flowja = np.asarray(cbc.get_data(text="FLOW-JA-FACE", kstpkper=kstpkper)[0]).ravel()
    lower_top = [n for n, x in enumerate(kind) if x == "lower"][0]
    aq_bottom = [n for n, x in enumerate(kind) if x == "aquitard"][-1]
    total = 0.0
    for cell in range(ncpl):
        n = lower_top * ncpl + cell
        row = ja[ia[n]:ia[n + 1]]
        total += float(flowja[ia[n] + int(np.flatnonzero(row == aq_bottom * ncpl + cell)[0])])
    res["leakage_down_m3_per_day"] = total
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="T10c face-flux diagnosis.")
    parser.add_argument("--config", default="t10c_aa_error.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t10c_face_flux.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t10c_face_flux.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t10c_face_flux", args.log)
    try:
        settings = load(args.config)
        spec = settings["face_flux_case"]
        g, d, p, name = float(spec["gradient"]), spec["direction"], float(spec["peclet"]), spec["layering"]
        layering = next(L for L in settings["horizon_layerings"] if L["label"] == name)
        config = case_config(settings, d, p, g)
        case = {"Na": int(settings["Na"]), "Ng": int(layering["Ng"]), "horizon_ratio": float(layering["horizon_ratio"])}
        t = float(spec["time_day"])
        a = ours(config, t)
        ws = ROOT / settings["workspace"] / f"i{g:g}_{d}_Pe{p:g}_{name}"
        m = mf6(ws, config, case, t)
        diff = {group: {s: a[group][s] - m[group][s] for s in SIDES} for group in ("upper", "lower")}
        diff_init = {s: a["upper_initial_thickness"][s] - m["upper"][s] for s in SIDES}
        area = float(Grid.from_config(config).area_m2.sum())
        result = {
            "description": "face-flux diagnosis (one output step) of the T10c J- difference with a regional gradient",
            "case": spec,
            "aquisalt": a,
            "mf6": m,
            "difference_aquisalt_minus_mf6_m3_per_day": diff,
            "difference_with_initial_thickness_conductance_m3_per_day": diff_init,
            "net_boundary_difference_upper_m3_per_day": float(sum(diff["upper"].values())),
            "net_boundary_difference_lower_m3_per_day": float(sum(diff["lower"].values())),
            "leakage_difference_m3_per_day": a["leakage_down_m3_per_day"] - m["leakage_down_m3_per_day"],
            "leakage_difference_per_area_m_per_day": (a["leakage_down_m3_per_day"] - m["leakage_down_m3_per_day"]) / area,
        }
        note(logger, f"T10c face flux: {result}")
        save(args.json, result, settings, started)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
