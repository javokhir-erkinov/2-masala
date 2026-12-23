"""The aquisalt density leakage in one vertical column against MF6 BUY.

Hypothesis of the author (tested here, not assumed): aquisalt h is the water table of the
upper horizon (p = 0 at z = h) and H the head of the lower horizon at the elevation z_H;
the freshwater head of a hydrostatic column changes with depth, dh_f/dz = -eps c, so
the freshwater heads at the aquitard faces are

    h_f(z_t) = h + eps c1 (h - z_t),     h_f(z_b) = H - eps c2 (z_b - z_H),

and the leakage (positive downward) through the aquitard with mean concentration c'_m is

    q_L = K'/b' [h - H + eps (c1 (h - z_t) + c'_m b' + c2 (z_b - z_H))]          ("columns").

The single-mean density option uses only q_L = K' [(h - H)/b' + eps c_mean]       ("6a").

(1) Hydrostatic equilibrium: one column, MF6 BUY with a constant head only in the top
    layer and no other boundary; steady state, so every flow is zero and the MF6 heads are
    its hydrostatic heads. They are compared with the hand-computed hydrostatic profile,
    converted to aquisalt h, H, and both formulas are evaluated.
(2) Steady leakage: constant heads in all upper layers (hydraulic head h) and all lower
    layers (hydraulic head equivalent to H at z_H), several h - H, two contrasts; the MF6
    leakage is compared with both formulas.

MF6 BUY solves for hydraulic heads, h_hyd = p/(rho g) + z with the cell density; in a
layer group of uniform concentration the hydrostatic h_hyd is constant, and
h_f = h_hyd (1 + eps c) - eps c z.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t10_mf6 import EXE, mf6_version


def geometry(settings: dict[str, Any]) -> dict[str, Any]:
    t10 = load(settings["t10_config"])
    base = load(t10["base_config"])
    f = base["fields"]
    b2 = float(t10["transport"]["fields"]["b2_m"])
    z_t = float(f["z1_m"])
    bprime = float(f["bprime_m"])
    z_b = z_t - bprime
    h = float(settings["water_table_m"])
    ng, na = int(settings["Ng"]), int(settings["Na"])
    upper_bottoms = [z_t + (h - z_t) * (ng - 1 - k) / ng for k in range(ng)]
    aquitard_bottoms = [z_t - bprime * (k + 1) / na for k in range(na)]
    lower_bottoms = [z_b - b2 * (k + 1) / ng for k in range(ng)]
    botm = upper_bottoms + aquitard_bottoms + lower_bottoms
    zs = float(f["zs_m"])
    tops = [zs] + botm[:-1]
    kind = ["upper"] * ng + ["aquitard"] * na + ["lower"] * ng
    # cell centres; the top (convertible) layer is saturated up to h
    centres = [0.5 * (min(top, h) + bot) if n == 0 else 0.5 * (top + bot) for n, (top, bot) in enumerate(zip(tops, botm))]
    return {
        "zs_m": zs, "z_t_m": z_t, "z_b_m": z_b, "bprime_m": bprime, "b2_m": b2, "lower_bottom_m": z_b - b2,
        "K1": float(f["K1_m_per_day"]), "Kprime": float(f["Kprime_m_per_day"]), "K2": float(f["T2_m2_per_day"]) / b2,
        "botm": botm, "tops": tops, "kind": kind, "centres": centres, "nlay": len(botm),
    }


def z_H_value(geo: dict[str, Any], definition: str) -> float:
    return {"top": geo["z_b_m"], "mid": geo["z_b_m"] - 0.5 * geo["b2_m"], "bottom": geo["lower_bottom_m"]}[definition]


def pressure_head(z: float, h: float, geo: dict[str, Any], c: dict[str, float], eps: float) -> float:
    """p/(rho0 g) of the hydrostatic column with water table h (hand computation)."""
    z_t, z_b = geo["z_t_m"], geo["z_b_m"]
    a1, ap, a2 = 1.0 + eps * c["c1"], 1.0 + eps * c["cprime"], 1.0 + eps * c["c2"]
    if z >= z_t:
        return a1 * (h - z)
    if z >= z_b:
        return a1 * (h - z_t) + ap * (z_t - z)
    return a1 * (h - z_t) + ap * (z_t - z_b) + a2 * (z_b - z)


def layer_concentrations(geo: dict[str, Any], c: dict[str, float]) -> np.ndarray:
    return np.array([c["c1"] if k == "upper" else c["cprime"] if k == "aquitard" else c["c2"] for k in geo["kind"]])


def leakage_formulas(h: float, H: float, geo: dict[str, Any], c: dict[str, float], eps: float, z_H: float) -> dict[str, float]:
    Kp, bp = geo["Kprime"], geo["bprime_m"]
    z_t, z_b = geo["z_t_m"], geo["z_b_m"]
    return {
        "6a_aquifers": Kp * ((h - H) / bp + eps * 0.5 * (c["c1"] + c["c2"])),
        "6a_aquitard": Kp * ((h - H) / bp + eps * c["cprime"]),
        "columns": Kp / bp * (h - H + eps * (c["c1"] * (h - z_t) + c["cprime"] * bp + c["c2"] * (z_b - z_H))),
        "columns_terms_m": {
            "upper_eps_c1_(h-z_t)": eps * c["c1"] * (h - z_t),
            "aquitard_eps_cprime_bprime": eps * c["cprime"] * bp,
            "lower_eps_c2_(z_b-z_H)": eps * c["c2"] * (z_b - z_H),
        },
    }


def run_mf6(ws: Path, geo: dict[str, Any], conc: np.ndarray, chd: list[tuple[int, float]], strt: np.ndarray,
            settings: dict[str, Any]) -> dict[str, Any]:
    import flopy

    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    eps, rho0 = float(settings["epsilon_m3_per_kg"]), float(settings["rho0_kg_per_m3"])
    ims = settings["mf6_ims"]
    nlay = geo["nlay"]
    side = float(np.sqrt(float(settings["column_area_m2"])))
    sim = flopy.mf6.MFSimulation(sim_name="sim", sim_ws=str(ws), exe_name=EXE, verbosity_level=0)
    flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=1, perioddata=[(1.0, 1, 1.0)])
    gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf", save_flows=True)
    ims_f = flopy.mf6.ModflowIms(sim, filename="gwf.ims", pname="ims_gwf", complexity="COMPLEX",
                                 outer_dvclose=ims["outer_dvclose"], outer_maximum=ims["outer_maximum"],
                                 inner_dvclose=ims["inner_dvclose"], rcloserecord=ims["inner_rclose"],
                                 inner_maximum=ims["inner_maximum"], linear_acceleration="BICGSTAB")
    sim.register_ims_package(ims_f, ["gwf"])
    flopy.mf6.ModflowGwfdis(gwf, nlay=nlay, nrow=1, ncol=1, delr=side, delc=side, top=geo["zs_m"], botm=geo["botm"])
    kk = np.array([geo["K1"] if k == "upper" else geo["Kprime"] if k == "aquitard" else geo["K2"] for k in geo["kind"]])
    icell = [1 if n == 0 else 0 for n in range(nlay)]
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=icell, k=kk, k33=kk, save_flows=True)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=icell, ss=0.0, sy=0.0, steady_state={0: True})
    flopy.mf6.ModflowGwfic(gwf, strt=strt.reshape(nlay, 1, 1))
    flopy.mf6.ModflowGwfbuy(gwf, denseref=rho0, nrhospecies=1,
                            packagedata=[(0, eps * rho0, 0.0, "gwt", "CONCENTRATION")])
    flopy.mf6.ModflowGwfchd(gwf, auxiliary=["CONCENTRATION"], pname="CHD-1",
                            stress_period_data={0: [((n, 0, 0), float(v), float(conc[n])) for n, v in chd]})
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="gwf.hds", budget_filerecord="gwf.cbc",
                           saverecord=[("HEAD", "LAST"), ("BUDGET", "LAST")], printrecord=[("BUDGET", "LAST")])
    gwt = flopy.mf6.ModflowGwt(sim, modelname="gwt")
    ims_t = flopy.mf6.ModflowIms(sim, filename="gwt.ims", pname="ims_gwt", complexity="COMPLEX",
                                 outer_dvclose=1e-10, outer_maximum=50, inner_dvclose=1e-11,
                                 rcloserecord=1e-10, inner_maximum=200, linear_acceleration="BICGSTAB")
    sim.register_ims_package(ims_t, ["gwt"])
    flopy.mf6.ModflowGwtdis(gwt, nlay=nlay, nrow=1, ncol=1, delr=side, delc=side, top=geo["zs_m"], botm=geo["botm"])
    flopy.mf6.ModflowGwtic(gwt, strt=conc.reshape(nlay, 1, 1))
    flopy.mf6.ModflowGwtmst(gwt, porosity=0.3)
    flopy.mf6.ModflowGwtadv(gwt, scheme="UPSTREAM")
    flopy.mf6.ModflowGwtcnc(gwt, stress_period_data={0: [((n, 0, 0), float(conc[n])) for n in range(nlay)]})
    flopy.mf6.ModflowGwtssm(gwt, sources=[("CHD-1", "AUX", "CONCENTRATION")])
    flopy.mf6.ModflowGwtoc(gwt, concentration_filerecord="gwt.ucn", saverecord=[("CONCENTRATION", "LAST")])
    flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea="gwf", exgmnameb="gwt", filename="sim.gwfgwt")
    sim.write_simulation(silent=True)
    ok, _ = sim.run_simulation(silent=True)
    if not ok:
        raise RuntimeError(f"MF6 failed in {ws}")
    listing = (ws / "gwf.lst").read_text(encoding="utf-8", errors="replace")
    import re

    pd = [float(v) for v in re.findall(r"PERCENT DISCREPANCY\s*=\s*([-+0-9.Ee]+)", listing)]
    heads = gwf.output.head().get_data().reshape(nlay)
    cbc = gwf.output.budget()
    chd_rec = cbc.get_data(text="CHD")[0]
    chd_q = {int(node) - 1: float(q) for node, _, q in zip(chd_rec["node"], chd_rec["node2"], chd_rec["q"])}
    ja = cbc.get_data(text="FLOW-JA-FACE")[0].ravel()
    conc_out = gwt.output.concentration().get_data().reshape(nlay)
    return {"heads_m": heads.tolist(), "chd_q_m3_per_day": chd_q, "max_abs_flow_ja_face_m3_per_day": float(np.max(np.abs(ja))),
            "percent_discrepancy": pd, "concentration_g_per_l": conc_out.tolist()}


def hydrostatic_test(settings: dict[str, Any], geo: dict[str, Any], ws_root: Path, logger) -> dict[str, Any]:
    eps = float(settings["epsilon_m3_per_kg"])
    hs = settings["hydrostatic"]
    c = {"c1": float(hs["c1_g_per_l"]), "cprime": float(hs["cprime_g_per_l"]), "c2": float(hs["c2_g_per_l"])}
    h = float(settings["water_table_m"])
    conc = layer_concentrations(geo, c)
    # hand-computed hydraulic heads at the cell centres (constant within each group)
    hyd = np.array([pressure_head(z, h, geo, c, eps) / (1.0 + eps * cc) + z for z, cc in zip(geo["centres"], conc)])
    mf6 = run_mf6(ws_root / "hydrostatic", geo, conc, [(0, h)], hyd, settings)
    heads = np.array(mf6["heads_m"])
    lower = [n for n, k in enumerate(geo["kind"]) if k == "lower"]
    out: dict[str, Any] = {
        "concentrations_g_per_l": c,
        "water_table_m": h,
        "mf6": mf6,
        "hand_hydraulic_heads_m": hyd.tolist(),
        "max_abs_mf6_minus_hand_hydraulic_head_m": float(np.max(np.abs(heads - hyd))),
        "freshwater_head_profile_m": {
            "z_t": pressure_head(geo["z_t_m"], h, geo, c, eps) + geo["z_t_m"],
            "z_b": pressure_head(geo["z_b_m"], h, geo, c, eps) + geo["z_b_m"],
        },
        "by_z_H": {},
    }
    for definition in settings["z_H_alternatives"]:
        z_H = z_H_value(geo, definition)
        H_hand = pressure_head(z_H, h, geo, c, eps) + z_H
        # from the MF6 lower-layer hydraulic heads: h_f = h_hyd (1 + eps c2) - eps c2 z
        H_mf6 = [heads[n] * (1.0 + eps * c["c2"]) - eps * c["c2"] * z_H for n in lower]
        H_from_mf6 = float(np.mean(H_mf6))
        out["by_z_H"][definition] = {
            "z_H_m": z_H,
            "H_hand_m": H_hand,
            "H_from_mf6_m": H_from_mf6,
            "H_from_mf6_spread_m": float(np.max(H_mf6) - np.min(H_mf6)),
            "h_minus_H_hand_m": h - H_hand,
            "qL_hand_heads_m_per_day": leakage_formulas(h, H_hand, geo, c, eps, z_H),
            "qL_mf6_heads_m_per_day": leakage_formulas(h, H_from_mf6, geo, c, eps, z_H),
        }
        q = out["by_z_H"][definition]["qL_hand_heads_m_per_day"]
        note(logger, f"hydrostatic z_H={definition}: H={H_hand:.9f} m; qL 6a_aquifers={q['6a_aquifers']:.6e} "
                     f"6a_aquitard={q['6a_aquitard']:.6e} columns={q['columns']:.3e} m/day")
    note(logger, f"hydrostatic MF6: max|flow|={mf6['max_abs_flow_ja_face_m3_per_day']:.3e}, "
                 f"max|h_mf6 - h_hand|={out['max_abs_mf6_minus_hand_hydraulic_head_m']:.3e} m")
    return out


def column_cases(settings: dict[str, Any], geo: dict[str, Any], ws_root: Path, logger) -> list[dict[str, Any]]:
    eps = float(settings["epsilon_m3_per_kg"])
    h = float(settings["water_table_m"])
    z_H = z_H_value(geo, settings["z_H_definition"])
    area = float(settings["column_area_m2"])
    rows = []
    for contrast in settings["column_cases"]["contrasts"]:
        c = {"c1": float(contrast["c1_g_per_l"]), "cprime": float(contrast["cprime_g_per_l"]), "c2": float(contrast["c2_g_per_l"])}
        conc = layer_concentrations(geo, c)
        for dh in settings["column_cases"]["head_differences_m"]:
            for density in (False, True):
                cc = c if density else {"c1": 0.0, "cprime": 0.0, "c2": 0.0}
                H = h - float(dh)
                H_hyd = (H + eps * cc["c2"] * z_H) / (1.0 + eps * cc["c2"])
                chd = [(n, h if k == "upper" else H_hyd) for n, k in enumerate(geo["kind"]) if k != "aquitard"]
                strt = np.array([h if k == "upper" else H_hyd if k == "lower" else 0.5 * (h + H_hyd) for k in geo["kind"]])
                label = f"{contrast['label']}_dh{dh:g}_{'buy' if density else 'off'}"
                mf6 = run_mf6(ws_root / label, geo, conc if density else np.zeros_like(conc), chd, strt, settings)
                upper_in = sum(q for n, q in mf6["chd_q_m3_per_day"].items() if geo["kind"][n] == "upper")
                lower_in = sum(q for n, q in mf6["chd_q_m3_per_day"].items() if geo["kind"][n] == "lower")
                q_mf6 = upper_in / area
                f = leakage_formulas(h, H, geo, cc, eps, z_H)
                rows.append({"label": label, "contrast": contrast["label"], "h_minus_H_m": float(dh), "density": density,
                             "H_m": H, "lower_hydraulic_head_m": H_hyd,
                             "qL_mf6_m_per_day": q_mf6, "mf6_upper_plus_lower_chd_m3_per_day": upper_in + lower_in,
                             "mf6_percent_discrepancy": mf6["percent_discrepancy"],
                             "qL_formulas_m_per_day": f, "mf6_heads_m": mf6["heads_m"]})
                note(logger, f"{label}: MF6 {q_mf6:.6e}, 6a {f['6a_aquifers']:.6e}, columns {f['columns']:.6e} m/day")
    # density effect = (with density) - (without) for each contrast and h - H
    effects = []
    for contrast in settings["column_cases"]["contrasts"]:
        for dh in settings["column_cases"]["head_differences_m"]:
            on = next(r for r in rows if r["contrast"] == contrast["label"] and r["h_minus_H_m"] == float(dh) and r["density"])
            off = next(r for r in rows if r["contrast"] == contrast["label"] and r["h_minus_H_m"] == float(dh) and not r["density"])
            d_mf6 = on["qL_mf6_m_per_day"] - off["qL_mf6_m_per_day"]
            e = {"contrast": contrast["label"], "h_minus_H_m": float(dh), "delta_qL_mf6_m_per_day": d_mf6}
            for key in ("6a_aquifers", "6a_aquitard", "columns"):
                d = on["qL_formulas_m_per_day"][key] - off["qL_formulas_m_per_day"][key]
                e[f"delta_qL_{key}_m_per_day"] = d
                e[f"delta_qL_{key}_minus_mf6_percent_of_mf6"] = 100.0 * (d - d_mf6) / d_mf6
            for key in ("6a_aquifers", "6a_aquitard", "columns"):
                q = on["qL_formulas_m_per_day"][key]
                e[f"qL_{key}_minus_mf6_percent_of_mf6"] = (100.0 * (q - on["qL_mf6_m_per_day"]) / on["qL_mf6_m_per_day"]
                                                          if on["qL_mf6_m_per_day"] != 0 else None)
            e["ratio_mf6_to_6a_aquifers"] = d_mf6 / e["delta_qL_6a_aquifers_m_per_day"]
            effects.append(e)
            note(logger, f"effect {contrast['label']} dh={dh}: MF6 {d_mf6:.6e}, columns {e['delta_qL_columns_m_per_day']:.6e} "
                         f"({e['delta_qL_columns_minus_mf6_percent_of_mf6']:+.3f}%), 6a {e['delta_qL_6a_aquifers_m_per_day']:.6e} "
                         f"(MF6/6a {e['ratio_mf6_to_6a_aquifers']:.3f})")
    return rows, effects


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="t6b_column.json")
    parser.add_argument("--output", default=str(JSON_DIR / "t6b_column.json"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    settings = load(args.config)
    logger = logger_for("t6b_column", LOG_DIR / "t6b_column.log")
    geo = geometry(settings)
    ws_root = ROOT / settings["workspace"]
    import flopy

    hydro = hydrostatic_test(settings, geo, ws_root, logger)
    rows, effects = column_cases(settings, geo, ws_root, logger)
    result = {
        "description": settings["description"],
        "versions": {"flopy": flopy.__version__, "mf6": mf6_version()},
        "formulas": {
            "6a": "q_L = K' [(h - H)/b' + eps c_mean], c_mean = (c1 + c2)/2 (6a_aquifers) or c' (6a_aquitard)",
            "columns": "q_L = K'/b' [h - H + eps (c1 (h - z_t) + c' b' + c2 (z_b - z_H))]",
            "positive": "downward, m/day (column area 1 m2, so m3/day = m/day)",
        },
        "geometry": {k: v for k, v in geo.items() if k not in ("kind",)},
        "z_H_definition": settings["z_H_definition"],
        "hydrostatic": hydro,
        "column_runs": rows,
        "density_effects": effects,
    }
    save(Path(args.output), result, settings, started)
    note(logger, f"written {args.output}")
    close_logger(logger)


if __name__ == "__main__":
    main()
