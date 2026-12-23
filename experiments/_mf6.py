"""MODFLOW 6 (GWF + GWT) twin of the aquisalt model on the same horizontal grid.

Layers from top: the upper horizon (``Ng`` model layers, the top one convertible; equal
thicknesses, or growing geometrically away from the aquitard with ``horizon_ratio``), the
aquitard (``Na`` layers of thickness b'/Na, K33 = K', K_h = kh_factor * K'), the lower
horizon (``Ng`` layers, total thickness b2, K = T2 / b2). All values come from the
aquisalt configuration (water ``fields``, ``forcing``, ``boundaries``, ``transport``) and
from the case dictionary; nothing physical is set here.

Correspondence with aquisalt (differences are listed in ``model_notes``):
- Dirichlet heads at the outer faces -> GHB on the edge cells with conductance
  K b dy / (dx / 2); b of the upper layer is the initial saturated thickness h0 - z1;
- recharge with c_R (RCH + SSM aux); evaporation E = E0 (1 - delta / delta_c) (EVT,
  linear segment, nu = 1 only) leaving its salt (SSM AUXMIXED, aux concentration 0);
- boundary inflow at the boundary concentration, outflow at the cell concentration
  (GHB + SSM aux), the well in the lower horizon (WEL);
- mass storage: porosity Sy in the upper horizon (aquisalt W1 = Sy (h - z1)), n' in the
  aquitard, n2 in the lower horizon; GWT has no elastic water storage term (TM 6-A61).
Time steps: aquisalt.flow.step_plan, one stress period per step.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.flow import step_plan
from aquisalt.grid import Grid

MODEL_NOTES = [
    "GHB conductance of the upper horizon uses the initial saturated thickness (aquisalt: the current one)",
    "MF6 adds the vertical resistance of half of each horizon cell (K33 of the horizon) to the aquitard",
    "MF6 has horizontal flow and diffusion (diffc) in the aquitard layers; aquisalt has none",
    "MF6 vertical dispersion/diffusion between a horizon cell centre and the aquitard uses half the horizon thickness; "
    "aquisalt takes c' = c1 (c2) at the aquitard faces (fully mixed horizon)",
    "GWT storage has no elastic (S2 (H - H_r)) term; aquisalt W2 = n2 b2 + S2 (H - H_r)",
]


def _layers(config: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    f = config["fields"]
    zs, z1 = float(f["zs_m"]), float(f["z1_m"])
    h0 = float(config["initial"]["h_m"])
    bprime = float(f["bprime_m"])
    b2 = float(config["transport"]["fields"]["b2_m"])
    ng = int(case.get("Ng", 1))
    na = int(case["Na"])
    ratio = float(case.get("horizon_ratio", 1.0))
    # Horizon layer thicknesses as fractions, the first one next to the aquitard; ratio > 1
    # grows them geometrically away from the aquitard (ratio = 1: equal parts).
    w = np.array([ratio**k for k in range(ng)])
    frac = w / w.sum()
    # Upper horizon (initial saturated thickness h0 - z1, the top layer reaches zs): from the
    # aquitard up, cumulative fractions.
    up_from_aq = np.concatenate([[0.0], np.cumsum(frac)])  # 0 .. 1 from z1 upwards
    upper_bottoms = [z1 + (h0 - z1) * float(up_from_aq[ng - 1 - k]) for k in range(ng)]
    aquitard_bottoms = [z1 - bprime * (k + 1) / na for k in range(na)]
    lower_top = z1 - bprime
    lower_bottoms = [lower_top - b2 * float(np.sum(frac[: k + 1])) for k in range(ng)]
    if ratio == 1.0:  # equal parts, written exactly
        upper_bottoms = [z1 + (h0 - z1) * (ng - 1 - k) / ng for k in range(ng)]
        lower_bottoms = [lower_top - b2 * (k + 1) / ng for k in range(ng)]
    botm = upper_bottoms + aquitard_bottoms + lower_bottoms
    tops = [zs] + botm[:-1]
    kind = ["upper"] * ng + ["aquitard"] * na + ["lower"] * ng
    return {"botm": botm, "tops": tops, "kind": kind, "ng": ng, "na": na, "nlay": len(botm)}


def build_simulation(config: dict[str, Any], case: dict[str, Any], mf6: dict[str, Any], ws: Path, exe: str):
    """Write the MF6 simulation for one case; returns (sim, info)."""
    import flopy

    grid = Grid.from_config(config)
    ny, nx = grid.shape
    f = config["fields"]
    t = config["transport"]
    tf = t["fields"]
    lay = _layers(config, case)
    nlay = lay["nlay"]
    kind = lay["kind"]
    evap = config["forcing"]["evaporation"]
    if float(evap.get("nu", 1.0)) != 1.0:
        raise ValueError("MF6 EVT twin needs nu = 1 (linear segment)")
    for group in ("upper", "lower"):
        for side, b in config["boundaries"][group].items():
            if b["type"] not in ("dirichlet", "no_flow"):
                raise ValueError("MF6 twin supports Dirichlet and no-flow boundaries only")
    plan = step_plan(config["time"])
    outputs = [float(v) for v in config["time"]["output_days"]]
    out_periods = [k for k, (_, end) in enumerate(plan) if end in outputs]
    save_all = bool(case.get("save_all_steps", False))

    delr = np.asarray(grid.dx_m, dtype=float)
    delc = np.asarray(grid.dy_m, dtype=float)[::-1]  # MF6 row 0 is the north row
    K1, Kp = float(f["K1_m_per_day"]), float(f["Kprime_m_per_day"])
    K2 = float(f["T2_m2_per_day"]) / float(tf["b2_m"])
    kh = {"upper": K1, "aquitard": float(case.get("kh_factor", 1.0)) * Kp, "lower": K2}
    kv = {"upper": K1, "aquitard": Kp, "lower": K2}
    k = np.array([kh[x] for x in kind])
    k33 = np.array([kv[x] for x in kind])
    icelltype = [1 if (x == "upper" and n == 0) else 0 for n, x in enumerate(kind)]
    b2 = float(tf["b2_m"])
    ss = np.array([
        float(mf6["upper_Ss_per_m"]) if x == "upper" else
        float(mf6["aquitard_Ss_per_m"]) if x == "aquitard" else float(f["S2"]) / b2
        for x in kind
    ])
    sy = np.array([float(f["Sy"]) if x == "upper" else 0.0 for x in kind])
    h0, H0 = float(config["initial"]["h_m"]), float(config["initial"]["H_m"])
    strt = np.array([h0 if x == "upper" else H0 if x == "lower" else h0 for x in kind])
    # optional per-layer head offsets (BUY): added to the initial head and to the
    # GHB head of each layer; zero unless the case gives them
    offsets = np.asarray(case.get("layer_head_offsets_m", np.zeros(nlay)), dtype=float)
    if offsets.shape != (nlay,):
        raise ValueError("layer_head_offsets_m needs one value per model layer")
    strt = strt + offsets

    sim = flopy.mf6.MFSimulation(sim_name="sim", sim_ws=str(ws), exe_name=exe, verbosity_level=0)
    flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=len(plan), perioddata=[(dt, 1, 1.0) for dt, _ in plan])
    gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf", save_flows=True)
    # case-level "gwf_ims_override" (config) replaces GWF solver settings of that case only;
    # without it the IMS file is the same as before
    ims = {**mf6["ims"], **case.get("gwf_ims_override", {})}
    gwf_ims_extra = {}
    if "preconditioner_levels" in ims:
        gwf_ims_extra["preconditioner_levels"] = int(ims["preconditioner_levels"])
    if "preconditioner_drop_tolerance" in ims:
        gwf_ims_extra["preconditioner_drop_tolerance"] = float(ims["preconditioner_drop_tolerance"])
    if "under_relaxation" in ims:
        gwf_ims_extra["under_relaxation"] = str(ims["under_relaxation"])
    if "backtracking_number" in ims:
        gwf_ims_extra["backtracking_number"] = int(ims["backtracking_number"])
    # rclose option: "STRICT" unless the case sets "gwf_rclose_strict": false
    gwf_rclose = [ims["gwf_inner_rclose"], "STRICT"] if ims.get("gwf_rclose_strict", True) else ims["gwf_inner_rclose"]
    ims_f = flopy.mf6.ModflowIms(
        sim, filename="gwf.ims", pname="ims_gwf", complexity="COMPLEX", print_option="SUMMARY",
        outer_dvclose=ims["gwf_outer_dvclose"], outer_maximum=ims["outer_maximum"],
        inner_dvclose=ims["gwf_inner_dvclose"], rcloserecord=gwf_rclose,
        inner_maximum=ims["inner_maximum"], linear_acceleration="BICGSTAB",
        **gwf_ims_extra,
    )
    sim.register_ims_package(ims_f, ["gwf"])
    flopy.mf6.ModflowGwfdis(gwf, nlay=nlay, nrow=ny, ncol=nx, delr=delr, delc=delc,
                            top=float(f["zs_m"]), botm=lay["botm"])
    npf_kwargs = dict(icelltype=icelltype, k=k, k33=k33, save_specific_discharge=True, save_saturation=True)
    if mf6.get("cell_averaging"):
        npf_kwargs["alternative_cell_averaging"] = mf6["cell_averaging"]
    flopy.mf6.ModflowGwfnpf(gwf, **npf_kwargs)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=icelltype, ss=ss, sy=sy, transient={0: True})
    flopy.mf6.ModflowGwfic(gwf, strt=np.broadcast_to(strt[:, None, None], (nlay, ny, nx)).copy())
    if case.get("buy"):
        # variable-density flow, rho = denseref + drhodc (c - crhoref); heads are
        # equivalent freshwater heads; no HHFORMULATION_RHS. Boundary packages have no DENSITY
        # aux, so MF6 takes the cell density for them.
        buy = case["buy"]
        flopy.mf6.ModflowGwfbuy(
            gwf, denseref=float(buy["denseref_kg_per_m3"]), nrhospecies=1,
            packagedata=[(0, float(buy["drhodc"]), float(buy["crhoref_g_per_l"]), "gwt", "CONCENTRATION")],
        )

    c_R = float(t["recharge_concentration_g_per_l"])
    rch = [((0, r, c), float(config["forcing"]["recharge_m_per_day"]), c_R) for r in range(ny) for c in range(nx)]
    flopy.mf6.ModflowGwfrch(gwf, auxiliary=["CONCENTRATION"], stress_period_data={0: rch}, pname="RCH-1")
    E0 = float(evap["E0_m_per_day"])
    if E0 > 0:
        evt = [((0, r, c), float(f["zs_m"]), E0, float(evap["delta_critical_m"]), 0.0)
               for r in range(ny) for c in range(nx)]
        flopy.mf6.ModflowGwfevt(gwf, auxiliary=["CONCENTRATION"], stress_period_data={0: evt}, pname="EVT-1")
    # Boundaries: GHB per edge cell and face.
    z1 = float(f["z1_m"])
    cin = t["boundary_inflow_concentration_g_per_l"]
    ghb = []
    upper_layers = [n for n, x in enumerate(kind) if x == "upper"]
    lower_layers = [n for n, x in enumerate(kind) if x == "lower"]

    def thickness(n: int) -> float:
        top = min(lay["tops"][n], h0) if kind[n] == "upper" else lay["tops"][n]
        return max(top - lay["botm"][n], 0.0)

    def side_head(group: str, side: str) -> float | None:
        b = config["boundaries"][group][side]
        if b["type"] == "no_flow":
            return None
        value = b["head_m"]
        if np.ndim(value) != 0:
            raise ValueError("MF6 twin supports scalar boundary heads only")
        return float(value)

    for n in upper_layers + lower_layers:
        group = "upper" if kind[n] == "upper" else "lower"
        kk = K1 if group == "upper" else K2
        b = thickness(n)
        hw, he = side_head(group, "west"), side_head(group, "east")
        hs, hn = side_head(group, "south"), side_head(group, "north")
        if offsets[n] != 0.0:
            hw, he, hs, hn = (None if v is None else v + float(offsets[n]) for v in (hw, he, hs, hn))
        for r in range(ny):
            j = ny - 1 - r
            if hw is not None:
                ghb.append(((n, r, 0), hw, kk * b * grid.dy_m[j] / (grid.dx_m[0] / 2.0), float(cin[group])))
            if he is not None:
                ghb.append(((n, r, nx - 1), he, kk * b * grid.dy_m[j] / (grid.dx_m[-1] / 2.0), float(cin[group])))
        for c in range(nx):
            if hs is not None:
                ghb.append(((n, ny - 1, c), hs, kk * b * grid.dx_m[c] / (grid.dy_m[0] / 2.0), float(cin[group])))
            if hn is not None:
                ghb.append(((n, 0, c), hn, kk * b * grid.dx_m[c] / (grid.dy_m[-1] / 2.0), float(cin[group])))
    flopy.mf6.ModflowGwfghb(gwf, auxiliary=["CONCENTRATION"], stress_period_data={0: ghb}, pname="GHB-1")
    wel = []
    for w in config["forcing"]["wells"]:
        j, i = grid.well_cell(w["x_m"], w["y_m"])
        layers = lower_layers if w["layer"] == "lower" else upper_layers
        share = 1.0 / len(layers)
        for n in layers:
            wel.append(((n, ny - 1 - j, i), -float(w["rate_m3_per_day"]) * share, float(t["injection_concentration_g_per_l"])))
    if wel:
        flopy.mf6.ModflowGwfwel(gwf, auxiliary=["CONCENTRATION"], stress_period_data={0: wel}, pname="WEL-1")
    periods = range(len(plan)) if save_all else out_periods
    flopy.mf6.ModflowGwfoc(
        gwf, head_filerecord="gwf.hds", budget_filerecord="gwf.cbc",
        saverecord={p: [("HEAD", "LAST"), ("BUDGET", "LAST")] for p in periods},
        printrecord={p: [("BUDGET", "LAST")] for p in range(len(plan))},
    )

    gwt = flopy.mf6.ModflowGwt(sim, modelname="gwt", save_flows=True)
    ims_t = flopy.mf6.ModflowIms(
        sim, filename="gwt.ims", pname="ims_gwt", complexity="COMPLEX", print_option="SUMMARY",
        outer_dvclose=ims["gwt_outer_dvclose"], outer_maximum=ims["outer_maximum"],
        inner_dvclose=ims["gwt_inner_dvclose"], rcloserecord=[ims["gwt_inner_rclose"], "STRICT"],
        inner_maximum=ims["inner_maximum"], linear_acceleration="BICGSTAB",
    )
    sim.register_ims_package(ims_t, ["gwt"])
    flopy.mf6.ModflowGwtdis(gwt, nlay=nlay, nrow=ny, ncol=nx, delr=delr, delc=delc,
                            top=float(f["zs_m"]), botm=lay["botm"])
    init = t["initial"]
    c0 = np.array([float(init["c1_g_per_l"]) if x == "upper" else float(init["c2_g_per_l"]) if x == "lower"
                   else float(init["cprime_g_per_l"]) for x in kind])
    flopy.mf6.ModflowGwtic(gwt, strt=np.broadcast_to(c0[:, None, None], (nlay, ny, nx)).copy())
    porosity = np.array([float(f["Sy"]) if x == "upper" else float(tf["n2"]) if x == "lower"
                         else float(tf["nprime"]) for x in kind])
    flopy.mf6.ModflowGwtmst(gwt, porosity=porosity)
    flopy.mf6.ModflowGwtadv(gwt, scheme=case.get("advection", "UPSTREAM"))
    aq_alh = float(case.get("aquitard_alpha_h_m", 0.0))
    aq_ath = float(case.get("aquitard_alpha_th_m", 0.0))
    hz_atv = case.get("horizon_atv_m")

    def per_layer(upper: float, aquitard: float, lower: float) -> np.ndarray:
        return np.array([upper if x == "upper" else aquitard if x == "aquitard" else lower for x in kind])

    flopy.mf6.ModflowGwtdsp(
        gwt,
        xt3d_off=not bool(case.get("xt3d", False)),
        alh=per_layer(float(tf["alpha_L1_m"]), aq_alh, float(tf["alpha_L2_m"])),
        ath1=per_layer(float(tf["alpha_T1_m"]), aq_ath, float(tf["alpha_T2_m"])),
        ath2=per_layer(float(tf["alpha_T1_m"]), aq_ath, float(tf["alpha_T2_m"])),
        alv=per_layer(float(tf["alpha_L1_m"]), float(tf["alphaprime_z_m"]), float(tf["alpha_L2_m"])),
        atv=per_layer(float(tf["alpha_T1_m"] if hz_atv is None else hz_atv), aq_ath,
                      float(tf["alpha_T2_m"] if hz_atv is None else hz_atv)),
        diffc=per_layer(float(tf["Dstar1_m2_per_day"]), float(tf["Dprime_star_m2_per_day"]),
                        float(tf["Dstar2_m2_per_day"])),
    )
    sources = [("RCH-1", "AUX", "CONCENTRATION"), ("GHB-1", "AUX", "CONCENTRATION")]
    if E0 > 0:
        # AUXMIXED: outflow at min(cell, aux) concentration; aux = 0 keeps the salt (plain AUX
        # would remove it at the cell concentration).
        sources.append(("EVT-1", "AUXMIXED", "CONCENTRATION"))
    if wel:
        sources.append(("WEL-1", "AUX", "CONCENTRATION"))
    flopy.mf6.ModflowGwtssm(gwt, sources=sources)
    if "fmi_correction" in case:
        flopy.mf6.ModflowGwtfmi(gwt, flow_imbalance_correction=bool(case["fmi_correction"]))
    flopy.mf6.ModflowGwtoc(
        gwt, concentration_filerecord="gwt.ucn", budget_filerecord="gwt.cbc",
        saverecord={p: [("CONCENTRATION", "LAST"), ("BUDGET", "LAST")] for p in periods},
        printrecord={p: [("BUDGET", "LAST")] for p in range(len(plan))},
    )
    flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea="gwf", exgmnameb="gwt", filename="sim.gwfgwt")
    info = {"plan": plan, "output_periods": list(periods), "layers": lay, "grid": grid,
            "n2": float(tf["n2"]), "nprime": float(tf["nprime"])}
    return sim, info


def percent_discrepancies(listing: Path) -> list[float]:
    """All 'PERCENT DISCREPANCY' values of the budget tables (incremental and cumulative)."""
    text = listing.read_text(encoding="utf-8", errors="replace")
    return [float(v) for v in re.findall(r"PERCENT DISCREPANCY\s*=\s*([-+0-9.Ee]+)", text)]


def read_results(ws: Path, info: dict[str, Any]) -> dict[str, Any]:
    """Per output time: h, H, c1, c2 (thickness-weighted over horizon layers), J- map
    (kg/day per cell, + into the lower horizon), lower-horizon mass n2 b c A, aquitard mass.
    Arrays are returned in aquisalt orientation (row j = south to north)."""
    import flopy
    from flopy.mf6.utils import MfGrdFile

    grid: Grid = info["grid"]
    lay = info["layers"]
    ny, nx = grid.shape
    ncpl = ny * nx
    kind = lay["kind"]
    upper = [n for n, x in enumerate(kind) if x == "upper"]
    aquitard = [n for n, x in enumerate(kind) if x == "aquitard"]
    lower = [n for n, x in enumerate(kind) if x == "lower"]
    hds = flopy.utils.HeadFile(str(ws / "gwf.hds"))
    ucn = flopy.utils.HeadFile(str(ws / "gwt.ucn"), text="CONCENTRATION")
    tcb = flopy.utils.CellBudgetFile(str(ws / "gwt.cbc"), precision="double")
    fcb = flopy.utils.CellBudgetFile(str(ws / "gwf.cbc"), precision="double")
    grb = MfGrdFile(str(ws / "gwf.dis.grb"), verbose=False)
    ia, ja = np.asarray(grb.ia), np.asarray(grb.ja)
    # Connection position of every lower-horizon top cell n to the aquitard bottom cell above.
    top_lower, bottom_aq = lower[0], aquitard[-1]
    first_upper_aq, last_upper = aquitard[0], upper[-1]
    pos_bottom = np.empty(ncpl, dtype=np.int64)
    pos_top = np.empty(ncpl, dtype=np.int64)
    for cell in range(ncpl):
        n = top_lower * ncpl + cell
        m = bottom_aq * ncpl + cell
        row = ja[ia[n]:ia[n + 1]]
        pos_bottom[cell] = ia[n] + int(np.flatnonzero(row == m)[0])
        n2 = first_upper_aq * ncpl + cell
        m2 = last_upper * ncpl + cell
        row2 = ja[ia[n2]:ia[n2 + 1]]
        pos_top[cell] = ia[n2] + int(np.flatnonzero(row2 == m2)[0])
    area = grid.area_m2
    botm, tops = lay["botm"], lay["tops"]
    out = []
    for kper in info["output_periods"]:
        key = (0, kper)
        head = hds.get_data(kstpkper=key)[:, ::-1, :]
        conc = ucn.get_data(kstpkper=key)[:, ::-1, :]
        h = head[upper[0]]
        H = head[lower[0]]
        sat = []
        for n in upper:
            top = np.minimum(tops[n], h)
            sat.append(np.maximum(top - botm[n], 0.0))
        sat = np.array(sat)
        c1 = np.sum(sat * conc[upper], axis=0) / np.sum(sat, axis=0)
        thick_lower = np.array([tops[n] - botm[n] for n in lower])
        c2 = np.sum(thick_lower[:, None, None] * conc[lower], axis=0) / np.sum(thick_lower)
        flowja_t = np.asarray(tcb.get_data(text="FLOW-JA-FACE", kstpkper=key)[0]).ravel()
        flowja_f = np.asarray(fcb.get_data(text="FLOW-JA-FACE", kstpkper=key)[0]).ravel()
        J_minus = flowja_t[pos_bottom].reshape(ny, nx)[::-1, :]  # kg/day into the lower horizon
        J_plus = flowja_t[pos_top].reshape(ny, nx)[::-1, :]  # kg/day into the aquitard from the upper horizon
        q_bottom = flowja_f[pos_bottom].reshape(ny, nx)[::-1, :]  # m3/day into the lower horizon
        out.append({
            "time_day": float(info["plan"][kper][1]),
            "h_m": h, "H_m": H, "c1_g_per_l": c1, "c2_g_per_l": c2,
            "c_layers_g_per_l": conc,
            "c1_adjacent_g_per_l": conc[upper[-1]], "c2_adjacent_g_per_l": conc[lower[0]],
            "J_minus_kg_per_day": J_minus, "J_plus_kg_per_day": J_plus, "q_bottom_m3_per_day": q_bottom,
            "lower_mass_kg": float(np.sum(thick_lower[:, None, None] * conc[lower] * area[None]) * info["n2"]),
            "aquitard_mass_kg": float(sum(np.sum((tops[n] - botm[n]) * conc[n] * area) for n in aquitard) * info["nprime"]),
        })
    return {"outputs": out,
            "gwf_percent_discrepancy": percent_discrepancies(ws / "gwf.lst"),
            "gwt_percent_discrepancy": percent_discrepancies(ws / "gwt.lst")}
