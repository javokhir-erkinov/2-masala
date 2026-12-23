"""Tables T12, T16, T16b, T17 for tools/tables.py.

Each table is built only if its result JSON exists. Numbers come from JSON keys (listed under
each table by tables.table)."""
from __future__ import annotations

from pathlib import Path

JSON = Path(__file__).resolve().parents[1] / "results" / "json"


def _exists(name: str) -> bool:
    return (JSON / name).exists()


def t12(get, fmt, table) -> list[str]:
    f = "t12_picard.json"
    if not _exists(f):
        return []
    cases = list(get(f, "cases"))
    package = "stop_max_normalized_residual_package" in get(f, f"cases/{cases[0]}/summary")
    rows = []
    for c in cases:
        s = f"cases/{c}/summary"
        row = [c, c.split("_")[0][1:] + " mm/day",
               (f, f"{s}/steps", "int"), (f, f"{s}/picard_max", "int"), (f, f"{s}/picard_mean", "g3")]
        if package:
            row.append((f, f"{s}/stop_max_normalized_residual_package", "g3"))
        row += [(f, f"{s}/stop_max_normalized_algebraic_residual", "g2"),
                (f, f"{s}/stop_max_abs_water_residual_m3", "g4"),
                (f, f"{s}/stop_max_water_relative_residual_to_wells", "g4"),
                (f, f"{s}/max_abs_salt_relative_residual", "g2"),
                (f, f"{s}/max_regime_switched_cells_per_iteration", "int")]
        rows.append(row)
    header = ["Case", "$E_0$", "steps", "Picard max", "Picard mean"]
    if package:
        header.append("normalized residual at stop (package criterion)")
    header += ["$\\|r\\|/\\|b\\|$ at stop (legacy)", "water residual max, m³", "water residual / well volume",
               "salt relative residual max", "cells switching regime, max"]
    return [table(
        "T12: Picard iteration under hard conditions",
        "base scenario water and salt, $z_s=h_0+\\Delta_c+0.05$ m (water table 5 cm below the evaporation limit, "
        "rising water table), 5 years; $\\tau$ = 1, 10, 30 days, $\\nu$ = 1 (2 only for $E_0=10$, $\\tau=30$)",
        header, rows, [f"{f}: cases/<case>/summary/*"])]


def t16b(get, fmt, table) -> list[str]:
    f = "t16b_water.json"
    if not _exists(f):
        return []
    out = []
    rows = []
    for r in ("200", "500", "1000"):
        rows.append([f"{r} m",
                     (f, f"item1_stored_orders/theis/{r}|100/p", "g3"),
                     (f, f"item1_stored_orders/hantush/{r}|100/p", "g3"),
                     (f, f"item2_hantush_6km/orders/{r}|100/p", "g3")])
    out.append(table(
        "T16b: grid order $p$ of the water model",
        "Theis and Hantush, $S=10^{-4}$, $\\Delta x$ = 50, 25, 12.5 m (central region with uniform spacing), $t$ = 100 days; "
        "$p=\\log_2(|s_{2\\Delta x}-s_{\\Delta x}|/|s_{\\Delta x}-s_{\\Delta x/2}|)$. Part 1: stored water-test results "
        "(central region 2×2 km); part 2: Hantush, central region 6×6 km (new run)",
        ["$r$", "Theis (part 1)", "Hantush, 2 km (part 1)", "Hantush, 6 km (part 2)"], rows,
        [f"{f}: item1_stored_orders/<theis|hantush>/<r>|100/p", f"{f}: item2_hantush_6km/orders/<r>|100/p"],
        note="The Hantush drawdown is steady: $p$ is the same at $t$ = 1 and 10 days (in the JSON). Second order holds "
             "only for the central region with uniform spacing."))
    rows = [[g, (f, f"item4_time_step_growth/max_over_points/{g}", "pctu3"),
             (f, f"item4_time_step_growth/runs/{g}/steps", "int")] for g in ("1.2", "1.1", "1.05", "1.025")]
    out.append(table(
        "T16b, part 4: time-step growth ratio $g$ and time error",
        "Theis, $\\Delta x$ = 25 m, first step 0.001 day, reference — Richardson from the two smallest $g$ "
        "(error $\\propto(g-1)$); points $r$ = 200, 500, 1000 m, $t$ = 1, 10, 100 days",
        ["$g$", "relative time error, max", "steps"], rows,
        [f"{f}: item4_time_step_growth/max_over_points/<g>", f"{f}: item4_time_step_growth/runs/<g>/steps"],
        note="None of the tested $g$ reached the target $5\\cdot10^{-4}$ (`largest_ratio_below_target`: null)."))
    return out


def t17(get, fmt, table) -> list[str]:
    f = "t17_well_grid.json"
    if not _exists(f):
        return []
    grids = ("50", "25", "12.5", "6.25")
    recs = get(f, "water/6.25/records")
    idx = {(r.get("r_m", "w"), r["t_day"]): i for i, r in enumerate(recs)}

    def cell(g, key, field, spec):
        rec = get(f, f"water/{g}/records[{idx[key]}]")
        if key[0] != "w" and not rec.get("available", True):
            return "— ($r<\\Delta x_w$)"
        return (f, f"water/{g}/records[{idx[key]}]/{field}", spec)

    rows = [[f"{g} m"] + [cell(g, (r, 100.0), "point_rel_err", "pct3") for r in (25.0, 50.0, 100.0, 300.0)]
            + [(f, f"water/{g}/records[{idx[('w', 100.0)]}]/rel_err_at_r_e", "pct3")] for g in grids]
    out = [table(
        "T17: cell size $\\Delta x_w$ around the well — water (Hantush–Jacob)",
        "water-test physical setting ($S_2=10^{-4}$, $K'=0.02$ m/day, domain 160 km), uniform cells of size $\\Delta x_w$ "
        "around the well, growth ≤1.2 outside; $t$ = 100 days; signed relative error at a point",
        ["$\\Delta x_w$", "$r$ = 25 m", "50 m", "100 m", "300 m", "well cell vs $r_e=0.2\\Delta x_w$"], rows,
        [f"{f}: water/<dx_w>/records[i]/point_rel_err (r_m, t_day = 100)", f"{f}: water/<dx_w>/records[i]/rel_err_at_r_e"],
        note="Self-check: on the finest grid the largest error at $r\\ge2\\Delta x_w$ is %s, water test 3 gives %s "
             "(`self_check`)." % (fmt(get(f, "self_check/max_abs_point_rel_err_r_ge_2dx"), "pctu3"),
                                  fmt(get(f, "self_check/benchmark_max_err"), "pctu3")))]
    rows = [[f"{g} m", (f, f"salt/{g}/values[-1]/c2_well_g_per_l", "g6"),
             (f, f"salt/{g}/values[-1]/well_salt_cumulative_kg", "g7"),
             (f, f"salt/{g}/balance_summary/max_salt_relative_residual", "g3")] for g in grids]
    out.append(table(
        "T17: cell size around the well — salt (20 years)",
        "base scenario (T7 setting, domain 34.65 km), uniform cells in a 500 m wide region around the well (the 2 km central region of T5 is not kept)",
        ["$\\Delta x_w$", "$c_2$ in the well cell, g/l", "salt taken by the well, kg", "salt balance relative residual, max"], rows,
        [f"{f}: salt/<dx_w>/values[-1]/*", f"{f}: salt/<dx_w>/balance_summary/max_salt_relative_residual"]))
    return out


T16_METRICS = (("cum_J_minus_net_kg", "cumulative net $J^-$, kg"), ("lower_mass_kg", "lower layer salt mass, kg"),
               ("c2_well_g_per_l", "$c_2$ in the well cell, g/l"))


def t16(get, fmt, table) -> list[str]:
    f = "t16_gci.json"
    if not _exists(f):
        return []
    fallback = bool(get(f, "trial/fallback_used"))
    rows = []
    for m, name in T16_METRICS:
        g = f"gci/{m}"
        d = get(f, g)
        digits = "g10" if m == "lower_mass_kg" else "g7"
        row = [name, (f, f"{g}/phi[2]", digits), (f, f"{g}/phi[1]", digits), (f, f"{g}/phi[0]", digits)]
        if "p" in d:
            row += [(f, f"{g}/p", "g3"), (f, f"{g}/phi_extrapolated", digits), (f, f"{g}/GCI_fine_percent", "g3"),
                    (f, f"{g}/asymptotic_ratio", "g6"), "yes" if d["oscillatory"] else "no"]
        else:
            row += ["not determined (difference 0)"] + ["—"] * 4
        rows.append(row)
    cond = ("base scenario (T9 setting, homogeneous case a), 20 years; L1/L2/L3: central cell 50/25/12.5 m, "
            "$M$ = 10/20/40, $\\tau_{max}$ = 10/5/2.5 days, refined together; $r_{21}$, $r_{32}$ — actual cell ratios; "
            "Celik et al. (2008), $F_s=1.25$")
    cond += ("; L3 refined only in the central region (8 hour rule)" if fallback else
             "; L3 fully refined (trial estimate %s hours < 8)" % fmt(get(f, "trial/estimate_hours"), "g3"))
    out = [table(
        "T16: grid convergence index (GCI)", cond,
        ["Quantity", "L1", "L2", "L3", "$p$", "Richardson value", "GCI$_{fine}$, %", "asymptotic ratio",
         "oscillatory"], rows,
        [f"{f}: gci/<metric>/phi[0..2] (0 — L3), p, phi_extrapolated, GCI_fine_percent, asymptotic_ratio, oscillatory"],
        note="An asymptotic ratio $\\mathrm{GCI}_{32}/(r_{21}^p\\,\\mathrm{GCI}_{fine})\\approx1$ means the solution is in the "
             "asymptotic range. The refinement changes space, time and $M$ together: $p$ is the combined order.")]
    rows = [[name, (f, f"heterogeneous_two_grids/{m}/L1", "g10" if m == "lower_mass_kg" else "g7"),
             (f, f"heterogeneous_two_grids/{m}/L2", "g10" if m == "lower_mass_kg" else "g7"),
             (f, f"heterogeneous_two_grids/{m}/relative_difference_L2_L1", "pct3"),
             (f, f"heterogeneous_two_grids/{m}/homogeneous_relative_difference_L2_L1", "pct3")] for m, name in T16_METRICS]
    out.append(table(
        "T16: discontinuous $K_1$ and $K'$ window (T9 d) — two grids",
        "T9 d case (heterogeneous $K_1(x,y)$ + $K'$ window), L1 and L2, 20 years; no order computed",
        ["Quantity", "L1", "L2", "$(L2-L1)/L2$", "$(L2-L1)/L2$ in the homogeneous case"], rows,
        [f"{f}: heterogeneous_two_grids/<metric>/*"] + (["t16_window_check.json: levels/<L>/window_area_m2"]
                                                         if _exists("t16_window_check.json") else []),
        note=_window_note(get, fmt)))
    out += t16_v10(get, fmt, table)
    return out


def t16_v10(get, fmt, table) -> list[str]:
    """T9 d with the area-fraction window on L1, L2, L3."""
    f = "t16_gci_v10.json"
    if not _exists(f):
        return []
    h = "heterogeneous_two_grids"
    rows = []
    for m, name in T16_METRICS:
        digits = "g10" if m == "lower_mass_kg" else "g7"
        rows.append([name, (f, f"{h}/{m}/L1", digits), (f, f"{h}/{m}/L2", digits), (f, f"{h}/{m}/L3", digits),
                     (f, f"{h}/{m}/relative_difference_L2_L1", "pct3"), (f, f"{h}/{m}/relative_difference_L3_L2", "pct3"),
                     (f, f"{h}/{m}/difference_ratio_L2L1_over_L3L2", "g3"),
                     (f, f"{h}/{m}/homogeneous_relative_difference_L3_L2", "pct3")])
    out = [table(
        "T16: T9 d case, area-fraction window — three grids",
        "heterogeneous $K_1(x,y)$ + $K'$ window, $K'=K'_0(1+99\\varphi)$; window area 40 000 m² on every grid; "
        "L1/L2/L3, 20 years",
        ["Quantity", "L1", "L2", "L3", "$(L2-L1)/L2$", "$(L3-L2)/L3$", "$\\lvert L2-L1\\rvert/\\lvert L3-L2\\rvert$",
         "homogeneous $(L3-L2)/L3$"], rows,
        [f"{f}: {h}/<metric>/L1, L2, L3, relative_difference_*, difference_ratio_L2L1_over_L3L2"],
        note="$\\lvert L2-L1\\rvert/\\lvert L3-L2\\rvert>1$: the difference decreases with grid refinement.")]
    rows = [[lv, (f, f"{h}/window_per_level/{lv}/window_area_m2", "int"),
             (f, f"{h}/window_per_level/{lv}/window_cells_full", "int"),
             (f, f"{h}/window_per_level/{lv}/window_cells_boundary", "int"),
             (f, f"{h}/window_per_level/{lv}/window_share_of_salt_down", "g4"),
             (f, f"{h}/window_per_level/{lv}/salt_down_boundary_cells_share", "g3")] for lv in ("L1", "L2", "L3")]
    out.append(table(
        "T16 (area-fraction window): window cells and the salt passed through them", "T9 d, 20 years; shares relative to the total downward $J^-$",
        ["Grid", "window area, m²", "full cells", "boundary cells", "window share ($\\sum\\varphi J^-$)",
         "boundary cells share"], rows,
        [f"{f}: {h}/window_per_level/<L>/*"],
        note="A boundary cell has a single aquitard salt column (window and background parts mix) — an approximation."))
    return out


def _window_note(get, fmt) -> str | None:
    w = "t16_window_check.json"
    if not _exists(w):
        return None
    return ("Note: the $K'$ window consists of the cells whose centre lies inside the square, so its area depends on the grid: "
            "%s m² on L1 (%s of the nominal area), %s m² on L2 (%s); %s m² on the T9 grid. The L1–L2 difference includes "
            "the difference of the window area and is not grid convergence. Recomputed with the area fraction in the next table."
            % (fmt(get(w, "levels/L1/window_area_m2"), "int"), fmt(get(w, "levels/L1/window_area_over_nominal"), "pctu2"),
               fmt(get(w, "levels/L2/window_area_m2"), "int"), fmt(get(w, "levels/L2/window_area_over_nominal"), "pctu2"),
               fmt(get(w, "t9_own_grid/window_area_m2"), "int")))


def tables(get, fmt, table) -> list[str]:
    out = []
    out += t12(get, fmt, table)
    out += t16(get, fmt, table)
    out += t16b(get, fmt, table)
    out += t17(get, fmt, table)
    return out
