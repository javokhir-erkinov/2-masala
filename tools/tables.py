"""Build results/tables/tables.md: parameter table and T1-T18 tables.

Usage: python tools/tables.py [--out results/tables/tables.md]

Every number in a table is read from a JSON file by a key path; the key paths are listed
under each table. Path syntax: dict keys separated by "/", list index "[3]" or "[-1]",
list-of-records selection "[key=value]". Missing JSON files or keys stop the script
(a table is never filled by hand). Number format: decimal point, 4 significant digits
unless the spec gives another format.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON = ROOT / "results" / "json"
CONFIGS = ROOT / "configs"
RERUN_PREFIX = "t11_"  # configs of the short reruns

_cache: dict[Path, object] = {}
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def load(name: str):
    path = (CONFIGS / name[len("configs/"):]) if name.startswith("configs/") else JSON / name
    if path not in _cache:
        _cache[path] = json.loads(path.read_text(encoding="utf-8"))
    return _cache[path]


def get(name: str, path: str):
    obj = load(name)
    for part in re.findall(r"[^/\[\]]+|\[[^\]]*\]", path):
        if part.startswith("["):
            inner = part[1:-1]
            if "=" in inner:
                k, v = inner.split("=", 1)
                matches = [r for r in obj if str(r.get(k)) == v]
                if len(matches) != 1:
                    raise KeyError(f"{name}: {path}: {len(matches)} records with {k}={v}")
                obj = matches[0]
            else:
                obj = obj[int(inner)]
        else:
            if part not in obj:
                raise KeyError(f"{name}: {path}: no key {part!r}")
            obj = obj[part]
    return obj


def fmt(v, spec: str = "g4") -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, str):
        return v
    if spec == "int":
        return f"{int(round(v)):,}".replace(",", " ")
    if spec.startswith("pct"):
        unsigned = spec.startswith("pctu")
        d = int(spec[4:] if unsigned else spec[3:] or 2)
        p = 100.0 * v
        if p != 0 and abs(p) < 10.0 ** -d:
            d = -int(math.floor(math.log10(abs(p)))) + 1
        s = f"{p:.{d}f}%" if unsigned else f"{p:+.{d}f}%"
    elif spec.startswith("f"):
        s = f"{v:.{int(spec[1:])}f}"
    else:
        n = int(spec[1:])
        if v == 0:
            return "0"
        e = int(math.floor(math.log10(abs(v))))
        if -3 <= e < 6:
            s = f"{v:.{max(n - 1 - e, 0)}f}"
            if "." in s:
                s = s.rstrip("0").rstrip(".")
        else:
            m = round(v / 10 ** e, n - 1)
            if abs(m) >= 10:
                e += 1
                m = round(v / 10 ** e, n - 1)
            ms = f"{m:.{n - 1}f}".rstrip("0").rstrip(".")
            return f"{ms}·10{str(e).translate(SUPERSCRIPT)}".replace("-", "−")
    ip, _, fp = s.partition(".")
    sign = ip[0] if ip[:1] in "+-" else ""
    ip = ip.lstrip("+-")
    if len(ip) > 4:
        ip = f"{int(ip):,}".replace(",", " ")
    return sign.replace("-", "−") + ip + ("." + fp if fp else "")


def table(title: str, conditions: str, header: list[str], rows: list[list], keys: list[str], note: str = "") -> str:
    """rows: cells are str (text) or (file, path[, fmt]) tuples."""
    out = [f"### {title}", "", f"Conditions: {conditions}", "", "| " + " | ".join(header) + " |",
           "|" + "---|" * len(header)]
    for row in rows:
        cells = []
        for c in row:
            if isinstance(c, tuple):
                cells.append(fmt(get(c[0], c[1]), c[2] if len(c) > 2 else "g4"))
            else:
                cells.append(str(c))
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "Keys: " + "; ".join(f"`{k}`" for k in keys)]
    if note:
        out += ["", note]
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------- parameter table
BASE = "configs/base_wide10.json"
T5C = "configs/t5_reduced_models.json"
DENS = "configs/t15c_density_6b.json"

# (symbol, layer, json file, key, unit, typical deposit, source)
PARAMETERS = [
    ("$K_1$", "upper aquifer", BASE, "fields/K1_m_per_day", "m/day", "sand", "E"),
    ("$S_y$", "upper aquifer", BASE, "fields/Sy", "—", "sand", "E"),
    ("$n_1$", "upper aquifer", T5C, "transport/fields/n1", "—", "sand", "E"),
    ("$z_s$", "upper aquifer", BASE, "fields/zs_m", "m", "—", "G"),
    ("$z_1$", "upper aquifer bottom", BASE, "fields/z1_m", "m", "—", "G"),
    ("$h_0$", "upper aquifer", BASE, "initial/h_m", "m", "—", "G"),
    ("$K'$", "aquitard", BASE, "fields/Kprime_m_per_day", "m/day", "clay, loam", "E"),
    ("$b'$", "aquitard", BASE, "fields/bprime_m", "m", "clay, loam", "G"),
    ("$n'$", "aquitard", T5C, "transport/fields/nprime", "—", "clay", "E"),
    ("$\\alpha'_z$", "aquitard", T5C, "transport/fields/alphaprime_z_m", "m", "clay", "E"),
    ("$D'^*$", "aquitard", T5C, "transport/fields/Dprime_star_m2_per_day", "m²/day", "—", "D"),
    ("$T_2$", "lower aquifer", BASE, "fields/T2_m2_per_day", "m²/day", "sand, gravel", "E"),
    ("$S_2$", "lower aquifer", BASE, "fields/S2", "—", "confined aquifer", "E"),
    ("$b_2$", "lower aquifer", T5C, "transport/fields/b2_m", "m", "—", "G"),
    ("$n_2$", "lower aquifer", T5C, "transport/fields/n2", "—", "sand", "E"),
    ("$\\alpha_{L}$", "both aquifers", T5C, "transport/fields/alpha_L1_m", "m", "—", "E"),
    ("$\\alpha_{T}$", "both aquifers", T5C, "transport/fields/alpha_T1_m", "m", "—", "E"),
    ("$D^*$", "both aquifers", T5C, "transport/fields/Dstar1_m2_per_day", "m²/day", "—", "D"),
    ("$W$ (recharge)", "surface", BASE, "forcing/recharge_m_per_day", "m/day", "—", "E"),
    ("$E_0$", "surface", BASE, "forcing/evaporation/E0_m_per_day", "m/day", "—", "E"),
    ("$\\Delta$ (extinction depth)", "surface", BASE, "forcing/evaporation/delta_critical_m", "m", "—", "E"),
    ("$Q_2$", "well, lower aquifer", BASE, "forcing/wells[0]/rate_m3_per_day", "m³/day", "—", "G"),
    ("$c_1(0)$", "upper aquifer", T5C, "transport/initial/c1_g_per_l", "g/l", "—", "E"),
    ("$c_2(0)$, $c'(0)$", "lower aquifer, aquitard", T5C, "transport/initial/c2_g_per_l", "g/l", "—", "E"),
    ("$c_W$", "recharge water", T5C, "transport/recharge_concentration_g_per_l", "g/l", "—", "E"),
    ("$\\varepsilon$", "water density", DENS, "density_leakage/epsilon", "m³/kg", "NaCl solution", "P"),
]
SOURCE_TEXT = {
    "E": "assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source)",
    "G": "assumed; basis: model geometry (synthetic scenario)",
    "D": "assumed; basis: $10^{-9}$ m²/s = $8.64\\cdot10^{-5}$ m²/day (order of molecular diffusion)",
    "P": "assumed; basis: $\\rho=\\rho_0(1+\\varepsilon c)$, 1 g/l NaCl ≈ 0.7 kg/m³ (`epsilon_note`, T15b)",
}


def parameter_table() -> str:
    out = ["## Parameters", "",
           "Conditions: base scenario (`configs/base_wide10.json`, salt `configs/t5_reduced_models.json`, "
           "density `configs/t15c_density_6b.json`). Every value is read from a config key.", "",
           "| Symbol | Layer | Value | Unit | Typical deposit | Source | Key |", "|---|---|---|---|---|---|---|"]
    estimated = []
    for sym, layer, f, key, unit, deposit, src in PARAMETERS:
        v = get(f, key)
        out.append(f"| {sym} | {layer} | {fmt(v)} | {unit} | {deposit} | {SOURCE_TEXT[src]} | `{f}: {key}` |")
        estimated.append(f"{sym} = {fmt(v)} {unit}")
    out += ["", "Typical deposit column: an assumption on which deposit type the value fits, not a source.",
            "", "**Assumed values** (no literature source; all of them):", ""]
    out += [f"- {e}" for e in estimated]
    out += ["", "Values taken from the literature appear only in the benchmark problems (T1 Liu, T2 Rowe–Booker, "
            "T11b Sudicky, T18 field points) and in the JSON of those experiments. The base scenario has no "
            "values taken from the literature.", ""]
    out += density_table()
    return "\n".join(out)


# (symbol, key under density_leakage, unit, meaning)
DENSITY = [
    ("$\\varepsilon$", "epsilon", "m³/kg", "density coefficient, $\\rho=\\rho_0(1+\\varepsilon c)$"),
    ("$\\xi$", "xi", "m³/kg", "viscosity coefficient, $\\delta=1-\\xi\\bar c'$"),
    ("viscosity", "viscosity", "—", "whether $\\delta$ is applied"),
    ("aquifer columns", "aquifer_columns", "—", "6b formula ($c_1(h-z_1)+\\bar c'b'+c_2(z_b-z_H)$); false — 6a"),
    ("$z_H$", "lower_head_elevation", "—", "elevation of $H$; `mid`: $z_H=z_b-b_2/2$"),
]


def density_table() -> list[str]:
    """Density options (6b setting) and every config where flow.density_leakage is enabled."""
    out = ["### Density settings (`flow.density_leakage`)", "",
           "Conditions: 6b setting (`configs/t15c_density_6b.json`). Package default: density term off "
           "(`enabled` absent or false); when enabled, `aquifer_columns` defaults to true and `lower_head_elevation` "
           "to `mid`.", "",
           "| Symbol | Value | Unit | Meaning | Source | Key |", "|---|---|---|---|---|---|"]
    for sym, key, unit, meaning in DENSITY:
        v = get(DENS, f"density_leakage/{key}")
        src = {
            "epsilon": SOURCE_TEXT["P"],
            "xi": "assumed; basis: order of the concentration dependence of NaCl solution viscosity "
                  "(not used in the computations)",
            "viscosity": "model choice: off in the computations ($\\delta=1$); the viscosity variant only in tests (hand calculation)",
        }.get(key, "model choice (6b): flux in the hydrostatic equilibrium test $\\le2.1\\cdot10^{-19}$ m/day "
                   "(`t6b_column.json`)")
        out.append(f"| {sym} | {fmt(v)} | {unit} | {meaning} | {src} | `{DENS}: density_leakage/{key}` |")
    out += ["", "**Experiments with the density term enabled** (`density_leakage.enabled` = true in the config; "
            "off in all other experiments, including T12, T16, T16b, T17):", "",
            "| Experiment | Config | aquisalt formula | $\\varepsilon$ | viscosity | Result |", "|---|---|---|---|---|---|"]
    enabled = set()
    for path in sorted(CONFIGS.glob("*.json")):
        if path.name.startswith(RERUN_PREFIX):
            continue  # the short reruns repeat listed experiments; not separate experiments
        d = json.loads(path.read_text(encoding="utf-8")).get("density_leakage")
        if isinstance(d, dict) and d.get("enabled"):
            enabled.add(path.name)
    listed = {c for _, c, _, _ in DENSITY_EXPERIMENTS}
    if enabled != listed:
        raise ValueError(f"density experiments list out of date: configs {sorted(enabled)}, listed {sorted(listed)}")
    for name, cfg, formula, result in DENSITY_EXPERIMENTS:
        d = get(f"configs/{cfg}", "density_leakage")
        out.append(f"| {name} | `configs/{cfg}` | {formula} | {fmt(d['epsilon'])} | {fmt(bool(d.get('viscosity', False)))} "
                   f"| `{result}` |")
    out += ["", "In the 6b formula $z_H$ = `mid`. The single-column test (`configs/t6b_column.json`, "
            "`experiments/t6b_column.py`) evaluates the 6a and 6b formulas by hand and compares them with MF6 BUY, "
            "not through the package setting. T15b ($r$) and $r_{6b}$ (`experiments/t15b_r6b.py`, from the T15c 6b "
            "cache) are estimates only, without a model run.", ""]
    return out


# (experiment, config, aquisalt formula, result JSON); checked against the configs with enabled = true
DENSITY_EXPERIMENTS = [
    ("T10d 6a", "t10d_density_mf6.json", "6a (`aquifer_columns` = false)", "results/json/t10d_density_mf6.json"),
    ("T10d 6b", "t10d_density_6b.json", "6b (`aquifer_columns` = true, $z_H$ = mid)", "results/json/t10d_density_6b.json"),
    ("T15c 6a", "t15c_density_effect.json", "6a", "results/json/t15c_density_effect.json"),
    ("T15c 6b", "t15c_density_6b.json", "6b ($z_H$ = mid)", "results/json/t15c_density_6b.json"),
    ("T15c 6b, T9 (c) area-fraction window", "t15c_density_6b_window10.json", "6b ($z_H$ = mid)",
     "results/json/t15c_density_6b_window10.json"),
]


# ----------------------------------------------------------------- experiment tables
def experiment_tables() -> list[str]:
    T = []
    w = "water_analytical_comparison.json"
    T.append(table(
        "Water tests: Theis and Hantush", "homogeneous aquifer, well at the centre, $\\Delta x$ = 50 and 25 m",
        ["Case", "max_err (relative to the largest drawdown)"],
        [[k, (w, f"{k}/max_err", "pctu3")] for k in ("theis_dx50", "theis_dx25", "hantush_dx50", "hantush_dx25")],
        [f"{w}: <case>/max_err"]))
    f = "t1_liu.json"
    T.append(table(
        "T1: Liu et al. (two aquifers + aquitard, Laplace solution)", "Liu benchmark, finest grid",
        ["Quantity", "Value"],
        [["$\\Delta x$, m", (f, "finest_check/dx_m")], ["$M$", (f, "finest_check/M")],
         ["$C_1$ max abs error", (f, "finest_check/C1_max_abs_err")],
         ["$C_2$ max abs error", (f, "finest_check/C2_max_abs_err")],
         ["$C_1$ order ($\\Delta x$ family, successive)", (f, "families/dx/exponential[-1]/C1_order_successive")],
         ["Aquitard $Pe'$", (f, "aquitard_peclet")]],
        [f"{f}: finest_check/*", f"{f}: families/dx/exponential[-1]/C1_order_successive", f"{f}: aquitard_peclet"]))
    f = "t2_rowe_booker.json"
    T.append(table(
        "T2: Rowe–Booker (salt through the aquitard)", "Rowe–Booker benchmark, several $v_a$",
        ["$v_a$, m/year", "$Pe'$", "$c_B^{max}/c_0$", "$t_{max}$, years"],
        [[(f, f"peak_table[{i}]/va_m_per_year"), (f, f"peak_table[{i}]/peclet_prime"),
          (f, f"peak_table[{i}]/cB_max_over_c0"), (f, f"peak_table[{i}]/t_max_year")] for i in range(5)],
        [f"{f}: peak_table[i]/va_m_per_year, peclet_prime, cB_max_over_c0, t_max_year",
         f"{f}: finest_check/cB_max_rel_err_to_reference_cB_max"],
        note="On the finest grid ($M$ = %s) the error of max $c_B$: %s." % (
            fmt(get(f, "finest_check/M")), fmt(get(f, "finest_check/cB_max_rel_err_to_reference_cB_max"), "pctu3"))))
    f = "t3_convergence_3a.json"
    rows = []
    for fam, par, unit in (("dx", "dx_m", "m"), ("M", "M_used", ""), ("tau", "tau_day", "day")):
        n = len(get(f, f"families/{fam}/rows"))
        rows.append([f"{fam}: {', '.join(fmt(get(f, f'families/{fam}/rows[{i}]/{par}')) for i in range(n))} {unit}".strip(),
                     (f, f"families/{fam}/J_minus_total_kg_per_day_orders[-1]", "g3"),
                     (f, f"families/{fam}/lower_layer_salt_mass_kg_orders[-1]", "g3"),
                     (f, f"families/{fam}/c2_well_cell_g_per_l_orders[-1]", "g3")])
    T.append(table(
        "T3: grid convergence", "base scenario (3a), 1000 days; order from the three finest grids",
        ["Family", "$J^-$ order", "lower mass order", "$c_2$ at the well order"], rows,
        [f"{f}: families/<family>/<quantity>_orders[-1]", f"{f}: families/<family>/rows[i]/<parameter>"],
        note="— : `null` in the JSON, order not determined: in the $M$ family the successive differences are 0 or at round-off level ($\\le10^{-13}$; `_differences`), $c_2$ differences $\\sim10^{-15}$ g/l."))
    f = "t4_balance_3a.json"
    T.append(table(
        "T4: water and salt balance", "base scenario (3a grid, well at a cell centre), 20 years", ["Quantity", "Value"],
        [["steps", (f, "summary/steps", "int")],
         ["water relative residual, max", (f, "summary/max_water_relative_residual")],
         ["salt relative residual, max", (f, "summary/max_salt_relative_residual")],
         ["steps above $10^{-10}$ (water/salt)",
          f"{get(f, 'summary/steps_with_water_relative_residual_ge_1e-10')} / {get(f, 'summary/steps_with_salt_relative_residual_ge_1e-10')}"],
         ["smallest concentration, g/l", (f, "summary/min_concentration_g_per_l")]],
        [f"{f}: summary/*"]))
    f = "t5_reduced_models.json"
    T.append(table(
        "T5: reduced exchange models (relative to M0, 20 years)", "base scenario, 20 years",
        ["Model", "lower mass", "$J^-$", "$c_2$ at the well"],
        [[m, (f, f"relative_to_M0/{m}[-1]/lower_mass_kg", "pct2"), (f, f"relative_to_M0/{m}[-1]/J_minus_kg_per_day", "pct1"),
          (f, f"relative_to_M0/{m}[-1]/c2_well_cell_g_per_l", "pct2")] for m in ("M1", "M2", "M3_equal", "M3_double")],
        [f"{f}: relative_to_M0/<model>[-1]/<quantity>"]))
    T.append(table(
        "T6/T18: 5% rule", "T6 map, all $R$, $\\Phi$ (`0.05_all_R_Phi`)", ["Model", "$Pe'$ up to", "$t/t_d$ from"],
        [[m, ("t18_rule.json", f"rules/{m}/0.05_all_R_Phi/chosen/Pe_prime_up_to", "g3"),
          ("t18_rule.json", f"rules/{m}/0.05_all_R_Phi/chosen/t_over_td_from", "g3")] for m in ("M1", "M2")],
        ["t18_rule.json: rules/<model>/0.05_all_R_Phi/chosen/*"]))
    f = "t7_evap_pumping.json"
    T.append(table(
        "T7: evaporation and pumping", "base scenario, 20 years; $c_2$ limit %s g/l" % fmt(get(f, "c2_limit_g_per_l")),
        ["$Q_2$, m³/day", "max $c_2$ at the well, g/l", "limit reached, day"],
        [[(f, f"pumping_table[{i}]/Q2_m3_per_day", "int"), (f, f"pumping_table[{i}]/c2_well_max_g_per_l", "g5"),
          (f, f"pumping_table[{i}]/first_time_c2_well_at_or_above_limit_day")] for i in range(4)],
        [f"{f}: pumping_table[i]/*"]))
    f = "t8_old_salt.json"
    T.append(table(
        "T8: old salt in the aquitard", "base scenario, 50 years", ["Case", "max $c_2$ at the well, g/l", "time of max, day"],
        [[r, (f, f"runs/{r}/c2_return/c2_well_g_per_l/max_g_per_l", "g4"),
          (f, f"runs/{r}/c2_return/c2_well_g_per_l/time_of_max_day")] for r in get(f, "runs")],
        [f"{f}: runs/<case>/c2_return/c2_well_g_per_l/*"]))
    f = "t9_window.json"
    n = "t9_window_v10.json"
    t9_cases = ("c_window", "d_heterogeneous_K1_and_window")
    if (JSON / n).exists():
        T.append(table(
            "T9: window in the aquitard — old (centre rule) and new (area fraction)",
            "base scenario, 20 years; window 200×200 m, $K'\\times100$; old: cells whose centre lies inside the square "
            "(40 500 m² on the 45 m grid), new: $K'=K'_0(1+99\\varphi)$, $\\varphi$ — fraction of the cell area inside the square",
            ["Case", "window area old / new, m²", "salt passed down old, kg", "new, kg",
             "window share old", "new", "$c_2$ at the well old, g/l", "new, g/l"],
            [[r, f"{fmt(get(f, f'runs/{r}/window_area_m2'), 'int')} / {fmt(get(n, f'runs/{r}/window_area_m2'), 'int')}",
              (f, f"runs/{r}/salt_down_total_kg", "g5"), (n, f"runs/{r}/salt_down_total_kg", "g5"),
              (f, f"runs/{r}/window_share_of_salt_down", "g4"), (n, f"runs/{r}/window_share_of_salt_down", "g4"),
              (f, f"runs/{r}/outputs[-1]/c2_well_g_per_l", "g5"), (n, f"runs/{r}/outputs[-1]/c2_well_g_per_l", "g5")]
             for r in t9_cases],
            [f"{f}, {n}: runs/<case>/window_area_m2, salt_down_total_kg, window_share_of_salt_down, "
             "outputs[-1]/c2_well_g_per_l"],
            note="Salt passed through the boundary cells of the new window (0 < $\\varphi$ < 1), relative to the total downward $J^-$: "
                 + "; ".join(f"{r[0]}: {fmt(get(n, f'runs/{r}/window_cells_boundary'), 'int')} cells, "
                             f"{fmt(get(n, f'runs/{r}/salt_down_boundary_cells_share'), 'g3')}" for r in t9_cases)
                 + ". A boundary cell has a single aquitard salt column (window and background parts mix) — an approximation."))
        g = "t16_window_gci.json"
        if (JSON / g).exists():
            labels = (("window_share_of_salt_down", "window share"),
                      ("lower_bound_full_cells_share", "lower bound (full cells)"),
                      ("upper_bound_full_plus_boundary_cells_share", "upper bound (full + boundary)"))
            T.append(table(
                "T9 (d) window share: Richardson extrapolation and GCI",
                "T16 grids L1–L3 (50/25/12.5 m), new window, 20 years; Celik et al. (2008), $F_s=1.25$",
                ["Quantity", "L1", "L2", "L3", "$p$", "extrapolated", "GCI (L3)", "asymptotic ratio"],
                [[lab, (g, f"results/{k}/phi[2]", "g4"), (g, f"results/{k}/phi[1]", "g4"), (g, f"results/{k}/phi[0]", "g4"),
                  (g, f"results/{k}/p", "g3"), (g, f"results/{k}/phi_extrapolated", "g4"),
                  f"{fmt(get(g, f'results/{k}/GCI_fine_percent'), 'g3')}%", (g, f"results/{k}/asymptotic_ratio", "g4")]
                 for k, lab in labels],
                [f"{g}: results/<quantity>/phi, p, phi_extrapolated, GCI_fine_percent, asymptotic_ratio",
                 f"{g}: results/article_value, results/t9_own_grid"],
                note="Article value: %s ± %s. On the T9 grid (d) %s (%s from the extrapolation), (c) %s (not computed on L1–L3)." % (
                    fmt(get(g, "results/article_value/extrapolated"), "g3"),
                    fmt(get(g, "results/article_value/GCI_fine_absolute"), "g2"),
                    fmt(get(g, "results/t9_own_grid/d_heterogeneous_K1_and_window/window_share_of_salt_down"), "g4"),
                    fmt(get(g, "results/t9_own_grid/d_heterogeneous_K1_and_window/minus_extrapolated"), "g3"),
                    fmt(get(g, "results/t9_own_grid/c_window/window_share_of_salt_down"), "g4"))))
    else:
        T.append(table(
            "T9: window in the aquitard", "base scenario, 20 years", ["Case", "salt passed down, kg", "window share"],
            [[r, (f, f"runs/{r}/salt_down_total_kg", "g4"), (f, f"runs/{r}/window_share_of_salt_down", "g4")]
             for r in t9_cases],
            [f"{f}: runs/<case>/salt_down_total_kg, window_share_of_salt_down"]))
    f = "t10_mf6.json"
    T.append(table(
        "T10: code verification against MODFLOW 6 (20 years, aquisalt − MF6 relative)", "T10 model, several $N_a$",
        ["Case", "$J^-$ domain", "$J^-$ centre", "aquitard mass", "$c_2$ at the well"],
        [[c, (f, f"comparisons/{c}/rows[-1]/J_minus_kg_per_day_domain/relative", "pct2"),
          (f, f"comparisons/{c}/rows[-1]/J_minus_kg_per_day_central/relative", "pct1"),
          (f, f"comparisons/{c}/rows[-1]/aquitard_mass_kg/relative", "pct1"),
          (f, f"comparisons/{c}/rows[-1]/c2_well_g_per_l/relative", "pct2")] for c in ("Na5", "Na10", "Na20", "Na10_G10")],
        [f"{f}: comparisons/<case>/rows[-1]/<quantity>/relative"]))
    f = "salt_2_checks.json"
    T.append(table(
        "T13, T14: full and condensed system, salt balance", "salt model tests",
        ["Quantity", "Value"],
        [["T13: max relative difference", (f, "t13_full_vs_condensed/max_relative_difference")],
         ["T14 (salt_t13): salt relative residual", (f, "salt_balance/salt_t13.json/max_relative_residual")],
         ["T14 (salt_front): salt relative residual", (f, "salt_balance/salt_front.json/max_relative_residual")]],
        [f"{f}: t13_full_vs_condensed/max_relative_difference", f"{f}: salt_balance/<config>/max_relative_residual"]))
    f = "t15a_aquitard_horizontal.json"
    T.append(table(
        "T15a: horizontal flow in the aquitard (aquisalt − MF6, 20 years)", "T10 model",
        ["Case", "$J^-$ domain", "$J^-$ centre", "aquitard mass"],
        [[c, (f, f"rows[{_idx15a(c)}]/relative_aquisalt_vs_mf6/J_minus_domain_kg_per_day", "pct2"),
          (f, f"rows[{_idx15a(c)}]/relative_aquisalt_vs_mf6/J_minus_central_kg_per_day", "pct1"),
          (f, f"rows[{_idx15a(c)}]/relative_aquisalt_vs_mf6/aquitard_mass_kg", "pct1")] for c in ("ah0_kh1", "ah10_kh100")],
        [f"{f}: rows[i]/relative_aquisalt_vs_mf6/*  (i: time_day = 7300, case)"]))
    f = "t15c_density_6b.json"
    o = "t15c_density_effect.json"
    T.append(table(
        "T15c: density effect, salt passed down (with density − without)",
        "6 cases, last time (T8 50 years, the others 20 years)", ["Case", "6a formula, kg", "6b formula, kg"],
        [[c, (o, f"cases/{c}/rows[-1]/cum_salt_down_kg/on_minus_off", "g4"),
          (f, f"cases/{c}/rows[-1]/cum_salt_down_kg/on_minus_off", "g4")] for c in get(f, "cases")],
        [f"{o}, {f}: cases/<case>/rows[-1]/cum_salt_down_kg/on_minus_off"],
        note="T15b (`t15b_density.json`, ratio $r$) is superseded by `t15c_density_6b.json` and $r_{6b}$ "
             "(`t15b_r6b.json`)."))
    w = "t15c_density_6b_window10.json"
    if (JSON / w).exists():
        c = "T9_c_window"
        rows = []
        for name, key, spec in (("salt passed down, kg", "rows[-1]/cum_salt_down_kg", "g6"),
                                ("$c_2$ at the well, g/l", "rows[-1]/c2_well_g_per_l", "g5"),
                                ("window share", "window_share_of_salt_down", "g4")):
            rows.append([name, (f, f"cases/{c}/{key}/off", spec), (w, f"cases/{c}/{key}/off", spec),
                         (f, f"cases/{c}/{key}/on_minus_off", spec), (w, f"cases/{c}/{key}/on_minus_off", spec)])
        T.append(table(
            "T15c 6b: T9 (c) window case — old and new window",
            "6b setting, 20 years; old: centre rule (40 500 m² on the 45 m grid), new: area fraction (40 000 m²)",
            ["Quantity", "no density, old", "no density, new", "density effect old", "density effect new"], rows,
            [f"{f}, {w}: cases/T9_c_window/rows[-1]/cum_salt_down_kg, c2_well_g_per_l, window_share_of_salt_down"]))
    f = "t10d_density_6b.json"
    T.append(table(
        "T10d: density effect, aquisalt 6b and MF6 BUY", "T10 model, $\\Delta c$ = 20 g/l",
        ["Time, day", "aquisalt 6b, m³/day", "MF6 `buy_columns`", "relative difference"],
        [[(f, f"cases/dc20/rows[{i}]/time_day", "int"),
          (f, f"cases/dc20/rows[{i}]/comparison/domain/qL_net_m3_per_day/columns|buy_columns/density_effect_aquisalt", "g5"),
          (f, f"cases/dc20/rows[{i}]/comparison/domain/qL_net_m3_per_day/columns|buy_columns/density_effect_mf6", "g5"),
          (f, f"cases/dc20/rows[{i}]/comparison/domain/qL_net_m3_per_day/columns|buy_columns/relative_effect", "pct1")]
         for i in range(3)],
        [f"{f}: cases/dc20/rows[i]/comparison/domain/qL_net_m3_per_day/columns|buy_columns/*"]))
    T += optional_part7_tables()
    return T


def _idx15a(case: str) -> int:
    rows = get("t15a_aquitard_horizontal.json", "rows")
    hits = [i for i, r in enumerate(rows) if r["case"] == case and r["time_day"] == 7300.0]
    if len(hits) != 1:
        raise KeyError(f"t15a rows: {case} at 7300 d: {len(hits)}")
    return hits[0]


def optional_part7_tables() -> list[str]:
    """T12, T16, T16b, T17; filled from part7_tables.py specs when the JSON exist."""
    try:
        from tools import part7_tables
    except ImportError:
        import importlib.util
        spec = importlib.util.spec_from_file_location("part7_tables", Path(__file__).with_name("part7_tables.py"))
        if spec is None or not Path(spec.origin).exists():
            return []
        part7_tables = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(part7_tables)
    return part7_tables.tables(get, fmt, table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "results" / "tables" / "tables.md"))
    args = parser.parse_args()
    parts = ["# Tables (built by `tools/tables.py`)", "",
             "Every number is read from a JSON key; the keys are listed under each table. The results are synthetic; "
             "the comparison with MODFLOW 6 is a code verification. Do not edit by hand: rebuild with "
             "`python tools/tables.py`.", "",
             parameter_table(), "## Experiments", ""]
    parts += experiment_tables()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
