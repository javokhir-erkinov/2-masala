"""T6: error map of the reduced aquitard exchange models (column problem).

Column between a large upper layer with fixed c1 = 1 and a mixed lower layer with fresh
through-flow (aquisalt.reduced.column_problem). Dimensionless parameters: Pe' (25 log
points), t/t_d (40 log points), sign of q_L (down/up), R = n'b'/(n2 b2) and
Phi = q_h t_d / (n2 b2) (three values each). For every model the signed relative error
of the lower-layer salt mass against M0. A refinement check (twice the steps and twice
M) on the base R, Phi gives the discretisation part of the errors.

Output: results/json/t6_error_map.json, results/csv/t6_error_map.csv,
results/figures/t6_error_map[_en].png/.pdf.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.reduced import DEFINITIONS, column_problem, column_sublayers

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save


def axes(settings: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    p, t = settings["peclet"], settings["t_over_td"]
    return (
        np.logspace(np.log10(p["min"]), np.log10(p["max"]), int(p["points"])),
        np.logspace(np.log10(t["min"]), np.log10(t["max"]), int(t["points"])),
    )


def solve_family(
    settings: dict[str, Any], models: list[str], substeps: int, sublayers: int, ratios, flushing
) -> dict[str, np.ndarray]:
    """Lower-layer masses, shape (sign, R, Phi, t, Pe) for every model."""
    aquitard = settings["aquitard"]
    nprime, bprime, dstar = aquitard["nprime"], aquitard["bprime_m"], aquitard["Dprime_star_m2_per_day"]
    td = bprime**2 / dstar
    peclet, t_over_td = axes(settings)
    signs = np.asarray(settings["qL_signs"], dtype=float)
    S, Rg, Fg, P = np.meshgrid(signs, np.asarray(ratios), np.asarray(flushing), peclet, indexing="ij")
    qL = (S * P * nprime * dstar / bprime).ravel()
    water = (nprime * bprime / Rg).ravel()
    through = (Fg.ravel() * water) / td
    shape = S.shape
    masses = {}
    for model in ["M0"] + models:
        out = column_problem(
            model, qL, nprime, bprime, dstar, water, through, t_over_td * td, substeps, sublayers,
            c1=float(settings["c1_g_per_l"]),
        )
        values = out["lower_mass_g_per_m2"]  # (t, columns)
        masses[model] = np.moveaxis(values.reshape((t_over_td.size,) + shape), 0, 3)
    return masses


def relative(masses: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    base = masses["M0"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {m: np.where(base > 0, (v - base) / np.where(base > 0, base, 1.0), np.nan) for m, v in masses.items() if m != "M0"}


def nested(array: np.ndarray) -> Any:
    return [nested(a) for a in array] if array.ndim > 1 else [None if not np.isfinite(v) else float(v) for v in array]


def _all_time_limit(peclet: np.ndarray, err: np.ndarray, tol: float) -> float | None:
    """Largest Pe' of the grid below which |eps| <= tol for every t/t_d of the map (None if none)."""
    ok = np.all(np.isfinite(err) & (np.abs(err) <= tol), axis=0)
    good = None
    for pi, p in enumerate(peclet):
        if not ok[pi]:
            break
        good = float(p)
    return good


def undefined_masks(eps_check_path: Path) -> dict[str, np.ndarray] | None:
    """Undefined-eps masks (t, Pe') of the base R, Phi from t6_eps_check.json."""
    if not eps_check_path.exists():
        return None
    data = load_json(eps_check_path)
    return {k: np.asarray(v, dtype=bool) for k, v in data["map"]["undefined_mask_base_R_Phi"].items()}


def figure(result: dict[str, Any], lang: str, source: Path | None = None,
           eps_check: Path | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D

    sys.path.insert(0, str(ROOT / "tools"))
    import q1_style as U

    L = {
        "en": {"x": "$Pe'$", "y": "$t/t_d$", "down": "downward ($q_L>0$)", "up": "upward ($q_L<0$)",
               "bar": "$\\varepsilon$, relative error of lower-layer salt mass",
               "l1": "$|\\varepsilon|=1\\%$", "l5": "$|\\varepsilon|=5\\%$", "l0": "$\\varepsilon=0$ (sign change)",
               "und": "undefined: $m_2<0.01\\,n_2b_2c_1$ in M0"},
    }[lang]
    titles = {"M1": "M1", "M2": "M2", "M3_double": "M3, $k_2=2k_1$"}
    peclet = np.asarray(result["peclet"])
    tt = np.asarray(result["t_over_td"])
    base = result["base_indices"]
    models = ["M1", "M2", "M3_double"]
    U.apply_style()
    fig, grid = plt.subplots(2, 3, figsize=(165 * U.MM, 4.9), sharex=True, sharey=True)
    # signed error, diverging classes: negative (model below M0) blue, positive red, |eps| < 0.1 % neutral
    bounds = [-1.0, -0.1, -0.05, -0.01, -0.001, 0.001, 0.01, 0.05, 0.1, 1.0, 10.0]
    # ColorBrewer RdBu classes (distinct lightness steps, colour-blind safe); |eps| < 0.001 neutral grey
    cmap = ListedColormap(["#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f0efec",
                           "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"])
    cmap.set_over("#67001f")
    norm = BoundaryNorm(bounds, cmap.N)
    halo = [pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()]
    rows = []
    masks = undefined_masks(eps_check) if eps_check is not None else None
    numbers: dict[str, Any] = {"R": result["R_values"][base[0]], "Phi": result["Phi_values"][base[1]],
                               "Pe_range": [float(peclet[0]), float(peclet[-1])],
                               "t_over_td_range": [float(tt[0]), float(tt[-1])], "panels": {}}
    for r, sign_index in enumerate((0, 1)):
        for c, model in enumerate(models):
            ax = grid[r, c]
            err = np.asarray(result["errors"][model], dtype=float)[sign_index, base[0], base[1]]
            signed = np.clip(np.nan_to_num(err, nan=10.0), -1.0, 10.0)
            undefined = masks["down" if sign_index == 0 else "up"] if masks is not None else np.zeros(err.shape, bool)
            # eps is not meaningful where M0 has (almost) no salt in the lower layer: no colour, no contour, hatch
            signed = np.ma.masked_where(undefined, signed)
            cs = ax.contourf(peclet, tt, signed, levels=bounds, cmap=cmap, norm=norm, extend="max")
            # contours of the signed field: continuous lines on both sides of the sign change (no fragments)
            c1 = ax.contour(peclet, tt, signed, levels=[-0.01, 0.01], colors=U.OKABE_ITO[0],
                            linestyles=U.LINESTYLES[0], linewidths=1.0)
            c5 = ax.contour(peclet, tt, signed, levels=[-0.05, 0.05], colors=U.OKABE_ITO[0],
                            linestyles=U.LINESTYLES[1], linewidths=1.0)
            c1.set_path_effects(halo)
            c5.set_path_effects(halo)
            zero = []
            if np.nanmin(signed) < 0.0 < np.nanmax(signed):
                c0 = ax.contour(peclet, tt, signed, levels=[0.0], colors=U.OKABE_ITO[0],
                                linestyles=U.LINESTYLES[2], linewidths=1.0)
                c0.set_path_effects(halo)
                zero = [c0]
            if undefined.any():
                ax.contourf(peclet, tt, undefined.astype(float), levels=[0.5, 1.5], colors="none",
                            hatches=["////"])
            ax.set_xscale("log")
            ax.set_yscale("log")
            # one label per level on its own computed contour line, away from eps = 0 and from other labels
            placed: list[tuple[float, float]] = []
            U.contour_labels_placed(ax, c1, {-0.01: "−1%", 0.01: "+1%"}, 0.25, avoid=zero, placed=placed)
            U.contour_labels_placed(ax, c5, {-0.05: "−5%", 0.05: "+5%"}, 0.6, avoid=zero, placed=placed)
            ax.set_title(f"{titles[model]}, {L['down'] if sign_index == 0 else L['up']}", fontsize=7.5)
            if r == 1:
                ax.set_xlabel(L["x"])
            if c == 0:
                ax.set_ylabel(L["y"])
            U.panel_letter(ax, "abcdef"[3 * r + c] + ")")
            finite = np.isfinite(err) & ~undefined
            numbers["panels"][f"{model}|{'down' if sign_index == 0 else 'up'}"] = {
                "share_abs_eps_le_1pct": float(np.mean(finite & (np.abs(err) <= 0.01))),
                "share_abs_eps_le_5pct": float(np.mean(finite & (np.abs(err) <= 0.05))),
                "share_negative": float(np.mean(finite & (err < 0))),
                "Pe_max_abs_eps_le_1pct_all_times": _all_time_limit(peclet, err, 0.01),
                "Pe_max_abs_eps_le_5pct_all_times": _all_time_limit(peclet, err, 0.05),
                "undefined_nodes": int(undefined.sum()),
                "nodes": int(err.size),
                "shares_over": "defined nodes counted, divided by all nodes of the map",
                "min_abs_eps_defined": float(np.min(np.abs(err[finite]))) if finite.any() else None,
            }
            for ti, t in enumerate(tt):
                for pi, p in enumerate(peclet):
                    rows.append([model, "down" if sign_index == 0 else "up", repr(p), repr(t), "" if not np.isfinite(err[ti, pi]) else repr(err[ti, pi])])
    bar = fig.colorbar(cs, ax=grid, shrink=0.85, ticks=bounds, spacing="uniform")
    bar.set_label(L["bar"])
    bar.ax.set_yticklabels(["−1", "−0.1", "−0.05",
                            "−0.01", "−0.001",
                            "0.001", "0.01",
                            "0.05", "0.1", "1", "10"])
    from matplotlib.patches import Patch

    handles = [Line2D([], [], color=U.OKABE_ITO[0], ls=U.LINESTYLES[k], lw=1.0) for k in (0, 1, 2)]
    texts = [L["l1"], L["l5"], L["l0"]]
    if masks is not None:
        handles.append(Patch(facecolor="white", edgecolor=U.TEXT, hatch="////", lw=0.5))
        texts.append(L["und"])
    fig.legend(handles, texts, loc="lower center", bbox_to_anchor=(0.45, -0.08),
               ncol=2, frameon=False)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t6_error_map{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sources = ([source] if source else []) + ([eps_check] if masks is not None else [])
    U.save_figure(fig, str(out), sources=sources or None, key_numbers=numbers,
              script="experiments/t6_error_map.py --figure-only")
    plt.close(fig)
    path = ROOT / "results/csv" / f"t6_error_map{suffix}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "qL_direction", "Pe_prime", "t_over_td", "relative_error_lower_mass"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="T6: error map of the reduced models.")
    parser.add_argument("--config", default="t6_error_map.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t6_error_map.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t6_error_map.log")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--figure-only", action="store_true", help="redraw the figures from the existing JSON, no computation")
    args = parser.parse_args()
    if args.figure_only:
        for lang in ("en",):
            figure(load_json(args.json), lang, args.json, JSON_DIR / "t6_eps_check.json")
        return
    started = time.perf_counter()
    logger = logger_for("t6", args.log)
    try:
        settings = load(args.config)
        peclet, t_over_td = axes(settings)
        rule = column_sublayers(float(peclet.max()), float(t_over_td.min()), int(settings["M_min"]))
        M = int(rule["M_initial"])
        ratios = settings["storage_ratio"]["values"]
        flushing = settings["flushing_number"]["values"]
        models = settings["models"]
        substeps = int(settings["substeps_per_output_interval"])
        masses = solve_family(settings, models, substeps, M, ratios, flushing)
        errors = relative(masses)
        note(logger, f"T6 main family: M={M}, substeps {substeps} ({time.perf_counter() - started:.0f} s)")
        base = [ratios.index(settings["storage_ratio"]["base"]), flushing.index(settings["flushing_number"]["base"])]
        check = settings["refinement_check"]
        fine = solve_family(
            settings, models, substeps * int(check["substeps_factor"]), M * int(check["M_factor"]),
            [ratios[base[0]]], [flushing[base[1]]],
        )
        fine_errors = relative(fine)
        refinement = {}
        for model in models:
            coarse = errors[model][:, base[0] : base[0] + 1, base[1] : base[1] + 1]
            change = np.abs(fine_errors[model] - coarse)
            relevant = np.isfinite(change) & (np.abs(fine_errors[model]) <= 0.2)
            near = np.isfinite(change) & (np.abs(fine_errors[model]) >= 0.005) & (np.abs(fine_errors[model]) <= 0.1)
            entry: dict[str, Any] = {
                "max_abs_change_all": float(np.nanmax(change)),
                "max_abs_change_where_abs_error_le_0_2": float(np.max(change[relevant])) if relevant.any() else None,
                "max_abs_change_where_abs_error_in_0_005_0_1": float(np.max(change[near])) if near.any() else None,
            }
            if near.any():
                where = np.unravel_index(int(np.argmax(np.where(near, change, -1.0))), change.shape)
                entry["location_of_max_in_0_005_0_1"] = {
                    "qL_sign": float(settings["qL_signs"][where[0]]),
                    "t_over_td": float(t_over_td[where[3]]),
                    "Pe_prime": float(peclet[where[4]]),
                    "error_coarse": float(coarse[where]),
                    "error_fine": float(fine_errors[model][where]),
                }
            refinement[model] = entry
        coarse_mass = masses["M0"][:, base[0] : base[0] + 1, base[1] : base[1] + 1]
        mass_change = np.abs(fine["M0"] / np.where(coarse_mass > 0, coarse_mass, 1.0) - 1.0)
        water = settings["aquitard"]["nprime"] * settings["aquitard"]["bprime_m"] / ratios[base[0]]
        visible = coarse_mass / water >= 1e-3  # c2 >= 1e-3 c1
        refinement["M0_lower_mass_relative_change_max_where_c2_ge_1e-3"] = float(np.max(mass_change[visible]))
        refinement["M0_lower_mass_relative_change_max_where_c2_gt_0"] = float(np.max(mass_change[coarse_mass > 0]))
        note(logger, f"T6 refinement check: {refinement}")
        result = {
            "description": settings["description"],
            "definitions": {
                **DEFINITIONS,
                "R": settings["storage_ratio"]["definition"],
                "Phi": settings["flushing_number"]["definition"],
                "error": "(m2_model - m2_M0) / m2_M0, m2 = n2 b2 c2 per unit area (signed); null where m2_M0 = 0",
            },
            "index_order": "errors[model][qL sign][R][Phi][t/t_d][Pe']",
            "peclet": peclet,
            "t_over_td": t_over_td,
            "qL_signs": settings["qL_signs"],
            "R_values": ratios,
            "Phi_values": flushing,
            "base_indices": base,
            "aquitard_M_rule": rule,
            "M_used": M,
            "substeps_per_output_interval": substeps,
            "errors": {m: nested(v) for m, v in errors.items()},
            "M0_lower_mass_g_per_m2": nested(masses["M0"]),
            "refinement_check": refinement,
            "M3_equal_equals_M2": bool(np.array_equal(masses["M2"], masses["M3_equal"], equal_nan=True)),
            "notes": settings["notes"],
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
        if not args.no_figure:
            for lang in ("en",):
                figure(load_json(args.json), lang, args.json)
            note(logger, "figures written")
    finally:
        close_logger(logger)


def load_json(path: Path) -> dict[str, Any]:
    import json

    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


if __name__ == "__main__":
    main()
