"""Base scenario (Fig. 6 of the article), drawn from t7_evap_pumping.json and its map file only.

a) leakage q_L = K'/b' (h - H) of the base run after 20 years, Eq. (3), from the stored head difference;
   downward positive; the line q_L = 0 is a contour interpolated linearly between the cell centres;
b) c2 in the well cell against time for Q2 = 0, 500, 1000 (base), 2000 m3/day and K' x0.1, x10.
   The inset repeats the curves that stay within a few mg/l of the initial value.

Usage: python -m experiments.fig06_base_scenario [--lang en]
Output: results/figures/fig06_base_scenario_<lang>.png/.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from aquisalt.grid import Grid  # noqa: E402

from ._article import U, language, number_format, save_article_figure  # noqa: E402
from ._common import CONFIGS, JSON_DIR, load  # noqa: E402

CURVES = (("Q2_0", "Q", 0), ("Q2_500", "Q", 500), ("base", "Q", 1000), ("Q2_2000", "Q", 2000), ("Kprime_x0.1", "K", 0.1), ("Kprime_x10", "K", 10))
INSET = ("Q2_0", "Q2_500", "base", "Kprime_x0.1")
CLASSES = (-5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 30.0)        # class limits of the map, 1e-5 m/day
DAYS_PER_YEAR = 365.0
TEXT = {
        "en": {"bar": "$q_L$, $10^{-5}$ m/d", "down": "downward", "up": "upward", "zero": "$q_L=0$", "well": "well", "t": "Time $t$, years", "c2": "$c_2$ in the well cell, g/l",
               "Q": "$Q_2$ = {} m³/d", "K": "$K'$ ×{}", "base": " (base)"}}


def main() -> None:
    lang = language("Draw the leakage map and the well concentration of the base scenario.")
    L, num = TEXT[lang], number_format(lang)
    src = [JSON_DIR / "t7_evap_pumping.json", JSON_DIR / "t7_evap_pumping_maps.npz", CONFIGS / "base_wide10.json"]
    data = json.loads(src[0].read_text(encoding="utf-8"))
    runs, setup = data["runs"], data["metadata"]["configuration"]
    water = load(setup["base_config"])
    grid, end = Grid.from_config(water), max(setup["time"]["output_days"])
    with np.load(src[1]) as maps:
        difference = maps[f"base|{end}|head_difference_map_m"]
    leakage = water["fields"]["Kprime_m_per_day"] / water["fields"]["bprime_m"] * difference
    j, i = runs["base"]["well_cell"]
    x0, y0 = grid.x_centres_m[i], grid.y_centres_m[j]
    U.apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(172 * U.MM, 106 * U.MM), width_ratios=(1.05, 1.0))
    # ------------------------------------------------------------- a) leakage
    scaled = 1.0e5 * leakage
    assert CLASSES[0] <= scaled.min() and scaled.max() <= CLASSES[-1], "leakage outside the classes of the map"
    blue, red = U.OKABE_ITO[4], U.OKABE_ITO[5]
    shades = [matplotlib.colors.to_rgb(c) for c in (red, blue)]
    mix = lambda c, w: tuple(1.0 - w * (1.0 - v) for v in c)  # noqa: E731
    colours = [mix(shades[0], w) for w in (0.85, 0.6, 0.38, 0.15)] + [mix(shades[1], w) for w in (0.15, 0.33, 0.52, 0.74, 1.0)]
    cmap = matplotlib.colors.ListedColormap(colours)
    mesh = a.pcolormesh(1e-3 * (grid.x_edges_m - x0), 1e-3 * (grid.y_edges_m - y0), scaled, cmap=cmap, norm=BoundaryNorm(CLASSES, cmap.N), rasterized=True)
    xc, yc = 1e-3 * (grid.x_centres_m - x0), 1e-3 * (grid.y_centres_m - y0)
    a.contour(xc, yc, scaled, levels=[0.0], colors="black", linewidths=1.1)
    a.plot(0.0, 0.0, ls="none", marker="+", ms=7, mew=1.2, color="white")
    crossing = float(np.interp(0.0, -scaled[j, i:], xc[i:]))
    for y, text in ((5.4, "$q_L>0$"), (-5.4, L["down"]), (10.0, "$q_L<0$"), (-10.0, L["up"])):
        a.text(0.0, y, text, ha="center", va="center", fontsize=8)
    a.set_aspect("equal")
    ticks = [-15, -10, -5, 0, 5, 10, 15]
    a.set_xticks(ticks)
    a.set_yticks(ticks)
    a.set_xlabel("$x-x_w$, km")
    a.set_ylabel("$y-y_w$, km")
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: num(v).replace("-", "\u2212")))
    bar = fig.colorbar(mesh, cax=a.inset_axes([0.0, -0.3, 1.0, 0.05]), orientation="horizontal", ticks=CLASSES, spacing="uniform", label=L["bar"])
    bar.ax.tick_params(labelsize=7)
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v).replace("-", "\u2212")))
    a.legend(handles=[Line2D([], [], color="black", lw=1.1, label=L["zero"]), Line2D([], [], ls="none", marker="+", ms=7, mew=1.2, color="black", label=L["well"])],
             loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8, borderaxespad=0.2)
    # ------------------------------------------------------------- b) well concentration
    initial = setup["transport"]["initial"]["c2_g_per_l"]
    inner = b.inset_axes([0.2, 0.62, 0.35, 0.32])
    at_end, n = {}, len(CURVES)
    for k, (label, kind, value) in enumerate(CURVES):
        series = runs[label]["series"]
        years = np.concatenate([[0.0], np.asarray(series["time_day"]) / DAYS_PER_YEAR])
        c2 = np.concatenate([[initial], series["c2_well_g_per_l"]])
        at_end[label] = float(c2[-1])
        every = (len(years) // 5 * k // n, len(years) // 5)
        text = L[kind].format(num(value)) + (L["base"] if label == "base" else "")
        b.plot(years, c2, label=text, markevery=every, **U.series_style(k))
        if label in INSET:
            inner.plot(years, c2, markevery=every, **U.series_style(k))
    low, high = min(at_end[c] for c in INSET), max(at_end[c] for c in INSET)
    inner.set_xlim(0.0, end / DAYS_PER_YEAR)
    inner.set_ylim(low - 0.15 * (high - low), high + 0.15 * (high - low))
    inner.tick_params(labelsize=7)
    inner.set_xticks([0, 10, 20])
    inner.set_yticks([0.5, 0.502, 0.504])
    b.set_xlim(0.0, end / DAYS_PER_YEAR)
    b.set_xticks([0, 5, 10, 15, 20])
    b.set_xlabel(L["t"])
    b.set_ylabel(L["c2"])
    for axis in (b.yaxis, inner.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8, handlelength=3.0, columnspacing=1.0)
    for ax, letter in ((a, "a)"), (b, "b)")):
        U.panel_letter(ax, letter)
    area, down = grid.area_m2, leakage > 0.0
    centre = np.abs(grid.x_centres_m - x0) <= setup["central_half_width_m"]
    key = {"time_year": end / DAYS_PER_YEAR, "leakage_formula": "q_L = K'/b' (h - H), Eq. (3)", "Kprime_m_per_day": water["fields"]["Kprime_m_per_day"], "bprime_m": water["fields"]["bprime_m"],
           "qL_well_cell_m_per_day": float(leakage[j, i]), "qL_min_m_per_day": float(leakage.min()), "qL_max_m_per_day": float(leakage.max()),
           "qL_mean_central_area_m_per_day": float((leakage * area)[np.ix_(centre, centre)].sum() / area[np.ix_(centre, centre)].sum()),
           "all_central_cells_downward": bool(down[np.ix_(centre, centre)].all()),
           "area_share_downward": float(area[down].sum() / area.sum()), "distance_of_zero_leakage_east_of_well_km": crossing,
           "downward_volume_m3_per_day": float((leakage * area)[down].sum()), "upward_volume_m3_per_day": float(-(leakage * area)[~down].sum()),
           "c2_well_at_end_g_per_l": at_end}
    save_article_figure(fig, "fig06_base_scenario", lang, src, key, "experiments/fig06_base_scenario.py")
    print(json.dumps(key))


if __name__ == "__main__":
    main()
