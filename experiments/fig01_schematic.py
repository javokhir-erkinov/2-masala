"""Schematic of the system and of the column problem (Fig. 1 of the article). Geometry only, not to scale.

a) cross-section: unconfined upper aquifer, aquitard, confined lower aquifer, well in the lower one,
   zones of downward and upward leakage; b) column between two mixed reservoirs.
Layer thicknesses named in the source file come from configs/base_wide10.json and t5_reduced_models.json.

Usage: python -m experiments.fig01_schematic [--lang en]
Output: results/figures/fig01_schematic_<lang>.png/.pdf.
"""

from __future__ import annotations


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from ._article import U, language, save_article_figure  # noqa: E402
from ._common import CONFIGS, load  # noqa: E402


WATER, SALT = U.OKABE_ITO[4], U.OKABE_ITO[5]
SOIL, CLAY = "#f4f1e8", "#d3d0c6"
TEXT = {
    "en": {"rain": "infiltration, $c_R$", "evap": "evaporation", "upper": "upper aquifer (unconfined)", "clay": "aquitard", "lower": "lower aquifer (confined)", "well": "well",
           "down": "downward leakage\n$q_L>0$", "up": "upward leakage\n$q_L<0$", "in1": "inflow\n$q_{1h}$, $c_s$", "out1": "outflow\n$c_1$", "in2": "lateral flow\n$q_h$, $c_b$", "out2": "outflow\n$c_2$",
           "mix1": "mixed, $c_1(t)$", "mix2": "mixed, $c_2(t)$", "col": "$c'(\\zeta,t)$", "water": "water flow", "salt": "salt flux"},
}


def arrow(ax, start, end, colour, dashed=False) -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.3, ls="--" if dashed else "-", shrinkA=0, shrinkB=0, mutation_scale=9))


def layers(ax, width, top=9.0) -> None:
    for y, h, c in ((0.0, 3.0, SOIL), (3.0, 2.0, CLAY), (5.0, top - 5.0, SOIL)):
        ax.add_patch(Rectangle((0, y), width, h, fc=c, ec="black", lw=0.8))


def thickness(ax, x, y0, y1, text) -> None:
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="<->", color="black", lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.text(x + 0.12, 0.5 * (y0 + y1), text, va="center", ha="left", fontsize=8)


def main() -> None:
    lang = language("Draw the schematic of the system and of the column.")
    L = TEXT[lang]
    U.apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(170 * U.MM, 92 * U.MM), width_ratios=(1.45, 1.0))
    # ------------------------------------------------------------- a) system
    layers(a, 14.0)
    x = np.linspace(0.0, 14.0, 300)
    table = 7.9 - 0.45 * np.exp(-((x - 7.0) / 2.6) ** 2)
    a.plot(x, table, color=WATER, lw=1.3)
    a.plot([1.0], [8.12], marker="v", color=WATER, ms=5, ls="none")
    # head of the lower aquifer: below h near the well (downward leakage), above h at the right (upward)
    head = table - 0.35 + 0.8 / (1.0 + np.exp(-(x - 11.0) / 0.35)) - 0.9 * np.exp(-((x - 7.0) / 2.2) ** 2)
    a.plot(x, head, color="black", lw=1.0, ls=":")
    a.text(2.2, 7.95, "$h$", fontsize=8, va="bottom", ha="center")
    a.text(2.2, 7.42, "$H$", fontsize=8, va="top", ha="center")
    a.add_patch(Rectangle((6.85, 0.5), 0.3, 9.6, fc="white", ec="black", lw=0.9, zorder=4))
    a.add_patch(Rectangle((6.85, 0.5), 0.3, 2.0, fc="white", ec="black", lw=0.9, hatch="----", zorder=5))
    arrow(a, (7.0, 10.1), (7.0, 11.1), WATER)
    a.text(7.25, 10.75, L["well"], fontsize=8, va="center")
    for xi in (1.6, 2.5, 3.4):
        arrow(a, (xi, 10.3), (xi, 9.1), WATER)
    a.text(2.5, 10.45, L["rain"], ha="center", va="bottom", fontsize=8)
    for xi in (11.2, 12.1, 13.0):
        arrow(a, (xi, 9.1), (xi, 10.3), WATER)
    a.text(12.1, 10.45, L["evap"], ha="center", va="bottom", fontsize=8)
    a.text(0.25, 8.6, L["upper"], fontsize=8, va="center")
    a.text(0.25, 0.4, L["lower"], fontsize=8, va="center")
    a.text(0.25, 4.0, L["clay"], fontsize=8, va="center")
    for xi in (5.0, 5.9, 8.1, 9.0):
        arrow(a, (xi, 5.45), (xi, 2.55), WATER)
    arrow(a, (12.9, 2.55), (12.9, 5.45), WATER)
    a.text(2.9, 6.1, L["down"], ha="center", va="center", fontsize=8)
    a.text(11.95, 6.1, L["up"], ha="center", va="center", fontsize=8)
    for y, t in ((5.0, "$J^+$"), (3.0, "$J^-$")):
        arrow(a, (10.4, y + 0.5), (10.4, y - 0.5), SALT, dashed=True)
        a.text(10.6, y - 0.32 if y > 4 else y - 0.35, t, fontsize=8, va="center")
    for xs, xe in ((1.5, 3.0), (12.5, 11.0)):                                   # flow towards the well
        arrow(a, (xs, 1.5), (xe, 1.5), WATER)
    a.set_xlim(-0.1, 14.1)
    a.set_ylim(-0.1, 11.5)
    # ------------------------------------------------------------- b) column
    b.add_patch(Rectangle((2.6, 5.0), 3.6, 4.0, fc=SOIL, ec="black", lw=0.8))
    b.add_patch(Rectangle((2.6, 3.0), 3.6, 2.0, fc=CLAY, ec="black", lw=0.8))
    b.add_patch(Rectangle((2.6, 0.0), 3.6, 3.0, fc=SOIL, ec="black", lw=0.8))
    b.text(4.4, 8.1, L["mix1"] + "\n$n_1b_1$", ha="center", va="center", fontsize=8)
    b.text(4.4, 0.75, L["mix2"] + "\n$n_2b_2$", ha="center", va="center", fontsize=8)
    b.text(5.35, 4.0, L["col"], ha="center", va="center", fontsize=8)
    arrow(b, (3.2, 5.45), (3.2, 2.55), WATER)
    b.text(3.35, 4.0, "$q_L$", fontsize=8, va="center")
    for y, t in ((5.0, "$J^+$"), (3.0, "$J^-$")):
        arrow(b, (4.4, y + 0.55), (4.4, y - 0.55), SALT, dashed=True)
        b.text(4.55, y + 0.4, t, fontsize=8, va="center")
    for y, i, o in ((6.8, L["in1"], L["out1"]), (1.9, L["in2"], L["out2"])):
        arrow(b, (1.5, y), (2.9, y), WATER)
        arrow(b, (5.9, y), (7.3, y), WATER)
        b.text(1.4, y, i, ha="right", va="center", fontsize=8)
        b.text(7.4, y, o, ha="left", va="center", fontsize=8)
    b.text(4.4, 9.3, "$c_1(0)$,  $c_2(0)=c'(\\zeta,0)=c_b$", ha="center", va="bottom", fontsize=8)
    thickness(b, 6.45, 3.0, 5.0, "$b'$, $n'$")
    b.set_xlim(-0.4, 9.0)
    b.set_ylim(-0.1, 11.5)
    for ax, letter in ((a, "a)"), (b, "b)")):
        ax.axis("off")
        ax.text(0.0, 1.0, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    handles = [plt.Line2D([], [], color=WATER, lw=1.3, label=L["water"]), plt.Line2D([], [], color=SALT, lw=1.3, ls="--", label=L["salt"])]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    base, salt = load("base_wide10.json"), load("t5_reduced_models.json")
    key = {"not_to_scale": True, "z1_m": base["fields"]["z1_m"], "zs_m": base["fields"]["zs_m"], "h0_m": base["initial"]["h_m"], "bprime_m": base["fields"]["bprime_m"],
           "Kprime_m_per_day": base["fields"]["Kprime_m_per_day"], "b2_m": salt["transport"]["fields"]["b2_m"], "well_layer": base["forcing"]["wells"][0]["layer"], "well_rate_m3_per_day": base["forcing"]["wells"][0]["rate_m3_per_day"]}
    save_article_figure(fig, "fig01_schematic", lang, [CONFIGS / "base_wide10.json", CONFIGS / "t5_reduced_models.json"], key, "experiments/fig01_schematic.py")


if __name__ == "__main__":
    main()
