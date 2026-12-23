"""Range of use of M2 (Fig. 2 of the article); the solid lines of a) are drawn from the R-resolved field of
t20_worst_case.npz; data: t20_worst_case.json, .npz, t14_formula_map.json, t14a_constants.json.

a) Pe' - t/t_d: contours 1 % and 5 % of the exact max |eps_M2| over all R, Phi and both leakage
   directions (matplotlib contour, linear interpolation of log10 of the maximum between computed
   grid nodes in log coordinates), criterion (29) for R1 = 0, gamma = 0:
   exp(Pe') - 1 + 0.31/tau = 0.05 and 0.01 with tau >= 5, field points and the base scenario. b) steady error F1 for downward leakage with the limits Pe'/2
   and Pe'. c) storage error: exact (markers), Eq. (20), its no-flushing limit 1/(6 tau - 1) and the
   supremum S(tau).

Usage: python -m experiments.fig02_criterion [--lang en]
Output: results/figures/fig02_criterion_<lang>.png/.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from ._article import U, language, number_format, save_article_figure  # noqa: E402
from ._common import JSON_DIR, load  # noqa: E402


TEXT = {
    "en": {"exact": "exact solution, {}%", "bound": "criterion (29), $R_1=0$, $\\gamma=0$, {}%",
           "hendry_wassenaar_1999": "Hendry–Wassenaar (1999)", "johnson_1989": "Johnson et al. (1989)",
           "base": "base scenario (median, 5–95%)", "yb": "$|\\varepsilon_\\infty|$, %", "yc": "$\\varepsilon_{st}$, %",
           "S": "$\\mathcal{S}(\\tau)$", "eq": "Eq. (20)", "limit": "Eq. (20), no flushing", "ex": "exact, $P=10^{-3}$"},
}


def main() -> None:
    lang = language("Draw the range of use of M2 and the two parts of its error.")
    L = TEXT[lang]

    def pair_style(k: int) -> dict:
        """Marker and line type of series k in one of the two pair colours (open markers stay open)."""
        colour = pair_colours[k % 2]
        return U.series_style(k) | {"color": colour, "mec": colour, "mfc": colour if k % 2 == 0 else "white"}

    num = number_format(lang)
    q = load("t20_audit_v09.json")["fig02"]
    src = [JSON_DIR / "t14_formula_map.json", JSON_DIR / "t20_worst_case.npz", JSON_DIR / "t14a_constants.json", JSON_DIR / "t20_worst_case.json"]
    d = json.loads(src[0].read_text(encoding="utf-8"))
    z = np.load(src[1])
    w = json.loads(src[3].read_text(encoding="utf-8"))
    constants = json.loads(src[2].read_text(encoding="utf-8"))["metadata"]["configuration"]
    const, t_min = float(constants["A"]), float(constants["T_min"])
    pair_colours = (U.OKABE_ITO[4], U.OKABE_ITO[5])          # panels b, c: pairs differ by marker and line type
    curves, rules = d["figure_curves"], d["rules"]
    U.apply_style()
    matplotlib.rcParams["mathtext.cal"] = "cmsy10"                  # calligraphic S as in the equations
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(172 * U.MM, 92 * U.MM), width_ratios=(1.25, 1.0, 1.0))

    # ---------------------------------------------------------------- a
    Pe, T = z["Pe_prime"], z["T_all"]
    level_colour = {0.05: U.OKABE_ITO[5], 0.01: U.OKABE_ITO[4]}
    with np.errstate(divide="ignore"):
        field = np.clip(np.log10(z["max_abs_eps_M2_all"]), -4.0, 4.0).T
    handles = []
    for level, colour in level_colour.items():
        cs = a.contour(np.log10(Pe), np.log10(T), field, levels=[np.log10(level)])
        segments = cs.allsegs[0]
        cs.remove()
        for k, s in enumerate(segments):
            a.plot(10.0 ** s[:, 0], 10.0 ** s[:, 1], color=colour, lw=1.6)
        handles.append(Line2D([], [], color=colour, lw=1.6, label=L["exact"].format(num(100 * level))))
    for level, colour in level_colour.items():
        y = np.geomspace(max(t_min, const / (level - np.expm1(Pe[0]))), float(T[-1]), 200)
        x = np.log1p(level - const / y)
        a.plot(x, y, color=colour, lw=1.2, ls="--")
        handles.append(Line2D([], [], color=colour, lw=1.2, ls="--", label=L["bound"].format(num(100 * level))))
    top = float(T[-1])
    for key, marker, colour in (("hendry_wassenaar_1999", "s", "black"), ("johnson_1989", "^", "black")):
        pts = [p for p in d["field_points"] if p["key"].startswith(key.split("_")[0])]
        a.plot([p["Pe_prime"] for p in pts], [p["t_over_td"] for p in pts], ls="none", marker=marker, ms=4, color=colour,
               mec="black", mew=0.4)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=4, color=colour, mec="black", mew=0.4, label=L[key]))
    base = d["base_scenario"]
    lo, mid, hi = (base["percentiles"].index(v) for v in (5.0, 50.0, 95.0))
    bx, by = base["Pe_prime"], base["t_over_td"]
    a.plot([bx[lo], bx[hi]], [by[mid], by[mid]], color="black", lw=1.2)
    a.plot([bx[mid], bx[mid]], [min(by[lo], by[hi]), max(by[lo], by[hi])], color="black", lw=1.2)
    a.plot([bx[mid]], [by[mid]], marker="D", ms=4, color="black", mfc="white", ls="none")
    handles.append(Line2D([], [], color="black", lw=1.2, marker="D", ms=4, mfc="white", label=L["base"]))
    for level, colour in level_colour.items():                  # labels: the contours differ only by colour
        left = level == min(level_colour)
        a.text(w["limits"]["M2_Pe_max_at_T_end"][f"{level:g}"]["new"] * (0.75 if left else 1.35), 300.0, f"{num(100 * level)}%",
               color=colour, fontsize=7, ha="right" if left else "left", va="center")
    a.set_xlim(Pe[0], Pe[-1])
    a.set_ylim(min(p["t_over_td"] for p in d["field_points"]) / 2.0, top)
    a.set_ylabel("$\\tau = t/t_d$")

    # ---------------------------------------------------------------- b
    x = np.asarray(curves["Pe_prime"])
    hb = []
    for k, s in enumerate(curves["steady"]):
        style = pair_style(k) | {"markevery": (2 * k + 1, 8), "ms": 3.5}
        y = 100.0 * np.abs(np.asarray(s["down"], dtype=float))
        line, = b.plot(x, y, label=f"$R$ = {num(s['R'])}, $\\Phi$ = {num(s['Phi'])}", **style)
        hb.append(line)
    for factor, name in ((0.5, "$Pe'/2$"), (1.0, "$Pe'$")):
        line, = b.plot(x, 100.0 * factor * x, color="black", lw=0.9, ls=(0, (6, 3)) if factor == 1.0 else (0, (2, 2)), label=name)
        hb.append(line)
    b.set_xlim(x[0], x[-1])
    b.set_ylim(100.0 * x[0] / 4.0, 200.0)
    b.set_ylabel(L["yb"])

    # ---------------------------------------------------------------- c
    t = np.asarray(curves["T"])
    hc = []
    for k, s in enumerate(curves["storage"]):
        style = pair_style(k)
        exact, f4 = 100.0 * np.asarray(s["exact"], dtype=float), 100.0 * np.asarray(s["F4"], dtype=float)
        c.plot(t, f4, color=style["color"], ls="--", lw=1.0)
        c.plot(t[k + 1::6], exact[k + 1::6], ls="none", marker=style["marker"], ms=3.5, color=style["color"], mfc=style["mfc"])
        hc.append(Line2D([], [], color=style["color"], ls="--", lw=1.0, marker=style["marker"], ms=3.5, mfc=style["mfc"],
                         label=f"$R$ = {num(s['R'])}, $\\Phi$ = {num(s['Phi'])}"))
    hc += [Line2D([], [], ls="none", marker="o", ms=3.5, color=U.TEXT2, label=L["ex"]),
           Line2D([], [], color=U.TEXT2, ls="--", lw=1.0, label=L["eq"])]
    S, f3 = 100.0 * np.asarray(curves["S"], dtype=float), 100.0 * np.asarray(curves["F3"], dtype=float)
    c.plot(t, S, color="black", lw=2.2, zorder=1)
    c.plot(t, f3, color="black", lw=1.3, ls=":")
    hc += [Line2D([], [], color="black", lw=2.2, label=L["S"]), Line2D([], [], color="black", lw=1.3, ls=":", label=L["limit"])]
    c.set_xlim(t[0], t[-1])
    c.set_ylim(0.05, 100.0)
    c.set_ylabel(L["yc"])

    from matplotlib.ticker import FuncFormatter, LogFormatterSciNotation, LogLocator
    plain = FuncFormatter(lambda v, _: num(v))
    for ax, letter, xlabel in ((a, "a)", "$Pe'$"), (b, "b)", "$Pe'$"), (c, "c)", "$\\tau = t/t_d$")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        U.panel_letter(ax, letter)
        ax.xaxis.set_major_locator(LogLocator(numticks=12))
        ax.yaxis.set_major_locator(LogLocator(numticks=12))
    for ax in (a, b):
        ax.xaxis.set_major_formatter(LogFormatterSciNotation())
    a.yaxis.set_major_formatter(LogFormatterSciNotation())
    for axis in (b.yaxis, c.yaxis, c.xaxis):
        axis.set_major_formatter(plain)
    kw = dict(frameon=False, fontsize=7, loc="upper left", borderaxespad=0.0, handlelength=2.6, labelspacing=0.3)
    a.legend(handles=handles, bbox_to_anchor=(-0.12, -0.2), **kw)
    b.legend(handles=hb, bbox_to_anchor=(-0.08, -0.2), **kw)
    c.legend(handles=hc, bbox_to_anchor=(-0.08, -0.2), **kw)

    key = {"criterion": {"formula": "exp(Pe') - 1 + 0.31/tau < e", "storage_constant": const, "tau_min": t_min, "gamma": 0.0, "R1": 0.0},
           "tau_star": {k: [{"Pe_prime": r["Pe_prime"], "tau_star": r["T_star_new"]} for r in v["rows_all_nodes"] if r["T_star_new"]] for k, v in w["map"].items()},
           "tau_star_note": "R resolved (t20_worst_case.json, map/<level>/rows_all_nodes/T_star_new)",
           "Pe_max_at_tau_end": {k: v["new"] for k, v in w["limits"]["M2_Pe_max_at_T_end"].items()}, "tau_end": top,
           "field": q["field"],
           "S_of_tau": [{k: r[k] for k in ("T", "S", "R_at_S", "Phi_at_S")} for r in d["S_of_T"]["rows"]],
           "base_scenario": {"Pe_prime": bx, "t_over_td": by, "percentiles": base["percentiles"]},
           "contour": "linear interpolation of log10 max|eps| of M2 (R resolved) between computed nodes (log axes)"}
    save_article_figure(fig, q["output"], lang, src, key, "experiments/fig02_criterion.py")


if __name__ == "__main__":
    main()
