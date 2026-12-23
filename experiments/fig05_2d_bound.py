"""Errors of the 2D runs with salty infiltration against the estimate of Eq. (29) (Fig. 5 of the article).

Every defined column-time point with tau >= 5 and u_lb >= f of the four variants; panel a M2, panel b M1.
Points inside the domain (u_s <= 1) and points with u_s > 1 (evaporation, outside the criterion) differ
by colour and marker. f is the share of Eq. (29). The y axis starts at Y_MIN; the points
below it are counted in the source file.

Usage: python -m experiments.fig05_2d_bound [--lang en]
Output: results/figures/fig05_2d_bound_<lang>.png/.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

from ._article import U, language, number_format, save_article_figure  # noqa: E402
from ._common import JSON_DIR, load  # noqa: E402
from .t14d_2d import parts_of  # noqa: E402


STYLE = {"above": (U.OKABE_ITO[5], "^", False), "domain": (U.OKABE_ITO[4], "o", True)}          # colour, marker, filled; drawing order
LEVEL, Y_MIN = 5.0, 0.01            # per cent
TEXT = {
        "en": {"x": "estimate of Eq. (29), %", "y": "$|\\varepsilon|$, %", "M2": "M2 (diffusive exchange only)", "M1": "M1 (no advection in the aquitard)", "line": "error = estimate", "level": "5% level",
               "domain": "$u_s$ ≤ 1 (domain of the criterion)", "above": "$u_s$ > 1 (evaporation, outside the criterion)"}}


def main() -> None:
    lang = language("Draw the errors of the coupled model against the estimate of Eq. (29).")
    L = TEXT[lang]

    num = number_format(lang)
    src = [JSON_DIR / "t14d_2d.json", JSON_DIR / "t14d_2d_points.npz", JSON_DIR / "t14d_selection.json"]
    chosen = json.loads(src[2].read_text(encoding="utf-8"))["selected_f"]
    share = float(load("t14d_applicability.json")["share_if_none_selected"] if chosen is None else chosen)
    with np.load(src[1]) as d:
        z = {k: d[k] for k in d.files}
    estimate, kind = 100.0 * z[f"u_s_D{share:g}"], parts_of(load("t14d_confirm.json"), z["u_s"])
    applied = np.isfinite(estimate)
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(170 * U.MM, 88 * U.MM), sharex=True, sharey=True)
    key: dict = {"share_f": share}
    used = applied & np.isfinite(z["eps_M2"])
    x0, x1, y1 = float(estimate[used].min()), float(estimate[used].max()), 100.0 * max(float(np.abs(z[f"eps_{m}"][used]).max()) for m in ("M1", "M2"))
    for n, model in enumerate(("M2", "M1")):
        ax, e = axes[n], 100.0 * np.abs(z[f"eps_{model}"])
        for part, (colour, marker, filled) in STYLE.items():
            m = used & kind[part]
            drawn = m & (e >= Y_MIN)
            ax.scatter(estimate[drawn], e[drawn], s=5, marker=marker, linewidths=0.35, edgecolors=colour, facecolors=colour if filled else "none", rasterized=True)
            key[f"{model}_{part}"] = {"points": int(m.sum()), "below_y_axis_not_drawn": int((m & (e < Y_MIN)).sum()), "estimate_below_level": int((m & (estimate < LEVEL)).sum()), "violations": int((m & (estimate < LEVEL) & (e >= LEVEL)).sum()),
                                      "above_estimate": int((m & (e > estimate)).sum()), "max_abs_eps_percent": float(e[m].max()) if m.any() else None,
                                      "max_abs_eps_percent_estimate_below_level": float(e[m & (estimate < LEVEL)].max()) if (m & (estimate < LEVEL)).any() else None}
        ax.plot([Y_MIN, 2.0 * x1], [Y_MIN, 2.0 * x1], color="black", lw=1.1)
        ax.axhline(LEVEL, color="black", lw=0.9, ls="--")
        ax.axvline(LEVEL, color="black", lw=0.9, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x0 / 1.15, 1.15 * x1)
        ax.set_ylim(Y_MIN, 1.6 * max(y1, LEVEL))
        ax.set_title(L[model], fontsize=9)
        ax.set_xlabel(L["x"])
        ax.xaxis.set_major_locator(FixedLocator([2.0, 5.0, 10.0, 20.0, 50.0]))
        ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1.0, 5.0, 10.0]))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
            axis.set_minor_formatter(NullFormatter())
        U.panel_letter(ax, "ab"[n] + ")")
    axes[0].set_ylabel(L["y"])
    handles = [Line2D([], [], ls="none", marker=STYLE[p][1], color=STYLE[p][0], mfc=STYLE[p][0] if STYLE[p][2] else "none", ms=4, label=L[p]) for p in ("domain", "above") if (used & kind[p]).any()]
    handles += [Line2D([], [], color="black", lw=1.1, label=L["line"]), Line2D([], [], color="black", lw=0.9, ls="--", label=L["level"])]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    save_article_figure(fig, "fig05_2d_bound", lang, src, key, "experiments/fig05_2d_bound.py")


if __name__ == "__main__":
    main()
