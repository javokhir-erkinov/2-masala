"""Finite upper aquifer figure (series 14b), drawn from the t14b result files only.

a) largest and smallest kappa_s over all R1, R, Phi of the grid (T >= 5, Pe' = 0) against
   Phi1 T = t/t_1, beside min(1, 1/(Phi1 T)); the nodes with Phi1 = 0 have no place on the log axis
   and are given in the source file. b) |eps_Delta| of M2 in the coupled 2D model against E''_2D;
   classes K22b_5 and outside of the variants of series 11a, the thin lower aquifer by its own marker.

Usage: python -m experiments.f_t14b_upper [--lang en]
Output: results/figures/fig_upper[_en].png/.pdf, results/csv/fig_upper[_en].csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

Y_MIN = 0.01            # per cent, panel b
IN, OUT, THIN = (U.OKABE_ITO[5], "o"), (U.OKABE_ITO[4], "^"), ("black", "D")
TEXT = {
    "en": {"xa": "$\\Phi_1 T = t/t_1$", "ya": "$\\kappa_s$", "xb": "$E''_{2D}$, %", "yb": "$|\\varepsilon_\\Delta|$ (M2), %", "max": "maximum", "min": "minimum",
           "factor": "$\\min(1,\\,1/(\\Phi_1T))$", "in": "criterion met (K22b_5)", "out": "outside", "thin": "thin lower aquifer, $b_2$ = {} m",
           "line": "$|\\varepsilon_\\Delta| = E''_{2D}$"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the figure of the finite upper aquifer from its result files.")
    parser.add_argument("--lang", choices=("en",), default="en")
    lang = parser.parse_args().lang
    L = TEXT[lang]

    def num(v: float) -> str:
        return f"{v:g}".replace(".", ".")

    src = [JSON_DIR / n for n in ("t14b_two_reservoir.json", "t14b_two_reservoir.npz", "t14b_indicator_2d.json", "t14b_indicator_2d_points.npz", "t14b_thin_b01.json")]
    d, two = (json.loads(src[k].read_text(encoding="utf-8")) for k in (0, 2))
    curve, z = np.load(src[1]), {k: v for k, v in np.load(src[3]).items()}
    b2 = float(json.loads(src[4].read_text(encoding="utf-8"))["configs_used"]["thin_b01"]["transport"]["fields"]["b2_m"])
    U.apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(170 * U.MM, 88 * U.MM))
    rows: list[list] = []
    x, top, low = curve["kappa_Phi1_T"], curve["kappa_max"], curve["kappa_min"]
    k = x > 0
    a.plot(x[k], top[k], color=IN[0], lw=1.2, marker="o", ms=3.5, label=L["max"])
    a.plot(x[k], low[k], color=OUT[0], lw=1.0, ls=":", marker="s", mfc="white", ms=3.5, label=L["min"])
    t = np.geomspace(x[k][0], x[k][-1], 300)
    a.plot(t, 1.0 / np.maximum(1.0, t), color="black", lw=1.1, ls="--", label=L["factor"])
    rows += [["a", n, repr(float(u)), repr(float(v))] for n, y in (("maximum", top), ("minimum", low)) for u, v in zip(x, y)]
    a.set_xscale("log")
    a.set_xlim(x[k][0], x[k][-1])
    a.set_ylim(min(0.0, 1.1 * float(low[k].min())), 1.1 * max(1.0, float(top.max())))     # Phi1 = 0 is not on the log axis
    a.set_xlabel(L["xa"])
    a.set_ylabel(L["ya"])

    e = np.abs(z["eps_M2"])
    use = np.isfinite(e) & np.isfinite(z["E2"])
    names = [str(v) for v in z["variant_names"]]
    thin = z["thin"][z["variant"]] | (z["variant"] == names.index("thin_b01"))
    hi = 130.0 * float(max(e[use].max(), z["E2"][use].max()))
    lo = 100.0 * float(z["E2"][use].min()) / 1.3
    numbers: dict = {"compared": int(use.sum()), "above_E": int((use & (e > z["E2"])).sum()), "below_y_axis_not_drawn": int((use & (100.0 * e < Y_MIN)).sum()), "y_axis_min_percent": Y_MIN}
    for name, (colour, marker), group in (("outside", OUT, ~thin & ~z["K22b_5"]), ("thin", THIN, thin), ("K22b_5", IN, ~thin & z["K22b_5"])):
        for filled, pick in ((True, z["qL"] > 0), (False, z["qL"] <= 0)):
            m = use & group & pick
            b.scatter(100.0 * z["E2"][m], 100.0 * e[m], s=5, marker=marker, linewidths=0.35, edgecolors=colour, facecolors=colour if filled else "none", rasterized=True)
            numbers[f"{name}_{'down' if filled else 'up_or_zero'}"] = int(m.sum())
    b.plot([lo, hi], [lo, hi], color="black", lw=1.1)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(lo, hi)
    b.set_ylim(Y_MIN, 200.0 * float(e[use].max()))
    b.set_xlabel(L["xb"])
    b.set_ylabel(L["yb"])
    plain = FuncFormatter(lambda v, _: num(v))
    for axis in (a.xaxis, b.xaxis, b.yaxis):
        axis.set_major_locator(LogLocator(numticks=12))
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(NullFormatter())
    a.xaxis.set_major_locator(LogLocator(base=100.0, numticks=12))
    a.yaxis.set_major_formatter(plain)
    U.panel_letter(a, "a)")
    U.panel_letter(b, "b)")
    kw = dict(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.1, -0.17), borderaxespad=0.0, ncol=2, handlelength=2.6)
    a.legend(**kw)
    b.legend(handles=[Line2D([], [], ls="none", marker=m, color=c, ms=4, label=n) for (c, m), n in ((IN, L["in"]), (OUT, L["out"]), (THIN, L["thin"].format(num(b2))))]
             + [Line2D([], [], color="black", lw=1.1, label=L["line"])], **kw)
    s = d["kappa_s"]
    key = {"kappa_s": {"max_T_ge_5": s["max_T_ge_5"], "min_T_ge_5": s["min_T_ge_5"], "at_Phi1_0": {"max": float(top[~k][0]), "min": float(low[~k][0])}, "tight_factor": s["tight_factor"]},
           "points_2D": numbers, "coverage_E2_M2": [r for r in two["pooled"]["all"]["coverage"] if r["model"] == "M2" and r["bound"] == "E2" and r["direction"] == "all"]}
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"fig_upper{suffix}.png"
    U.save_figure(fig, str(out), sources=src, key_numbers=key, script="experiments/f_t14b_upper.py")
    with (ROOT / "results/csv" / f"fig_upper{suffix}.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["panel", "series", "Phi1_T", "kappa_s (the points of panel b are in fig_2d_bound.csv.gz)"])
        w.writerows(rows)
    print(f"written {out}")


if __name__ == "__main__":
    main()
