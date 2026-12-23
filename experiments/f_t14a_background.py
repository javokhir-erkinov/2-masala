"""Background figure of series 14a, drawn from t14a_background.json and .npz only.

a) largest steady |eps_M2| over all R, Phi of the grid and both directions for three values of
   gamma = c_b/c1, beside the limits Pe'/(1 - gamma). b) T*(Pe') for a 5 % error beside the
   criterion Pe'/(1 - gamma) + A/T = 0.05.

Usage: python -m experiments.f_t14a_background [--lang en]
Output: results/figures/fig_background[_en].png/.pdf, results/csv/fig_background[_en].csv.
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
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

GAMMA = (0.0, 0.1, 0.5)
LEVEL = 0.05
TEXT = {
    "en": {"ya": "$\\max|\\varepsilon_{M2}|$, steady, %", "yb": "$t/t_d$", "exact": "exact, $\\gamma$ = {}", "limit": "$Pe'/(1-\\gamma)$, $\\gamma$ = {}",
           "crit": "criterion, $\\gamma$ = {}"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the background figure of series 14a from its result files.")
    parser.add_argument("--lang", choices=("en",), default="en")
    lang = parser.parse_args().lang
    L = TEXT[lang]

    def num(v: float) -> str:
        return f"{v:g}".replace(".", ".")

    src = [JSON_DIR / "t14a_background.json", JSON_DIR / "t14a_background.npz"]
    d = json.loads(src[0].read_text(encoding="utf-8"))
    z = np.load(src[1])
    Pe = z["Pe_prime"]
    const, t_min = float(d["criterion"]["definition"]["A"]), float(d["criterion"]["definition"]["T_min"])
    U.apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(170 * U.MM, 85 * U.MM))
    rows, numbers, top = [], {}, float(z["T"][-1])
    for k, g in enumerate(GAMMA):
        colour, marker = (U.OKABE_ITO[4], U.OKABE_ITO[5], "black")[k], U.MARKERS[k]
        steady = 100.0 * np.maximum(z[f"steady_down_g{g:g}"], z[f"steady_up_g{g:g}"])
        limit = 100.0 * Pe / (1.0 - g)
        a.plot(Pe, steady, color=colour, lw=1.3, marker=marker, ms=3.5, mfc="white", markevery=(k, 4), label=L["exact"].format(num(g)))
        a.plot(Pe, limit, color=colour, lw=1.0, ls="--", label=L["limit"].format(num(g)))
        rows += [["a", f"exact gamma={g:g}", repr(float(x)), repr(float(y))] for x, y in zip(Pe, steady)]
        rows += [["a", f"limit gamma={g:g}", repr(float(x)), repr(float(y))] for x, y in zip(Pe, limit)]
        pts = [(r["Pe_prime"], r["T_star"]) for r in d["time_limits"]["rows"] if r["level"] == LEVEL and r["gamma"] == g and r["T_star"] is not None]
        x, y = np.array(pts).T
        b.plot(x, y, color=colour, lw=1.3, marker=marker, ms=3.5, mfc="white", label=L["exact"].format(num(g)))
        t = np.geomspace(max(t_min, const / (LEVEL - Pe[0] / (1.0 - g))), top, 200)
        p = (1.0 - g) * (LEVEL - const / t)
        b.plot(p, t, color=colour, lw=1.0, ls="--", label=L["crit"].format(num(g)))
        rows += [["b", f"T* gamma={g:g}", repr(float(u)), repr(float(v))] for u, v in pts]
        rows += [["b", f"criterion gamma={g:g}", repr(float(u)), repr(float(v))] for u, v in zip(p, t)]
        numbers[f"gamma_{g:g}"] = d["time_limits"]["summary"][f"{LEVEL:g}_gamma_{g:g}"]
    a.set_xlim(Pe[0], Pe[-1])
    b.set_xlim(Pe[0], 0.1)
    b.set_ylim(t_min, top)
    a.set_ylabel(L["ya"])
    b.set_ylabel(L["yb"])
    plain = FuncFormatter(lambda v, _: num(v))
    for ax, letter in ((a, "a)"), (b, "b)")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("$Pe'$")
        U.panel_letter(ax, letter)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(numticks=12))
            axis.set_major_formatter(plain)
            axis.set_minor_formatter(NullFormatter())
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.1, -0.17), borderaxespad=0.0, ncol=2, handlelength=2.6)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"fig_background{suffix}.png"
    U.save_figure(fig, str(out), sources=src, key_numbers=numbers, script="experiments/f_t14a_background.py")
    with (ROOT / "results/csv" / f"fig_background{suffix}.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["panel", "series", "Pe_prime", "y (panel a in percent, panel b t/t_d)"])
        w.writerows(rows)
    print(f"written {out}")


if __name__ == "__main__":
    main()
