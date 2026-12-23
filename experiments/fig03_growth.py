"""Signed error of M2 while the source excess falls (Fig. 3 of the article).

a) eps of M2 against tau for four values of u_s; b) the same curves against u2 of M0. The curve for
u_s = 0 ends where u2 of M0 falls below 0.01 (eps undefined); the open symbols in a) beyond that point
are the values of t17_growth_sign, computed without this limit. Nothing is computed here.

Usage: python -m experiments.fig03_growth [--lang en]
Output: results/figures/fig03_growth_<lang>.png/.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from ._article import U, language, number_format, save_article_figure  # noqa: E402
from ._common import JSON_DIR, load  # noqa: E402

TEXT = {"en": {"y": "$\\varepsilon$ (M2), %", "beyond": "$u_s$ = 0, beyond\nthe defined range", "floor": "error undefined"}}


def main() -> None:
    lang = language("Draw the signed error of M2 with a falling source.")
    L, num, settings = TEXT[lang], number_format(lang), load("t18_figures_balance.json")
    q = settings["fig04"]
    src = [JSON_DIR / q["curves"], JSON_DIR / q["beyond"]]
    z, beyond = np.load(src[0]), json.loads(src[1].read_text(encoding="utf-8"))[q["beyond_key"]]
    plain = FuncFormatter(lambda v, _: num(v).replace("-", "\u2212"))
    U.apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(q["width_mm"] * U.MM, q["height_mm"] * U.MM), sharey=True)
    key = {}
    for n, us in enumerate(z["u_s"]):
        base, e = z[f"u2_M0_{n}"], 100.0 * z[f"eps_M2_{n}"]
        k = base >= float(q["undefined_below_u2"])
        style = U.series_style((0, 4, 5, 3)[n])
        for ax, x in ((a, z["T"]), (b, base)):
            ax.plot(x[k], e[k], label=f"$u_s$ = {num(us)}", markevery=(8 * n, 45), **style)
        t, e = z["T"][k], e[k]
        j = int(np.argmax(np.abs(e)))
        key[f"u_s={float(us):g}"] = {"first": {"tau": float(t[0]), "eps_percent": float(e[0])}, "last_drawn": {"tau": float(t[-1]), "eps_percent": float(e[-1])},
                                     "largest_abs": {"tau": float(t[j]), "eps_percent": float(e[j]), "sign": "negative" if e[j] < 0.0 else "positive"}, "largest_signed_percent": float(e.max())}
    rows = [r for r in beyond if r["tau"] in q["beyond_tau"]]
    if len(rows) != len(q["beyond_tau"]) or any(r["defined_with_threshold"] for r in rows):
        raise ValueError("the values beyond the defined range are not the expected ones")
    a.plot([r["tau"] for r in rows], [100.0 * r["M2"] for r in rows], ls="none", marker="o", ms=5.5, mfc="white", mec=U.OKABE_ITO[0], mew=1.0)
    key["beyond_defined_range"] = [{"tau": r["tau"], "eps_percent": 100.0 * r["M2"], "u2_M0": r["u2_M0"]} for r in rows]
    zero = key["u_s=0"]
    found = {"tau_5": zero["first"]["eps_percent"], "tau_38.13": zero["last_drawn"]["eps_percent"]}
    for name, v in q["expected_percent"].items():
        if round(found[name], 4) != v:
            raise ValueError(f"{name}: {found[name]} instead of {v}")
    for ax in (a, b):
        for level in q["levels_percent"]:
            ax.axhline(level, color="black", lw=0.7, ls=(0, (1, 2)))
        ax.axhline(0.0, color=U.GREY, lw=0.6)
        ax.set_xscale("log")
        ax.set_ylim(*q["y_axis"]["limits"])
        ax.set_yticks([-15, -10, -5, 0, 5])
        ax.xaxis.set_major_locator(LogLocator(numticks=10))
        ax.xaxis.set_minor_formatter(NullFormatter())
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(plain)
    a.set_xlim(*q["x_axis_a"]["limits"])
    b.set_xlim(*q["x_axis_b"]["limits"])
    b.axvline(float(q["undefined_below_u2"]), color="black", lw=0.8)
    b.text(0.0096, 0.04, L["floor"], transform=b.get_xaxis_transform(), rotation=90, ha="left", va="bottom", fontsize=8)
    for level in q["levels_percent"]:
        a.text(950.0, level + 0.15, ("+" if level > 0 else "\u2212") + f"{num(abs(level))}%", ha="right", va="bottom", fontsize=8)
    a.set_xlabel("$\\tau = t/t_d$")
    b.set_xlabel("$u_2$ (M0)")
    a.set_ylabel(L["y"])
    U.panel_letter(a, "a)")
    U.panel_letter(b, "b)")
    handles, _ = a.get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec=U.OKABE_ITO[0], mew=1.0, label=L["beyond"]))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=8, columnspacing=1.4)
    save_article_figure(fig, q["output"], lang, src, key, "experiments/fig03_growth.py")
    print(json.dumps(key, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
