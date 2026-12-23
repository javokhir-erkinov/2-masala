"""Ratio of error to estimate where criterion (29) is met (Fig. 4 of the article).

Plane of u_s and Phi1 tau. a) gamma = 0.1, b) gamma = 0.5: largest |eps|/estimate of M1 and M2 over the
nodes of a cell where the criterion is met at 5 % and eps is defined; cells with a ratio of 1 or more have a
black edge. Left of the first cell where the criterion is met it does not apply (grey); u_s = 1 is dashed.
Data: t18_applicability only.

Usage: python -m experiments.fig04_applicability [--lang en]
Output: results/figures/fig04_applicability_<lang>.png/.pdf.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from ._article import U, language, number_format, save_article_figure  # noqa: E402
from ._common import JSON_DIR, load  # noqa: E402

TEXT = {"en": {"ratio": "largest $|\\varepsilon|$/estimate", "none": "criterion does not apply"}}


def edges(v: np.ndarray) -> np.ndarray:
    middle = 0.5 * (v[1:] + v[:-1])
    return np.concatenate(([v[0] - (middle[0] - v[0])], middle, [v[-1] + (v[-1] - middle[-1])]))


def main() -> None:
    lang = language("Draw the ratio of error to estimate where criterion (29) is met, gamma 0.1 and 0.5.")
    L, num, settings = TEXT[lang], number_format(lang), load("t19_audit_v08.json")
    q, stem = settings["fig03"], settings["fig03"]["source"]
    src = [JSON_DIR / f"{stem}.json", JSON_DIR / f"{stem}.npz"]
    info, z = json.loads(src[0].read_text(encoding="utf-8")), np.load(src[1])
    us, product, models = z["u_s"], z["Phi1_T"], info["models"]
    ratio, met = z["max_ratio"].max(axis=0), z["met"] > 0
    winner, limits = z["max_ratio"].argmax(axis=0), q["ratio_class_limits"]
    x, y = edges(us), 10.0 ** edges(np.log10(product))
    inside = us <= q["edge_of_domain_u_s"] + 1e-9
    shades = U.sequential_colors(4)
    classes = ListedColormap(shades[1:]).with_extremes(under=shades[0], over=U.OKABE_ITO[1], bad=(1.0, 1.0, 1.0, 0.0))
    norm = BoundaryNorm(limits, 3)
    plain = FuncFormatter(lambda v, _: num(v))
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(q["width_mm"] * U.MM, q["height_mm"] * U.MM), sharex=True, sharey=True)
    key = {}
    for n, g in enumerate(z["gamma"]):
        image = axes[n].pcolormesh(x, y, np.where(met[n], ratio[n], np.nan).T, cmap=classes, norm=norm, rasterized=True)
        for j, k in np.argwhere(met[n] & (ratio[n] >= 1.0)):
            axes[n].add_patch(Rectangle((x[j], y[k]), x[j + 1] - x[j], y[k + 1] - y[k], fill=False, ec="black", lw=0.9, zorder=3))
        entry = {}
        for part, cut in (("u_s_up_to_1", inside), ("u_s_above_1", ~inside)):
            use = met[n] & cut[:, None]
            j, k = np.unravel_index(int(np.argmax(np.where(use, ratio[n], -1.0))), use.shape)
            m = int(winner[n, j, k])
            values = ratio[n][use]
            counts = np.bincount(np.digitize(values, limits), minlength=len(limits) + 1)
            entry[part] = {"cells_met": int(use.sum()), "cells_ratio_ge_1": int((values >= 1.0).sum()), "largest_ratio": float(ratio[n, j, k]), "model": models[m],
                           "node": {"u_s": float(us[j]), "Phi1_tau": float(product[k]), **dict(zip(info["ratio_at_columns"], (float(v) for v in z["ratio_at"][m, n, j, k])))},
                           "cells_per_class": dict(zip([f"<{limits[0]:g}", *(f"{a:g}-{b:g}" for a, b in zip(limits, limits[1:])), f">={limits[-1]:g}"], (int(v) for v in counts)))}
        rows = [r for r in info["rows"] if r["part"] == "domain" and abs(r["gamma"] - float(g)) < 1e-12]
        entry["domain_rows_of_t18"] = {r["model"]: {"mean_ratio_over_nodes": r["mean_ratio_over_nodes"], "max_ratio": r["max_ratio"], "nodes_met_defined": r["nodes_met_defined"],
                                                    "nodes_above_estimate": r["nodes_above_estimate"]} for r in rows}
        entry["panel"] = "ab"[n]
        key[f"gamma={float(g):g}"] = entry
        axes[n].set_title(f"$\\gamma$ = {num(g)}", fontsize=9)
        axes[n].set_xlabel("$u_s$")
    left = float(x[np.flatnonzero(met.any(axis=(0, 2)))[0]])
    for n, ax in enumerate(axes):
        ax.set_yscale("log")
        ax.set_xlim(*q["x_axis"]["limits"])
        ax.set_ylim(y[0], y[-1])
        ax.axvspan(q["x_axis"]["limits"][0], left, color="#e6e6e6", lw=0, zorder=0)
        ax.axvline(left, color="#808080", lw=0.6, zorder=2)
        ax.text(0.5 * (q["x_axis"]["limits"][0] + left), 1.0, L["none"], rotation=90, ha="center", va="center", fontsize=8)
        ax.axvline(q["edge_of_domain_u_s"], color="black", lw=1.1, ls="--", zorder=4, path_effects=[withStroke(linewidth=2.6, foreground="white")])
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
        ax.xaxis.set_major_formatter(plain)
        ax.yaxis.set_major_locator(LogLocator(numticks=12))
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(NullFormatter())
        U.panel_letter(ax, "ab"[n] + ")")
    axes[0].set_ylabel("$\\Phi_1\\tau = t/t_1$")
    bar = fig.colorbar(image, ax=axes, extend="both", extendfrac=0.33, ticks=limits, spacing="uniform", label=L["ratio"])
    bar.ax.yaxis.set_major_formatter(plain)
    key["nodes_per_cell"], key["ratio_class_limits"], key["removed"] = info["nodes_per_cell"], limits, q["removed"]
    key["grey_from_u_s"], key["criterion_applies_from_cell_edge"] = float(q["x_axis"]["limits"][0]), left
    key["cells_u_s_up_to_1_ratio_ge_1"] = sum(key[f"gamma={float(g):g}"]["u_s_up_to_1"]["cells_ratio_ge_1"] for g in z["gamma"])
    save_article_figure(fig, q["output"], lang, src, key, "experiments/fig04_applicability.py")
    print(json.dumps(key, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
