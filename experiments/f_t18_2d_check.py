"""Figure of t18_2d_check (drawn from the result files only).

Every column-time point of the seven aquitard variants (t18_2d_check_points.npz, written by
experiments.t18_2d_check; the discretisation run '_fine' is left out) in the plane Pe' (log) -
t/t_d (log). Panel a: M2 (diffusive exchange, EUREKA form), panel b: M1. Category by |eps|:
< 1 %, 1-5 %, >= 5 % (own colour and marker each); eps undefined: grey open marker. Downward
leakage filled markers, upward open markers. Black dashed lines: the rule boundary Pe' = 0.02,
t/t_d = 6 (from configs via t18_2d_check.json, 'settings.rule').

Usage: python -m experiments.f_t18_2d_check [--lang en]
Output: results/figures/t18_2d_check[_en].png and .pdf, results/csv/t18_2d_check_fig[_en].csv.gz
(every plotted point).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

GREY = "#9a9a9a"
CATS = [  # (lower bound, upper bound, colour index in OKABE_ITO, marker)
    (0.0, 0.01, 2, "o"),
    (0.01, 0.05, 1, "s"),
    (0.05, np.inf, 5, "^"),
]

LABELS = {
    "en": {"x": "$Pe'$", "y": "$t/t_d$", "a": "M2 (diffusive exchange only)", "b": "M1 ($q_L$ = 0 in the aquitard salt equation)",
           "cats": ["$|\\varepsilon|$ < 1%", "1% ≤ $|\\varepsilon|$ < 5%", "$|\\varepsilon|$ ≥ 5%"],
           "und": "$\\varepsilon$ undefined", "down": "downward leakage (filled)", "up": "upward leakage (open)",
           "rule": "rule boundary"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the figure of t18_2d_check from its result files.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]
    src_json = JSON_DIR / "t18_2d_check.json"
    src_npz = JSON_DIR / "t18_2d_check_points.npz"
    result = json.loads(src_json.read_text(encoding="utf-8"))
    rule = result["settings"]["rule"]
    variants = [k for k in result["variants"] if not k.endswith("_fine")]
    data = np.load(src_npz)
    P = {name: np.concatenate([data[f"{k}__{name}"] for k in variants])
         for name in ("Pe", "t_over_td", "qL", "eps_M1", "eps_M2", "time_day")}
    variant_of = np.concatenate([np.full(data[f"{k}__Pe"].size, k, dtype=object) for k in variants])
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(170 * U.MM, 78 * U.MM), sharex=True, sharey=True)
    numbers: dict[str, float] = {}
    positive = (P["Pe"] > 0) & (P["t_over_td"] > 0)
    numbers["points_total"] = int(P["Pe"].size)
    numbers["points_not_plotted_Pe_or_t_zero"] = int((~positive).sum())
    for ax, model, title, letter in ((axes[0], "M2", L["a"], "a)"), (axes[1], "M1", L["b"], "b)")):
        eps = P[f"eps_{model}"]
        undefined = ~np.isfinite(eps) & positive
        ax.scatter(P["Pe"][undefined], P["t_over_td"][undefined], s=6, marker="o", facecolors="none",
                   edgecolors=GREY, linewidths=0.4, rasterized=True)
        numbers[f"{model}|undefined"] = int(undefined.sum())
        for (lo, hi, ci, mk), name in zip(CATS, L["cats"]):
            colour = U.OKABE_ITO[ci]
            cat = np.isfinite(eps) & (np.abs(np.nan_to_num(eps)) >= lo) & (np.abs(np.nan_to_num(eps)) < hi) & positive
            for direction, fill in ((P["qL"] > 0, True), (P["qL"] <= 0, False)):
                m = cat & direction
                ax.scatter(P["Pe"][m], P["t_over_td"][m], s=7, marker=mk,
                           facecolors=colour if fill else "none", edgecolors=colour, linewidths=0.5, rasterized=True)
                numbers[f"{model}|{lo:g}-{hi:g}|{'down' if fill else 'up_or_zero'}"] = int(m.sum())
        pe, tt = float(rule["Pe_max"]), float(rule["t_over_td_min"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8)
        U.panel_letter(ax, letter)
        ax.set_xlabel(L["x"])
        lims_y = (min(P["t_over_td"][positive].min(), tt) / 1.5, max(P["t_over_td"][positive].max(), tt) * 1.5)
        lims_x = (min(P["Pe"][positive].min(), pe) / 1.5, max(P["Pe"][positive].max(), pe) * 1.5)
        ax.plot([pe, pe], [tt, lims_y[1]], color="black", ls="--", lw=1.0)
        ax.plot([lims_x[0], pe], [tt, tt], color="black", ls="--", lw=1.0)
        ax.set_xlim(*lims_x)
        ax.set_ylim(*lims_y)
        a_mask = (P["Pe"] < pe) & (P["t_over_td"] > tt) & np.isfinite(eps)
        numbers[f"{model}|class_A_points_defined"] = int(a_mask.sum())
        numbers[f"{model}|class_A_max_abs_eps"] = float(np.abs(eps[a_mask]).max()) if a_mask.any() else None
    axes[0].set_ylabel(L["y"])
    handles = [Line2D([], [], ls="none", marker=mk, color=U.OKABE_ITO[ci], mfc=U.OKABE_ITO[ci], ms=4, label=name)
               for (lo, hi, ci, mk), name in zip(CATS, L["cats"])]
    handles += [Line2D([], [], ls="none", marker="o", color=GREY, mfc="none", ms=4, label=L["und"]),
                Line2D([], [], ls="none", marker="o", color=U.TEXT, mfc=U.TEXT, ms=4, label=L["down"]),
                Line2D([], [], ls="none", marker="o", color=U.TEXT, mfc="none", ms=4, label=L["up"]),
                Line2D([], [], color="black", ls="--", lw=1.0, label=L["rule"])]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    from matplotlib.ticker import FuncFormatter
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    from matplotlib.ticker import LogFormatterSciNotation
    for ax in axes:
        ax.xaxis.set_major_formatter(LogFormatterSciNotation())
    fig.get_layout_engine().set(rect=(0, 0.13, 1, 1))
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t18_2d_check{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    U.save_figure(fig, str(out), sources=[src_json, src_npz], key_numbers={"t18_2d_check": numbers},
              script="experiments/f_t18_2d_check.py")
    path = ROOT / "results/csv" / f"t18_2d_check_fig{suffix}.csv.gz"
    import io
    # mtime=0: the compressed file depends on the content only (no time stamp in the gzip header)
    with gzip.GzipFile(path, "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["variant", "time_day", "Pe_prime", "t_over_td", "qL_m_per_day", "eps_M1", "eps_M2"])
        for k in range(P["Pe"].size):
            w.writerow([variant_of[k], repr(float(P["time_day"][k])), repr(float(P["Pe"][k])), repr(float(P["t_over_td"][k])),
                        repr(float(P["qL"][k])),
                        "" if not np.isfinite(P["eps_M1"][k]) else repr(float(P["eps_M1"][k])),
                        "" if not np.isfinite(P["eps_M2"][k]) else repr(float(P["eps_M2"][k]))])
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
