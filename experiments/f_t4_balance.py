"""Figure of T4: per-step water and salt balance residuals over 20 years (drawn from the JSON only).

Usage: python -m experiments.f_t4_balance [--lang en] [--stem t4_balance_3a]
Output: results/figures/<stem>[_en].png and .pdf, results/csv/<stem>[_en].csv.
Default source t4_balance_3a.json (current grid, well at a cell centre); t4_balance.json
(earlier grid, well on a cell face, not runnable with the current code) is not used for the figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402

from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

LABELS = {
    "en": {
        "x": "Time $t$, years",
        "water": "Water balance residual",
        "salt": "Salt balance residual",
        "abs_w": "$|R_V|$, m³",
        "rel_w": "$|R_V|/V_Q$",
        "abs_s": "$|R_M|$, kg",
        "rel_s": "$|R_M|/M_Q$",
        "crit": "relative criterion $10^{-10}$",
        "zero": "exact zero (at axis bottom)",
        "abs_y_w": "$|R_V|$, m³",
        "abs_y_s": "$|R_M|$, kg",
        "rel_y": "relative residual",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T4 balance figure from a T4 result JSON.")
    parser.add_argument("--lang", choices=("en",), default="en")
    parser.add_argument("--stem", default="t4_balance_3a", help="result JSON stem in results/json")
    args = parser.parse_args()
    L = LABELS[args.lang]
    with (JSON_DIR / f"{args.stem}.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    rows = data["rows"]
    years = [r["time_day"] / 365.0 for r in rows]
    series = {
        "water": ([abs(r["water_residual_m3"]) for r in rows], [r["water_relative_residual"] for r in rows]),
        "salt": ([abs(r["salt_residual_kg"]) for r in rows], [r["salt_relative_residual"] for r in rows]),
    }
    U.apply_style()
    # absolute and relative residuals on separate axes: the 1e-10 criterion applies to the relative residual only
    fig, axes = plt.subplots(2, 2, figsize=(165 * U.MM, 4.4), sharex=True)
    letters = (("a)", "b)"), ("c)", "d)"))
    for col, key in enumerate(("water", "salt")):
        absolute, relative = series[key]
        tag = "w" if key == "water" else "s"
        for row, (values, name, ylab) in enumerate(
            ((absolute, f"abs_{tag}", L[f"abs_y_{tag}"]), (relative, f"rel_{tag}", L[f"rel_{tag}"]))
        ):
            ax = axes[row, col]
            st = U.series_style(row)
            positive = [(y, v) for y, v in zip(years, values) if v > 0]
            zeros = [y for y, v in zip(years, values) if v == 0]
            # dense step series: line without markers; exact zeros cannot be shown on a log axis
            ax.semilogy([p[0] for p in positive], [p[1] for p in positive], color=st["color"], ls=st["ls"],
                        lw=0.8, label=L[name])
            if row == 1:
                ax.axhline(1e-10, color=U.GREY, ls=U.LINE_STYLES[2], lw=0.8, label=L["crit"])
            low = 10.0 ** math.floor(math.log10(min(p[1] for p in positive))) / 10.0
            high = 10.0 ** math.ceil(math.log10(max(max(p[1] for p in positive), 1e-10 if row else 0.0) * 3.0))
            ax.set_ylim(low, high)
            if zeros:
                ax.plot(zeros, [low] * len(zeros), ls="none", marker="v", ms=4, color=st["color"],
                        mfc="white", clip_on=False, zorder=5, label=L["zero"])
            ax.set_ylabel(ylab)
            ax.set_xlim(0, 20)
            ax.yaxis.set_major_locator(mt.LogLocator(base=10.0, numticks=6))
            ax.yaxis.set_minor_locator(mt.LogLocator(base=10.0, subs=(1.0,), numticks=30))
            ax.yaxis.set_minor_formatter(mt.NullFormatter())
            ax.yaxis.set_major_formatter(mt.LogFormatterMathtext())
            if row == 0:
                ax.set_title(L[key], fontsize=8)
            else:
                ax.set_xlabel(L["x"])
                ax.set_xticks(range(0, 21, 5))
            U.panel_letter(ax, letters[row][col])
    # one common legend below the panels (series are named by the y-axis labels)
    handles, labels = [], []
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab in (L["crit"], L["zero"]) and lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"{args.stem}{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    numbers = {
        "steps": len(rows),
        "max_water_relative_residual": max(r["water_relative_residual"] for r in rows),
        "max_salt_relative_residual": max(r["salt_relative_residual"] for r in rows),
        "max_abs_water_residual_m3": max(abs(r["water_residual_m3"]) for r in rows),
        "max_abs_salt_residual_kg": max(abs(r["salt_residual_kg"]) for r in rows),
        "relative_criterion": 1e-10,
        # reporting windows (years); boundaries describe the drop of the water residual visible in the figure
        "relative_residual_by_period": {
            f"{a}-{b}_year": {
                "water_max": max(r["water_relative_residual"] for r in rows if a * 365 <= r["time_day"] < b * 365 + (b == 20)),
                "water_min": min(r["water_relative_residual"] for r in rows if a * 365 <= r["time_day"] < b * 365 + (b == 20)),
                "salt_max": max(r["salt_relative_residual"] for r in rows if a * 365 <= r["time_day"] < b * 365 + (b == 20)),
            } for a, b in ((0, 5), (5, 7), (7, 20))
        },
        "picard_stopping_rule": "not stored in the JSON; aquisalt/flow.py lines 304-306: head change < 1e-8 m, "
                                "normalized residual < 1e-10, relative balance residual < 1e-10",
        "steps_with_exact_zero_salt_residual_day": [r["time_day"] for r in rows if r["salt_residual_kg"] == 0],
        "steps_with_exact_zero_water_residual_day": [r["time_day"] for r in rows if r["water_residual_m3"] == 0],
    }
    U.save_figure(fig, str(out), sources=[JSON_DIR / f"{args.stem}.json"], key_numbers=numbers,
              script="experiments/f_t4_balance.py")
    csv_path = ROOT / "results/csv" / f"{args.stem}{suffix}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["time_year", "water_abs_residual_m3", "water_relative_residual", "salt_abs_residual_kg", "salt_relative_residual"]
        )
        for y, wa, wr, sa, sr in zip(years, *series["water"], *series["salt"]):
            writer.writerow([repr(y), repr(wa), repr(wr), repr(sa), "" if sr is None else repr(sr)])
    print(f"written {out} and {csv_path}")


if __name__ == "__main__":
    main()
