"""Figure of T10 (drawn from results/json/t10_mf6.json only).

Relative difference aquisalt - MODFLOW 6, (aquisalt - MF6)/|MF6|, at the saved times (1, 5, 20 years):
a) J- over the central area (around the well) for the MF6 aquitard layering N_a = 5, 10, 20
   (one horizon layer each);
b) salt in the aquitard for N_a = 10 with one layer per horizon and with 10 graded horizon layers
   (case Na10_G10).
Only values of the JSON are drawn; the lines join computed points (no interpolation between times
is claimed, markers show the computed points).

Usage: python -m experiments.f_t10_mf6 [--lang en]
Output: results/figures/t10_mf6[_en].png and .pdf, results/csv/t10_mf6_fig[_en].csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

DAYS_PER_YEAR = 365.0

LABELS = {
    "en": {
        "x": "Time, years",
        "a": "Relative difference of central $J^-$, %",
        "b": "Relative difference of aquitard salt, %",
        "Na5": "$N_a=5$",
        "Na10": "$N_a=10$",
        "Na20": "$N_a=20$",
        "Na10_G10": "$N_a=10$, 10 horizon layers",
    },
}

# (panel letter, JSON key, cases); the style index of a case is the same in both panels
PANELS = (("a)", "J_minus_kg_per_day_central", ("Na5", "Na10", "Na20"), "a"),
          ("b)", "aquitard_mass_kg", ("Na10", "Na10_G10"), "b"))
STYLE_INDEX = {"Na5": 0, "Na10": 1, "Na20": 2, "Na10_G10": 3}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T10 figure from results/json/t10_mf6.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]
    source = JSON_DIR / "t10_mf6.json"
    with source.open(encoding="utf-8") as stream:
        data = json.load(stream)
    comparisons = data["comparisons"]
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(165 * U.MM, 3.2))
    rows = []
    numbers: dict[str, float] = {}
    for ax, (letter, key, cases, ylabel) in zip(axes, PANELS):
        for case in cases:
            sel = comparisons[case]["rows"]
            years = [r["time_day"] / DAYS_PER_YEAR for r in sel]
            rel = [100.0 * r[key]["relative"] for r in sel]
            ax.plot(years, rel, label=L[case], **U.series_style(STYLE_INDEX[case]))
            for r, y, e in zip(sel, years, rel):
                rows.append([letter[0], case, key, r["time_day"], r[key]["aquisalt"], r[key]["mf6"], e])
                numbers[f"{letter[0]}|{case}|t={y:g}"] = e
        ax.axhline(0.0, color=U.TEXT2, lw=0.6)
        ax.set_xlabel(L["x"])
        ax.set_ylabel(L[ylabel])
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.legend(loc="best", frameon=False, fontsize=7)
        U.panel_letter(ax, letter)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t10_mf6{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    asosiy = {"relative_difference_percent": numbers,
              "mf6_max_abs_percent_discrepancy": {
                  case: [comparisons[case]["mf6_gwf_max_abs_percent_discrepancy"],
                         comparisons[case]["mf6_gwt_max_abs_percent_discrepancy"]] for case in comparisons}}
    U.save_figure(fig, str(out), sources=[source], key_numbers=asosiy, script="experiments/f_t10_mf6.py")
    path = ROOT / "results/csv" / f"t10_mf6_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "case", "quantity", "time_day", "aquisalt", "mf6", "relative_difference_percent"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
