"""Figure of T10c (drawn from results/json/t10c_aa_error.json only).

Relative error of the thickness-averaged (AA) horizon of aquisalt against MODFLOW 6 with graded
horizon layers (reference layering of the JSON, G40), against Pe':
a) J+ at 1 year; b) salt in the aquitard at 20 years.
Lines: regional gradient i = 0 and 0.001 (colour and marker), leakage down and up (line style).

Usage: python -m experiments.f_t10c_aa_error [--lang en]
Output: results/figures/t10c_aa_error[_en].png and .pdf, results/csv/t10c_aa_error_fig[_en].csv.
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

LABELS = {
    "en": {
        "x": "Aquitard Péclet number $Pe'$",
        "a": "Relative error of $J^+$, %",
        "b": "Relative error of aquitard salt, %",
        "ta": "1 year",
        "tb": "20 years",
        "i": "$i$={v}",
        "down": "downward ($h>H$)",
        "up": "upward ($h<H$)",
    },
}

PANELS = (("a)", "J_plus", 365.0, "a", "ta"), ("b)", "aquitard_mass", 7300.0, "b", "tb"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T10c figure from results/json/t10c_aa_error.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]
    dec = "."
    with (JSON_DIR / "t10c_aa_error.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    ref = data["reference_layering"]
    table = data["table"]
    gradients = sorted({r["regional_gradient"] for r in table})
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(165 * U.MM, 3.2))
    rows = []
    for ax, (letter, key, time, ylabel, tlabel) in zip(axes, PANELS):
        for g_index, g in enumerate(gradients):
            for d_index, direction in enumerate(("down", "up")):
                sel = sorted((r for r in table if r["regional_gradient"] == g and r["direction"] == direction
                              and r["time_day"] == time), key=lambda r: r["peclet_target"])
                pe = [r["peclet_target"] for r in sel]
                err = [100.0 * r["relative"][ref][key] for r in sel]
                text = L["i"].format(v=f"{g:g}".replace(".", dec)) + ", " + L[direction]
                ax.plot(pe, err, label=text, **U.series_style(2 * g_index + d_index))
                rows += [[letter[0], g, direction, time, p, e] for p, e in zip(pe, err)]
        ax.axhline(0.0, color=U.TEXT2, lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel(L["x"])
        ax.set_ylabel(L[ylabel])
        ax.text(0.97, 0.97, L[tlabel], transform=ax.transAxes, ha="right", va="top", fontsize=8, color=U.TEXT)
        U.panel_letter(ax, letter)
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t10c_aa_error{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    numbers = {"reference_layering": ref,
               "relative_error_percent": {f"{r[0]}|i={r[1]:g}|{r[2]}|t={r[3]:g}|Pe={r[4]:g}": r[5] for r in rows}}
    U.save_figure(fig, str(out), sources=[JSON_DIR / "t10c_aa_error.json"], key_numbers=numbers,
              script="experiments/f_t10c_aa_error.py")
    path = ROOT / "results/csv" / f"t10c_aa_error_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "regional_gradient", "direction", "time_day", "peclet", "relative_error_percent"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
