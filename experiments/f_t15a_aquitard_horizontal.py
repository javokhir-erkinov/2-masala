"""Figure of T15a (drawn from results/json/t15a_aquitard_horizontal.json only).

Effect of horizontal dispersion and flow in the aquitard (MODFLOW 6 against MODFLOW 6 with
alpha_h = 0, K_h/K_v = 1, same grid) on J- at 20 years, against K_h/K_v for alpha_h = 0, 1, 10 m:
a) J- over the central area around the well; b) J- over the whole domain.

Usage: python -m experiments.f_t15a_aquitard_horizontal [--lang en]
Output: results/figures/t15a_aquitard_horizontal[_en].png and .pdf,
results/csv/t15a_aquitard_horizontal_fig[_en].csv.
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
        "x": "Aquitard $K_h/K_v$",
        "a": "Change of central $J^-$, %",
        "b": "Change of $J^-$ over the model area, %",
        "alpha": r"$\alpha_h$={v} m",
        "t": "20 years",
    },
}

PANELS = (("a)", "J_minus_central_kg_per_day", "a"), ("b)", "J_minus_domain_kg_per_day", "b"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T15a figure from results/json/t15a_aquitard_horizontal.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]
    with (JSON_DIR / "t15a_aquitard_horizontal.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    last = max(r["time_day"] for r in data["rows"])
    rows_last = [r for r in data["rows"] if r["time_day"] == last]
    alphas = sorted({r["aquitard_alpha_h_m"] for r in rows_last})
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(165 * U.MM, 3.0))
    out_rows = []
    for ax, (letter, key, ylabel) in zip(axes, PANELS):
        for k, a in enumerate(alphas):
            sel = sorted((r for r in rows_last if r["aquitard_alpha_h_m"] == a), key=lambda r: r["kh_over_kv"])
            x = [r["kh_over_kv"] for r in sel]
            y = [100.0 * r["relative_mf6_vs_mf6_reference"][key] for r in sel]
            ax.plot(x, y, label=L["alpha"].format(v=f"{a:g}"), **U.series_style(k))
            out_rows += [[letter[0], a, xi, yi] for xi, yi in zip(x, y)]
        ax.axhline(0.0, color=U.TEXT2, lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel(L["x"])
        ax.set_ylabel(L[ylabel])
        ax.text(0.03, 0.97, L["t"], transform=ax.transAxes, ha="left", va="top", fontsize=8, color=U.TEXT)
        U.panel_letter(ax, letter)
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=3, frameon=False, fontsize=7, handlelength=3.2)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t15a_aquitard_horizontal{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    numbers = {"time_day": last, "reference": "MF6 with alpha_h = 0, Kh/Kv = 1 (relative_mf6_vs_mf6_reference)",
               "change_percent": {f"{r[0]}|alpha_h={r[1]:g}|kh_over_kv={r[2]:g}": r[3] for r in out_rows}}
    U.save_figure(fig, str(out), sources=[JSON_DIR / "t15a_aquitard_horizontal.json"], key_numbers=numbers,
              script="experiments/f_t15a_aquitard_horizontal.py")
    path = ROOT / "results/csv" / f"t15a_aquitard_horizontal_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "alpha_h_m", "kh_over_kv", "change_percent_vs_mf6_reference"])
        writer.writerows(out_rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
