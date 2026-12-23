"""Figure of T10d (drawn from results/json/t10d_density_mf6.json only).

Density effect on the leakage, (q_L with density) - (q_L without density), summed over the
whole grid (net, m3/day, + downward), at the saved times (1, 5, 20 years):
a) concentration contrast 4.5 g/l, b) 20 g/l. Series: aquisalt with c_mean = (c1 + c2)/2,
aquisalt with the aquitard mean, MODFLOW 6 BUY with the heads read at the aquitard faces
(buy_faces). The MF6 run with the heads as given (buy_center) is not drawn (fourth series);
its values are in the JSON, the CSV and the caption numbers. Lines join computed points
(markers); nothing is interpolated.

Usage: python -m experiments.f_t10d_density_mf6 [--lang en]
Output: results/figures/t10d_density_mf6[_en].png and .pdf, results/csv/t10d_density_mf6_fig[_en].csv.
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
METRIC = "qL_net_m3_per_day"
ZONE = "domain"

LABELS = {
    "en": {
        "x": "Time, years",
        "y": "Density effect, $\\Delta q_L$, m$^3$/day",
        "aquifers": "aquisalt, $\\bar c=(c_1+c_2)/2$",
        "aquitard": "aquisalt, $\\bar c=\\bar c'$",
        "mf6": "MODFLOW 6 BUY ($h$, $H$ at the faces)",
        "dc4.5": "a) $\\Delta c=4.5$ g/l",
        "dc20": "b) $\\Delta c=20$ g/l",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T10d figure from results/json/t10d_density_mf6.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]
    source = JSON_DIR / "t10d_density_mf6.json"
    with source.open(encoding="utf-8") as stream:
        data = json.load(stream)
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(165 * U.MM, 3.2))
    rows = []
    numbers: dict[str, float] = {}
    for ax, label in zip(axes, ("dc4.5", "dc20")):
        sel = data["cases"][label]["rows"]
        years = [r["time_day"] / DAYS_PER_YEAR for r in sel]
        series = (
            ("aquifers", [r["comparison"][ZONE][METRIC]["aquifers|buy_faces"]["density_effect_aquisalt"] for r in sel], 0),
            ("aquitard", [r["comparison"][ZONE][METRIC]["aquitard|buy_faces"]["density_effect_aquisalt"] for r in sel], 1),
            ("mf6", [r["comparison"][ZONE][METRIC]["aquifers|buy_faces"]["density_effect_mf6"] for r in sel], 2),
        )
        for key, values, style in series:
            ax.plot(years, values, label=L[key], **U.series_style(style))
            for r, y, v in zip(sel, years, values):
                numbers[f"{label}|{key}|t={y:g}"] = v
        for r, y in zip(sel, years):
            centre = r["comparison"][ZONE][METRIC]["aquifers|buy_center"]["density_effect_mf6"]
            numbers[f"{label}|mf6_buy_center|t={y:g}"] = centre
            v = r["values"][ZONE]
            rows.append([label, r["time_day"], v["aquisalt_off"][METRIC], v["aquisalt_aquifers"][METRIC],
                         v["aquisalt_aquitard"][METRIC], v["mf6_off"][METRIC], v["mf6_buy_faces"][METRIC],
                         v["mf6_buy_center"][METRIC]])
        ax.axhline(0.0, color=U.TEXT2, lw=0.6)
        ax.set_xlabel(L["x"])
        ax.set_ylabel(L["y"])
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_title(L[label], loc="left", fontsize=8)
        ax.legend(loc="best", frameon=False, fontsize=7)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t10d_density_mf6{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    U.save_figure(fig, str(out), sources=[source], key_numbers={"density_effect_qL_net_domain_m3_per_day": numbers},
              script="experiments/f_t10d_density_mf6.py")
    path = ROOT / "results/csv" / f"t10d_density_mf6_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "time_day", "aquisalt_off", "aquisalt_aquifers", "aquisalt_aquitard", "mf6_off",
                         "mf6_buy_faces", "mf6_buy_center"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
