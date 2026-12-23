"""Figure of t10d_density_6b (drawn from JSON only).

a) T10 model, delta c = 20 g/l: density effect on the leakage, (q_L with density) -
   (q_L without density), summed over the whole grid (net, m3/day, + downward) at the saved
   times (1, 5, 20 years). Series: aquisalt 6a expression with c_mean = (c1 + c2)/2
   (results/json/t10d_density_mf6.json), aquisalt 6b aquifer-column expression and
   MODFLOW 6 BUY with the 6b reading of h and H (buy_columns), both from
   results/json/t10d_density_6b.json. MF6 buy_faces and buy_center are in the CSV and the
   caption numbers. Lines join computed points (markers); nothing is interpolated.
b) One vertical column (results/json/t6b_column.json): density effect on q_L, mm/day, for
   the two contrasts, MF6 BUY, 6b and 6a (c_mean = (c1 + c2)/2); h - H = 0.05 m (the effect
   does not depend on h - H, all values in the JSON).

Usage: python -m experiments.f_t10d_density_6b [--lang en]
Output: results/figures/t10d_density_6b[_en].png and .pdf, results/csv/t10d_density_6b_fig[_en].csv.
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

from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

DAYS_PER_YEAR = 365.0
METRIC = "qL_net_m3_per_day"
ZONE = "domain"
CASE = "dc20"
COLUMN_DH = 0.05

LABELS = {
    "en": {
        "x": "Time, years",
        "y": "Density effect, $\\Delta q_L$, m$^3$/day",
        "6a": "aquisalt, 6a ($\\bar c=(c_1+c_2)/2$)",
        "6b": "aquisalt, 6b (aquifer columns)",
        "mf6": "MODFLOW 6 BUY",
        "a": "a) T10 model, $\\Delta c=20$ g/l",
        "b": "b) one column",
        "yb": "Density effect, $\\Delta q_L$, mm/day",
        "dc4.5": "$\\Delta c=4.5$ g/l",
        "dc20": "$\\Delta c=20$ g/l",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw figure 3 (6b) from the T10d and t6b_column JSON files.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]
    src_old = JSON_DIR / "t10d_density_mf6.json"
    src_new = JSON_DIR / "t10d_density_6b.json"
    src_col = JSON_DIR / "t6b_column.json"
    old = json.loads(src_old.read_text(encoding="utf-8"))["cases"][CASE]["rows"]
    new = json.loads(src_new.read_text(encoding="utf-8"))["cases"][CASE]["rows"]
    col = json.loads(src_col.read_text(encoding="utf-8"))["density_effects"]
    U.apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(165 * U.MM, 3.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    rows: list[list] = []
    numbers: dict[str, float] = {}
    years = [r["time_day"] / DAYS_PER_YEAR for r in new]
    assert [r["time_day"] for r in old] == [r["time_day"] for r in new]
    series = (
        ("6a", [r["comparison"][ZONE][METRIC]["aquifers|buy_faces"]["density_effect_aquisalt"] for r in old], 1),
        ("6b", [r["comparison"][ZONE][METRIC]["columns|buy_columns"]["density_effect_aquisalt"] for r in new], 0),
        ("mf6", [r["comparison"][ZONE][METRIC]["columns|buy_columns"]["density_effect_mf6"] for r in new], 2),
    )
    for key, values, style in series:
        ax_a.plot(years, values, label=L[key], **U.series_style(style))
        for y, v in zip(years, values):
            numbers[f"a|{key}|t={y:g}"] = v
    for r, y in zip(new, years):
        for mv in ("buy_faces", "buy_center"):
            numbers[f"a|mf6_{mv}|t={y:g}"] = r["comparison"][ZONE][METRIC][f"columns|{mv}"]["density_effect_mf6"]
        v = r["values"][ZONE]
        rows.append(["a", CASE, r["time_day"], v["aquisalt_off"][METRIC], v["aquisalt_columns"][METRIC],
                     v["mf6_off"][METRIC], v["mf6_buy_columns"][METRIC], v["mf6_buy_faces"][METRIC],
                     v["mf6_buy_center"][METRIC]])
    ax_a.axhline(0.0, color=U.TEXT2, lw=0.6)
    ax_a.set_xlabel(L["x"])
    ax_a.set_ylabel(L["y"])
    ax_a.set_xticks([1, 5, 10, 15, 20])
    ax_a.set_ylim(bottom=0.0)
    ax_a.set_title(L["a"], loc="left", fontsize=8)
    ax_a.legend(loc="center right", frameon=False, fontsize=7)

    contrasts = ["dc4.5", "dc20"]
    keys = (("mf6", "delta_qL_mf6_m_per_day", 2), ("6b", "delta_qL_columns_m_per_day", 0),
            ("6a", "delta_qL_6a_aquifers_m_per_day", 1))
    width = 0.26
    x = np.arange(len(contrasts))
    for j, (key, field, style) in enumerate(keys):
        values = []
        for c in contrasts:
            e = next(e for e in col if e["contrast"] == c and e["h_minus_H_m"] == COLUMN_DH)
            values.append(1000.0 * e[field])
            numbers[f"b|{c}|{key}_mm_per_day"] = 1000.0 * e[field]
            rows.append(["b", c, COLUMN_DH, key, 1000.0 * e[field], None, None, None, None])
        st = U.series_style(style)
        ax_b.bar(x + (j - 1) * width, values, width=width, color=st["color"], label=L[key],
                 edgecolor=U.TEXT2, linewidth=0.4, hatch=(None, "///", "..")[j])
    ax_b.set_xticks(x)
    ax_b.set_ylabel(L["yb"])
    ax_b.set_title(L["b"], loc="left", fontsize=8)
    ax_b.legend(loc="upper left", frameon=False, fontsize=7)
    ax_b.set_xticklabels([L[c] for c in contrasts])
    ax_b.set_ylim(0.0, 1.45 * max(numbers[f"b|dc20|{k}_mm_per_day"] for k, _, _ in keys))
    fig.tight_layout()
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t10d_density_6b{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    U.save_figure(fig, str(out), sources=[src_new, src_old, src_col],
              key_numbers={"density_effect": numbers}, script="experiments/f_t10d_density_6b.py")
    path = ROOT / "results/csv" / f"t10d_density_6b_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "case", "time_day_or_h_minus_H_m", "aquisalt_off_or_series", "aquisalt_columns_or_value",
                         "mf6_off", "mf6_buy_columns", "mf6_buy_faces", "mf6_buy_center"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
