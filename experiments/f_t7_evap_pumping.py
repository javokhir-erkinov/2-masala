"""Figure of T7 (drawn from results/json/t7_evap_pumping.json only).

a) c2 in the well cell against time for Q2 = 0, 500, 1000, 2000 m3/day and K' x0.1, x10;
b) central mean c1 against time for E0 = 0.5, 1, 1.5, 3, 6 mm/day (E0 = 0 is outside the model scope,
   h > zs, and is not drawn);
c) central mean c1 against time for zs - h0 = 1, 2, 4 m.

Usage: python -m experiments.f_t7_evap_pumping [--lang en]
Output: results/figures/t7_evap_pumping[_en].png and .pdf, results/csv/t7_evap_pumping_fig[_en].csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ._common import JSON_DIR, ROOT, load  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

LABELS = {
    "en": {
        "x": "Time $t$, years",
        "c2": "$c_2$ in the well cell, g/l",
        "c1": "Central mean $\\bar c_1$, g/l",
        "limit": "1 g/l (approximate limit)",
        "Q": "$Q_2$={v} m³/day",
        "K": "$K'$ ×{v}",
        "E": "$E_0$={v} mm/day",
        "z": "$z_s-h_0$={v} m",
        "base": " (base)",
        "group": "$Q_2$ = 0, 500, 1000 (base) m³/day\nand $K'$ ×0.1: one line",
    },
}

PANEL_A = [("Q2_0", "Q", "0"), ("Q2_500", "Q", "500"), ("base", "Q", "1000"), ("Q2_2000", "Q", "2000"),
           ("Kprime_x0.1", "K", "0.1"), ("Kprime_x10", "K", "10")]
# Panel a) variants that coincide at figure resolution (drawn as one line, the base run); the script checks
# that their difference from the base run stays below FLAT_GROUP_DISPLAY_LIMIT_G_PER_L (1 % of the 0.5 g/l y range).
FLAT_GROUP = ("Q2_0", "Q2_500", "base", "Kprime_x0.1")
FLAT_GROUP_DISPLAY_LIMIT_G_PER_L = 0.005
PANEL_B = [("E0_0.5", "E", "0.5"), ("E0_1", "E", "1"), ("E0_1.5", "E", "1.5"), ("base", "E", "3"),
           ("E0_6", "E", "6")]
PANEL_C = [("zs_minus_h0_1", "z", "1"), ("base", "z", "2"), ("zs_minus_h0_4", "z", "4")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T7 figure from results/json/t7_evap_pumping.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]
    with (JSON_DIR / "t7_evap_pumping.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    runs = data["runs"]
    initial = load(data["metadata"]["configuration"]["name"] + ".json")["transport"]["initial"]
    dec = "."
    U.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(166 * U.MM, 4.0))
    rows = []
    a_series: dict[str, tuple[list[float], list[float]]] = {}
    numbers: dict[str, object] = {"c2_initial_g_per_l": initial["c2_g_per_l"], "c1_initial_g_per_l": initial["c1_g_per_l"],
                                  "c2_limit_g_per_l": data["c2_limit_g_per_l"]}
    ax = axes[0]
    for label, kind, value in PANEL_A:
        series = runs[label]["series"]
        years = [0.0] + [t / 365.0 for t in series["time_day"]]
        c2 = [initial["c2_g_per_l"]] + list(series["c2_well_g_per_l"])
        a_series[label] = (years, c2)
        rows += [["a", label, repr(y), repr(c)] for y, c in zip(years, c2)]
    # the variants of FLAT_GROUP give the same curve at figure resolution: drawn as one line (the base run);
    # their largest difference from the base run is computed here and given in the caption
    by, bc = a_series["base"]
    base_at = dict(zip(by, bc))
    spread = 0.0
    for label in FLAT_GROUP:
        ys, cs = a_series[label]
        spread = max(spread, max(abs(c - base_at[y]) for y, c in zip(ys, cs) if y in base_at))
    assert spread < FLAT_GROUP_DISPLAY_LIMIT_G_PER_L, "flat group no longer coincides at figure resolution"
    numbers["a|flat_group_max_abs_difference_from_base_g_per_l"] = spread
    drawn = [("base", L["group"])] + [(lab, L[kind].format(v=value.replace(".", dec)))
                                      for lab, kind, value in PANEL_A if lab not in FLAT_GROUP]
    for k, (label, text) in enumerate(drawn):
        years, c2 = a_series[label]
        # dense daily series: markers only at every n-th point, shifted per series
        n = max(1, len(years) // 6)
        ax.plot(years, c2, label=text, markevery=(k * n // len(drawn), n), **U.series_style(k))
    ax.axhline(data["c2_limit_g_per_l"], color=U.GREY, ls=":", lw=0.8, label=L["limit"])
    panels = [(axes[0], "a)")]
    for ax, panel, letter in ((axes[1], PANEL_B, "b)"), (axes[2], PANEL_C, "c)")):
        for k, (label, kind, value) in enumerate(panel):
            outputs = runs[label]["outputs"]
            years = [0.0] + [o["time_day"] / 365.0 for o in outputs]
            c1 = [initial["c1_g_per_l"]] + [o["c1_central_mean_g_per_l"] for o in outputs]
            text = L[kind].format(v=value.replace(".", dec)) + (L["base"] if label == "base" else "")
            ax.plot(years, c1, label=text, **U.series_style(k))
            numbers[f"{letter[0]}|{label}|c1_central_mean_at_end_g_per_l"] = c1[-1]
            numbers[f"{letter[0]}|{label}|c1_central_mean_min_g_per_l"] = min(c1)
            numbers[f"{letter[0]}|{label}|time_of_min_year"] = years[c1.index(min(c1))]
            rows += [[letter[0], label, repr(y), repr(c)] for y, c in zip(years, c1)]
        panels.append((ax, letter))
    for ax, letter in panels:
        ax.set_xlabel(L["x"])
        ax.set_ylabel(L["c2"] if letter == "a)" else L["c1"])
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2 if letter == "b)" else 1, frameon=False,
                  fontsize=7, handlelength=2.6, columnspacing=0.8, handletextpad=0.4)
        U.panel_letter(ax, letter)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t7_evap_pumping{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    # panel a): the curves that stay at the initial value, largest deviation over 20 years (from the JSON)
    c0 = initial["c2_g_per_l"]
    for label, (years, c2) in a_series.items():
        numbers[f"a|{label}|c2_well_at_end_g_per_l"] = c2[-1]
        numbers[f"a|{label}|max_abs_c2_minus_initial_g_per_l"] = max(abs(c - c0) for c in c2)
        above = [y for y, c in zip(years, c2) if c >= data["c2_limit_g_per_l"]]
        numbers[f"a|{label}|first_time_c2_ge_limit_year"] = above[0] if above else None
    flat = list(FLAT_GROUP)
    numbers["a|flat_group"] = flat
    numbers["a|flat_group_max_abs_c2_minus_initial_g_per_l"] = max(
        numbers[f"a|{lab}|max_abs_c2_minus_initial_g_per_l"] for lab in flat)
    U.save_figure(fig, str(out), sources=[JSON_DIR / "t7_evap_pumping.json"], key_numbers=numbers,
              script="experiments/f_t7_evap_pumping.py")
    path = ROOT / "results/csv" / f"t7_evap_pumping_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "variant", "time_year", "value_g_per_l"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
