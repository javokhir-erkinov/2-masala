"""Figure of T15c (drawn from results/json/t15c_density_effect.json only).

a) Median of |q_L,on - q_L,off| / |q_L,off| over the columns of each bin of the T15b ratio
   r = eps |c1 - c2| b' / |h - H| (density-off run), at the last output time of each case;
   a point is drawn at the geometric middle of its bin (bins with no column and the open
   last bin are left out); lines join computed points only.
b) Change of the cumulative salt leaving the aquitard downward at the last output time,
   (on - off) / off, %, per case.

Usage: python -m experiments.f_t15c_density_effect [--lang en]
Output: results/figures/t15c_density_effect[_en].png and .pdf, results/csv/t15c_density_effect_fig[_en].csv.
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

from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

NAMES = {
    "en": {"T5_M0_base": "base", "T7_Kprime_x10": "$K'\\times10$", "T7_Q2_2000": "$Q_2=2000$",
           "T8_cprime0_20_well": "$c'_0=20$, well", "T8_cprime0_20_nowell": "$c'_0=20$, no well",
           "T9_c_window": "window"},
}
LABELS = {
    "en": {"xa": "$r=\\varepsilon|c_1-c_2|b'/|h-H|$", "ya": "Median of $|\\Delta q_L|/|q_L|$",
           "xb": "Change of salt leaving downward, %"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T15c figure from results/json/t15c_density_effect.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L, N = LABELS[args.lang], NAMES[args.lang]
    source = JSON_DIR / "t15c_density_effect.json"
    with source.open(encoding="utf-8") as stream:
        data = json.load(stream)
    cases = data["cases"]
    U.apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(165 * U.MM, 3.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    rows = []
    numbers: dict[str, float] = {}
    labels = list(cases)
    for k, label in enumerate(labels):
        last = cases[label]["rows"][-1]
        xs, ys = [], []
        for b in last["r_bins"]:
            if b["columns"] == 0 or b["median_relative_qL_change"] is None or b["r_high"] > 1e100 or b["r_low"] <= 0:
                continue
            xs.append(math.sqrt(b["r_low"] * b["r_high"]))
            ys.append(b["median_relative_qL_change"])
            rows.append(["a", label, last["time_day"], b["r_low"], b["r_high"], b["columns"], b["median_relative_qL_change"]])
        if xs:
            ax_a.plot(xs, ys, label=N[label], **U.series_style(k))
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlabel(L["xa"])
    ax_a.set_ylabel(L["ya"])
    ax_a.legend(loc="best", frameon=False, fontsize=7)
    U.panel_letter(ax_a, "a)")
    rel = []
    for label in labels:
        d = cases[label]["rows"][-1]["cum_salt_down_kg"]
        value = 100.0 * d["on_minus_off"] / d["off"] if d["off"] else float("nan")
        rel.append(value)
        numbers[f"b|{label}"] = value
        rows.append(["b", label, cases[label]["rows"][-1]["time_day"], d["off"], d["on"], None, value])
    y = range(len(labels))
    ax_b.barh(list(y), rel, color=U.series_style(0)["color"], height=0.6)
    ax_b.set_yticks(list(y))
    ax_b.set_yticklabels([N[x] for x in labels], fontsize=7)
    ax_b.invert_yaxis()
    ax_b.axvline(0.0, color=U.TEXT2, lw=0.6)
    ax_b.set_xlabel(L["xb"])
    U.panel_letter(ax_b, "b)")
    fig.tight_layout()
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t15c_density_effect{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    U.save_figure(fig, str(out), sources=[source], key_numbers={"salt_down_change_percent": numbers},
              script="experiments/f_t15c_density_effect.py")
    path = ROOT / "results/csv" / f"t15c_density_effect_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "case", "time_day", "r_low_or_salt_off_kg", "r_high_or_salt_on_kg", "columns",
                         "median_relative_qL_change_or_percent"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
