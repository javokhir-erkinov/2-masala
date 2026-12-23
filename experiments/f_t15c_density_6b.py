"""Figure of t15c_density_6b (drawn from JSON only).

a) 6b aquifer-column expression (results/json/t15c_density_6b.json): median of
   |q_L,on - q_L,off| / |q_L,off| over the columns of each bin of the T15b ratio
   r = eps |c1 - c2| b' / |h - H| (density-off run), at the last output time of each case;
   a point at the geometric middle of its bin (bins with no column and the open last bin
   left out); lines join computed points only.
b) Change of the cumulative salt leaving the aquitard downward at the last output time,
   (on - off) / off, %, per case: 6a expression (results/json/t15c_density_effect.json)
   and 6b expression side by side.

Usage: python -m experiments.f_t15c_density_6b [--lang en]
Output: results/figures/t15c_density_6b[_en].png and .pdf, results/csv/t15c_density_6b_fig[_en].csv.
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
import numpy as np  # noqa: E402

from ._common import JSON_DIR, ROOT  # noqa: E402
from .f_t15c_density_effect import NAMES  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

LABELS = {
    "en": {"xa": "$r=\\varepsilon|c_1-c_2|b'/|h-H|$", "ya": "Median of $|\\Delta q_L|/|q_L|$ (6b)",
           "xb": "Change of salt leaving downward, %", "6a": "6a", "6b": "6b"},
}


def salt_change(case: dict) -> float:
    d = case["rows"][-1]["cum_salt_down_kg"]
    return 100.0 * d["on_minus_off"] / d["off"] if d["off"] else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw figure 4 (6b) from the T15c JSON files.")
    parser.add_argument("--lang", choices=("en",), default="en")
    args = parser.parse_args()
    L, N = LABELS[args.lang], NAMES[args.lang]
    src_new = JSON_DIR / "t15c_density_6b.json"
    src_old = JSON_DIR / "t15c_density_effect.json"
    new = json.loads(src_new.read_text(encoding="utf-8"))["cases"]
    old = json.loads(src_old.read_text(encoding="utf-8"))["cases"]
    U.apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(165 * U.MM, 3.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    rows: list[list] = []
    numbers: dict[str, float] = {}
    labels = list(new)
    assert labels == list(old)
    for k, label in enumerate(labels):
        last = new[label]["rows"][-1]
        xs, ys = [], []
        for b in last["r_bins"]:
            if b["columns"] == 0 or b["median_relative_qL_change"] is None or b["r_high"] > 1e100 or b["r_low"] <= 0:
                continue
            xs.append(math.sqrt(b["r_low"] * b["r_high"]))
            ys.append(b["median_relative_qL_change"])
            rows.append(["a", label, last["time_day"], b["r_low"], b["r_high"], b["columns"], b["median_relative_qL_change"]])
            numbers[f"a|{label}|r={b['r_low']:g}-{b['r_high']:g}"] = b["median_relative_qL_change"]
        if xs:
            ax_a.plot(xs, ys, label=N[label], **U.series_style(k))
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlabel(L["xa"])
    ax_a.set_ylabel(L["ya"])
    ax_a.legend(loc="best", frameon=False, fontsize=7)
    U.panel_letter(ax_a, "a)")
    y = np.arange(len(labels))
    h = 0.38
    for j, (key, cases, style, hatch) in enumerate((("6a", old, 1, "///"), ("6b", new, 0, None))):
        values = [salt_change(cases[label]) for label in labels]
        for label, v in zip(labels, values):
            numbers[f"b|{key}|{label}"] = v
            d = cases[label]["rows"][-1]["cum_salt_down_kg"]
            rows.append(["b", f"{label}|{key}", cases[label]["rows"][-1]["time_day"], d["off"], d["on"], None, v])
        ax_b.barh(y + (j - 0.5) * h, values, height=h, color=U.series_style(style)["color"], label=L[key],
                  edgecolor=U.TEXT2, linewidth=0.4, hatch=hatch)
    ax_b.set_yticks(list(y))
    ax_b.set_yticklabels([N[x] for x in labels], fontsize=7)
    ax_b.invert_yaxis()
    ax_b.axvline(0.0, color=U.TEXT2, lw=0.6)
    ax_b.set_xlabel(L["xb"])
    ax_b.legend(loc="best", frameon=False, fontsize=7)
    U.panel_letter(ax_b, "b)")
    fig.tight_layout()
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t15c_density_6b{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    U.save_figure(fig, str(out), sources=[src_new, src_old], key_numbers={"t15c_6b": numbers},
              script="experiments/f_t15c_density_6b.py")
    path = ROOT / "results/csv" / f"t15c_density_6b_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "case", "time_day", "r_low_or_salt_off_kg", "r_high_or_salt_on_kg", "columns",
                         "median_relative_qL_change_or_percent"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
