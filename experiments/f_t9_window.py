"""Figure of T9: c2 maps at 1, 5 and 20 years for cases (c) and (d), +-500 m around the well; cases (a) and (b)
are not drawn (c2 practically unchanged, their map maxima are written to the _source.json for the caption) (drawn from results/json/t9_window.json and t9_window_maps.npz only).

Usage: python -m experiments.f_t9_window [--lang en] [--stem t9_window_v10] [--article]
Output: results/figures/<stem>[_en].png and .pdf, results/csv/<stem>_fig[_en].csv
(<stem> = t9_window: cell-centre window; t9_window_v10: area-fraction window).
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
from matplotlib.patches import Rectangle  # noqa: E402

from ._article import save_article_figure  # noqa: E402
from ._common import JSON_DIR, ROOT, load  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

# Display window around the well (presentation only, not a model parameter). The script checks that the
# plume (c2 above the initial value by more than PLUME_CONTRAST_G_PER_L) lies inside it.
FIGURE_HALF_WIDTH_M = 500.0
PLUME_CONTRAST_G_PER_L = 0.01
SHOWN_CASES = ("c_window", "d_heterogeneous_K1_and_window")

LABELS = {
    "en": {
        "cases": {"c_window": "Aquitard window",
                  "d_heterogeneous_K1_and_window": "Heterogeneous\n$K_1$ and window"},
        "t": "{v} yr", "x": "$x-x_w$, m", "y": "$y-y_w$, m", "cb": "$c_2$, g/l",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T9 c2 maps.")
    parser.add_argument("--lang", choices=("en",), default="en")
    parser.add_argument("--stem", default="t9_window", help="result JSON stem (t9_window or t9_window_v10)")
    parser.add_argument("--article", action="store_true", help="write only the article copy of the figure")
    args = parser.parse_args()
    L = LABELS[args.lang]
    with (JSON_DIR / f"{args.stem}.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    settings = load(data["metadata"]["configuration"]["name"] + ".json")
    maps = np.load(JSON_DIR / f"{args.stem}_maps.npz")
    times = [float(t) for t in settings["map_times_day"]]
    window = settings["window"]
    cases = list(data["runs"].keys())
    vmin = float(settings["transport"]["initial"]["c2_g_per_l"])
    numbers: dict[str, object] = {"c2_initial_g_per_l": vmin, "map_times_day": times,
                                  "figure_half_width_m": FIGURE_HALF_WIDTH_M}
    # cases not drawn: c2 practically unchanged; their maximum over the whole map goes to the caption
    for case in cases:
        for t in times:
            numbers[f"{case}|{t:g}|c2_map_max_g_per_l"] = float(np.max(maps[f"{case}|{t}|c2_map_g_per_l"]))
    shown = [c for c in cases if c in SHOWN_CASES]
    vmax = max(float(np.max(maps[f"{c}|{t}|c2_map_g_per_l"])) for c in shown for t in times)
    U.apply_style()
    fig, axes = plt.subplots(len(shown), len(times), figsize=(165 * U.MM, 2.0 * len(shown) + 0.3), sharex=True,
                             sharey=True)
    rows = []
    mesh = None
    for r, case in enumerate(shown):
        run = data["runs"][case]
        numbers[f"{case}|window_area_m2"] = run["window_area_m2"]
        numbers[f"{case}|window_share_of_salt_down"] = run["window_share_of_salt_down"]
        j, i = run["well_cell"]
        x = np.asarray(run["x_centres_m"]) - run["x_centres_m"][i]
        y = np.asarray(run["y_centres_m"]) - run["y_centres_m"][j]
        cx, cy = np.abs(x) <= FIGURE_HALF_WIDTH_M, np.abs(y) <= FIGURE_HALF_WIDTH_M
        for c, t in enumerate(times):
            ax = axes[r, c]
            full = maps[f"{case}|{t}|c2_map_g_per_l"]
            plume = full > vmin + PLUME_CONTRAST_G_PER_L
            if plume.any():
                jj, ii = np.where(plume)
                assert np.all(np.abs(x[ii]) < FIGURE_HALF_WIDTH_M) and np.all(np.abs(y[jj]) < FIGURE_HALF_WIDTH_M), \
                    "plume reaches the edge of the display window"
                numbers[f"{case}|{t:g}|plume_x_range_m"] = [float(x[ii].min()), float(x[ii].max())]
                numbers[f"{case}|{t:g}|plume_y_range_m"] = [float(y[jj].min()), float(y[jj].max())]
            numbers[f"{case}|{t:g}|c2_well_g_per_l"] = float(full[j, i])
            field = full[np.ix_(cy, cx)]
            mesh = ax.pcolormesh(x[cx], y[cy], field, shading="nearest", cmap=U.CMAP_SEQ, vmin=vmin, vmax=vmax,
                                 rasterized=True)
            ax.plot(0, 0, ls="none", marker="+", ms=6, mew=1.0, color=U.OKABE_ITO[5])
            ox, oy = window["centre_offset_from_well_m"]
            sx, sy = window["size_m"]
            ax.add_patch(Rectangle((ox - sx / 2, oy - sy / 2), sx, sy, fill=False, ec=U.OKABE_ITO[5], lw=0.8, ls="--"))
            ax.set_aspect("equal")
            ax.set_xlim(-FIGURE_HALF_WIDTH_M, FIGURE_HALF_WIDTH_M)
            ax.set_ylim(-FIGURE_HALF_WIDTH_M, FIGURE_HALF_WIDTH_M)
            ax.set_xticks([-500, 0, 500])
            ax.set_yticks([-500, 0, 500])
            ax.set_title(L["t"].format(v=f"{t / 365.0:g}"), fontsize=8)
            if c == 0:
                ax.set_ylabel(L["cases"][case] + "\n" + L["y"], fontsize=7.5)
            if r == len(shown) - 1:
                ax.set_xlabel(L["x"])
            U.panel_letter(ax, "abcdef"[r * len(times) + c] + ")")
            for yy, row in zip(y[cy], field):
                for xx, v in zip(x[cx], row):
                    rows.append([case, repr(t), repr(float(xx)), repr(float(yy)), repr(float(v))])
    bar = fig.colorbar(mesh, ax=axes, shrink=0.8, label=L["cb"])
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"{args.stem}{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.article:
        save_article_figure(fig, "fig08_window", args.lang, [JSON_DIR / f"{args.stem}.json", JSON_DIR / f"{args.stem}_maps.npz"], numbers,
                            f"experiments/f_t9_window.py --stem {args.stem} --article")
        return
    U.save_figure(fig, str(out), sources=[JSON_DIR / f"{args.stem}.json", JSON_DIR / f"{args.stem}_maps.npz"],
              key_numbers=numbers, script="experiments/f_t9_window.py")
    path = ROOT / "results/csv" / f"{args.stem}_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "time_day", "x_minus_well_m", "y_minus_well_m", "c2_g_per_l"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
