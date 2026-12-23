"""Figure of t0_5a_crossing (drawn from results/json/t0_5a_crossing.json only).

a) c2 in the well cell, b) c2 at the observation cell (225 m east, 45 m north of the well),
against time (outputs every 30 days): T9 (c) window, T9 (d) heterogeneous K1 + window for the
10 seeds (thin lines), T7 K' x10; 1 g/l line and the interpolated crossing times (markers).

Usage: python -m experiments.f_t0_5a_crossing [--lang en] [--stem t0_5a_crossing_v10]
Output: results/figures/<stem>[_en].png and .pdf, results/csv/<stem>_fig[_en].csv
(<stem> = t0_5a_crossing: cell-centre window; t0_5a_crossing_v10: area-fraction window).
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
        "well": "$c_2$ in the well cell, g/l",
        "obs": "$c_2$ at the observation cell, g/l",
        "c": "T9 (c) window",
        "d": "T9 (d) heterogeneous $K_1$ + window, {n} seeds\n(one line per seed: ensemble spread)",
        "k": "T7 $K'$ ×10, no window",
        "limit": "1 g/l",
        "cross": "time of reaching 1 g/l",
    },
}

def series(run: dict, key: str, c2_initial: float) -> tuple[list[float], list[float]]:
    years = [0.0] + [r["time_day"] / 365.0 for r in run["rows"]]
    return years, [c2_initial] + [r[key] for r in run["rows"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the 0.5-0.6 figure from results/json/t0_5a_crossing.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    parser.add_argument("--stem", default="t0_5a_crossing", help="result JSON stem in results/json")
    args = parser.parse_args()
    L = LABELS[args.lang]
    with (JSON_DIR / f"{args.stem}.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    runs = data["runs"]
    settings = data["metadata"]["configuration"]
    limit = float(settings["c2_limit_g_per_l"])
    c2_initial = float(load(settings["t7_config"])["transport"]["initial"]["c2_g_per_l"])
    d_runs = [k for k, r in runs.items() if r["label"] == "d_heterogeneous_K1_and_window"]
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(165 * U.MM, 3.3))
    rows = []
    for ax, key, cross_key, ylabel, letter, ytop in (
            (axes[0], "c2_well_g_per_l", "well_outputs", L["well"], "a)", 1.4),
            (axes[1], "c2_observation_g_per_l", "observation_outputs", L["obs"], "b)", 4.0)):
        for n, name in enumerate(d_runs):
            years, c2 = series(runs[name], key, c2_initial)
            ax.plot(years, c2, color=U.GREY, ls="-", lw=0.5,
                    label=L["d"].format(n=len(d_runs)) if n == 0 else None)
            rows += [[letter[0], name, repr(y), repr(c)] for y, c in zip(years, c2)]
            t = runs[name]["crossing_day"][cross_key]
            if t is not None:
                ax.plot(t / 365.0, limit, ls="none", marker="o", ms=2.2, color=U.GREY)
        for k, (name, text) in enumerate((("t9_c_window_seed12345", L["c"]), ("t7_Kprime_x10", L["k"]))):
            st = U.series_style(k + 4)  # 4: blue, solid, inverted triangle; 5: vermilion, dash-dot pattern, P
            color, marker = st["color"], st["marker"]
            years, c2 = series(runs[name], key, c2_initial)
            n = max(1, len(years) // 6)
            ax.plot(years, c2, label=text, markevery=(k * n // 2, n), **st)
            rows += [[letter[0], name, repr(y), repr(c)] for y, c in zip(years, c2)]
            t = runs[name]["crossing_day"][cross_key]
            if t is not None:
                ax.plot(t / 365.0, limit, ls="none", marker=marker, ms=4, color=color, mec="white", mew=0.4)
        ax.axhline(limit, color=U.TEXT2, ls=":", lw=0.7)
        x_text, ha = (0.3, "left") if letter == "a)" else (19.7, "right")
        ax.text(x_text, limit, L["limit"], ha=ha, va="bottom", fontsize=7, color=U.TEXT2)
        ax.set_xlabel(L["x"])
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 20)
        data_max = max(max(r[key] for r in run["rows"]) for run in runs.values())
        assert data_max <= ytop, f"{key}: data maximum {data_max} above the axis limit {ytop}"
        ax.set_ylim(0, ytop)
        U.panel_letter(ax, letter)
    handles, texts = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="none", marker="o", ms=3, color=U.TEXT2))
    texts.append(L["cross"])
    fig.legend(handles, texts, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"{args.stem}{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    # ensemble spread of T9 (d) at the last output (min-max over the seeds), well and observation cell
    spread = {}
    for key in ("c2_well_g_per_l", "c2_observation_g_per_l"):
        last = [series(runs[k], key, c2_initial)[1][-1] for k in d_runs]
        spread[key] = {"min": min(last), "max": max(last),
                       "time_year": series(runs[d_runs[0]], key, c2_initial)[0][-1]}
    numbers = {"c2_limit_g_per_l": limit, "d_ensemble_spread_at_end": spread,
               "crossing_day": {name: run["crossing_day"] for name, run in runs.items()},
               "d_seeds": len(d_runs),
               "d_seeds_reaching_limit_at_well": sum(1 for k in d_runs if runs[k]["crossing_day"]["well_outputs"] is not None),
               "d_seeds_reaching_limit_at_observation": sum(
                   1 for k in d_runs if runs[k]["crossing_day"]["observation_outputs"] is not None)}
    U.save_figure(fig, str(out), sources=[JSON_DIR / f"{args.stem}.json"], key_numbers=numbers,
              script="experiments/f_t0_5a_crossing.py")
    path = ROOT / "results/csv" / f"{args.stem}_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "run", "time_year", "c2_g_per_l"])
        writer.writerows(rows)
        writer.writerow([])
        writer.writerow(["run", "crossing_well_day", "crossing_observation_day"])
        for name, run in runs.items():
            writer.writerow([name, run["crossing_day"]["well_outputs"], run["crossing_day"]["observation_outputs"]])
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
