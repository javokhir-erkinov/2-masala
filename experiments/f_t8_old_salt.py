"""Figure of T8 (drawn from results/json/t8_old_salt.json only).

a) aquitard salt mass / initial aquitard salt against time;
b) c2 in the well cell against time; c'_0 = 0.5, 5, 20 g/l, well on (solid) and off (dashed).

Usage: python -m experiments.f_t8_old_salt [--lang en] [--article]
Output: results/figures/t8_old_salt[_en].png and .pdf, results/csv/t8_old_salt_fig[_en].csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ._article import save_article_figure  # noqa: E402
from ._common import JSON_DIR, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

LABELS = {
    "en": {"x": "Time $t$, years", "frac": "$M'/M'_0$, aquitard salt mass", "c2": "$c_2$ in the well cell, g/l",
           "c0": "$c'_0$={v} g/l", "on": "well on", "off": "well off"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the T8 figure from results/json/t8_old_salt.json.")
    parser.add_argument("--lang", choices=("en",), default="en")
    parser.add_argument("--article", action="store_true", help="write only the article copy of the figure")
    args = parser.parse_args()
    L = LABELS[args.lang]
    with (JSON_DIR / "t8_old_salt.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    runs = data["runs"]
    levels = sorted({r["cprime0_g_per_l"] for r in runs.values()})
    level_index = {c: k for k, c in enumerate(levels)}
    dec = "."
    U.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(165 * U.MM, 3.4))
    rows = []
    fractions: dict[tuple[float, bool], dict[float, float]] = {}
    for label, run in runs.items():
        c0 = run["cprime0_g_per_l"]
        st = U.series_style((0, 1, 4)[level_index[c0]])  # colour and marker of the c'0 level (black, orange, blue: well apart)
        st.update(ls="-" if run["well_on"] else "--", mfc=st["color"] if run["well_on"] else "white")
        text = L["c0"].format(v=f"{c0:g}".replace(".", dec)) + ", " + (L["on"] if run["well_on"] else L["off"])
        s = run["series"]
        years = [t / 365.0 for t in s["time_day"]]
        fraction = [m / run["initial_aquitard_mass_kg"] for m in s["aquitard_mass_kg"]]
        n = max(1, len(years) // 6)
        every = (level_index[c0] * n // 3 + (0 if run["well_on"] else n // 2), n)
        axes[0].plot(years, fraction, label=text, markevery=every, **st)
        fractions[(c0, bool(run["well_on"]))] = dict(zip(s["time_day"], fraction))
        fractions[(c0, bool(run["well_on"]), "c2")] = dict(zip(s["time_day"], s["c2_well_g_per_l"]))
        axes[1].plot(years, s["c2_well_g_per_l"], label=text, markevery=every, **st)
        rows += [[label, repr(y), repr(f), repr(c)] for y, f, c in zip(years, fraction, s["c2_well_g_per_l"])]
    for ax, key, letter in zip(axes, ("frac", "c2"), ("a)", "b)")):
        ax.set_xlabel(L["x"])
        ax.set_ylabel(L[key])
        ax.set_xlim(0, 50)
        U.panel_letter(ax, letter)
    handles, texts = axes[1].get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t8_old_salt{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    # well on/off difference of M'/M'_0 and c2 at common output days (from the JSON)
    numbers: dict[str, object] = {}
    for c0 in levels:
        on, off = fractions[(c0, True)], fractions[(c0, False)]
        common = sorted(set(on) & set(off))
        diff = [abs(on[t] - off[t]) for t in common]
        numbers[f"cprime0_{c0:g}|max_abs_frac_on_minus_off"] = max(diff)
        numbers[f"cprime0_{c0:g}|frac_on_at_end"] = on[common[-1]]
        numbers[f"cprime0_{c0:g}|frac_off_at_end"] = off[common[-1]]
        con, coff = fractions[(c0, True, "c2")], fractions[(c0, False, "c2")]
        numbers[f"cprime0_{c0:g}|c2_on_at_end_g_per_l"] = con[common[-1]]
        numbers[f"cprime0_{c0:g}|c2_off_at_end_g_per_l"] = coff[common[-1]]
        numbers["end_time_year"] = common[-1] / 365.0
    if args.article:
        save_article_figure(fig, "fig07_old_salt", args.lang, [JSON_DIR / "t8_old_salt.json"], numbers, "experiments/f_t8_old_salt.py --article")
        return
    U.save_figure(fig, str(out), sources=[JSON_DIR / "t8_old_salt.json"], key_numbers=numbers,
              script="experiments/f_t8_old_salt.py")
    path = ROOT / "results/csv" / f"t8_old_salt_fig{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "time_year", "aquitard_salt_over_initial", "c2_well_g_per_l"])
        writer.writerows(rows)
    print(f"written {out} and {path}")


if __name__ == "__main__":
    main()
