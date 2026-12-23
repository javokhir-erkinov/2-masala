"""Richardson extrapolation and GCI of the T9 (d) window share on T16 L1-L3 (no model run).

Reads results/json/t16_gci_v10.json (heterogeneous_two_grids/window_per_level/<L>) and applies the
Celik et al. (2008) procedure of experiments/t16_gci.py (gci) to:
- window_share_of_salt_down (sum phi J- / sum J-, area-fraction window),
- salt_down_full_cells_share and salt_down_full_cells_share + salt_down_boundary_cells_share
  (lower and upper bounds of the window share on each grid).
The T9 own-grid values (results/json/t9_window_v10.json) are compared with the extrapolated value.
Output: results/json/t16_window_gci.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ._common import JSON_DIR, load, save
from .t16_gci import gci


def main() -> None:
    parser = argparse.ArgumentParser(description="T16 window share: Richardson extrapolation and GCI.")
    parser.add_argument("--config", default="t16_gci_v10.json")
    parser.add_argument("--source", type=Path, default=JSON_DIR / "t16_gci_v10.json")
    parser.add_argument("--t9", type=Path, default=JSON_DIR / "t9_window_v10.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t16_window_gci.json")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    data = json.loads(args.source.read_text(encoding="utf-8"))
    w = data["heterogeneous_two_grids"]["window_per_level"]
    h = [data["cell_size_at_well_m"][lv] for lv in ("L3", "L2", "L1")]
    fs = float(settings["Fs"])
    quantities = {
        "window_share_of_salt_down": [w[lv]["window_share_of_salt_down"] for lv in ("L3", "L2", "L1")],
        "lower_bound_full_cells_share": [w[lv]["salt_down_full_cells_share"] for lv in ("L3", "L2", "L1")],
        "upper_bound_full_plus_boundary_cells_share": [w[lv]["salt_down_full_cells_share"]
                                                       + w[lv]["salt_down_boundary_cells_share"]
                                                       for lv in ("L3", "L2", "L1")],
    }
    out = {name: gci(phi, h, fs) for name, phi in quantities.items()}
    main_q = out["window_share_of_salt_down"]
    if "phi_extrapolated" in main_q:
        ext = main_q["phi_extrapolated"]
        band = main_q["GCI_fine_percent"] / 100.0 * abs(main_q["phi"][0])
        out["article_value"] = {"extrapolated": ext, "GCI_fine_absolute": band,
                                "note": "extrapolated value +- GCI_fine (absolute = GCI_fine_percent/100 * |phi_L3|)"}
    t9 = json.loads(args.t9.read_text(encoding="utf-8"))["runs"]
    out["t9_own_grid"] = {c: {"window_share_of_salt_down": t9[c]["window_share_of_salt_down"],
                              "minus_extrapolated": (t9[c]["window_share_of_salt_down"] - out["article_value"]["extrapolated"])
                              if "article_value" in out and c.startswith("d_") else None}
                          for c in t9}
    for name, res in out.items():
        print(name, res)
    save(args.json, {"description": "T9 (d) window share on T16 L1-L3: Richardson extrapolation and GCI (Celik et al. 2008)",
                     "h_m": h, "Fs": fs, "results": out,
                     "notes": ["phi ordered fine (L3), medium (L2), coarse (L1)",
                               "the extrapolation is for T9 (d) (heterogeneous K1 + window) on the T16 grids; T9 (c) was not run on L1-L3",
                               "the T9 own grid (45 m central cells) is not one of the T16 levels"]},
         settings, started)


if __name__ == "__main__":
    main()
