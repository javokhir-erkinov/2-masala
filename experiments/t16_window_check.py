"""T16 check: K' window area and well-cell K1 on each T16 level (no model run).

The T9 window is the set of cells whose centres lie inside the square (configs/t9_window.json,
window.cell_rule), so its area depends on the grid. The K1 field is the same continuous
realization (fixed seed) sampled at the cell centres. Output: results/json/t16_window_check.json.
With --config t16_gci_v10.json (window_config with the area-fraction rule) the window
area is sum(phi * cell area); the number of boundary cells (0 < phi < 1) is recorded per grid
(--json results/json/t16_window_check_v10.json).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, load, save
from ._scenario import build
from .t16_gci import level_config, window_spec
from .t9_window import uses_fraction, window_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="T16: window area per level.")
    parser.add_argument("--config", default="t16_gci.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t16_window_check.json")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    t9 = load(settings["scenario_config"])
    spec = window_spec(settings)
    fraction = uses_fraction(spec)
    case = next(c for c in t9["cases"] if c["label"] == settings["heterogeneous_case"]["label"])
    nominal = float(spec["size_m"][0]) * float(spec["size_m"][1])

    def geometry(grid: Grid, well: dict) -> dict:
        area_cells = np.outer(grid.dy_m, grid.dx_m)
        phi = window_weights(grid, well, spec)
        area = float((area_cells * phi).sum())
        j, i = grid.well_cell(well["x_m"], well["y_m"])
        out = {"window_area_m2": area, "window_area_over_nominal": area / nominal,
               "well_cell_size_m": float(grid.dx_m[i]),
               "well_at_cell_centre": bool(np.isclose(grid.x_centres_m[i], well["x_m"])
                                           and np.isclose(grid.y_centres_m[j], well["y_m"]))}
        if fraction:
            boundary = (phi > 0) & (phi < 1)
            out.update({"window_cells_full": int((phi >= 1).sum()), "window_cells_boundary": int(boundary.sum()),
                        "boundary_cells_area_m2": float(area_cells[boundary].sum()),
                        "boundary_cells_window_part_m2": float((area_cells * phi)[boundary].sum())})
        else:
            out["window_cells"] = int((phi > 0).sum())
        return out

    levels = {}
    for lv in settings["levels"]:
        cfg = level_config(settings, lv, case, [1.0])
        grid = Grid.from_config(cfg)
        well = cfg["forcing"]["wells"][0]
        j, i = grid.well_cell(well["x_m"], well["y_m"])
        levels[lv["label"]] = {**geometry(grid, well),
                               "well_cell_K1_m_per_day": float(np.asarray(cfg["fields"]["K1_m_per_day"])[j, i])}
        print(lv["label"], levels[lv["label"]])
    own = build(t9)
    t9_grid = geometry(Grid.from_config(own), own["forcing"]["wells"][0])
    print("T9 own grid", t9_grid)
    areas = [v["window_area_m2"] for v in [*levels.values(), t9_grid]]
    save(args.json, {"description": "T16: K' window area and well-cell K1 per level (geometry only)",
                     "window": spec, "nominal_area_m2": nominal, "levels": levels,
                     "t9_own_grid": t9_grid,
                     "area_max_minus_min_m2": max(areas) - min(areas),
                     "area_equal_on_all_grids": bool(np.allclose(areas, nominal, rtol=0, atol=1e-6))}, settings, started)


if __name__ == "__main__":
    main()
