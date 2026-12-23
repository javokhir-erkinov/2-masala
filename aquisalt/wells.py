"""Cell-centred well sinks and injection sources."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .grid import Grid


FloatArray = NDArray[np.float64]


def well_rate_fields(config: dict[str, Any], grid: Grid) -> tuple[FloatArray, FloatArray, list[dict[str, Any]]]:
    """Return upper/lower extraction rates in m3/day and mapped well metadata."""
    upper = np.zeros(grid.shape, dtype=float)
    lower = np.zeros(grid.shape, dtype=float)
    mapped: list[dict[str, Any]] = []
    for well in config["forcing"].get("wells", []):
        layer = well["layer"]
        if layer not in ("upper", "lower"):
            raise ValueError(f"Unsupported well layer: {layer}")
        rate = float(well["rate_m3_per_day"])
        if not np.isfinite(rate):
            raise ValueError("Well rates must be finite")
        j, i = grid.well_cell(float(well["x_m"]), float(well["y_m"]))
        target = upper if layer == "upper" else lower
        target[j, i] += rate
        mapped.append(
            {
                "layer": layer,
                "x_m": float(well["x_m"]),
                "y_m": float(well["y_m"]),
                "row": j,
                "column": i,
                "offset_from_cell_centre_m": [
                    float(well["x_m"]) - float(grid.x_centres_m[i]),
                    float(well["y_m"]) - float(grid.y_centres_m[j]),
                ],
                "rate_m3_per_day": rate,
                "equivalent_radius_m": 0.2 * float(grid.dx_m[i]),
            }
        )
    return upper, lower, mapped
