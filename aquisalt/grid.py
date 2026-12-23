"""Finite-volume grid construction and cell/face geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def _widths(
    length: float, spacing: float | list[float] | dict[str, float], name: str
) -> FloatArray:
    if isinstance(spacing, list):
        widths = np.asarray(spacing, dtype=float)
        if widths.ndim != 1 or widths.size == 0 or np.any(widths <= 0):
            raise ValueError(f"{name} must contain positive cell widths")
        if not np.isclose(widths.sum(), length, rtol=0.0, atol=1e-10):
            raise ValueError(f"{name} widths must sum to the domain length")
        return widths
    if isinstance(spacing, dict):
        if spacing.get("type") != "symmetric_geometric":
            raise ValueError(f"{name} spacing type must be 'symmetric_geometric'")
        central_spacing = float(spacing["central_spacing_m"])
        central_width = float(spacing["central_width_m"])
        max_growth = float(spacing["max_growth_ratio"])
        if central_spacing <= 0 or central_width <= 0 or max_growth < 1:
            raise ValueError(f"{name} graded-spacing values must be positive")
        if max_growth > 1.2:
            raise ValueError(f"{name} max_growth_ratio cannot exceed 1.2")
        central_cells = int(np.ceil(central_width / central_spacing))
        if central_cells % 2 == 0:
            central_cells += 1
        outside_length = (length - central_cells * central_spacing) / 2.0
        if outside_length <= 0:
            raise ValueError(f"{name} domain must exceed the central uniform region")

        outside_cells = 1
        while (
            central_spacing
            * np.sum(max_growth ** np.arange(outside_cells, dtype=float))
            < outside_length
        ):
            outside_cells += 1
        if outside_cells * central_spacing > outside_length:
            raise ValueError(f"{name} cannot fit a symmetric graded grid")

        lower_ratio = 1.0
        upper_ratio = max_growth
        for _ in range(80):
            ratio = 0.5 * (lower_ratio + upper_ratio)
            total = central_spacing * float(
                np.sum(ratio ** np.arange(outside_cells, dtype=float))
            )
            if total < outside_length:
                lower_ratio = ratio
            else:
                upper_ratio = ratio
        outside = central_spacing * upper_ratio ** np.arange(
            outside_cells, dtype=float
        )
        widths = np.concatenate((outside[::-1], np.full(central_cells, central_spacing), outside))
        correction = length - float(widths.sum())
        widths[0] += correction / 2.0
        widths[-1] += correction / 2.0
        if np.any(widths <= 0):
            raise ValueError(f"{name} produced nonpositive cell widths")
        if not np.isclose(widths.sum(), length, rtol=0.0, atol=1e-8):
            raise ValueError(f"{name} widths do not sum to the domain length")
        return widths
    if spacing <= 0:
        raise ValueError(f"{name} must be positive")
    count = int(round(length / spacing))
    if count < 1 or not np.isclose(count * spacing, length, rtol=0.0, atol=1e-10):
        raise ValueError(f"Domain length must be divisible by {name}")
    return np.full(count, spacing, dtype=float)


@dataclass(frozen=True)
class Grid:
    """Rectangular cell-centred grid with possibly nonuniform spacing."""

    x_edges_m: FloatArray
    y_edges_m: FloatArray
    dx_m: FloatArray
    dy_m: FloatArray
    x_centres_m: FloatArray
    y_centres_m: FloatArray
    area_m2: FloatArray

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Grid":
        domain = config["domain"]
        dx = _widths(domain["length_x_m"], domain["dx_m"], "dx_m")
        dy = _widths(domain["length_y_m"], domain["dy_m"], "dy_m")
        x_edges = np.concatenate(([0.0], np.cumsum(dx)))
        y_edges = np.concatenate(([0.0], np.cumsum(dy)))
        return cls(
            x_edges_m=x_edges,
            y_edges_m=y_edges,
            dx_m=dx,
            dy_m=dy,
            x_centres_m=(x_edges[:-1] + x_edges[1:]) / 2.0,
            y_centres_m=(y_edges[:-1] + y_edges[1:]) / 2.0,
            area_m2=np.outer(dy, dx),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self.dy_m.size, self.dx_m.size

    @property
    def size(self) -> int:
        return int(self.dx_m.size * self.dy_m.size)

    def well_cell(self, x_m: float, y_m: float, tolerance: float = 1e-9) -> tuple[int, int]:
        """Cell containing a well; raises if the well lies on a cell face.

        A point whose distance to two cell centres differs by less than
        ``tolerance`` times the local cell size is taken as lying on the face."""
        j, i = self.nearest_cell(x_m, y_m)
        for centres, value, index, sizes, axis in (
            (self.x_centres_m, x_m, i, self.dx_m, "x"),
            (self.y_centres_m, y_m, j, self.dy_m, "y"),
        ):
            distance = np.abs(centres - value)
            for other in (index - 1, index + 1):
                if 0 <= other < centres.size and abs(distance[other] - distance[index]) <= tolerance * float(sizes[index]):
                    raise ValueError(
                        f"Well at ({x_m}, {y_m}) lies on a cell face in {axis} "
                        f"(between centres {centres[min(index, other)]} and {centres[max(index, other)]} m); "
                        "move the well or choose a grid that places it inside a cell"
                    )
        return j, i

    def nearest_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Return the nearest cell centre; ties select the lower index."""
        if not (self.x_edges_m[0] <= x_m <= self.x_edges_m[-1]):
            raise ValueError(f"Well x coordinate {x_m} lies outside the domain")
        if not (self.y_edges_m[0] <= y_m <= self.y_edges_m[-1]):
            raise ValueError(f"Well y coordinate {y_m} lies outside the domain")
        i = int(np.argmin(np.abs(self.x_centres_m - x_m)))
        j = int(np.argmin(np.abs(self.y_centres_m - y_m)))
        return j, i
