"""Water-table-dependent potential evaporation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def evaporation_rate(
    head_m: FloatArray,
    surface_elevation_m: FloatArray,
    rate_m_per_day: float,
    critical_depth_m: float,
    exponent: float,
) -> FloatArray:
    """Compute actual evaporation depth rate using the specified three regimes."""
    depth = surface_elevation_m - head_m
    result = np.zeros_like(head_m, dtype=float)
    above_surface = depth < 0.0
    active = (depth >= 0.0) & (depth < critical_depth_m)
    result[above_surface] = rate_m_per_day
    result[active] = rate_m_per_day * np.power(
        1.0 - depth[active] / critical_depth_m, exponent
    )
    return result
