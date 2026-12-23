"""Discrete two-layer water balance accounting."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .grid import Grid


FloatArray = NDArray[np.float64]


def water_balance(
    old_h: FloatArray,
    old_H: FloatArray,
    new_h: FloatArray,
    new_H: FloatArray,
    Sy: FloatArray,
    S2: FloatArray,
    grid: Grid,
    dt_day: float,
    recharge_m_per_day: float,
    evaporation_m_per_day: FloatArray,
    total_well_rate_m3_per_day: float,
    boundary_inflow_m3_per_day: float,
    delta_h_m: FloatArray | None = None,
    delta_H_m: FloatArray | None = None,
    boundary_gross_m3_per_day: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Evaluate storage change minus integrated external water sources.

    ``boundary_gross_m3_per_day`` is ``(inflow, outflow)``, both non-negative,
    summed face by face (see :func:`boundary_gross_rates`). Without wells the
    relative residual is normalised by the gross water turnover of the step:
    recharge + evaporation + boundary inflow + boundary outflow
    + |delta V1| + |delta V2|. The former normaliser (absolute sum of the net
    external flows, at least 1 m3) is kept as ``relative_residual_legacy``.
    """
    head_change = new_h - old_h if delta_h_m is None else delta_h_m
    lower_head_change = new_H - old_H if delta_H_m is None else delta_H_m
    delta_v1 = float(np.sum(Sy * head_change * grid.area_m2))
    delta_v2 = float(np.sum(S2 * lower_head_change * grid.area_m2))
    recharge = float(recharge_m_per_day * np.sum(grid.area_m2) * dt_day)
    evaporation = float(np.sum(evaporation_m_per_day * grid.area_m2) * dt_day)
    wells = float(total_well_rate_m3_per_day * dt_day)
    boundary = float(boundary_inflow_m3_per_day * dt_day)
    residual = delta_v1 + delta_v2 - (recharge - evaporation - wells + boundary)
    has_extraction = wells > 0
    legacy_reference = wells if has_extraction else max(
        abs(recharge) + abs(evaporation) + abs(boundary), 1.0
    )
    if boundary_gross_m3_per_day is None:
        boundary_in = max(boundary, 0.0)
        boundary_out = max(-boundary, 0.0)
    else:
        boundary_in = float(boundary_gross_m3_per_day[0]) * dt_day
        boundary_out = float(boundary_gross_m3_per_day[1]) * dt_day
    gross_turnover = (
        abs(recharge) + abs(evaporation) + boundary_in + boundary_out
        + abs(delta_v1) + abs(delta_v2)
    )
    if has_extraction:
        reference = wells
        definition = "volume extracted by wells"
    elif gross_turnover > 0.0:
        reference = gross_turnover
        definition = (
            "gross water turnover of the step: recharge + evaporation + boundary inflow"
            " + boundary outflow + |dV1| + |dV2|"
        )
    else:
        reference = 1.0
        definition = "gross water turnover is zero, denominator 1 m3"
    relative_residual = float(abs(residual) / reference)
    return {
        "delta_V1_m3": delta_v1,
        "delta_V2_m3": delta_v2,
        "recharge_m3": recharge,
        "evaporation_m3": evaporation,
        "wells_extracted_m3": wells,
        "boundary_inflow_m3": boundary,
        "residual_m3": float(residual),
        "relative_residual": relative_residual,
        "relative_residual_to_well_extraction": (
            relative_residual if has_extraction else None
        ),
        "reference_volume_m3": float(reference),
        "reference_volume_definition": definition,
        "boundary_inflow_gross_m3": float(boundary_in),
        "boundary_outflow_gross_m3": float(boundary_out),
        "gross_turnover_m3": float(gross_turnover),
        "relative_residual_to_gross_turnover": (
            float(abs(residual) / gross_turnover) if gross_turnover > 0.0 else None
        ),
        "relative_residual_legacy": float(abs(residual) / legacy_reference),
        "reference_volume_legacy_m3": float(legacy_reference),
        "reference_volume_legacy_definition": (
            "volume extracted by wells" if has_extraction else "sum of absolute external flows, at least 1 m3"
        ),
    }


def boundary_gross_rates(
    heads: FloatArray,
    boundaries: dict[str, Any],
    grid: Grid,
    transmissivity: FloatArray,
) -> tuple[float, float]:
    """Gross boundary inflow and outflow (both >= 0) in m3/day, face by face.

    Uses the same conductances as :func:`boundary_rate`; the net value of
    :func:`boundary_rate` is not recomputed from these sums.
    """
    inflow = 0.0
    outflow = 0.0
    for side in ("west", "east", "south", "north"):
        rate = _side_face_rates(heads, boundaries[side], side, grid, transmissivity)
        if rate is None:
            continue
        inflow += float(np.sum(rate[rate > 0.0]))
        outflow += float(-np.sum(rate[rate < 0.0]))
    return inflow, outflow


def _side_face_rates(
    heads: FloatArray,
    boundary: dict[str, Any],
    side: str,
    grid: Grid,
    transmissivity: FloatArray,
) -> FloatArray | None:
    kind = boundary["type"]
    if kind == "no_flow":
        return None
    if side == "west":
        line = heads[:, 0]
        conductance = transmissivity[:, 0] * grid.dy_m / (grid.dx_m[0] / 2.0)
        length = grid.dy_m
    elif side == "east":
        line = heads[:, -1]
        conductance = transmissivity[:, -1] * grid.dy_m / (grid.dx_m[-1] / 2.0)
        length = grid.dy_m
    elif side == "south":
        line = heads[0, :]
        conductance = transmissivity[0, :] * grid.dx_m / (grid.dy_m[0] / 2.0)
        length = grid.dx_m
    else:
        line = heads[-1, :]
        conductance = transmissivity[-1, :] * grid.dx_m / (grid.dy_m[-1] / 2.0)
        length = grid.dx_m
    if kind == "dirichlet":
        external = np.asarray(boundary["head_m"], dtype=float)
        if external.ndim == 0:
            external = np.full(line.shape, float(external))
        return conductance * (external - line)
    if kind == "robin":
        chi = np.asarray(boundary["chi_m_per_day"], dtype=float)
        external = np.asarray(boundary["external_head_m"], dtype=float)
        if chi.ndim == 0:
            chi = np.full(line.shape, float(chi))
        if external.ndim == 0:
            external = np.full(line.shape, float(external))
        return chi * length * (external - line)
    raise ValueError(f"Unsupported boundary type: {kind}")


def boundary_rate(
    heads: FloatArray,
    boundaries: dict[str, Any],
    grid: Grid,
    transmissivity: FloatArray,
) -> float:
    """Net boundary inflow (positive into the model) in m3/day."""
    ny, nx = grid.shape
    total = 0.0
    for side in ("west", "east", "south", "north"):
        boundary = boundaries[side]
        kind = boundary["type"]
        if kind == "no_flow":
            continue
        if side == "west":
            line = heads[:, 0]
            conductance = transmissivity[:, 0] * grid.dy_m / (grid.dx_m[0] / 2.0)
            length = grid.dy_m
        elif side == "east":
            line = heads[:, -1]
            conductance = transmissivity[:, -1] * grid.dy_m / (grid.dx_m[-1] / 2.0)
            length = grid.dy_m
        elif side == "south":
            line = heads[0, :]
            conductance = transmissivity[0, :] * grid.dx_m / (grid.dy_m[0] / 2.0)
            length = grid.dx_m
        else:
            line = heads[-1, :]
            conductance = transmissivity[-1, :] * grid.dx_m / (grid.dy_m[-1] / 2.0)
            length = grid.dx_m
        if kind == "dirichlet":
            external = np.asarray(boundary["head_m"], dtype=float)
            if external.ndim == 0:
                external = np.full(line.shape, float(external))
            total += float(np.sum(conductance * (external - line)))
        elif kind == "robin":
            chi = np.asarray(boundary["chi_m_per_day"], dtype=float)
            external = np.asarray(boundary["external_head_m"], dtype=float)
            if chi.ndim == 0:
                chi = np.full(line.shape, float(chi))
            if external.ndim == 0:
                external = np.full(line.shape, float(external))
            total += float(np.sum(chi * length * (external - line)))
        else:
            raise ValueError(f"Unsupported boundary type: {kind}")
    return total
