"""Absolute salt balance of one coupled step (kg; g/l * m3 = kg)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def salt_balance(
    masses_old: dict[str, float],
    masses_new: dict[str, float],
    step: dict[str, Any],
    c1: FloatArray,
    c2: FloatArray,
    c_recharge: float,
    c_injection: float,
    c_boundary: dict[str, float],
    boundary_cells: dict[str, NDArray[np.int64]],
    area_m2: FloatArray | None = None,
    J_top: FloatArray | None = None,
    J_bottom: FloatArray | None = None,
) -> dict[str, Any]:
    """Return residual = dM1 + dM2 + dM' - tau (recharge salt - well salt + boundary salt).

    Well salt is the net extracted mass (extraction at the new cell concentration
    minus injection at c_Q). Boundary salt is the net inflow (inflow at the boundary
    concentration minus outflow at the new cell concentration). Evaporation removes
    water only, so it has no salt term.

    The relative residual is divided by the gross salt turnover of
    the step, all in kg: boundary inflow and outflow (summed face by face, each
    taken positive), recharge salt, well extraction and injection (each positive),
    tau * sum A |J+| and tau * sum A |J-| (when the interface fluxes are given) and
    |dM1| + |dM2| + |dM'|. If the turnover is zero the total salt mass is used.
    The former measure (well salt if positive, otherwise total mass) is kept as
    ``relative_residual_legacy``; the ratio to the total mass is also stored.
    """
    tau = float(step["dt_day"])
    fluxes = step["fluxes"]
    recharge = tau * float(np.sum(fluxes["recharge_m3_per_day"]) * c_recharge)
    wells_out = 0.0
    wells_extraction = 0.0
    wells_injection = 0.0
    boundary = 0.0
    boundary_in = 0.0
    boundary_out = 0.0
    for layer, values in (("upper", c1), ("lower", c2)):
        wells = fluxes[f"{layer}_well_m3_per_day"].ravel()
        extraction = tau * float(np.sum(np.maximum(wells, 0.0) * values))
        injection = tau * float(np.sum(np.maximum(-wells, 0.0)) * c_injection)
        wells_extraction += extraction
        wells_injection += injection
        wells_out += extraction - injection
        for side, cells in boundary_cells.items():
            flow = fluxes[f"{layer}_{side}_boundary_m3_per_day"]
            inflow = tau * float(np.sum(np.maximum(flow, 0.0)) * c_boundary[layer])
            outflow = tau * float(np.sum(np.maximum(-flow, 0.0) * values[cells]))
            boundary += inflow - outflow
            boundary_in += inflow
            boundary_out += outflow
    change = {key: masses_new[key] - masses_old[key] for key in masses_old}
    storage = change["upper_kg"] + change["lower_kg"] + change["aquitard_kg"]
    residual = storage - (recharge - wells_out + boundary)
    total = masses_new["upper_kg"] + masses_new["lower_kg"] + masses_new["aquitard_kg"]
    if wells_out > 0:
        legacy_reference, legacy_definition = wells_out, "salt mass extracted by wells (kg)"
    else:
        legacy_reference, legacy_definition = max(abs(total), 1e-300), "total salt mass in the system (kg)"
    interface_top = 0.0
    interface_bottom = 0.0
    if area_m2 is not None and J_top is not None and J_bottom is not None:
        area = np.asarray(area_m2, dtype=float).ravel()
        interface_top = tau * float(np.sum(area * np.abs(np.asarray(J_top).ravel())))
        interface_bottom = tau * float(np.sum(area * np.abs(np.asarray(J_bottom).ravel())))
    storage_gross = abs(change["upper_kg"]) + abs(change["lower_kg"]) + abs(change["aquitard_kg"])
    gross_turnover = (
        boundary_in
        + boundary_out
        + abs(recharge)
        + wells_extraction
        + wells_injection
        + interface_top
        + interface_bottom
        + storage_gross
    )
    if gross_turnover > 0.0:
        reference = gross_turnover
        definition = (
            "gross salt turnover of the step (kg): boundary inflow + outflow (face by face), "
            "recharge salt, salt extracted and injected by wells, tau*sum A|J+|, tau*sum A|J-|, "
            "|dM1|+|dM2|+|dM'|"
        )
    else:
        reference, definition = max(abs(total), 1e-300), "total salt mass in the system (kg)"
    return {
        "delta_M1_kg": change["upper_kg"],
        "delta_M2_kg": change["lower_kg"],
        "delta_Mprime_kg": change["aquitard_kg"],
        "recharge_salt_kg": recharge,
        "wells_extracted_salt_kg": wells_out,
        "boundary_inflow_salt_kg": boundary,
        "total_mass_kg": total,
        "residual_kg": float(residual),
        "boundary_inflow_gross_salt_kg": boundary_in,
        "boundary_outflow_gross_salt_kg": boundary_out,
        "wells_extraction_salt_kg": wells_extraction,
        "wells_injection_salt_kg": wells_injection,
        "interface_top_gross_salt_kg": interface_top,
        "interface_bottom_gross_salt_kg": interface_bottom,
        "storage_change_gross_kg": storage_gross,
        "gross_turnover_kg": float(gross_turnover),
        "relative_residual": float(abs(residual) / reference),
        "relative_residual_to_gross_turnover": (
            float(abs(residual) / gross_turnover) if gross_turnover > 0.0 else None
        ),
        "relative_residual_legacy": float(abs(residual) / legacy_reference),
        "relative_residual_to_total_mass": float(abs(residual) / max(abs(total), 1e-300)),
        "reference_kg": float(reference),
        "reference_definition": definition,
        "legacy_reference_kg": float(legacy_reference),
        "legacy_reference_definition": legacy_definition,
    }
