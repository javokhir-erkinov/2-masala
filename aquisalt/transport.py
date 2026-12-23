"""Implicit finite-volume solute transport in the two aquifers with a condensed aquitard.

Unknowns are the depth-averaged concentrations c1 (upper aquifer) and c2 (lower
aquifer) of every cell, in g/l (= kg/m3). For each cell of area A, with water
contents W1 = Sy (h - z1) and W2 = n2 b2 + S2 (H - H_r), the backward-Euler step is

    A (W^{n+1} c^{n+1} - W^n c^n) / tau + sum_faces (advective + dispersive flux)
        = sources - sinks,

using the discrete water flows of the same water step (``FlowModel._transport_fluxes``).
Advection is implicit upwind (default) or upwind plus a van Leer TVD correction
applied as a deferred correction (comparison only). Dispersion uses the face-normal
diagonal tensor entry (default); the full tensor adds the mixed-derivative terms.
The aquitard columns are condensed so that J+ and J- enter as 2x2 blocks per cell.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu

from .aquitard_column import (
    AQUITARD_SCHEMES,
    Condensation,
    ColumnOperator,
    column_operator,
    condense,
    interface_fluxes,
    refine_profiles,
    required_sublayers,
)
from .grid import Grid
from .params import field
from .salt_balance import salt_balance


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Numerical controls (not physical parameters).
TVD_TOLERANCE = 1e-13
LINEAR_TOLERANCE = 1e-13
MAX_REFINEMENTS = 20

# Aquitard scheme and sublayer rule.
DEFAULT_AQUITARD_SCHEME = "exponential"
M_RULES = ("auto", "peclet_only")
M_RULE_TIME_COEFFICIENT = 3.2  # confirmed against the Laplace reference (experiments/m_rule_laplace.py)
M_RULE_TIME_SCHEMES = ("exponential", "samarskii")


def initial_sublayer_rule(
    minimum: int,
    rule: str,
    scheme: str,
    t_min_day: float,
    bprime: FloatArray,
    dprime_star: FloatArray,
) -> dict[str, Any]:
    """Initial M = max(M_min, ceil(3.2 / sqrt(t_min / t_d))), t_d = b'^2 / D'_z.

    D'_z = (alpha'_z |qL| + n' D'*) / n' >= D'*, so t_d is evaluated with D'* (qL = 0),
    the largest value, and taken as the maximum over all columns. The Peclet term
    ceil(max Pe' / 4) is applied at every step (``TransportModel.advance``). The time
    term is used only with ``M_rule = "auto"`` and the exponential or samarskii scheme
    (it is not valid for upwind)."""
    record: dict[str, Any] = {
        "rule": rule,
        "scheme": scheme,
        "M_min": int(minimum),
        "t_min_report_days": float(t_min_day),
        "time_coefficient": M_RULE_TIME_COEFFICIENT,
        "t_d_definition": "t_d = max over columns of b'^2 / D'*, D'* = Dprime_star (D'_z at qL = 0)",
    }
    usable = (dprime_star > 0) & (bprime > 0)
    time_term = None
    t_d = None
    if np.any(usable):
        t_d = float(np.max(bprime[usable] ** 2 / dprime_star[usable]))
        time_term = int(math.ceil(M_RULE_TIME_COEFFICIENT / math.sqrt(t_min_day / t_d)))
    record["t_d_day"] = t_d
    record["M_time_term"] = time_term
    apply_time = rule == "auto" and scheme in M_RULE_TIME_SCHEMES and time_term is not None
    record["time_term_applied"] = bool(apply_time)
    if rule == "auto" and scheme not in M_RULE_TIME_SCHEMES:
        record["note"] = "time term not applied: the rule is not valid for the upwind scheme"
    elif rule == "auto" and time_term is None:
        record["note"] = "time term not applied: D'* = 0 in every column"
    record["M_initial"] = max(int(minimum), time_term) if apply_time else int(minimum)
    return record


def concentration_field(value: Any, grid: Grid, name: str) -> FloatArray:
    """Scalar, full array, or {"type": "split_x", "x_m", "west", "east"} field."""
    if isinstance(value, dict):
        if value.get("type") != "split_x":
            raise ValueError(f"{name}: unsupported field type {value.get('type')!r}")
        west = grid.x_centres_m[None, :] < float(value["x_m"])
        result = np.where(west, float(value["west"]), float(value["east"]))
        return np.broadcast_to(result, grid.shape).astype(float)
    return field(value, grid.shape, name, minimum=0.0)


@dataclass(frozen=True)
class Faces:
    """Interior faces of one layer, flattened: flow from ``first`` to ``second``."""

    first: IntArray
    second: IntArray
    beyond_first: IntArray  # neighbour of ``first`` away from ``second`` (-1: none)
    beyond_second: IntArray  # neighbour of ``second`` away from ``first`` (-1: none)
    length_m: FloatArray  # face length
    distance_m: FloatArray  # centre-to-centre distance
    axis: IntArray  # 0: x-face, 1: y-face


def _faces(grid: Grid) -> Faces:
    ny, nx = grid.shape
    index = np.arange(grid.size, dtype=np.int64).reshape(ny, nx)
    first_x, second_x = index[:, :-1].ravel(), index[:, 1:].ravel()
    pad_x = np.full((ny, 1), -1, dtype=np.int64)
    beyond_first_x = np.concatenate((pad_x, index[:, :-2]), axis=1).ravel() if nx > 1 else first_x
    beyond_second_x = np.concatenate((index[:, 2:], pad_x), axis=1).ravel() if nx > 1 else first_x
    length_x = np.repeat(grid.dy_m, max(nx - 1, 0))
    distance_x = np.tile(0.5 * (grid.dx_m[:-1] + grid.dx_m[1:]), ny)
    first_y, second_y = index[:-1, :].ravel(), index[1:, :].ravel()
    pad_y = np.full((1, nx), -1, dtype=np.int64)
    beyond_first_y = np.concatenate((pad_y, index[:-2, :]), axis=0).ravel() if ny > 1 else first_y
    beyond_second_y = np.concatenate((index[2:, :], pad_y), axis=0).ravel() if ny > 1 else first_y
    length_y = np.tile(grid.dx_m, max(ny - 1, 0))
    distance_y = np.repeat(0.5 * (grid.dy_m[:-1] + grid.dy_m[1:]), nx)
    return Faces(
        first=np.concatenate((first_x, first_y)),
        second=np.concatenate((second_x, second_y)),
        beyond_first=np.concatenate((beyond_first_x, beyond_first_y)),
        beyond_second=np.concatenate((beyond_second_x, beyond_second_y)),
        length_m=np.concatenate((length_x, length_y)),
        distance_m=np.concatenate((distance_x, distance_y)),
        axis=np.concatenate(
            (np.zeros(first_x.size, dtype=np.int64), np.ones(first_y.size, dtype=np.int64))
        ),
    )


def _boundary_cells(grid: Grid) -> dict[str, IntArray]:
    ny, nx = grid.shape
    index = np.arange(grid.size, dtype=np.int64).reshape(ny, nx)
    return {
        "west": index[:, 0],
        "east": index[:, -1],
        "south": index[0, :],
        "north": index[-1, :],
    }


class TransportModel:
    """Salt transport driven by the discrete water flows of a ``FlowModel``."""

    def __init__(self, config: dict[str, Any], grid: Grid, logger: logging.Logger | None = None) -> None:
        if "transport" not in config:
            raise ValueError("Missing configuration section: transport")
        self.config = config
        self.grid = grid
        shape = grid.shape
        settings = config["transport"]
        values = settings["fields"]
        water = config["fields"]

        def positive(name: str) -> FloatArray:
            result = field(values[name], shape, f"transport.fields.{name}", minimum=0.0)
            if np.any(result <= 0):
                raise ValueError(f"transport.fields.{name} must be positive")
            return result

        def nonnegative(name: str) -> FloatArray:
            return field(values[name], shape, f"transport.fields.{name}", minimum=0.0)

        self.n = {"upper": positive("n1"), "lower": positive("n2")}
        self.b2 = positive("b2_m")
        self.nprime = positive("nprime")
        self.alpha_L = {"upper": nonnegative("alpha_L1_m"), "lower": nonnegative("alpha_L2_m")}
        self.alpha_T = {"upper": nonnegative("alpha_T1_m"), "lower": nonnegative("alpha_T2_m")}
        self.dstar = {
            "upper": nonnegative("Dstar1_m2_per_day"),
            "lower": nonnegative("Dstar2_m2_per_day"),
        }
        self.alpha_z = nonnegative("alphaprime_z_m")
        self.dprime_star = nonnegative("Dprime_star_m2_per_day")
        self.H_reference = field(values["H_reference_m"], shape, "transport.fields.H_reference_m")
        self.Sy = field(water["Sy"], shape, "Sy", 0.0)
        self.S2 = field(water["S2"], shape, "S2", 0.0)
        self.z1 = field(water["z1_m"], shape, "z1_m")
        self.bprime = field(water["bprime_m"], shape, "bprime_m", 0.0)
        self.c_R = float(settings["recharge_concentration_g_per_l"])
        self.c_boundary = {
            layer: float(settings["boundary_inflow_concentration_g_per_l"][layer])
            for layer in ("upper", "lower")
        }
        self.c_Q = float(settings["injection_concentration_g_per_l"])
        for name, value in (("recharge", self.c_R), ("injection", self.c_Q), *self.c_boundary.items()):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Concentration {name} must be finite and nonnegative")
        self.advection = settings.get("advection", "upwind")
        if self.advection not in ("upwind", "tvd_van_leer"):
            raise ValueError("transport.advection must be 'upwind' or 'tvd_van_leer'")
        self.tensor = settings.get("dispersion_tensor", "diagonal")
        if self.tensor not in ("diagonal", "full"):
            raise ValueError("transport.dispersion_tensor must be 'diagonal' or 'full'")
        self.tvd_max_iterations = int(settings.get("tvd_max_iterations", 50))
        self.logger = logger
        self.aquitard_scheme = settings.get("aquitard_scheme", DEFAULT_AQUITARD_SCHEME)
        if self.aquitard_scheme not in AQUITARD_SCHEMES:
            raise ValueError(f"transport.aquitard_scheme must be one of {AQUITARD_SCHEMES}")
        if self.aquitard_scheme == "upwind":
            message = (
                "transport.aquitard_scheme = 'upwind' is a comparison scheme only "
                "(first order in M; the time term of the M rule is not valid for it)"
            )
            warnings.warn(message, stacklevel=2)
            if logger is not None:
                logger.warning(message)
        # Test-only switch: drop S2 (H - H_r) from W2 to show why it is required.
        self.lower_storage_consistent = bool(settings.get("lower_storage_consistent", True))
        aquitard = settings["aquitard"]
        self.minimum_sublayers = int(aquitard["M_min"])
        if self.minimum_sublayers < 1:
            raise ValueError("transport.aquitard.M_min must be at least 1")
        self.M_rule = aquitard.get("M_rule", "auto")
        if self.M_rule not in M_RULES:
            raise ValueError(f"transport.aquitard.M_rule must be one of {M_RULES}")
        output_days = [float(t) for t in config["time"]["output_days"]]
        self.t_min_report = float(settings.get("t_min_report_days", output_days[0]))
        if not np.isfinite(self.t_min_report) or self.t_min_report <= 0:
            raise ValueError("transport.t_min_report_days must be positive")
        self.rule = initial_sublayer_rule(
            self.minimum_sublayers,
            self.M_rule,
            self.aquitard_scheme,
            self.t_min_report,
            self.bprime.ravel(),
            self.dprime_star.ravel(),
        )
        self.sublayers = self.rule["M_initial"]
        self.max_peclet = 0.0
        self.max_peclet_term = 0
        if logger is not None:
            logger.info("aquitard M rule: %s", self.rule)
        initial = settings["initial"]
        self.c1 = concentration_field(initial["c1_g_per_l"], grid, "c1")
        self.c2 = concentration_field(initial["c2_g_per_l"], grid, "c2")
        cprime = initial["cprime_g_per_l"]
        if cprime == "linear_between_layers":
            fraction = (np.arange(self.sublayers) + 0.5) / self.sublayers
            self.cprime = (
                self.c1.ravel()[:, None] * (1.0 - fraction)[None, :]
                + self.c2.ravel()[:, None] * fraction[None, :]
            )
        else:
            values_c = concentration_field(cprime, grid, "cprime").ravel()
            self.cprime = np.repeat(values_c[:, None], self.sublayers, axis=1)
        self.faces = _faces(grid)
        self.boundary_cells = _boundary_cells(grid)
        self.area = grid.area_m2.ravel()

    def sublayer_report(self) -> dict[str, Any]:
        """M actually used and the term of the rule that determined it."""
        terms = {"M_min": self.minimum_sublayers, "peclet": self.max_peclet_term}
        if self.rule["time_term_applied"]:
            terms["time"] = int(self.rule["M_time_term"])
        largest = max(terms.values())
        report = dict(self.rule)
        report.update(
            {
                "M_peclet_term_max": int(self.max_peclet_term),
                "max_peclet_prime": float(self.max_peclet),
                "M_used": int(self.sublayers),
                "determined_by": [name for name, value in terms.items() if value == largest],
                "note_multiple": "when the Peclet term raises M during the run, M becomes a multiple "
                "of the current value (sublayers are split, mass and bounds preserved)",
            }
        )
        return report

    # ------------------------------------------------------------------ storage
    def water_content(self, h: FloatArray, H: FloatArray) -> tuple[FloatArray, FloatArray]:
        """W1 = Sy (h - z1), W2 = n2 b2 + S2 (H - H_r) (m of water per unit area)."""
        upper = self.Sy * (h - self.z1)
        lower = self.n["lower"] * self.b2
        if self.lower_storage_consistent:
            lower = lower + self.S2 * (H - self.H_reference)
        return upper, lower

    def masses(self, h: FloatArray, H: FloatArray) -> dict[str, float]:
        """Salt masses (kg) of the two aquifers and of the aquitard."""
        w1, w2 = self.water_content(h, H)
        delta = (self.bprime.ravel() / self.sublayers)[:, None]
        return {
            "upper_kg": float(np.sum(self.area * w1.ravel() * self.c1.ravel())),
            "lower_kg": float(np.sum(self.area * w2.ravel() * self.c2.ravel())),
            "aquitard_kg": float(
                np.sum(self.area * np.sum(self.nprime.ravel()[:, None] * delta * self.cprime, axis=1))
            ),
        }

    # --------------------------------------------------------------- face data
    def _layer_face_flows(self, fluxes: dict[str, FloatArray], layer: str) -> FloatArray:
        east = fluxes[f"{layer}_east_face_m3_per_day"].ravel()
        north = fluxes[f"{layer}_north_face_m3_per_day"].ravel()
        return np.concatenate((east, north))

    def _velocities(
        self,
        layer: str,
        flows: FloatArray,
        boundary: dict[str, FloatArray],
        thickness: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Face-normal and face-tangential pore velocities (m/day) of interior faces."""
        grid = self.grid
        faces = self.faces
        porosity = self.n[layer].ravel()
        b = thickness.ravel()
        face_n = 0.5 * (porosity[faces.first] + porosity[faces.second])
        face_b = 0.5 * (b[faces.first] + b[faces.second])
        normal = flows / (face_n * face_b * faces.length_m)
        # Cell-centre velocity components: mean of the two opposite face velocities.
        size = grid.size
        dx = np.tile(grid.dx_m, grid.shape[0])
        dy = np.repeat(grid.dy_m, grid.shape[1])
        cell_nb = porosity * b
        sums = {0: np.zeros(size), 1: np.zeros(size)}
        for axis in (0, 1):
            mask = faces.axis == axis
            np.add.at(sums[axis], faces.first[mask], normal[mask])
            np.add.at(sums[axis], faces.second[mask], normal[mask])
        cells = self.boundary_cells
        sums[0][cells["west"]] += boundary["west"] / (cell_nb[cells["west"]] * dy[cells["west"]])
        sums[0][cells["east"]] -= boundary["east"] / (cell_nb[cells["east"]] * dy[cells["east"]])
        sums[1][cells["south"]] += boundary["south"] / (cell_nb[cells["south"]] * dx[cells["south"]])
        sums[1][cells["north"]] -= boundary["north"] / (cell_nb[cells["north"]] * dx[cells["north"]])
        centre = {axis: 0.5 * sums[axis] for axis in (0, 1)}
        tangential = np.where(
            faces.axis == 0,
            0.5 * (centre[1][faces.first] + centre[1][faces.second]),
            0.5 * (centre[0][faces.first] + centre[0][faces.second]),
        )
        return normal, tangential

    def _dispersion(
        self, layer: str, normal: FloatArray, tangential: FloatArray, thickness: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Face coefficients n b D_nn and n b D_nt (m3/day per unit gradient length)."""
        faces = self.faces
        speed = np.hypot(normal, tangential)
        alpha_l = self.alpha_L[layer].ravel()
        alpha_t = self.alpha_T[layer].ravel()
        dstar = self.dstar[layer].ravel()
        face_l = 0.5 * (alpha_l[faces.first] + alpha_l[faces.second])
        face_t = 0.5 * (alpha_t[faces.first] + alpha_t[faces.second])
        face_d = 0.5 * (dstar[faces.first] + dstar[faces.second])
        safe = np.where(speed > 0, speed, 1.0)
        d_nn = face_t * speed + np.where(speed > 0, (face_l - face_t) * normal**2 / safe, 0.0) + face_d
        d_nt = np.where(speed > 0, (face_l - face_t) * normal * tangential / safe, 0.0)
        porosity = self.n[layer].ravel()
        b = thickness.ravel()
        nb = 0.5 * (porosity[faces.first] + porosity[faces.second]) * 0.5 * (
            b[faces.first] + b[faces.second]
        )
        conductance = nb * d_nn * faces.length_m / faces.distance_m
        cross = nb * d_nt * faces.length_m
        return conductance, cross, d_nn

    def _gradient_operators(self) -> tuple[csr_matrix, csr_matrix]:
        """Cell-centred d/dx and d/dy (central inside, one-sided at the edges)."""
        grid = self.grid
        ny, nx = grid.shape
        index = np.arange(grid.size).reshape(ny, nx)
        operators = []
        for axis, centres, count in ((1, grid.x_centres_m, nx), (0, grid.y_centres_m, ny)):
            rows: list[int] = []
            cols: list[int] = []
            data: list[float] = []
            if count > 1:
                for position in range(count):
                    low = max(position - 1, 0)
                    high = min(position + 1, count - 1)
                    span = centres[high] - centres[low]
                    if axis == 1:
                        cells, lows, highs = index[:, position], index[:, low], index[:, high]
                    else:
                        cells, lows, highs = index[position, :], index[low, :], index[high, :]
                    rows.extend(cells.tolist() * 2)
                    cols.extend(highs.tolist() + lows.tolist())
                    data.extend([1.0 / span] * cells.size + [-1.0 / span] * cells.size)
            operators.append(
                coo_matrix((data, (rows, cols)), shape=(grid.size, grid.size)).tocsr()
            )
        return operators[0], operators[1]

    # ------------------------------------------------------------- assembly
    def assemble(
        self, step: dict[str, Any], condensation: Condensation
    ) -> tuple[csr_matrix, FloatArray, dict[str, Any]]:
        """Assemble the condensed 2n x 2n horizon system of one step."""
        grid = self.grid
        size = grid.size
        dt = float(step["dt_day"])
        fluxes = step["fluxes"]
        area = self.area
        w1_old, w2_old = self.water_content(step["old_h"], step["old_H"])
        w1_new, w2_new = self.water_content(step["h"], step["H"])
        thickness = {"upper": step["h"] - self.z1, "lower": self.b2}
        rows: list[FloatArray] = []
        cols: list[FloatArray] = []
        data: list[FloatArray] = []
        rhs = np.zeros(2 * size)
        details: dict[str, Any] = {"layers": {}}

        def add(r: FloatArray, c: FloatArray, v: FloatArray) -> None:
            rows.append(np.asarray(r, dtype=np.int64))
            cols.append(np.asarray(c, dtype=np.int64))
            data.append(np.asarray(v, dtype=float))

        storage_new = {"upper": area * w1_new.ravel() / dt, "lower": area * w2_new.ravel() / dt}
        storage_old = {"upper": area * w1_old.ravel() / dt, "lower": area * w2_old.ravel() / dt}
        previous = {"upper": self.c1.ravel(), "lower": self.c2.ravel()}
        cells = np.arange(size, dtype=np.int64)
        gradient_x, gradient_y = (None, None)
        if self.tensor == "full":
            gradient_x, gradient_y = self._gradient_operators()
        faces = self.faces
        for layer, offset in (("upper", 0), ("lower", size)):
            add(cells + offset, cells + offset, storage_new[layer])
            rhs[offset : offset + size] += storage_old[layer] * previous[layer]
            flows = self._layer_face_flows(fluxes, layer)
            boundary = {
                side: fluxes[f"{layer}_{side}_boundary_m3_per_day"]
                for side in ("west", "east", "south", "north")
            }
            # Upwind advection.
            positive = np.maximum(flows, 0.0)
            negative = np.maximum(-flows, 0.0)
            first = faces.first + offset
            second = faces.second + offset
            add(first, first, positive)
            add(second, first, -positive)
            add(second, second, negative)
            add(first, second, -negative)
            # Boundary advection: inflow carries the boundary concentration.
            for side, flow in boundary.items():
                index = self.boundary_cells[side] + offset
                np.add.at(rhs, index, np.maximum(flow, 0.0) * self.c_boundary[layer])
                add(index, index, np.maximum(-flow, 0.0))
            # Wells: extraction removes the cell concentration, injection adds c_Q.
            wells = fluxes[f"{layer}_well_m3_per_day"].ravel()
            add(cells + offset, cells + offset, np.maximum(wells, 0.0))
            rhs[offset : offset + size] += np.maximum(-wells, 0.0) * self.c_Q
            if layer == "upper":
                rhs[:size] += fluxes["recharge_m3_per_day"].ravel() * self.c_R
            # Dispersion.
            normal, tangential = self._velocities(layer, flows, boundary, thickness[layer])
            conductance, cross, d_nn = self._dispersion(layer, normal, tangential, thickness[layer])
            add(first, first, conductance)
            add(second, second, conductance)
            add(first, second, -conductance)
            add(second, first, -conductance)
            if self.tensor == "full":
                # Mixed-derivative flux from ``first`` to ``second``:
                # -n b D_nt (dc/dt)_face * length, (dc/dt)_face = mean of the two cells.
                tangent_gradient = []
                for axis in (0, 1):
                    operator = gradient_y if axis == 0 else gradient_x
                    mask = faces.axis == axis
                    selection = coo_matrix(
                        (
                            np.full(2 * int(mask.sum()), 0.5),
                            (
                                np.concatenate((np.flatnonzero(mask),) * 2),
                                np.concatenate((faces.first[mask], faces.second[mask])),
                            ),
                        ),
                        shape=(faces.first.size, size),
                    ).tocsr()
                    tangent_gradient.append(selection @ operator)
                face_gradient = (tangent_gradient[0] + tangent_gradient[1]).tocoo()
                weight = -cross[face_gradient.row] * face_gradient.data
                add(faces.first[face_gradient.row] + offset, face_gradient.col + offset, weight)
                add(faces.second[face_gradient.row] + offset, face_gradient.col + offset, -weight)
            details["layers"][layer] = {
                "max_pore_velocity_m_per_day": float(np.max(np.hypot(normal, tangential), initial=0.0)),
                "max_D_nn_m2_per_day": float(np.max(d_nn, initial=0.0)),
            }
        # Aquitard exchange: +A J+ in the upper row, -A J- in the lower row.
        add(cells, cells, area * condensation.top_c1)
        add(cells, cells + size, area * condensation.top_c2)
        rhs[:size] -= area * condensation.top_constant
        add(cells + size, cells, -area * condensation.bottom_c1)
        add(cells + size, cells + size, -area * condensation.bottom_c2)
        rhs[size:] += area * condensation.bottom_constant
        matrix = coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(2 * size, 2 * size),
        ).tocsr()
        matrix.sum_duplicates()
        return matrix, rhs, details

    def _tvd_correction(self, step: dict[str, Any], c1: FloatArray, c2: FloatArray) -> FloatArray:
        """Explicit van Leer high-order flux correction (deferred), conservative."""
        size = self.grid.size
        faces = self.faces
        correction = np.zeros(2 * size)
        for layer, offset, values in (("upper", 0, c1), ("lower", size, c2)):
            flows = self._layer_face_flows(step["fluxes"], layer)
            forward = flows >= 0
            upwind = np.where(forward, faces.first, faces.second)
            downwind = np.where(forward, faces.second, faces.first)
            far = np.where(forward, faces.beyond_first, faces.beyond_second)
            c_up = values[upwind]
            c_down = values[downwind]
            c_far = np.where(far >= 0, values[np.maximum(far, 0)], c_up)
            jump = c_down - c_up
            safe = np.where(jump != 0, jump, 1.0)
            ratio = np.where(jump != 0, (c_up - c_far) / safe, 0.0)
            limiter = (ratio + np.abs(ratio)) / (1.0 + np.abs(ratio))
            flux = np.abs(flows) * 0.5 * limiter * jump
            np.add.at(correction, upwind + offset, -flux)
            np.add.at(correction, downwind + offset, flux)
        return correction

    # ----------------------------------------------------------------- step
    def advance(self, step: dict[str, Any], return_system: bool = False) -> dict[str, Any]:
        """Advance c1, c2 and c' over one water step using that step's flows."""
        grid = self.grid
        size = grid.size
        qL = step["fluxes"]["qL_m_per_day"].ravel()
        required, peclet = required_sublayers(
            qL,
            self.nprime.ravel(),
            self.bprime.ravel(),
            self.alpha_z.ravel(),
            self.dprime_star.ravel(),
            self.minimum_sublayers,
        )
        self.max_peclet = max(self.max_peclet, peclet)
        self.max_peclet_term = max(self.max_peclet_term, int(math.ceil(peclet / 4.0)))
        refined = False
        if required > self.sublayers:
            factor = -(-required // self.sublayers)
            new_count = self.sublayers * factor
            self.cprime = refine_profiles(self.cprime, new_count)
            if self.logger is not None:
                self.logger.info(
                    "aquitard sublayers %d -> %d (max Pe'=%.6g, t=%.12g day)",
                    self.sublayers,
                    new_count,
                    peclet,
                    step["time_day"],
                )
            self.sublayers = new_count
            refined = True
        old_h, old_H = step["old_h"], step["old_H"]
        masses_old = self.masses(old_h, old_H)
        c1_old, c2_old, cprime_old = self.c1.copy(), self.c2.copy(), self.cprime.copy()
        operator = column_operator(
            qL,
            self.nprime.ravel(),
            self.bprime.ravel(),
            self.alpha_z.ravel(),
            self.dprime_star.ravel(),
            self.sublayers,
            float(step["dt_day"]),
            scheme=self.aquitard_scheme,
        )
        condensation = condense(operator, self.cprime)
        matrix, rhs, details = self.assemble(step, condensation)
        factor_lu = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A")
        solution = self._refined_solve(factor_lu, matrix, rhs)
        tvd_iterations = 0
        if self.advection == "tvd_van_leer":
            for tvd_iterations in range(1, self.tvd_max_iterations + 1):
                correction = self._tvd_correction(step, solution[:size], solution[size:])
                updated = self._refined_solve(factor_lu, matrix, rhs + correction)
                change = float(np.max(np.abs(updated - solution)))
                solution = updated
                if change <= TVD_TOLERANCE * max(1.0, float(np.max(np.abs(solution)))):
                    break
        relative_residual = float(
            np.linalg.norm(matrix @ solution - rhs) / max(np.linalg.norm(rhs), 1e-300)
        )
        c1 = solution[:size]
        c2 = solution[size:]
        cprime = (
            condensation.a * c1[:, None] + condensation.b * c2[:, None] + condensation.g
        )
        top, bottom = interface_fluxes(operator, c1, c2, cprime)
        self.c1 = c1.reshape(grid.shape).copy()
        self.c2 = c2.reshape(grid.shape).copy()
        self.cprime = cprime
        masses_new = self.masses(step["h"], step["H"])
        balance = salt_balance(
            masses_old,
            masses_new,
            step,
            c1,
            c2,
            self.c_R,
            self.c_Q,
            self.c_boundary,
            self.boundary_cells,
            area_m2=grid.area_m2,
            J_top=top,
            J_bottom=bottom,
        )
        everything_old = np.concatenate((c1_old.ravel(), c2_old.ravel(), cprime_old.ravel()))
        everything_new = np.concatenate((c1, c2, cprime.ravel()))
        result: dict[str, Any] = {
            "time_day": float(step["time_day"]),
            "dt_day": float(step["dt_day"]),
            "sublayers": int(self.sublayers),
            "sublayers_refined": refined,
            "max_peclet_prime": float(peclet),
            "tvd_iterations": int(tvd_iterations),
            "relative_linear_residual": relative_residual,
            "min_concentration_g_per_l": float(np.min(everything_new)),
            "max_concentration_g_per_l": float(np.max(everything_new)),
            "previous_min_g_per_l": float(np.min(everything_old)),
            "previous_max_g_per_l": float(np.max(everything_old)),
            "J_top_g_per_m2_day": top,
            "J_bottom_g_per_m2_day": bottom,
            "salt_balance": balance,
            "details": details,
        }
        if return_system:
            result["system"] = {
                "matrix": matrix,
                "rhs": rhs,
                "condensation": condensation,
                "operator": operator,
                "cprime_old": cprime_old,
                "c1_old": c1_old,
                "c2_old": c2_old,
            }
        return result

    @staticmethod
    def _refined_solve(factor, matrix: csr_matrix, rhs: FloatArray) -> FloatArray:
        solution = np.asarray(factor.solve(rhs), dtype=float)
        scale = max(float(np.linalg.norm(rhs)), 1e-300)
        previous = float("inf")
        for _ in range(MAX_REFINEMENTS):
            residual = rhs - matrix @ solution
            relative = float(np.linalg.norm(residual)) / scale
            if relative <= LINEAR_TOLERANCE * 1e-2 or relative > 0.5 * previous:
                break
            previous = relative
            solution = solution + np.asarray(factor.solve(residual), dtype=float)
        return solution


def assemble_full_system(
    model: TransportModel, step: dict[str, Any], operator: ColumnOperator, cprime_old: FloatArray
) -> tuple[csr_matrix, FloatArray]:
    """Uncondensed system with unknowns [c1, c2, c'] (T13 reference).

    The horizon rows are those of ``TransportModel.assemble`` without the
    condensed aquitard terms; J+ = F0 c1 - B0 c'_1 and J- = FM c'_M - BM c2 are
    written with the column node unknowns, and every node row is multiplied by A.
    """
    size = model.grid.size
    count = cprime_old.shape[1]
    zero = Condensation(
        a=np.zeros_like(cprime_old),
        b=np.zeros_like(cprime_old),
        g=np.zeros_like(cprime_old),
        top_c1=np.zeros(size),
        top_c2=np.zeros(size),
        top_constant=np.zeros(size),
        bottom_c1=np.zeros(size),
        bottom_c2=np.zeros(size),
        bottom_constant=np.zeros(size),
    )
    horizon, horizon_rhs, _ = model.assemble(step, zero)
    area = model.area
    cells = np.arange(size)
    node = 2 * size + cells[:, None] * count + np.arange(count)[None, :]
    rows = [horizon.tocoo().row]
    cols = [horizon.tocoo().col]
    data = [horizon.tocoo().data]

    def add(r, c, v) -> None:
        rows.append(np.asarray(r).ravel())
        cols.append(np.asarray(c).ravel())
        data.append(np.asarray(v, dtype=float).ravel())

    add(cells, cells, area * operator.top_forward)
    add(cells, node[:, 0], -area * operator.top_backward)
    add(cells + size, node[:, -1], -area * operator.bottom_forward)
    add(cells + size, cells + size, area * operator.bottom_backward)
    add(node, node, area[:, None] * operator.diagonal)
    if count > 1:
        add(node[:, 1:], node[:, :-1], area[:, None] * operator.lower[:, 1:])
        add(node[:, :-1], node[:, 1:], area[:, None] * operator.upper[:, :-1])
    add(node[:, 0], cells, -area * operator.top_forward)
    add(node[:, -1], cells + size, -area * operator.bottom_backward)
    total = 2 * size + size * count
    matrix = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(total, total)
    ).tocsr()
    rhs = np.concatenate(
        (horizon_rhs, (area[:, None] * operator.storage[:, None] * cprime_old).ravel())
    )
    return matrix, rhs


def m_matrix_report(matrix: csr_matrix) -> dict[str, Any]:
    """Direct M-matrix checks: positive diagonal, nonpositive off-diagonal, dominance."""
    matrix = csr_matrix(matrix)
    diagonal = matrix.diagonal()
    off = matrix - diags(diagonal)
    off = off.tocoo()
    positive_off = off.data > 0
    absolute = abs(off).tocsr()
    row_off = np.asarray(absolute.sum(axis=1)).ravel()
    column_off = np.asarray(absolute.sum(axis=0)).ravel()
    row_margin = (diagonal - row_off) / np.where(diagonal != 0, np.abs(diagonal), 1.0)
    column_margin = (diagonal - column_off) / np.where(diagonal != 0, np.abs(diagonal), 1.0)
    return {
        "min_diagonal": float(np.min(diagonal)),
        "positive_off_diagonal_count": int(np.count_nonzero(positive_off)),
        "max_off_diagonal": float(np.max(off.data, initial=-np.inf)),
        "min_row_dominance_margin": float(np.min(row_margin)),
        "min_column_dominance_margin": float(np.min(column_margin)),
        "definition": "margin = (a_ii - sum_{j!=i} |a_ij|) / a_ii (row) or over column i",
    }
