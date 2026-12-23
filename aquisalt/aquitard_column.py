"""One-dimensional solute transport across the aquitard, one column per cell.

The aquitard (0 < zeta < b', zeta downward) of every horizontal cell is split into
M equal sublayers. Cell-centred finite volumes with upwind advection and central
dispersion give, for interface k (k = 0 top, k = M bottom), the downward flux

    J_k = F_k * c_up - B_k * c_down,   F_k = max(qL, 0) + G_k,  B_k = max(-qL, 0) + G_k,

where G_k = n' D'_z / delta inside the column and 2 n' D'_z / delta at the two
half-cell boundary interfaces, n' D'_z = alpha'_z |qL| + n' D'*. The boundary values
are c1 (zeta = 0) and c2 (zeta = b'). The implicit node equations form a
tridiagonal system per column; it is solved with the Thomas algorithm for three
right-hand sides so that c' = a c1 + b c2 + g, and the boundary fluxes J+ = J_0,
J- = J_M become linear functions of c1 and c2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def dispersion_product(
    qL: FloatArray, nprime: FloatArray, alpha_z: FloatArray, dstar: FloatArray
) -> FloatArray:
    """Return n' D'_z = alpha'_z |qL| + n' D'* (m/day)."""
    return alpha_z * np.abs(qL) + nprime * dstar


def column_peclet(
    qL: FloatArray,
    nprime: FloatArray,
    bprime: FloatArray,
    alpha_z: FloatArray,
    dstar: FloatArray,
) -> FloatArray:
    """Return Pe' = |qL| b' / (n' D'_z) for every column."""
    product = dispersion_product(qL, nprime, alpha_z, dstar)
    return np.divide(
        np.abs(qL) * bprime,
        product,
        out=np.zeros_like(product, dtype=float),
        where=product > 0,
    )


def required_sublayers(
    qL: FloatArray,
    nprime: FloatArray,
    bprime: FloatArray,
    alpha_z: FloatArray,
    dstar: FloatArray,
    minimum: int,
) -> tuple[int, float]:
    """Return (M, max Pe') with M >= max(M_min, ceil(max Pe' / 4)) over all columns."""
    peclet = float(np.max(column_peclet(qL, nprime, bprime, alpha_z, dstar)))
    return max(int(minimum), int(math.ceil(peclet / 4.0))), peclet


def refine_profiles(profiles: FloatArray, sublayers: int) -> FloatArray:
    """Split every sublayer into equal parts; mass and bounds are preserved exactly."""
    current = profiles.shape[1]
    if sublayers % current != 0:
        raise ValueError("The refined sublayer count must be a multiple of the current one")
    return np.repeat(profiles, sublayers // current, axis=1)


@dataclass(frozen=True)
class ColumnOperator:
    """Tridiagonal node operator and boundary-interface coefficients of all columns."""

    lower: FloatArray  # (m, M) coefficient of c'_{k-1}; lower[:, 0] unused
    diagonal: FloatArray  # (m, M)
    upper: FloatArray  # (m, M) coefficient of c'_{k+1}; upper[:, -1] unused
    storage: FloatArray  # (m,) n' delta / tau per unit area
    top_forward: FloatArray  # F_0
    top_backward: FloatArray  # B_0
    bottom_forward: FloatArray  # F_M
    bottom_backward: FloatArray  # B_M
    thickness: FloatArray  # delta (m)


AQUITARD_SCHEMES = ("upwind", "samarskii", "exponential")


def bernoulli(x: FloatArray) -> FloatArray:
    """B(x) = x / (e^x - 1), with B(0) = 1, evaluated without cancellation (expm1)."""
    x = np.asarray(x, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        denominator = np.expm1(x)
        value = np.where(x == 0.0, 1.0, x / np.where(x == 0.0, 1.0, denominator))
    # For large positive x, expm1 overflows to inf and x/inf = 0, which is the limit.
    return np.where(np.isfinite(value), value, 0.0)


def interface_coefficients(
    qL: FloatArray, product: FloatArray, distance: FloatArray, scheme: str
) -> tuple[FloatArray, FloatArray]:
    """(F, B) of J = F c_up - B c_down across a link of length ``distance``.

    upwind:      F = q+ + E/d,            B = q- + E/d
    samarskii:   F = q+ + kappa E/d,      B = q- + kappa E/d,  kappa = 1/(1 + |q| d / (2E))
                 (equal to central advection with diffusion kappa E + |q| d / 2, i.e. the
                 upwind artificial diffusion is compensated to second order)
    exponential: F = (E/d) B(-P),          B = (E/d) B(P),  P = q d / E  (Scharfetter-Gummel /
                 Il'in-Allen-Southwell; J = q (c_up e^P - c_down) / (e^P - 1))
    Here E = n' D'_z. F, B >= 0 for every q in all three schemes. For E = 0 the
    samarskii and exponential links reduce to upwind.
    """
    positive = np.maximum(qL, 0.0)
    negative = np.maximum(-qL, 0.0)
    conductance = product / distance
    if scheme == "upwind":
        return positive + conductance, negative + conductance
    if scheme == "samarskii":
        cell_peclet = np.divide(
            np.abs(qL) * distance,
            product,
            out=np.full_like(product, np.inf, dtype=float),
            where=product > 0,
        )
        reduced = np.where(product > 0, conductance / (1.0 + 0.5 * cell_peclet), 0.0)
        return positive + reduced, negative + reduced
    if scheme == "exponential":
        safe = np.where(product > 0, product, 1.0)
        peclet = qL * distance / safe
        forward = np.where(product > 0, conductance * bernoulli(-peclet), positive)
        backward = np.where(product > 0, conductance * bernoulli(peclet), negative)
        return forward, backward
    raise ValueError(f"Unknown aquitard scheme {scheme!r}; use one of {AQUITARD_SCHEMES}")


def column_operator(
    qL: FloatArray,
    nprime: FloatArray,
    bprime: FloatArray,
    alpha_z: FloatArray,
    dstar: FloatArray,
    sublayers: int,
    dt_day: float,
    scheme: str = "upwind",
) -> ColumnOperator:
    """Build the implicit column operator for all columns (dt_day may be inf: steady).

    ``scheme`` selects the link flux (``interface_coefficients``); "upwind" is the
    standard scheme and is evaluated exactly as before the other schemes existed.
    """
    count = int(sublayers)
    if count < 1:
        raise ValueError("The aquitard needs at least one sublayer")
    delta = bprime / count
    product = dispersion_product(qL, nprime, alpha_z, dstar)
    storage = np.zeros_like(delta) if math.isinf(dt_day) else nprime * delta / dt_day
    if scheme == "upwind":
        interior = product / delta
        boundary = 2.0 * product / delta
        positive = np.maximum(qL, 0.0)
        negative = np.maximum(-qL, 0.0)
        inner_forward, inner_backward = positive + interior, negative + interior
        edge_forward, edge_backward = positive + boundary, negative + boundary
    else:
        inner_forward, inner_backward = interface_coefficients(qL, product, delta, scheme)
        edge_forward, edge_backward = interface_coefficients(qL, product, 0.5 * delta, scheme)
    # Interface k = 0..M; F_k multiplies the value above, B_k the value below.
    forward = np.repeat(inner_forward[:, None], count + 1, axis=1)
    backward = np.repeat(inner_backward[:, None], count + 1, axis=1)
    forward[:, 0] = edge_forward
    backward[:, 0] = edge_backward
    forward[:, -1] = edge_forward
    backward[:, -1] = edge_backward
    # Node k (1..M) lies between interfaces k-1 and k.
    diagonal = storage[:, None] + forward[:, 1:] + backward[:, :-1]
    lower = -forward[:, :-1]
    upper = -backward[:, 1:]
    return ColumnOperator(
        lower=lower,
        diagonal=diagonal,
        upper=upper,
        storage=storage,
        top_forward=forward[:, 0].copy(),
        top_backward=backward[:, 0].copy(),
        bottom_forward=forward[:, -1].copy(),
        bottom_backward=backward[:, -1].copy(),
        thickness=delta,
    )


def thomas_solve(
    lower: FloatArray, diagonal: FloatArray, upper: FloatArray, rhs: FloatArray
) -> FloatArray:
    """Solve many tridiagonal systems at once (progonka).

    ``lower``, ``diagonal`` and ``upper`` have shape (m, M); ``rhs`` has shape
    (m, M) or (m, M, r). lower[:, 0] and upper[:, -1] are ignored.
    """
    count = diagonal.shape[1]
    extra = rhs.ndim == 3
    modified_upper = np.empty_like(diagonal)
    modified_rhs = np.empty_like(rhs)
    denominator = diagonal[:, 0].copy()
    modified_upper[:, 0] = upper[:, 0] / denominator
    modified_rhs[:, 0] = rhs[:, 0] / (denominator[:, None] if extra else denominator)
    for k in range(1, count):
        denominator = diagonal[:, k] - lower[:, k] * modified_upper[:, k - 1]
        modified_upper[:, k] = upper[:, k] / denominator
        if extra:
            modified_rhs[:, k] = (
                rhs[:, k] - lower[:, k][:, None] * modified_rhs[:, k - 1]
            ) / denominator[:, None]
        else:
            modified_rhs[:, k] = (rhs[:, k] - lower[:, k] * modified_rhs[:, k - 1]) / denominator
    solution = np.empty_like(rhs)
    solution[:, -1] = modified_rhs[:, -1]
    for k in range(count - 2, -1, -1):
        if extra:
            solution[:, k] = modified_rhs[:, k] - modified_upper[:, k][:, None] * solution[:, k + 1]
        else:
            solution[:, k] = modified_rhs[:, k] - modified_upper[:, k] * solution[:, k + 1]
    return solution


@dataclass(frozen=True)
class Condensation:
    """c' = a c1 + b c2 + g and J+/J- as linear functions of c1 and c2 (per unit area)."""

    a: FloatArray
    b: FloatArray
    g: FloatArray
    top_c1: FloatArray  # dJ+/dc1
    top_c2: FloatArray  # dJ+/dc2
    top_constant: FloatArray
    bottom_c1: FloatArray  # dJ-/dc1
    bottom_c2: FloatArray  # dJ-/dc2
    bottom_constant: FloatArray


def condense(operator: ColumnOperator, previous: FloatArray) -> Condensation:
    """Eliminate the column unknowns; ``previous`` is c'^n with shape (m, M)."""
    rows, count = previous.shape
    rhs = np.zeros((rows, count, 3), dtype=float)
    rhs[:, 0, 0] = operator.top_forward
    rhs[:, -1, 1] += operator.bottom_backward
    rhs[:, :, 2] = operator.storage[:, None] * previous
    solved = thomas_solve(operator.lower, operator.diagonal, operator.upper, rhs)
    a, b, g = solved[:, :, 0], solved[:, :, 1], solved[:, :, 2]
    f0, b0 = operator.top_forward, operator.top_backward
    fm, bm = operator.bottom_forward, operator.bottom_backward
    return Condensation(
        a=a,
        b=b,
        g=g,
        top_c1=f0 - b0 * a[:, 0],
        top_c2=-b0 * b[:, 0],
        top_constant=-b0 * g[:, 0],
        bottom_c1=fm * a[:, -1],
        bottom_c2=fm * b[:, -1] - bm,
        bottom_constant=fm * g[:, -1],
    )


def interface_fluxes(
    operator: ColumnOperator, c1: FloatArray, c2: FloatArray, profiles: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return J+ (top) and J- (bottom) from the node values (g/l * m/day)."""
    top = operator.top_forward * c1 - operator.top_backward * profiles[:, 0]
    bottom = operator.bottom_forward * profiles[:, -1] - operator.bottom_backward * c2
    return top, bottom


def steady_profile(
    zeta: FloatArray, bprime: float, c1: float, c2: float, peclet: float
) -> FloatArray:
    """Analytical steady profile c'(zeta) for constant qL >= 0."""
    if peclet == 0.0:
        return c1 + (c2 - c1) * zeta / bprime
    return c1 + (c2 - c1) * np.expm1(peclet * zeta / bprime) / math.expm1(peclet)


def steady_flux(qL: float, c1: float, c2: float, peclet: float) -> float:
    """Analytical steady flux J = qL (c1 e^Pe - c2) / (e^Pe - 1) for qL > 0."""
    return qL * (c1 * math.exp(peclet) - c2) / math.expm1(peclet)
