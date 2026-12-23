"""Two aquifers coupled through an aquitard with given velocities (Liu, Yeh, Yeh 2013 type).

Upper:  dC1/dt = D1 C1'' - v1 C1' - G1 / (theta b),   C1(0, t) = C0,
Lower:  dC2/dt = D2 C2'' - v2 C2' + G2 / (theta b),   C2(0, t) = 0,
Aquitard: dCa/dt = Da Ca'' - va Ca',  Ca = C1 on top, Ca = C2 at the bottom, Ca(., 0) = 0,
G1 = theta_a (va Ca - Da dCa/dz) at the top, G2 the same at the bottom; x >= 0,
all concentrations zero at t = 0, R = 1.

In the Laplace domain G1 = a11 C1 + a12 C2 and G2 = a21 C1 + a22 C2 with the
coefficients of :mod:`aquisalt.reference.aquitard` (porosity theta_a, Darcy flux
theta_a va, E = theta_a Da). The aquifer equations become a constant-coefficient
2x2 second-order system; written as Y' = A Y with Y = (C1, C1', C2, C2') its
solutions are e^{lambda x}, lambda the roots of the quartic det(A - lambda I) = 0
(the eigenvalues of A). The two roots with the smallest real part (decaying as
x -> inf) are kept and their weights follow from the two inlet conditions.

``tang_1981_transform`` is the single-fracture solution of Tang, Frind and
Sudicky (1981) written independently: one aquifer, va = 0, infinite matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import aquitard


@dataclass(frozen=True)
class LiuParameters:
    b_m: float
    theta: float
    theta_a: float
    ba_m: float
    v1_m_per_day: float
    v2_m_per_day: float
    va_m_per_day: float
    D1_m2_per_day: float
    D2_m2_per_day: float
    Da_m2_per_day: float
    C0: float = 1.0


def transform(s: NDArray[np.complex128], x: NDArray[np.float64], p: LiuParameters) -> NDArray[np.complex128]:
    """Transformed (C1, C2) at the points ``x``; shape (len(s), 2, len(x))."""
    s = np.asarray(s, dtype=complex)
    a11, a12, a21, a22 = aquitard.flux_coefficients(
        s, p.theta_a, p.theta_a * p.Da_m2_per_day, p.theta_a * p.va_m_per_day, p.ba_m
    )
    scale = p.theta * p.b_m
    count = s.size
    A = np.zeros((count, 4, 4), dtype=complex)
    A[:, 0, 1] = 1.0
    A[:, 1, 0] = (s + a11 / scale) / p.D1_m2_per_day
    A[:, 1, 1] = p.v1_m_per_day / p.D1_m2_per_day
    A[:, 1, 2] = (a12 / scale) / p.D1_m2_per_day
    A[:, 2, 3] = 1.0
    A[:, 3, 0] = -(a21 / scale) / p.D2_m2_per_day
    A[:, 3, 2] = (s - a22 / scale) / p.D2_m2_per_day
    A[:, 3, 3] = p.v2_m_per_day / p.D2_m2_per_day
    eigenvalues, vectors = np.linalg.eig(A)
    order = np.argsort(eigenvalues.real, axis=1)[:, :2]
    rows = np.arange(count)[:, None]
    lam = eigenvalues[rows, order]  # (count, 2)
    V = vectors[rows[:, :, None], np.arange(4)[None, None, :], order[:, :, None]]  # (count, 2, 4)
    V = np.transpose(V, (0, 2, 1))  # (count, 4, 2): component, mode
    system = np.stack((V[:, 0, :], V[:, 2, :]), axis=1)  # rows: C1(0), C2(0)
    rhs = np.zeros((count, 2), dtype=complex)
    rhs[:, 0] = p.C0 / s
    weights = np.linalg.solve(system, rhs[:, :, None])[:, :, 0]  # (count, 2)
    x = np.asarray(x, dtype=float)
    modes = weights[:, :, None] * np.exp(lam[:, :, None] * x[None, None, :])  # (count, 2, nx)
    c1 = np.einsum("km,kmx->kx", V[:, 0, :], modes)
    c2 = np.einsum("km,kmx->kx", V[:, 2, :], modes)
    return np.stack((c1, c2), axis=1)


def tang_1981_transform(
    s: NDArray[np.complex128],
    x: NDArray[np.float64],
    v: float,
    D: float,
    theta: float,
    b: float,
    theta_m: float,
    Dm: float,
    C0: float = 1.0,
) -> NDArray[np.complex128]:
    """Tang, Frind, Sudicky (1981): C = (C0/s) exp(x (v - sqrt(v^2 + 4 D k)) / (2D)),
    k = s + theta_m sqrt(Dm s) / (theta b); shape (len(s), len(x))."""
    s = np.asarray(s, dtype=complex)[:, None]
    k = s + theta_m * np.sqrt(Dm * s) / (theta * b)
    lam = (v - np.sqrt(v * v + 4.0 * D * k)) / (2.0 * D)
    return C0 / s * np.exp(lam * np.asarray(x, dtype=float)[None, :])
