"""Finite clay layer between a finite-mass source and a mixed base aquifer (Rowe and Booker 1985 type).

Clay (0 < z < H, z downward): n dc/dt = n D c'' - va c',  f = va c - n D c'.
Top:    H_f dc_T/dt = -f(0),  c_T(0) = c0  (H_f = inf: c_T = c0 for all t).
Bottom: n_b h dc_B/dt = f(H) - v_b h c_B / L,  c_B(0) = 0;  c(z, 0) = 0.

With f(0) = a11 c_T + a12 c_B and f(H) = a21 c_T + a22 c_B from
:mod:`aquisalt.reference.aquitard`, the transformed problem is the 2x2 system
(the 3x3 system "column + two ODEs" after the column is eliminated):

    (H_f s + a11) c_T + a12 c_B = H_f c0
    -a21 c_T + (n_b h s - a22 + v_b h / L) c_B = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import aquitard


@dataclass(frozen=True)
class RoweBookerParameters:
    H_m: float
    n: float
    D_m2_per_year: float
    va_m_per_year: float
    Hf_m: float  # inf: constant source concentration
    c0: float
    nb: float
    h_m: float
    L_m: float
    vb_m_per_year: float


def pools(s: NDArray[np.complex128], p: RoweBookerParameters) -> tuple[NDArray, NDArray]:
    """Transformed (c_T, c_B)."""
    s = np.asarray(s, dtype=complex)
    a11, a12, a21, a22 = aquitard.flux_coefficients(s, p.n, p.n * p.D_m2_per_year, p.va_m_per_year, p.H_m)
    outflow = p.vb_m_per_year * p.h_m / p.L_m
    bottom_diagonal = p.nb * p.h_m * s - a22 + outflow
    if np.isinf(p.Hf_m):
        top = p.c0 / s
        bottom = a21 * top / bottom_diagonal
        return top, bottom
    det = (p.Hf_m * s + a11) * bottom_diagonal + a12 * a21
    top = p.Hf_m * p.c0 * bottom_diagonal / det
    bottom = p.Hf_m * p.c0 * a21 / det
    return top, bottom


def transform(s: NDArray[np.complex128], p: RoweBookerParameters) -> NDArray[np.complex128]:
    """(c_T, c_B) stacked, shape (len(s), 2)."""
    top, bottom = pools(s, p)
    return np.stack((top, bottom), axis=1)


def profile_transform(
    s: NDArray[np.complex128], z: NDArray[np.float64], p: RoweBookerParameters
) -> NDArray[np.complex128]:
    """Transformed clay concentration c(z, s), shape (len(s), len(z))."""
    top, bottom = pools(s, p)
    return aquitard.profile(s, z, top, bottom, p.n, p.n * p.D_m2_per_year, p.va_m_per_year, p.H_m)
