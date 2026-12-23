"""Laplace-domain solution of the aquitard column with constant coefficients.

Column (zeta downward, 0 < zeta < b):  n dc/dt = E c'' - q c',  c(0) = c_T, c(b) = c_B,
c(zeta, 0) = 0, where q is the Darcy flux (downward > 0) and E = n D_z. The
downward solute flux is J = q c - E c'. In the Laplace domain, with
omega = q / (2E) and beta = sqrt(omega^2 + n s / E),

    c(zeta) = e^{omega zeta} [c_T sinh(beta (b - zeta)) + c_B e^{-omega b} sinh(beta zeta)] / sinh(beta b),
    J(0) = a11 c_T + a12 c_B,  J(b) = a21 c_T + a22 c_B,
    a11 = q/2 + E beta coth(beta b),   a12 = -E beta e^{-omega b} / sinh(beta b),
    a21 = E beta e^{omega b} / sinh(beta b),  a22 = q/2 - E beta coth(beta b).

Hyperbolic functions are written with e^{-2 beta b} so that no overflow occurs;
``thickness = inf`` gives the semi-infinite column (a12 = a21 = 0).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


Complex = NDArray[np.complex128]


def _beta(s: Complex, porosity: float, product: float, darcy_flux: float) -> tuple[Complex, float]:
    omega = darcy_flux / (2.0 * product)
    beta = np.sqrt(omega**2 + porosity * np.asarray(s, dtype=complex) / product)
    return beta, omega


def flux_coefficients(
    s: Complex, porosity: float, product: float, darcy_flux: float, thickness: float
) -> tuple[Complex, Complex, Complex, Complex]:
    """(a11, a12, a21, a22) of the top and bottom fluxes (see module docstring)."""
    beta, omega = _beta(s, porosity, product, darcy_flux)
    half = 0.5 * darcy_flux
    if np.isinf(thickness):
        zero = np.zeros_like(beta)
        return half + product * beta, zero, zero, half - product * beta
    x = np.exp(-2.0 * beta * thickness)
    coth = (1.0 + x) / (1.0 - x)
    a12 = -product * beta * 2.0 * np.exp(-(omega + beta) * thickness) / (1.0 - x)
    a21 = product * beta * 2.0 * np.exp((omega - beta) * thickness) / (1.0 - x)
    return half + product * beta * coth, a12, a21, half - product * beta * coth


def profile(
    s: Complex,
    zeta: NDArray[np.float64],
    top: Complex,
    bottom: Complex,
    porosity: float,
    product: float,
    darcy_flux: float,
    thickness: float,
) -> Complex:
    """Transformed concentration c(zeta, s); shape (len(s), len(zeta))."""
    beta, omega = _beta(s, porosity, product, darcy_flux)
    beta = beta[:, None]
    z = np.asarray(zeta, dtype=float)[None, :]
    top = np.asarray(top)[:, None]
    bottom = np.asarray(bottom)[:, None]
    if np.isinf(thickness):
        return top * np.exp((omega - beta) * z)
    b = thickness
    denominator = 1.0 - np.exp(-2.0 * beta * b)
    upper = top * np.exp(omega * z) * (np.exp(-beta * z) - np.exp(-beta * (2.0 * b - z)))
    lower = bottom * np.exp(omega * (z - b)) * (np.exp(-beta * (b - z)) - np.exp(-beta * (b + z)))
    return (upper + lower) / denominator


def no_flux_bottom_coefficient(
    s: Complex, porosity: float, product: float, thickness: float
) -> Complex:
    """J(0) / c_T for q = 0 and a no-flux far side: E beta tanh(beta b) (Sudicky and Frind 1982)."""
    beta, _ = _beta(s, porosity, product, 0.0)
    if np.isinf(thickness):
        return product * beta
    x = np.exp(-2.0 * beta * thickness)
    return product * beta * (1.0 - x) / (1.0 + x)
