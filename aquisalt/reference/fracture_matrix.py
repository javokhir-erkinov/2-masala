"""Sand layer with diffusion into a finite silt layer (Tang et al. 1981; Sudicky and Frind 1982).

Sand (half-thickness b, porosity theta, x >= 0):
    dC/dt = D C'' - v C' - G / (theta b),  G = theta_m Dm dc/dz at the sand-silt contact,
silt (thickness B, porosity theta_m, no advection) with a no-flux far side
(symmetry or an impermeable boundary). In the Laplace domain
G = theta_m Dm beta tanh(beta B) C, beta = sqrt(s / Dm) (B = inf: tanh = 1), hence
C(x, s) = A e^{lambda x},  lambda = (v - sqrt(v^2 + 4 D k)) / (2 D),
k = s + theta_m Dm beta tanh(beta B) / (theta b).
Inlet: "dirichlet" C(0) = C0, or "flux" v C - D C' = v C0 (third type).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import aquitard


def transform(
    s: NDArray[np.complex128],
    x: NDArray[np.float64],
    v: float,
    D: float,
    theta: float,
    b: float,
    theta_m: float,
    Dm: float,
    B: float,
    C0: float = 1.0,
    inlet: str = "dirichlet",
) -> NDArray[np.complex128]:
    """Transformed sand concentration, shape (len(s), len(x))."""
    s = np.asarray(s, dtype=complex)
    exchange = aquitard.no_flux_bottom_coefficient(s, theta_m, theta_m * Dm, B)
    k = s + exchange / (theta * b)
    lam = (v - np.sqrt(v * v + 4.0 * D * k)) / (2.0 * D)
    if inlet == "dirichlet":
        amplitude = C0 / s
    elif inlet == "flux":
        amplitude = v * C0 / (s * (v - D * lam))
    else:
        raise ValueError("inlet must be 'dirichlet' or 'flux'")
    return amplitude[:, None] * np.exp(lam[:, None] * np.asarray(x, dtype=float)[None, :])
