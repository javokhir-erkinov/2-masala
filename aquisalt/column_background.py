"""Column problem of aquisalt.column_exact with a background concentration, and its salt fluxes.

Upper layer c1 (fixed, t > 0); aquitard, lower layer and lateral inflow at c_b for t = 0:

    dc2/dT = R j + (Phi + P- R) c_b - (Phi + P+ R) c2,   gamma = c_b / c1,   Delta = c1 - c_b.

All results are scaled with Delta: u2 = (c2 - c_b) / Delta, so that dm2 = n2 b2 Delta u2.
M0  the shift u = c - c_b gives the problem with c_b = 0 (the c_b terms cancel by the water
    balance): u2 = c2_exact("M0").
M1  no advection in the aquitard, so the shift leaves the outflow term - P c_b:
        U2 = [R G1 - P R gamma/(1 - gamma)] / (s [s + Phi + P+ R + R G2]),
        G1 = sqrt(s)/sinh(sqrt(s)), G2 = sqrt(s) coth(sqrt(s)).
M2  linear ordinary differential equation with constant forcing.

Fluxes of M0 with c_b = 0 in units of n' D'_z c1 / b' (Laplace transforms, beta = sqrt(P^2/4 + s)):
    J-:  (s + Phi + P+ R) C2 / R                    (balance of the lower layer)
    J+:  [beta coth(beta) + P/2] C1 - [beta e^{-P/2} / sinh(beta)] C2
and the salt that entered from above, the time integral of J+ (transform divided by s).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .column_exact import SADDLE_END, SADDLE_LIMIT, SADDLE_STEP, TALBOT_TERMS, _broadcast, _scaled_transform, c2_exact

FloatArray = NDArray[np.float64]


def _talbot_sum(transform, T: FloatArray) -> FloatArray:
    """Fixed Talbot inversion of transform(s) at one time per column."""
    m = TALBOT_TERMS
    theta = np.arange(1, m) * np.pi / m
    cot = np.cos(theta) / np.sin(theta)
    z = np.concatenate(([0.4 * m + 0j], 0.4 * m * theta * (cot + 1j)))[:, None]
    weight = np.concatenate(([0.5 + 0j], 1.0 + 1j * (theta + (theta * cot - 1.0) * cot)))[:, None]
    return 0.4 / T * np.sum(np.real(weight * np.exp(z) * transform(z / T)), axis=0)


def outflow_response(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """H(T), inverse of R / (s [s + Phi + P+ R + R sqrt(s) coth(sqrt(s))])."""
    P, T, R, Phi = _broadcast(P, T, R, Phi)
    p, t, r, f = P.ravel(), T.ravel(), R.ravel(), Phi.ravel()
    out = np.empty(p.size)
    for start in range(0, p.size, 40_000):
        k = slice(start, start + 40_000)

        def H(s):
            x = np.sqrt(s)
            d = np.exp(-2.0 * x)
            return r[k] / (s * (s + f[k] + np.maximum(p[k], 0.0) * r[k] + r[k] * x * (1.0 + d) / (1.0 - d)))

        out[k] = _talbot_sum(H, t[k])
    return out.reshape(P.shape)


def u2_diffusive_storage(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike, gamma: ArrayLike) -> FloatArray:
    """u2 of M1 with background (exact)."""
    g = np.asarray(gamma, dtype=float)
    return c2_exact("M1", P, T, R, Phi) - np.asarray(P) * g / (1.0 - g) * outflow_response(P, T, R, Phi)


def u2_quasi_steady(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike, gamma: ArrayLike) -> FloatArray:
    """u2 of M2 with background, from the equation for c2 itself (not through the shift)."""
    P, T, R, Phi, g = (np.asarray(v, dtype=float) for v in (P, T, R, Phi, gamma))
    c1, cb = 1.0 / (1.0 - g), g / (1.0 - g)                                      # in units of Delta
    rate = R + Phi + np.maximum(P, 0.0) * R
    end = (R * c1 + (Phi + np.maximum(-P, 0.0) * R) * cb) / rate
    return -(end - cb) * np.expm1(-rate * T)


def advective_error(P: ArrayLike, R: ArrayLike, Phi: ArrayLike, gamma: ArrayLike) -> FloatArray:
    """First-order term in P: -(P/2) [(Phi + 2R)/(Phi + R) + 2 gamma/(1 - gamma)]; modulus <= Pe'/(1 - gamma)."""
    R, Phi, g = (np.asarray(v, dtype=float) for v in (R, Phi, gamma))
    return -0.5 * np.asarray(P, dtype=float) * ((Phi + 2.0 * R) / (Phi + R) + 2.0 * g / (1.0 - g))


def top_flux_coefficients(s: ArrayLike, P: ArrayLike):
    """(A1, A2) of J+ b'/(n' D'_z) = A1 C1 - A2 C2."""
    P = np.asarray(P, dtype=float)
    s = np.asarray(s, dtype=complex)
    half = 0.5 * np.abs(P)
    beta = np.sqrt(half * half + s)
    decay, one_minus = np.exp(-2.0 * beta), -np.expm1(-2.0 * beta)
    small = s / (beta + half)                                                     # beta - |P|/2
    first = np.where(P >= 0.0, beta + half, small) + 2.0 * beta * decay / one_minus
    return first, 2.0 * beta * np.exp(-beta - 0.5 * P) / one_minus


def _top_flux_transform(s, P, R, Phi):
    half = 0.5 * np.abs(P)
    beta = np.sqrt(half * half + s)
    first, _ = top_flux_coefficients(s, P)
    # C2 = scaled e^{P/2 - beta}; with e^{-beta - P/2} of A2 this gives e^{-2 beta}
    second = 2.0 * beta * np.exp(-2.0 * beta) / -np.expm1(-2.0 * beta) * _scaled_transform(s, beta, P, np.maximum(P, 0.0), R, Phi)
    return first / s - second


def top_flux(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """J+ b' / (n' D'_z c1) of M0, c_b = 0."""
    P, T, R, Phi = _broadcast(P, T, R, Phi)
    p, r, f = P.ravel(), R.ravel(), Phi.ravel()
    return _talbot_sum(lambda s: _top_flux_transform(s, p, r, f), T.ravel()).reshape(P.shape)


def entered_salt(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """Integral of J+ over 0..T, in units of n' b' c1."""
    P, T, R, Phi = _broadcast(P, T, R, Phi)
    p, r, f = P.ravel(), R.ravel(), Phi.ravel()
    return _talbot_sum(lambda s: _top_flux_transform(s, p, r, f) / s, T.ravel()).reshape(P.shape)


def bottom_flux(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """J- b' / (n' D'_z c1) of M0, c_b = 0; contours chosen as in column_exact."""
    P, T, R, Phi = _broadcast(P, T, R, Phi)
    shape = P.shape
    P, T, R, Phi = P.ravel(), T.ravel(), R.ravel(), Phi.ravel()
    out_rate = np.maximum(P, 0.0)
    saddle = (np.abs(P) * T - 1.0) / np.sqrt(T) <= SADDLE_LIMIT
    result = np.empty(P.size)
    for flag in (True, False):
        k = np.flatnonzero(saddle == flag)
        if not k.size:
            continue
        p, t, r, f, o = P[k], T[k], R[k], Phi[k], out_rate[k]
        half = 0.5 * np.abs(p)
        if not flag:
            def J(s):
                beta = np.sqrt(half * half + s)
                return (s + f + o * r) / r * _scaled_transform(s, beta, p, o, r, f) * np.exp(0.5 * p - beta)

            result[k] = _talbot_sum(J, t)
            continue
        root = np.sqrt(t)
        mu = np.maximum(0.5 / t, half + 1.0 / root)
        u = (np.arange(int(round(SADDLE_END / SADDLE_STEP)) + 1) * SADDLE_STEP)[:, None]
        y = u / root
        beta = mu + 1j * y
        s = (mu - half + 1j * y) * (mu + half + 1j * y)
        kernel = (s + f + o * r) / r * _scaled_transform(s, beta, p, o, r, f) * 2.0 * beta
        values = np.real(kernel * np.exp(-u * u + 1j * y * (2.0 * mu * t - 1.0)))
        values[0] *= 0.5
        result[k] = SADDLE_STEP / root / np.pi * np.sum(values, axis=0) * np.exp(
            0.5 * p - mu + (mu - half) * (mu + half) * t)
    return result.reshape(shape)


def boundary_response(P: ArrayLike, T: ArrayLike, which: int, order: int) -> FloatArray:
    """J+ b'/(n' D'_z) at time T caused by a boundary concentration T^(order-1) (order 1 step, 2 ramp):
    which = 1 at the top (with sign +), which = 2 at the bottom (the flux is minus this value)."""
    P, T = _broadcast(P, T)
    p = P.ravel()
    return _talbot_sum(lambda s: top_flux_coefficients(s, p)[which - 1] / s**order, T.ravel()).reshape(P.shape)
