"""Exact (Laplace) solution of the column problem for M0 and M1, dimensionless form.

Aquitard (zeta = z/b', 0..1):  dc/dT = c'' - Pa c',  C(0) = 1/s, C(1) = C2,  c(zeta, 0) = 0.
Lower layer:  (s + Phi + P+ R) C2 = R [Pa C2 - C'(1)],  c2(0) = 0.
Pa = P in M0; Pa = 0 in M1 (the water balance keeps P+). With beta = sqrt(Pa^2/4 + s)

    C2 = (1/s) 2 beta e^{Pa/2 - beta} / (1 - e^{-2 beta})
         / [ (s + Phi)/R + P+ - Pa/2 + beta coth(beta) ].

This is the problem of aquisalt.reference.rowe_booker with a constant source (H_f = inf);
the test compares the two transforms. Only exponentials with a non-positive exponent occur
except the factor e^{Pa/2 - beta}, which is combined with e^{sT} before it is evaluated.

Two inversions in double precision, both vectorised over columns:

talbot     fixed Talbot contour (Abate and Valko 2004), as aquisalt.reference.laplace.talbot.
saddle     contour Re beta = mu in the beta plane, i.e. a parabola s = (mu + i y)^2 - Pa^2/4.
           The exponent is E0 - y^2 T + i y (2 mu T - 1), E0 = Pa/2 - mu + (mu^2 - Pa^2/4) T;
           mu = max(1/(2T), |Pa|/2 + 1/sqrt(T)) keeps all poles (real s <= 0) on the left.
           E0 is taken out of the sum, so ratios of very small c2 stay accurate.

The fixed Talbot contour loses digits before the arrival of a sharp front (|Pa| >> 1, T < 1/|Pa|)
and cannot resolve c2 << 1e-12. ``c2_exact`` therefore takes the saddle contour where
(|Pa| T - 1)/sqrt(T) <= SADDLE_LIMIT (moderate growth of e^{E0}) and Talbot elsewhere.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
SADDLE_LIMIT = 8.0
TALBOT_TERMS = 24
SADDLE_STEP = 1.0 / 6.0       # step in y sqrt(T)
SADDLE_END = 7.0              # last node in y sqrt(T); e^{-49} of the maximum
CHUNK = 40_000


def _scaled_transform(s, beta, Pa, outflow, R, Phi):
    """C2(s) without the factor e^{Pa/2 - beta}; outflow = P+."""
    decay = np.exp(-2.0 * beta)
    one_minus = -np.expm1(-2.0 * beta)
    denominator = (s + Phi) / R + outflow - 0.5 * Pa + beta * (1.0 + decay) / one_minus
    return 2.0 * beta / (one_minus * denominator * s)


def transform(s: ArrayLike, Pa, outflow, R, Phi):
    """C2(s) of the column (complex s)."""
    s = np.asarray(s, dtype=complex)
    beta = np.sqrt(0.25 * np.asarray(Pa, dtype=float) ** 2 + s)
    return _scaled_transform(s, beta, Pa, outflow, R, Phi) * np.exp(0.5 * np.asarray(Pa) - beta)


def _talbot(Pa, outflow, T, R, Phi):
    m = TALBOT_TERMS
    theta = np.arange(1, m) * np.pi / m
    cot = np.cos(theta) / np.sin(theta)
    z = np.concatenate(([0.4 * m + 0j], 0.4 * m * theta * (cot + 1j)))[:, None]        # s T
    weight = np.concatenate(([0.5 + 0j], 1.0 + 1j * (theta + (theta * cot - 1.0) * cot)))[:, None]
    s = z / T
    beta = np.sqrt(0.25 * Pa**2 + s)
    values = _scaled_transform(s, beta, Pa, outflow, R, Phi) * np.exp(z + 0.5 * Pa - beta)
    return 0.4 / T * np.sum(np.real(weight * values), axis=0)


def _saddle(Pa, outflow, T, R, Phi):
    root = np.sqrt(T)
    half = 0.5 * np.abs(Pa)
    mu = np.maximum(0.5 / T, half + 1.0 / root)
    count = int(round(SADDLE_END / SADDLE_STEP)) + 1
    u = (np.arange(count) * SADDLE_STEP)[:, None]
    y = u / root
    beta = mu + 1j * y
    # s = beta^2 - Pa^2/4 written as a product to avoid cancellation
    s = (mu - half + 1j * y) * (mu + half + 1j * y)
    kernel = _scaled_transform(s, beta, Pa, outflow, R, Phi) * 2.0 * beta
    values = np.real(kernel * np.exp(-u * u + 1j * y * (2.0 * mu * T - 1.0)))
    values[0] *= 0.5
    mantissa = SADDLE_STEP / root / np.pi * np.sum(values, axis=0)
    exponent = 0.5 * Pa - mu + (mu - half) * (mu + half) * T
    return mantissa, exponent


def _broadcast(*arrays):
    return [np.ascontiguousarray(a, dtype=float) for a in np.broadcast_arrays(*arrays)]


def log_c2_exact(model: str, P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike,
                 method: str = "auto") -> FloatArray:
    """Natural logarithm of c2/c1 for M0 or M1 (finite also where c2 underflows)."""
    if model not in ("M0", "M1"):
        raise ValueError("model must be M0 or M1")
    P, T, R, Phi = _broadcast(P, T, R, Phi)
    shape = P.shape
    P, T, R, Phi = P.ravel(), T.ravel(), R.ravel(), Phi.ravel()
    Pa = P if model == "M0" else np.zeros_like(P)
    outflow = np.maximum(P, 0.0)
    if method == "auto":
        use_saddle = (np.abs(Pa) * T - 1.0) / np.sqrt(T) <= SADDLE_LIMIT
    else:
        use_saddle = np.full(P.size, {"saddle": True, "talbot": False}[method])
    result = np.empty(P.size)
    for flag in (True, False):
        index = np.flatnonzero(use_saddle == flag)
        for start in range(0, index.size, CHUNK):
            k = index[start : start + CHUNK]
            args = (Pa[k], outflow[k], T[k], R[k], Phi[k])
            with np.errstate(divide="ignore", invalid="ignore"):
                if flag:
                    mantissa, exponent = _saddle(*args)
                    result[k] = np.log(mantissa) + exponent
                else:
                    result[k] = np.log(_talbot(*args))
    return result.reshape(shape)


def c2_exact(model: str, P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike,
             method: str = "auto") -> FloatArray:
    """c2/c1 for M0 or M1 (P signed, broadcast over all arguments)."""
    return np.exp(log_c2_exact(model, P, T, R, Phi, method))
