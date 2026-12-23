"""Numerical inversion of Laplace transforms in double precision.

Two independent methods are provided so that every reference value can be
checked against a second inversion:

* ``talbot``: fixed Talbot contour (Abate and Valko 2004, Int. J. Numer. Meth.
  Eng. 60, 979-993);
* ``dehoog``: Fourier series accelerated with the quotient-difference continued
  fraction (de Hoog, Knight and Stokes 1982, SIAM J. Sci. Stat. Comput. 3,
  357-366), in the form of Hollenbeck (1998, ``invlap.m``);
* ``euler``: Fourier series on the Bromwich line with Euler summation (Abate and
  Whitt 2006, INFORMS J. Comput. 18, 408-421).

The Talbot contour runs to Re s -> -inf. For transforms with a transport delay
(an advective front, F ~ e^{-s x / v}) the integrand grows there and the Talbot
value is wrong while t < x / v; the two Bromwich-line methods are not affected.

``transform`` takes a complex array ``s`` (1-D) and returns an array whose first
axis matches ``s``; any trailing axes are inverted together.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray


Transform = Callable[[NDArray[np.complex128]], NDArray[np.complex128]]


def talbot(transform: Transform, t: float, terms: int = 24) -> NDArray[np.float64]:
    """Fixed-Talbot inversion at one time ``t > 0``."""
    if t <= 0:
        raise ValueError("Talbot inversion needs t > 0")
    m = int(terms)
    r = 2.0 * m / (5.0 * t)
    theta = np.arange(1, m) * np.pi / m
    cot = np.cos(theta) / np.sin(theta)
    nodes = np.concatenate(([r + 0j], r * theta * (cot + 1j)))
    sigma = theta + (theta * cot - 1.0) * cot
    values = np.asarray(transform(nodes), dtype=complex)
    weights = np.concatenate(([0.5 * np.exp(r * t) + 0j], np.exp(t * nodes[1:]) * (1.0 + 1j * sigma)))
    shape = (-1,) + (1,) * (values.ndim - 1)
    total = np.sum(np.real(weights.reshape(shape) * values), axis=0)
    return r / m * total


def dehoog(
    transform: Transform,
    t: float,
    terms: int = 20,
    period_factor: float = 2.0,
    tolerance: float = 1e-12,
) -> NDArray[np.float64]:
    """de Hoog inversion at one time ``t > 0`` with period ``T = period_factor * t``."""
    if t <= 0:
        raise ValueError("de Hoog inversion needs t > 0")
    m = int(terms)
    period = period_factor * t
    gamma = -np.log(tolerance) / (2.0 * period)
    k = np.arange(2 * m + 1)
    nodes = gamma + 1j * np.pi * k / period
    a = np.asarray(transform(nodes), dtype=complex).copy()
    a[0] = a[0] / 2.0
    # Components whose transform underflows (|F| < 1e-250 at every node) are zero
    # to double precision; the qd table would divide by zero for them.
    zero = np.all(np.abs(a) < 1e-250, axis=0)
    if np.any(zero):
        a = np.where(zero, 1.0, a)
    return _dehoog_table(a, zero, m, gamma, period, t)


def _dehoog_table(a, zero, m, gamma, period, t):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _dehoog_qd(a, zero, m, gamma, period, t)


def _dehoog_qd(a, zero, m, gamma, period, t):
    tail = a.shape[1:]
    # Quotient-difference table (partial underflow gives inf/nan, checked at the end).
    e = np.zeros((2 * m + 1, m + 1) + tail, dtype=complex)
    q = np.zeros((2 * m, m + 1) + tail, dtype=complex)
    q[:, 1] = a[1 : 2 * m + 1] / a[0 : 2 * m]
    for r in range(1, m + 1):
        length = 2 * (m - r) + 1
        e[0:length, r] = q[1 : length + 1, r] - q[0:length, r] + e[1 : length + 1, r - 1]
        if r < m:
            rq = r + 1
            length_q = 2 * (m - rq) + 2
            q[0:length_q, rq] = (
                q[1 : length_q + 1, rq - 1] * e[1 : length_q + 1, rq - 1] / e[0:length_q, rq - 1]
            )
    d = np.zeros((2 * m + 1,) + tail, dtype=complex)
    d[0] = a[0]
    d[1 : 2 * m : 2] = -q[0, 1 : m + 1]
    d[2 : 2 * m + 1 : 2] = -e[0, 1 : m + 1]
    z = np.exp(1j * np.pi * t / period)
    A = np.zeros((2 * m + 2,) + tail, dtype=complex)
    B = np.zeros((2 * m + 2,) + tail, dtype=complex)
    A[1] = d[0]
    B[0] = 1.0
    B[1] = 1.0
    for n in range(2, 2 * m + 2):
        A[n] = A[n - 1] + d[n - 1] * z * A[n - 2]
        B[n] = B[n - 1] + d[n - 1] * z * B[n - 2]
    h2m = 0.5 * (1.0 + (d[2 * m - 1] - d[2 * m]) * z)
    remainder = -h2m * (1.0 - np.sqrt(1.0 + d[2 * m] * z / h2m**2))
    A[2 * m + 1] = A[2 * m] + remainder * A[2 * m - 1]
    B[2 * m + 1] = B[2 * m] + remainder * B[2 * m - 1]
    value = np.exp(gamma * t) * np.real(A[2 * m + 1] / B[2 * m + 1]) / period
    value = np.where(zero, 0.0, value)
    if not np.all(np.isfinite(value)):
        raise FloatingPointError("de Hoog inversion produced a non-finite value")
    return value


def euler(transform: Transform, t: float, terms: int = 16) -> NDArray[np.float64]:
    """Abate-Whitt Euler-summation inversion at one time ``t > 0``."""
    if t <= 0:
        raise ValueError("Euler inversion needs t > 0")
    m = int(terms)
    from math import comb

    xi = np.zeros(2 * m + 1)
    xi[0] = 0.5
    xi[1 : m + 1] = 1.0
    xi[2 * m] = 2.0 ** (-m)
    for k in range(1, m):
        xi[2 * m - k] = xi[2 * m - k + 1] + 2.0 ** (-m) * comb(m, k)
    k = np.arange(2 * m + 1)
    eta = (-1.0) ** k * xi
    beta = m * np.log(10.0) / 3.0 + 1j * np.pi * k
    values = np.asarray(transform(beta / t), dtype=complex)
    shape = (-1,) + (1,) * (values.ndim - 1)
    return 10.0 ** (m / 3.0) / t * np.sum(eta.reshape(shape) * np.real(values), axis=0)


def invert(transform: Transform, times, method: str = "talbot", **options) -> NDArray[np.float64]:
    """Invert at several times; result has shape (len(times), ...)."""
    function = {"talbot": talbot, "dehoog": dehoog, "euler": euler}[method]
    return np.stack([function(transform, float(t), **options) for t in times])
