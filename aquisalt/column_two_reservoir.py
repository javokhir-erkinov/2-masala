"""Exact solution of the aquitard column between two well mixed reservoirs.

Dimensionless form (P, T, R, Phi as in aquisalt.asymptotics; R1 = n' b'/(n1 b1),
Phi1 = q_1h t_d/(n1 b1), c_s inflow concentration of the upper aquifer):

    dc1/dT = (Phi1 + P+ R1) c_s - (Phi1 + P- R1) c1 - R1 j+
    dc2/dT = R j- + (Phi + P- R) c_b - (Phi + P+ R) c2

j+, j- are the salt fluxes through the two faces of the aquitard in units of n' D'_z / b'.
c1(0) is given; the aquitard and the lower layer start at c_b.

Scaling u = (c - c_b)/Delta, Delta = c1(0) - c_b, g = gamma/(1 - gamma) = c_b/Delta,
u_s = (sigma - gamma)/(1 - gamma). A uniform state c_b carries j = P c_b in the models with
advection in the aquitard (M0, M2a); there the terms with c_b cancel by the water balance
P+ - P- = P. M1 and M2 have no such flux, so P g stays as a source (+R1 P g above, -R P g below):

    [s + Phi1 + P- R1 + R1 H1] U1 - R1 H2 U2 = 1 + (Phi1 + P+ R1) u_s / s + chi R1 P g / s
    -R G1 U1 + [s + Phi + P+ R + R G2] U2    = -chi R P g / s

H1, H2 (upper face) and G1, G2 (lower face) of the models, w = sqrt(p^2 + 4 s):
    H1 = (w/2) coth(w/2) + p/2,  H2 = (w/2) e^{-p/2}/sinh(w/2),  G1 = H2 e^p,  G2 = H1 - p
    M0: p = P, chi = 0;  M1: p = 0, chi = 1;  M2: all equal to 1, chi = 1;
    M2a: s = 0 in H and G with p = P, chi = 0.

Because H1 G2 - H2 G1 = s (0 for M2, M2a), the determinant has no subtraction:
    D = (s + e1)(s + e2) + (s + e1) R G2 + (s + e2) R1 H1 + R1 R (H1 G2 - H2 G1),
    e1 = Phi1 + P- R1,  e2 = Phi + P+ R.

M0 and M1 are inverted numerically: the part of U2 that arrives through the aquitard on the
contours of aquisalt.column_exact (saddle contour or fixed Talbot), everything else with fixed
Talbot. M2 and M2a are a 2 x 2 linear system with constant coefficients, solved by the matrix
function phi1(A T), phi1(x) = (e^x - 1)/x.

The same equations without the shift (``direct_concentrations``) serve as a check of the c_b terms.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .column_background import _talbot_sum, top_flux_coefficients
from .column_exact import SADDLE_END, SADDLE_LIMIT, SADDLE_STEP, _broadcast

FloatArray = NDArray[np.float64]
CHUNK = 40_000
MODELS = ("M0", "M1", "M2", "M2a")
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(10)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS


# ------------------------------------------------------------------ transforms
def _check(model: str) -> None:
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")


def face_coefficients(model: str, s, P):
    """(H1, H2, G1, G2, H1 G2 - H2 G1) of a model for complex s."""
    _check(model)
    s = np.asarray(s, dtype=complex)
    P = np.asarray(P, dtype=float)
    if model == "M2":
        one = np.ones(np.broadcast_shapes(s.shape, P.shape))
        return one, one, one, one, 0.0
    if model == "M2a":
        safe = np.where(P == 0.0, 1.0, P)
        down = np.where(P == 0.0, 1.0, safe / -np.expm1(-safe))                   # B(-P)
        up = np.where(P == 0.0, 1.0, safe / np.expm1(safe))                       # B(P)
        return down, up, down, up, 0.0
    p = P if model == "M0" else np.zeros_like(P)
    H1, H2 = top_flux_coefficients(s, p)
    G2, G1 = top_flux_coefficients(s, -p)
    return H1, H2, G1, G2, s


def _system(model, P, R, Phi, R1, Phi1, g, us):
    """Rates e1, e2 and the constant sources (f1, f2) of the two balances (times 1/s)."""
    chi = 1.0 if model in ("M1", "M2") else 0.0
    down, up = np.maximum(P, 0.0), np.maximum(-P, 0.0)
    return Phi1 + up * R1, Phi + down * R, (Phi1 + down * R1) * us + chi * R1 * P * g, -chi * R * P * g


def transforms(model: str, s, P, R, Phi, R1, Phi1, g=0.0, us=1.0):
    """(U1, U2) of the scaled problem for complex s."""
    H1, H2, G1, G2, product = face_coefficients(model, s, P)
    e1, e2, f1, f2 = _system(model, P, R, Phi, R1, Phi1, g, us)
    r1, r2 = 1.0 + f1 / s, f2 / s
    D = (s + e1) * (s + e2) + (s + e1) * R * G2 + (s + e2) * R1 * H1 + R1 * R * product
    return ((s + e2 + R * G2) * r1 + R1 * H2 * r2) / D, ((s + e1 + R1 * H1) * r2 + R * G1 * r1) / D


def _prepare(P, T, R, Phi, R1, Phi1, gamma, sigma):
    gamma = np.asarray(gamma, dtype=float)
    g = gamma / (1.0 - gamma)
    us = (np.asarray(sigma, dtype=float) - gamma) / (1.0 - gamma)
    values = (P, T, R, Phi, R1, Phi1, g, us)
    return np.broadcast_shapes(*(np.shape(v) for v in values)), [a.ravel() for a in _broadcast(*values)]


def _in_chunks(function, shape, arrays):
    out = np.empty(arrays[0].size)
    for start in range(0, out.size, CHUNK):
        k = slice(start, start + CHUNK)
        out[k] = function(*(a[k] for a in arrays))
    return out.reshape(shape)


def _arrival_saddle(model, P, T, R, Phi, R1, Phi1, g, us):
    """Inverse of R G1 r1 / D along Re beta = mu, as column_exact._saddle."""
    p = P if model == "M0" else np.zeros_like(P)
    root, half = np.sqrt(T), 0.5 * np.abs(p)
    mu = np.maximum(0.5 / T, half + 1.0 / root)
    u = (np.arange(int(round(SADDLE_END / SADDLE_STEP)) + 1) * SADDLE_STEP)[:, None]
    y = u / root
    beta = mu + 1j * y
    s = (mu - half + 1j * y) * (mu + half + 1j * y)
    H1, _, _, G2, product = face_coefficients(model, s, P)
    e1, e2, f1, _ = _system(model, P, R, Phi, R1, Phi1, g, us)
    D = (s + e1) * (s + e2) + (s + e1) * R * G2 + (s + e2) * R1 * H1 + R1 * R * product
    scaled_G1 = 2.0 * beta / -np.expm1(-2.0 * beta)                               # G1 without e^{p/2 - beta}
    values = np.real(R * scaled_G1 * (1.0 + f1 / s) / D * 2.0 * beta * np.exp(-u * u + 1j * y * (2.0 * mu * T - 1.0)))
    values[0] *= 0.5
    return SADDLE_STEP / root / np.pi * np.sum(values, axis=0) * np.exp(0.5 * p - mu + (mu - half) * (mu + half) * T)


def _u2_inverted(model, method):
    def function(P, T, R, Phi, R1, Phi1, g, us):
        p = P if model == "M0" else np.zeros_like(P)
        if method == "auto":
            saddle = (np.abs(p) * T - 1.0) / np.sqrt(T) <= SADDLE_LIMIT
        else:
            saddle = np.full(P.size, {"saddle": True, "talbot": False}[method])
        out = np.empty(P.size)
        for flag in (True, False):
            k = np.flatnonzero(saddle == flag)
            if not k.size:
                continue
            a = [v[k] for v in (P, R, Phi, R1, Phi1, g, us)]
            if flag:
                out[k] = _arrival_saddle(model, a[0], T[k], *a[1:])
                if model == "M1" and np.any(a[0] * a[5] != 0.0):
                    def source(s):
                        H1, _, _, G2, product = face_coefficients(model, s, a[0])  # noqa: B023
                        p_, r, f, r1, f1, g_, u_ = a                               # noqa: B023
                        e1, e2, _, second = _system(model, p_, r, f, r1, f1, g_, u_)
                        D = (s + e1) * (s + e2) + (s + e1) * r * G2 + (s + e2) * r1 * H1 + r1 * r * product
                        return (s + e1 + r1 * H1) * second / (s * D)

                    out[k] += _talbot_sum(source, T[k])
            else:
                out[k] = _talbot_sum(lambda s: transforms(model, s, *a)[1], T[k])  # noqa: B023
        return out
    return function


# ------------------------------------------------------------------ closed solution of M2 and M2a
def _phi1(x):
    small = np.abs(x) < 1e-8
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 + 0.5 * x, np.expm1(safe) / safe)


def _phi1_slope(x):
    """Derivative of phi1; power series for |x| < 0.5."""
    small = np.abs(x) < 0.5
    safe = np.where(small, 1.0, x)
    closed = ((safe - 1.0) * np.exp(safe) + 1.0) / (safe * safe)
    series, term, inside = np.zeros_like(x), np.full_like(x, 0.5), np.where(small, x, 0.0)
    for k in range(1, 18):                                                        # sum k x^(k-1)/(k+1)!
        series = series + k * term
        term = term * inside / (k + 2.0)
    return np.where(small, series, closed)


def _phi1_difference(x, y):
    """(phi1(x) - phi1(y))/(x - y); Gauss quadrature of the slope where x and y are close."""
    d = x - y
    close = np.abs(d) < 0.1 * np.maximum(1.0, np.maximum(np.abs(x), np.abs(y)))
    quotient = (_phi1(x) - _phi1(y)) / np.where(close, 1.0, d)
    mean = sum(w * _phi1_slope(y + t * d) for t, w in zip(_NODES, _WEIGHTS))
    return np.where(close, mean, quotient)


def _closed(model, which):
    def function(P, T, R, Phi, R1, Phi1, g, us):
        H1, H2, G1, G2, _ = face_coefficients(model, 0.0, P)
        e1, e2, f1, f2 = _system(model, P, R, Phi, R1, Phi1, g, us)
        a11, a12, a21, a22 = -(e1 + R1 * H1), R1 * H2, R * G1, -(e2 + R * G2)
        chi = 1.0 if model == "M2" else 0.0
        # A u(0) + f with u(0) = (1, 0), without the subtraction Phi1 - Phi1
        v1 = Phi1 * (us - 1.0) + R1 * (np.maximum(P, 0.0) * us - np.maximum(-P, 0.0) - H1 + chi * P * g)
        v2 = a21 + f2
        half = 0.5 * (a11 - a22)
        q = np.sqrt(half * half + a12 * a21)
        fast = 0.5 * (a11 + a22) - q
        determinant = e1 * e2 + e1 * R * G2 + e2 * R1 * H1
        slow = np.where(fast != 0.0, determinant / np.where(fast != 0.0, fast, 1.0), 0.0)
        near_lower = np.where(half >= 0.0, fast, slow)                            # eigenvalue next to a22
        other = np.where(half >= 0.0, slow, fast)
        scale = q + np.abs(half)
        shift = np.where(scale > 0.0, a12 * a21 / np.where(scale > 0.0, scale, 1.0), 0.0)
        lower_shift = np.where(half >= 0.0, shift, -shift)                        # a22 - near_lower
        first, slope = _phi1(near_lower * T), _phi1_difference(other * T, near_lower * T)
        if which == 2:
            return T * (first * v2 + slope * T * (a21 * v1 + lower_shift * v2))
        return 1.0 + T * (first * v1 + slope * T * ((2.0 * half + lower_shift) * v1 + a12 * v2))
    return function


# ------------------------------------------------------------------ public functions
def lower_concentration(model: str, P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike, R1: ArrayLike, Phi1: ArrayLike,
                        gamma: ArrayLike = 0.0, sigma: ArrayLike = 1.0, method: str = "auto") -> FloatArray:
    """u2 = (c2 - c_b)/(c1(0) - c_b). method: auto, saddle, talbot (M0, M1) or inversion (M2, M2a by Talbot)."""
    _check(model)
    shape, arrays = _prepare(P, T, R, Phi, R1, Phi1, gamma, sigma)
    if model in ("M2", "M2a"):
        if method == "inversion":
            return _in_chunks(lambda p, t, *a: _talbot_sum(lambda s: transforms(model, s, p, *a)[1], t), shape, arrays)
        return _in_chunks(_closed(model, 2), shape, arrays)
    return _in_chunks(_u2_inverted(model, method), shape, arrays)


def upper_concentration(model: str, P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike, R1: ArrayLike, Phi1: ArrayLike,
                        gamma: ArrayLike = 0.0, sigma: ArrayLike = 1.0, method: str = "auto") -> FloatArray:
    """u1 = (c1 - c_b)/(c1(0) - c_b)."""
    _check(model)
    shape, arrays = _prepare(P, T, R, Phi, R1, Phi1, gamma, sigma)
    if model in ("M2", "M2a") and method != "inversion":
        return _in_chunks(_closed(model, 1), shape, arrays)
    return _in_chunks(lambda p, t, *a: _talbot_sum(lambda s: transforms(model, s, p, *a)[0], t), shape, arrays)


def aquitard_salt(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike, R1: ArrayLike, Phi1: ArrayLike,
                  gamma: ArrayLike = 0.0, sigma: ArrayLike = 1.0, nodes: int = 24) -> FloatArray:
    """Salt of the aquitard above c_b in M0, units n' b' Delta: integral of the profile over the depth.

    The transformed profile is e^{P z/2} [U1 sinh(beta (1 - z)) + U2 e^{-P/2} sinh(beta z)]/sinh(beta), beta = w/2;
    it is integrated by Gauss quadrature, not through the salt balance."""
    shape, arrays = _prepare(P, T, R, Phi, R1, Phi1, gamma, sigma)
    z, weight = np.polynomial.legendre.leggauss(nodes)
    z, weight = 0.5 * (z + 1.0), 0.5 * weight

    def function(p, t, *a):
        def profile(s):
            U1, U2 = transforms("M0", s, p, *a)
            beta = np.sqrt(0.25 * p * p + s)
            below = -np.expm1(-2.0 * beta)
            total = 0.0
            for x, w in zip(z, weight):
                upper = np.exp(-beta * x) * -np.expm1(-2.0 * beta * (1.0 - x)) / below
                lower = np.exp(-beta * (1.0 - x)) * -np.expm1(-2.0 * beta * x) / below
                total = total + w * np.exp(0.5 * p * x) * (U1 * upper + U2 * np.exp(-0.5 * p) * lower)
            return total
        return _talbot_sum(profile, t)
    return _in_chunks(function, shape, arrays)


def boundary_salt(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike, R1: ArrayLike, Phi1: ArrayLike,
                  gamma: ArrayLike = 0.0, sigma: ArrayLike = 1.0) -> tuple[FloatArray, FloatArray]:
    """(net salt, gross salt) through the lateral boundaries of both aquifers up to T in M0, units n' b' Delta.

    Concentrations are counted from c_b, as in u."""
    shape, arrays = _prepare(P, T, R, Phi, R1, Phi1, gamma, sigma)
    parts = []
    for sign in (1.0, -1.0):
        def function(p, t, r, f, r1, f1, g, us):
            e1, e2, source, _ = _system("M0", p, r, f, r1, f1, g, us)

            def flow(s):
                U1, U2 = transforms("M0", s, p, r, f, r1, f1, g, us)
                return source / (r1 * s * s) - sign * (e1 / r1 * U1 + e2 / r * U2) / s  # noqa: B023
            return _talbot_sum(flow, t)
        parts.append(_in_chunks(function, shape, arrays))
    return parts[0], parts[1]


def direct_transforms(model: str, s, P, R, Phi, R1, Phi1, gamma, sigma):
    """(C1, C2) in units of c1(0) from the equations for c itself.

    The aquitard starts at c_b, so its solution is c_b/s plus the response to C1 - c_b/s and C2 - c_b/s:
        j+ = chi0 P c_b/s + H1 (C1 - c_b/s) - H2 (C2 - c_b/s), j- the same with G1, G2,
    chi0 = 1 where the model keeps the advective flux of a uniform state (M0, M2a)."""
    H1, H2, G1, G2, _ = face_coefficients(model, s, P)
    keeps = P if model in ("M0", "M2a") else 0.0 * P
    down, up = np.maximum(P, 0.0), np.maximum(-P, 0.0)
    a11, a22 = s + Phi1 + R1 * up + R1 * H1, s + Phi + R * down + R * G2
    r1 = 1.0 + (Phi1 + R1 * down) * sigma / s - R1 * (keeps - H1 + H2) * gamma / s
    r2 = gamma + (Phi + R * up) * gamma / s + R * (keeps - G1 + G2) * gamma / s
    D = a11 * a22 - R1 * H2 * R * G1
    return (a22 * r1 + R1 * H2 * r2) / D, (a11 * r2 + R * G1 * r1) / D


def direct_concentrations(model: str, P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike, R1: ArrayLike, Phi1: ArrayLike,
                          gamma: ArrayLike, sigma: ArrayLike = 1.0) -> tuple[FloatArray, FloatArray]:
    """(c1, c2)/c1(0) from ``direct_transforms``; also valid for gamma = 1, where the shift has no scale."""
    _check(model)
    P, T, R, Phi, R1, Phi1, gamma, sigma = _broadcast(P, T, R, Phi, R1, Phi1, gamma, sigma)
    a = [v.ravel() for v in (P, R, Phi, R1, Phi1, gamma, sigma)]
    return tuple(_talbot_sum(lambda s: direct_transforms(model, s, *a)[i], T.ravel()).reshape(P.shape) for i in (0, 1))  # noqa: B023


# ------------------------------------------------------------------ steady state
def _bernoulli(x):
    """B(x) = x/(e^x - 1), B(0) = 1."""
    x = np.asarray(x, dtype=float)
    safe = np.where(x == 0.0, 1.0, x)
    return np.where(x == 0.0, 1.0, safe / np.expm1(safe))


def steady_concentrations(model: str, P: ArrayLike, R: ArrayLike, Phi: ArrayLike, R1: ArrayLike, Phi1: ArrayLike,
                          gamma: ArrayLike = 0.0, sigma: ArrayLike = 1.0) -> tuple[FloatArray, FloatArray]:
    """Steady (u1, u2): limit of s (U1, U2) for s -> 0. The system must have an outflow (D(0) > 0).

    The initial state drops out; M0 and M2a have the same steady state, and so have M1 and M2."""
    _check(model)
    shape, (P, _, R, Phi, R1, Phi1, g, us) = _prepare(P, 1.0, R, Phi, R1, Phi1, gamma, sigma)
    H1, H2, G1, G2, _ = face_coefficients("M2a" if model in ("M0", "M2a") else "M2", 0.0, P)
    e1, e2, f1, f2 = _system(model, P, R, Phi, R1, Phi1, g, us)
    D = e1 * e2 + e1 * R * G2 + e2 * R1 * H1
    if np.any(D <= 0.0):
        raise ValueError("no outflow from the column: the steady state depends on the initial salt")
    return (((e2 + R * G2) * f1 + R1 * H2 * f2) / D).reshape(shape), (((e1 + R1 * H1) * f2 + R * G1 * f1) / D).reshape(shape)


def source_factor(P: ArrayLike, R1: ArrayLike, Phi1: ArrayLike, gamma: ArrayLike, u_s: ArrayLike) -> FloatArray:
    """K = [(Phi1 + R1 P+) u_s - e1 P g]/[(Phi1 + R1 P+) u_s B(-P)]: the part of 1 + eps_inf without R and Phi.

    Phi1 = R1 = 0 is the constant source c1(0), i.e. u_s = 1. Where the steady source excess is not
    positive K is infinite for P != 0; K = 1 for P = 0."""
    P, R1, Phi1, gamma, u_s = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (P, R1, Phi1, gamma, u_s)))
    constant = (R1 == 0.0) & (Phi1 == 0.0)
    e1 = np.where(constant, 1.0, Phi1 + R1 * np.maximum(-P, 0.0))
    supply = np.where(constant, 1.0, (Phi1 + R1 * np.maximum(P, 0.0)) * u_s)
    positive = supply > 0.0
    ratio = e1 / np.where(positive, supply, 1.0)
    K = np.where(positive, (1.0 - P * gamma / (1.0 - gamma) * ratio) / _bernoulli(-P), np.inf)
    return np.where(P == 0.0, 1.0, K)


def steady_error_two_reservoir(P: ArrayLike, R: ArrayLike, Phi: ArrayLike, R1: ArrayLike, Phi1: ArrayLike,
                               gamma: ArrayLike = 0.0, u_s: ArrayLike = 1.0) -> FloatArray:
    """eps_inf of M1 and M2: 1 + eps_inf = K D0/D2. With x = Phi/R + P+

        D0/D2 = [x (e1 + R1 B(-P)) + e1 B(P)]/[x (e1 + R1) + e1]."""
    P, R, Phi, R1, Phi1 = (np.asarray(v, dtype=float) for v in (P, R, Phi, R1, Phi1))
    e1 = np.where((R1 == 0.0) & (Phi1 == 0.0), 1.0, Phi1 + R1 * np.maximum(-P, 0.0))
    x = Phi / R + np.maximum(P, 0.0)
    top, bottom = x * (e1 + R1 * _bernoulli(-P)) + e1 * _bernoulli(P), x * (e1 + R1) + e1
    known = bottom > 0.0
    quotient = np.where(known, top / np.where(known, bottom, 1.0), np.nan)
    return source_factor(P, R1, Phi1, gamma, u_s) * quotient - 1.0


def steady_supremum(P: ArrayLike, gamma: ArrayLike, u_s: ArrayLike, R1: ArrayLike, Phi1: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """(|eps_inf| at Phi = 0, limit of |eps_inf| for Phi/R -> infinity); A_2 is the larger one.

    D0/D2 is a linear fractional function of x = Phi/R + P+ with a derivative of constant sign,
    the sign of e1 [e1 (1 - B(P)) + R1 P]; therefore |K D0/D2 - 1| has its supremum at an end of x."""
    P, gamma, u_s, R1, Phi1 = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (P, gamma, u_s, R1, Phi1)))
    K = source_factor(P, R1, Phi1, gamma, u_s)
    e1 = np.where((R1 == 0.0) & (Phi1 == 0.0), 1.0, Phi1 + R1 * np.maximum(-P, 0.0))
    x = np.maximum(P, 0.0)
    first = (x * (e1 + R1 * _bernoulli(-P)) + e1 * _bernoulli(P)) / np.where(x * (e1 + R1) + e1 > 0.0, x * (e1 + R1) + e1, 1.0)
    last = (e1 + R1 * _bernoulli(-P)) / np.where(e1 + R1 > 0.0, e1 + R1, 1.0)
    still = P == 0.0
    return np.where(still, 0.0, np.abs(K * np.where(still, 1.0, first) - 1.0)), np.where(still, 0.0, np.abs(K * np.where(still, 1.0, last) - 1.0))
