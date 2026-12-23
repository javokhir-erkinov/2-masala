"""Series 14b: the column between two mixed reservoirs and the hypotheses H1-H3.

Dimensionless problem and scaling of aquisalt.column_two_reservoir; hypotheses, grids, levels and
seeds in configs/t14b_two_reservoir.json (committed before the results). Parts:
  inversion    M0 and M1 against mpmath de Hoog (30 digits) at random points, M2 and M2a closed against Talbot
  H1           closed supremum A(Pe', gamma) of the steady error; formula, supremum over Phi/R, time
  kappa        storage effect of the finite upper aquifer at Pe' = 0 and the tightest min(a, b/(Phi1 T))
  advective    advective part of E_up
  H3           criterion and bound on the main and the sensitivity grid
  boundary     the limit of the criterion itself at R1 = 0, beside series 14a
  random       H3 and the tight factor at random points off the grid

Output: results/json/t14b_two_reservoir.json, t14b_two_reservoir.npz,
results/csv/t14b_h3_violations.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import asymptotics as A
from aquisalt import column_two_reservoir as W
from aquisalt.column_exact import SADDLE_LIMIT

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace, where_max

AXES = ("sign", "Pe_prime", "R1", "Phi1", "R", "Phi", "T")
COLUMNS = ("part", "model", "check", "level", "sigma", "gamma", "Pe_prime", "sign", "R1", "Phi1", "R", "Phi", "T", "eps", "bound", "excess_pp")
EXCESS_FLOOR = 1e-12          # rounding of eps and of the bound; not a tolerance of the criterion


# ------------------------------------------------------------------ closed expressions of the hypotheses
def advective_supremum(Pe, gamma):
    """A(Pe', gamma) = exp(Pe') (1 + Pe' gamma/(1 - gamma)) - 1."""
    x = np.asarray(Pe, dtype=float) * np.asarray(gamma, dtype=float) / (1.0 - np.asarray(gamma, dtype=float))
    return np.expm1(Pe) * (1.0 + x) + x


def flushing(Phi1, T):
    """min(1, 1/(Phi1 T)); 1 for Phi1 = 0."""
    return 1.0 / np.maximum(1.0, np.asarray(Phi1, dtype=float) * T)


def upper_term(R1, Pe, T, gamma, Phi1):
    """E_up of H2."""
    return R1 * (1.0 + Pe * T / (1.0 - gamma)) * flushing(Phi1, T)


def steady_error(P, R, Phi, gamma):
    """Steady eps of M1 and M2 with constant c1: Eq. (16) with the background factor of series 14a."""
    return (1.0 - P * gamma / (1.0 - gamma)) * (1.0 + A.steady_error(P, R, Phi)) - 1.0


# ------------------------------------------------------------------ inversion control
def _reference(job):
    import mpmath as mp

    model, digits, P, T, R, Phi, R1, Phi1, gamma, sigma = job
    with mp.workdps(digits):
        p0, r, f, r1, f1, gm, sg = (mp.mpf(v) for v in (P, R, Phi, R1, Phi1, gamma, sigma))
        g, us = gm / (1 - gm), (sg - gm) / (1 - gm)
        p, chi = (p0, 0) if model == "M0" else (mp.mpf(0), 1)
        down, up = max(p0, mp.mpf(0)), max(-p0, mp.mpf(0))

        def F(s):
            w = mp.sqrt(p * p + 4 * s)
            co, si = w / 2 * mp.coth(w / 2), w / 2 / mp.sinh(w / 2)
            H1, H2, G1, G2 = co + p / 2, si * mp.exp(-p / 2), si * mp.exp(p / 2), co - p / 2
            a11, a22 = s + f1 + r1 * up + r1 * H1, s + f + r * down + r * G2
            b1, b2 = 1 + (f1 + r1 * down) * us / s + chi * r1 * p0 * g / s, -chi * r * p0 * g / s
            return (a11 * b2 + r * G1 * b1) / (a11 * a22 - r1 * H2 * r * G1)

        return float(mp.re(mp.invertlaplace(F, mp.mpf(T), method="dehoog")))


def inversion(settings: dict[str, Any], workers: int) -> dict[str, Any]:
    q = settings["inversion_control"]
    rng, n = np.random.default_rng(int(q["seed"])), int(q["points"])

    def log_uniform(limits):
        return limits[0] * (limits[1] / limits[0]) ** rng.random(n)

    p = {"P": log_uniform(q["Pe_prime"]) * np.where(rng.random(n) < 0.5, 1.0, -1.0)}
    for key in ("T", "R", "Phi", "R1", "Phi1"):
        p[key] = log_uniform(q[key])
    zero = float(q["zero_share_of_Phi_and_Phi1"])
    for key in ("Phi", "Phi1"):
        p[key] = np.where(rng.random(n) < zero, 0.0, p[key])
    for key in ("gamma", "sigma"):
        p[key] = q[key][0] + (q[key][1] - q[key][0]) * rng.random(n)
    limit = float(q["explain_above"])
    out: dict[str, Any] = {"points": n, "rows": []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for model in ("M0", "M1"):
            jobs = [(model, int(q["digits"]), *(float(v[k]) for v in p.values())) for k in range(n)]
            exact = np.array(list(pool.map(_reference, jobs, chunksize=10)))
            for method in ("auto", "talbot"):
                value = W.lower_concentration(model, **p, method=method)
                rel = np.abs(value / exact - 1.0)
                k = int(np.argmax(rel))
                far = rel > limit
                out["rows"].append({"model": model, "method": method, "max_relative_difference": float(rel[k]), "median": float(np.median(rel)),
                                    "at": {a: float(v[k]) for a, v in p.items()} | {"u2": float(exact[k])}, "points_above_limit": int(far.sum()),
                                    "largest_u2_above_limit": float(np.abs(exact[far]).max()) if far.any() else None,
                                    "max_absolute_difference_above_limit": float(np.abs(value - exact)[far].max()) if far.any() else None,
                                    "max_relative_difference_defined": float(rel[np.abs(exact) >= float(settings["undefined_fraction"])].max())})
    out["saddle_share"] = {m: float(np.mean((np.abs(p["P"] if m == "M0" else 0.0 * p["P"]) * p["T"] - 1.0) / np.sqrt(p["T"]) <= SADDLE_LIMIT)) for m in ("M0", "M1")}
    for model in ("M2", "M2a"):
        closed, numeric = W.lower_concentration(model, **p), W.lower_concentration(model, **p, method="inversion")
        rel = np.abs(numeric / closed - 1.0)
        k = int(np.argmax(rel))
        out["rows"].append({"model": model, "method": "closed against Talbot", "max_relative_difference": float(rel[k]), "median": float(np.median(rel)),
                            "at": {a: float(v[k]) for a, v in p.items()} | {"u2": float(closed[k])}, "points_above_limit": int((rel > limit).sum())})
    return out


# ------------------------------------------------------------------ H1
def hypothesis_1(settings: dict[str, Any], say) -> dict[str, Any]:
    q = settings["H1_check"]
    rng, n = np.random.default_rng(int(q["seed"])), int(q["formula_points"])

    def log_uniform(limits):
        return limits[0] * (limits[1] / limits[0]) ** rng.random(n)

    Pe, R, Phi = log_uniform(q["Pe_prime"]), log_uniform(q["R"]), log_uniform(q["Phi"])
    gamma = q["gamma"][0] + (q["gamma"][1] - q["gamma"][0]) * rng.random(n)
    bound = advective_supremum(Pe, gamma)
    down_bound = Pe / ((1.0 - gamma) * (1.0 + Pe))
    up0, down0 = steady_error(-Pe, R, 0.0, gamma), steady_error(Pe, R, 0.0, gamma)
    up, down = np.abs(steady_error(-Pe, R, Phi, gamma)), np.abs(steady_error(Pe, R, Phi, gamma))
    formula = {"points": n, "max_abs_difference_up_Phi_0": float(np.abs(up0 - bound).max()), "max_relative_difference_up_Phi_0": float(np.abs(up0 / bound - 1.0).max()),
               "max_abs_difference_down_Phi_0": float(np.abs(-down0 - down_bound).max()), "max_relative_difference_down_Phi_0": float(np.abs(-down0 / down_bound - 1.0).max()),
               "random_Phi_above_A_up": int((up > bound * (1 + 1e-12)).sum()), "max_ratio_up": float((up / bound).max()),
               "random_Phi_above_formula_down": int((down > down_bound * (1 + 1e-12)).sum()), "max_ratio_down": float((down / down_bound).max())}
    s = q["supremum"]
    pe, phi = logspace(s["Pe_prime"]), logspace(s["Phi_over_R"])
    rows, curves = [], {"H1_Pe_prime": pe}
    for g in s["gamma"]:
        for sign, name, closed in ((-1.0, "up", advective_supremum(pe, g)), (1.0, "down", pe / ((1.0 - g) * (1.0 + pe)))):
            e = np.abs(steady_error(sign * pe[:, None], 1.0, phi[None, :], g))
            top, at = e.max(axis=1), phi[e.argmax(axis=1)]
            rows.append({"gamma": g, "direction": name, "max_relative_difference": float(np.abs(top / closed - 1.0).max()), "max_abs_difference": float(np.abs(top - closed).max()),
                         "maximum_always_at_Phi_0": bool((at == 0.0).all()), "Pe_prime_where_not_at_0": [float(x) for x in pe[at > 0.0]]})
            curves[f"H1_sup_{name}_g{g:g}"] = top
    say("H1: formula and supremum")
    t = q["time"]
    Pe_t, R_t, Phi_t, T_t = np.asarray(t["Pe_prime"], float), logspace(t["R"]), logspace(t["Phi"]), np.asarray(t["T"], float)
    floor = float(settings["undefined_fraction"])
    r, f, tt = R_t[:, None, None], Phi_t[None, :, None], T_t[None, None, :]
    base0 = W.lower_concentration("M0", 0.0, tt, r, f, 0.0, 0.0)
    e0 = np.where(base0 >= floor, np.abs(W.lower_concentration("M2", 0.0, tt, r, f, 0.0, 0.0) / base0 - 1.0), np.nan)
    S = np.nanmax(e0, axis=(0, 1))
    time_rows = []
    sg = np.array([1.0, -1.0])
    P = (sg[:, None] * Pe_t[None, :])[:, :, None, None, None]
    grid = (P, T_t[None, None, None, None, :], R_t[None, None, :, None, None], Phi_t[None, None, None, :, None])
    base = W.lower_concentration("M0", *grid, 0.0, 0.0)
    for g in t["gamma"]:
        for m in settings["models"]:
            e = np.where(base >= floor, np.abs(W.lower_concentration(m, *grid, 0.0, 0.0, g) / base - 1.0), np.nan)
            limit = advective_supremum(Pe_t, g)[None, :, None, None, None] + S
            over = e - limit
            w = where_max(over, {"sign": sg, "Pe_prime": Pe_t, "R": R_t, "Phi": Phi_t, "T": T_t})
            time_rows.append({"gamma": g, "model": m, "defined": int(np.isfinite(e).sum()), "above": int((over > EXCESS_FLOOR).sum()), "max_excess_pp": 100.0 * w["value"],
                              "at": {k: v for k, v in w.items() if k != "value"}, "max_ratio": float(np.nanmax(e / limit))})
    say("H1: time")
    return {"formula": formula, "supremum": rows, "S_exact": [{"T": float(a), "S_exact": float(b), "T_S_exact": float(a * b)} for a, b in zip(T_t, S)],
            "time": time_rows}, curves


# ------------------------------------------------------------------ grids
def grid_axes(g: dict[str, Any], models_grid: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    R = g["R"]
    return {"sign": np.asarray(g["signs"], float), "Pe_prime": np.asarray(g["Pe_prime"], float), "R1": np.asarray(g["R1"], float),
            "Phi1": np.asarray(g["Phi1"], float), "R": np.unique(np.concatenate((logspace(R), np.asarray(R["extra"], float)))),
            "Phi": np.asarray(g["Phi"], float), "T": np.asarray(g["T"], float)}


def _block(job):
    """u2 of M0, M1, M2 on R1 x Phi1 x R x Phi x T for one signed P (M1 and M2 at gamma = 0 and the part per g)."""
    P, sigma, R1, Phi1, R, Phi, T = job
    a = (P, T[None, None, None, None, :], R[None, None, :, None, None], Phi[None, None, None, :, None], R1[:, None, None, None, None], Phi1[None, :, None, None, None])
    out = {"M0": W.lower_concentration("M0", *a, 0.0, sigma)}
    for m in ("M1", "M2"):
        out[m] = W.lower_concentration(m, *a, 0.0, sigma)
        # sigma = 1: u_s = 1 for every gamma, so u2 is linear in g; gamma = 0.5 has g = 1
        out[m + "_g"] = W.lower_concentration(m, *a, 0.5, 1.0) - out[m] if sigma == 1.0 and P != 0.0 else np.zeros_like(out[m])
    return out


def fields(axes: dict[str, np.ndarray], sigma: float, pool) -> dict[str, np.ndarray]:
    """Arrays with the axes of AXES."""
    jobs = [(float(s * p), sigma, *(axes[k] for k in AXES[2:])) for s in axes["sign"] for p in axes["Pe_prime"]]
    blocks = list(pool.map(_block, jobs))
    shape = tuple(axes[k].size for k in AXES)
    return {k: np.stack([b[k] for b in blocks]).reshape(shape) for k in blocks[0]}


def errors_of(u: dict[str, np.ndarray], gamma: float, models) -> dict[str, np.ndarray]:
    g = gamma / (1.0 - gamma)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {m: (u[m] + g * u[m + "_g"]) / u["M0"] - 1.0 for m in models}


def mesh(axes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(zip(AXES, np.meshgrid(*(axes[k] for k in AXES), indexing="ij", sparse=True)))


def criterion_rows(settings, axes_or_points, eps, defined, gamma, sigma, part, listed) -> list[dict[str, Any]]:
    """H3 for one gamma and sigma; ``axes_or_points`` gives broadcastable coordinate arrays."""
    c, x = settings["criterion"], axes_or_points
    late = x["T"] >= float(c["T_min"])
    bound = advective_supremum(x["Pe_prime"], gamma) + float(c["A_storage"]) / x["T"] + upper_term(x["R1"], x["Pe_prime"], x["T"], gamma, x["Phi1"])
    bound = np.broadcast_to(bound, defined.shape)
    late = np.broadcast_to(late, defined.shape) & defined
    single = np.ones(defined.shape, bool)
    if "sign" in x and np.ndim(x["sign"]) > 1:                                   # P = 0 occurs once per sign on the grid
        single = np.broadcast_to((x["Pe_prime"] > 0.0) | (x["sign"] > 0.0), defined.shape)
    late = late & single
    nonlinear = float(settings["nonlinear_from_bound"])
    rows = []

    def largest(field, mask):
        if not mask.any():
            return None
        k = np.unravel_index(int(np.argmax(np.where(mask, field, -np.inf))), field.shape)
        return k

    def place(k):
        return {a: float(np.broadcast_to(x[a], defined.shape)[k]) for a in AXES} | {"gamma": float(np.broadcast_to(gamma, defined.shape)[k]), "sigma": float(sigma)}

    def where(bad):
        """State of the column at the violations: c1 of M0 (scaled), Phi1 and T; diagnostics only."""
        if not bad.any():
            return None
        at = {a: np.broadcast_to(x[a], defined.shape)[bad] for a in AXES}
        u1 = W.upper_concentration("M0", at["sign"] * at["Pe_prime"], at["T"], at["R"], at["Phi"], at["R1"], at["Phi1"], np.broadcast_to(gamma, defined.shape)[bad], sigma)
        return {"u1_M0": [float(u1.min()), float(np.median(u1)), float(u1.max())], "Phi1": [float(v) for v in np.unique(at["Phi1"])], "R1": [float(v) for v in np.unique(at["R1"])],
                "Phi": [float(v) for v in np.unique(at["Phi"])], "T": [float(v) for v in np.unique(at["T"])], "Pe_prime": [float(v) for v in np.unique(at["Pe_prime"])],
                "up": int(((at["sign"] < 0) & (at["Pe_prime"] > 0)).sum())}

    for m, e in eps.items():
        size = np.abs(e)
        for level in settings["levels"]:
            inside = late & (bound < level)
            bad = inside & (size >= level)
            k = largest(size, inside)
            rows.append({"model": m, "check": "criterion", "level": level, "nodes": int(inside.sum()), "max_abs_eps": float(size[k]) if k else None,
                         "at": place(k) if k else None, "violations": int(bad.sum()), "max_excess_pp": float(100.0 * (size[bad].max() - level)) if bad.any() else None,
                         "eps_positive": int((e[bad] > 0).sum()), "violations_where": where(bad)})
            for j in map(tuple, np.argwhere(bad)[:400]):
                listed.append({"part": part, "model": m, "check": "criterion", "level": level, **place(j), "eps": float(e[j]), "bound": float(bound[j]), "excess_pp": float(100.0 * (size[j] - level))})
        for name, region in (("bound_below_0.2", late & (bound < nonlinear)), ("bound_from_0.2", late & (bound >= nonlinear))):
            over = np.where(region, size - bound, -np.inf)
            bad = over > EXCESS_FLOOR
            k = largest(over, region)
            q = largest(size / bound, region)
            rows.append({"model": m, "check": name, "level": None, "nodes": int(region.sum()), "max_abs_eps": float(size[region].max()) if region.any() else None,
                         "violations": int(bad.sum()), "max_excess_pp": float(100.0 * over[k]) if k else None, "max_excess_at": place(k) if k else None,
                         "max_ratio": float((size / bound)[q]) if q else None, "max_ratio_at": place(q) if q else None,
                         "eps_positive": int((e[bad] > 0).sum()), "violations_where": where(bad)})
            order = np.argwhere(bad)
            if order.shape[0] > 400:
                order = order[np.argsort(-over[bad])[:400]]
            for j in map(tuple, order):
                listed.append({"part": part, "model": m, "check": name, "level": None, **place(j), "eps": float(e[j]), "bound": float(bound[j]), "excess_pp": float(100.0 * over[j])})
    return rows


# ------------------------------------------------------------------ section 4.2
def kappa(settings, axes, u, single) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray]:
    """kappa_s of M2 at Pe' = 0 on R1 x Phi1 x R x Phi x T."""
    floor = float(settings["undefined_fraction"])
    i = int(np.flatnonzero(axes["Pe_prime"] == 0.0)[0])
    base, quick = u["M0"][0, i], u["M2"][0, i]
    base0, quick0 = single["M0"][0, i], single["M2"][0, i]                        # R1 = 0
    ok = (base >= floor) & (base0 >= floor)
    R1, Phi1, T = axes["R1"][:, None, None, None, None], axes["Phi1"][None, :, None, None, None], axes["T"][None, None, None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(ok, (quick / base / (quick0 / base0) - 1.0) / R1, np.nan)
    ax = {a: axes[a] for a in AXES[2:]}
    product = np.broadcast_to(Phi1 * T, k.shape)
    factor = flushing(Phi1, T)
    late = np.broadcast_to(T >= float(settings["criterion"]["T_min"]), k.shape)
    values = np.unique(np.round(np.log10(np.where(product > 0, product, np.nan)[np.isfinite(k) & (product > 0)]), 9))
    rows = []
    for v in [None, *values]:
        near = (product == 0.0) if v is None else (product > 0) & (np.abs(np.log10(np.where(product > 0, product, 1.0)) - v) < 1e-6)
        for band, when in (("T_ge_5", late), ("all_T", np.ones(k.shape, bool))):
            x = k[near & when & np.isfinite(k)]
            if x.size:
                phi_t = 0.0 if v is None else float(10.0**v)
                rows.append({"Phi1_T": phi_t, "band": band, "nodes": int(x.size), "max": float(x.max()), "min": float(x.min()), "factor": float(flushing(phi_t, 1.0))})
    kl = np.where(late, k, np.nan)
    a = np.nanmax(kl)
    b = np.nanmax(np.where(product > 0, kl * product, np.nan))
    per = []
    for n, r1 in enumerate(axes["R1"]):
        an = where_max(kl[n], {x: ax[x] for x in AXES[3:]})
        bn = where_max(np.where(product[n] > 0, kl[n] * product[n], np.nan), {x: ax[x] for x in AXES[3:]})
        per.append({"R1": float(r1), "a": an["value"], "a_at": an, "b": bn["value"], "b_at": bn, "min": float(np.nanmin(kl[n])),
                    "max_over_min_1_PhiT": float(np.nanmax(kl[n] / factor[0]))})
    over = kl / factor
    result = {"nodes": int(np.isfinite(k).sum()), "nodes_T_ge_5": int(np.isfinite(kl).sum()), "max_T_ge_5": where_max(kl, ax), "min_T_ge_5": float(np.nanmin(kl)),
              "max_all_T": where_max(k, ax), "min_all_T": float(np.nanmin(k)), "ratio_to_min_1_PhiT_T_ge_5": where_max(over, ax), "nodes_above_min_1_PhiT_T_ge_5": int((over > 1.0 + EXCESS_FLOOR).sum()),
              "tight_factor": {"a": float(a), "b": float(b), "max_ratio_kappa_to_factor": float(np.nanmax(kl / np.minimum(a, np.where(product > 0, b / np.where(product > 0, product, 1.0), np.inf))))},
              "per_R1": per, "by_Phi1_T": rows}
    curve = [x for x in rows if x["band"] == "T_ge_5"]
    return result, {"kappa_Phi1_T": np.array([x["Phi1_T"] for x in curve]), "kappa_max": np.array([x["max"] for x in curve]), "kappa_min": np.array([x["min"] for x in curve])}, k


# ------------------------------------------------------------------ section 4.3
def advective_part(settings, axes, u, single, gammas) -> list[dict[str, Any]]:
    floor, t_min = float(settings["undefined_fraction"]), float(settings["advective_part"]["T_min"])
    x = mesh(axes)
    i = int(np.flatnonzero(axes["Pe_prime"] == 0.0)[0])
    later = [n for n in range(axes["Pe_prime"].size) if n != i]
    rows = []
    for g in gammas:
        one, two = errors_of(u, g, settings["models"]), errors_of(single, g, settings["models"])
        ok = (u["M0"] >= floor) & (single["M0"] >= floor)
        ok = ok & ok[:, [i]]
        scale = x["R1"] * x["Pe_prime"] / (1.0 - g) * np.minimum(x["T"], 1.0 / np.where(x["Phi1"] > 0, x["Phi1"], np.finfo(float).tiny))
        for m in settings["models"]:
            part = (one[m] - one[m][:, [i]]) - (two[m] - two[m][:, [i]])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(ok & (x["T"] >= t_min) & (x["Pe_prime"] > 0), np.abs(part) / scale, np.nan)
            for n, name in enumerate(("down", "up")):
                field = ratio[n][later]
                w = where_max(field, {"Pe_prime": axes["Pe_prime"][later]} | {a: axes[a] for a in AXES[2:]})
                rows.append({"gamma": g, "model": m, "direction": name, "nodes": int(np.isfinite(field).sum()), "max_ratio": w["value"],
                             "at": {k: v for k, v in w.items() if k != "value"}, "nodes_above_1": int((field > 1.0).sum()), "p95_ratio": float(np.nanpercentile(field, 95.0)),
                             "max_ratio_per_Pe_prime": {f"{p:g}": float(np.nanmax(field[j])) for j, p in enumerate(axes["Pe_prime"][later])}})
    return rows


# ------------------------------------------------------------------ section 4.6
def _limit_rows(job) -> list[dict[str, Any]]:
    settings, level, g, earlier = job
    q, c = settings["boundary_check"], settings["criterion"]
    T, R, Phi = logspace(q["T"]), logspace(q["R"]), logspace(q["Phi"])
    sg, rows = np.array([1.0, -1.0]), []
    room = level - float(c["A_storage"]) / T
    t, room = T[room > 0.0], room[room > 0.0]
    low, high = np.zeros(t.size), np.ones(t.size)
    for _ in range(200):                                                          # A(Pe', gamma) = room, increasing in Pe'
        middle = 0.5 * (low + high)
        above = advective_supremum(middle, g) > room
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    grid = (sg[:, None, None, None] * low[None, :, None, None], t[None, :, None, None], R[None, None, :, None], Phi[None, None, None, :])
    base = W.lower_concentration("M0", *grid, 0.0, 0.0)
    for m in ("M2", "M1"):
        e = np.where(base >= float(settings["undefined_fraction"]), np.abs(W.lower_concentration(m, *grid, 0.0, 0.0, g) / base - 1.0), np.nan)
        w = where_max(e, {"sign": sg, "T": t, "R": R, "Phi": Phi})
        w["Pe_prime"] = float(np.interp(w["T"], t, low))
        old = [x for x in earlier if x["gamma"] == g and x["level"] == level and x["model"] == m][0]
        rows.append({"gamma": g, "level": level, "model": m, "nodes": int(e.size), "defined": int(np.isfinite(e).sum()), "max_defined": w,
                     "excess_pp": float(100.0 * (w["value"] - level)), "nodes_above_level": int((e >= level).sum()),
                     "series_14a": {"max": old["max_defined"]["value"], "excess_pp": old["excess_pp"], "nodes_above_level": old["nodes_above_level"], "nodes": old["nodes"]}})
    return rows


def boundary(settings: dict[str, Any], pool) -> list[dict[str, Any]]:
    q = settings["boundary_check"]
    earlier = json.loads((JSON_DIR / q["source"]).read_text(encoding="utf-8"))["boundary"]
    return [x for rows in pool.map(_limit_rows, [(settings, level, g, earlier) for level in settings["levels"] for g in q["gamma"]]) for x in rows]


# ------------------------------------------------------------------ section 4.7
def random_check(settings: dict[str, Any], tight: dict[str, float], listed) -> dict[str, Any]:
    q = settings["random_check"]
    rng, n = np.random.default_rng(int(q["seed"])), int(q["points"])

    def log_uniform(limits):
        return limits[0] * (limits[1] / limits[0]) ** rng.random(n)

    x = {k: log_uniform(q[k]) for k in AXES[1:]}
    x["sign"] = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    gamma = q["gamma"][0] + (q["gamma"][1] - q["gamma"][0]) * rng.random(n)
    a = (x["sign"] * x["Pe_prime"], x["T"], x["R"], x["Phi"], x["R1"], x["Phi1"])
    floor = float(settings["undefined_fraction"])
    base = W.lower_concentration("M0", *a)
    eps = {m: W.lower_concentration(m, *a, gamma) / base - 1.0 for m in settings["models"]}
    rows = criterion_rows(settings, x, eps, base >= floor, gamma, 1.0, "random", listed)
    b = (0.0, x["T"], x["R"], x["Phi"])
    m0, m2 = (W.lower_concentration(m, *b, x["R1"], x["Phi1"]) for m in ("M0", "M2"))
    z0, z2 = (W.lower_concentration(m, *b, 0.0, 0.0) for m in ("M0", "M2"))
    ok = (m0 >= floor) & (z0 >= floor)
    k = (m2 / m0 / (z2 / z0) - 1.0)[ok] / x["R1"][ok]
    product = (x["Phi1"] * x["T"])[ok]
    factor = np.minimum(tight["a"], tight["b"] / product)
    plain = np.minimum(1.0, 1.0 / product)
    j = int(np.argmax(k / factor))
    place = {v: float(x[v][ok][j]) for v in ("R1", "Phi1", "R", "Phi", "T")}
    return {"points": n, "defined": int((base >= floor).sum()), "H3": rows,
            "kappa": {"points": int(ok.sum()), "max": float(k.max()), "min": float(k.min()), "above_tight_factor": int((k > factor).sum()), "max_ratio_to_tight_factor": float((k / factor)[j]), "at": place,
                      "above_min_1_PhiT": int((k > plain).sum()), "max_ratio_to_min_1_PhiT": float((k / plain).max())}}


def quick_numbers() -> list[dict[str, Any]]:
    """Quick check values, recomputed here."""
    def e(m, *a):
        return float(W.lower_concentration(m, *a) / W.lower_concentration("M0", *a) - 1.0)

    rows = [{"point": "R1=0, P=1e-3, R=0.233, Phi=0, T=6", "eps_M2": e("M2", 1e-3, 6.0, 0.233, 0.0, 0.0, 0.0), "stated": 0.0499}]
    up = [(r, e("M2", -0.04, 1000.0, r, 0.0, 0.01, 10.0)) for r in (1.0, 5.0, 10.0)]
    rows.append({"point": "Pe'=0.04 up, T=1000, Phi=0, R1=0.01, Phi1=10; R = 1, 5, 10", "eps_M2": [v for _, v in up], "stated": 0.04081})
    rows.append({"point": "P=-0.02, Phi1=0, R1=0.075, Phi=0.1, R=0.01, T=100", "eps_M2": e("M2", -0.02, 100.0, 0.01, 0.1, 0.075, 0.0), "stated": -0.138})
    k = [(e("M2", 1e-4, t, 5.0, 0.0, 0.01, 0.0) - e("M2", 1e-4, t, 5.0, 0.0, 0.0, 0.0)) / 0.01 for t in (5.0, 10.0, 100.0, 1000.0)]
    rows.append({"point": "kappa, P=1e-4, R1=0.01, Phi=Phi1=0, R=5; T = 5, 10, 100, 1000", "eps_M2": k, "stated": 0.998})
    rows.append({"point": "R1=0, gamma=0, T=1000, Pe'=0.04969 up, R=10, Phi=0", "eps_M2": e("M2", -0.04969, 1000.0, 10.0, 0.0, 0.0, 0.0), "stated": 0.05094})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14b: finite upper aquifer, dense check.")
    parser.add_argument("--config", default="t14b_two_reservoir.json")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14b_two_reservoir.log")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    logger = logger_for("t14b_two_reservoir", args.log)

    def say(text: str) -> None:
        note(logger, f"{text} ({time.perf_counter() - started:.0f} s)")

    try:
        result: dict[str, Any] = {"description": settings["description"], "definitions": settings["definitions"], "hypotheses": settings["hypotheses"],
                                  "quick_check": quick_numbers(), "inversion": inversion(settings, args.workers)}
        say("inversion")
        result["H1"], curves = hypothesis_1(settings, say)
        g = settings["main_grid"]
        axes = grid_axes(g)
        x, listed, floor = mesh(axes), [], float(settings["undefined_fraction"])
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            u = fields(axes, 1.0, pool)
            single = fields(axes | {"R1": np.array([0.0]), "Phi1": np.array([0.0])}, 1.0, pool)
            defined = u["M0"] >= floor
            result["main_grid"] = {"axes": axes, "nodes_per_gamma": int(defined.size), "defined_share": float(defined.mean())}
            say(f"main grid: {defined.size} nodes per gamma")
            result["kappa_s"], more, k = kappa(settings, axes, u, single)
            curves |= more
            say("kappa")
            result["advective_part"] = advective_part(settings, axes, u, single, g["gamma"])
            say("advective part")
            result["H3_main"] = {f"{v:g}": criterion_rows(settings, x, errors_of(u, v, settings["models"]), defined, v, 1.0, "main", listed) for v in g["gamma"]}
            say("H3 on the main grid")
            del u, single
            s = settings["sensitivity_grid"]
            coarse = {a: (v if a in ("sign", "Pe_prime") else v[::2]) for a, v in axes.items()} | {"Pe_prime": np.asarray(s["Pe_prime"], float)}
            result["sensitivity_grid"] = {"axes": coarse}
            result["H3_sensitivity"] = {}
            for sigma in s["sigma"]:
                v = fields(coarse, float(sigma), pool)
                ok = v["M0"] >= floor
                result["H3_sensitivity"][f"{sigma:g}"] = {"nodes": int(ok.size), "defined_share": float(ok.mean()),
                                                          "rows": criterion_rows(settings, mesh(coarse), errors_of(v, 0.0, settings["models"]), ok, 0.0, float(sigma), "sensitivity", listed)}
            say("H3 on the sensitivity grid")
            result["boundary"] = boundary(settings, pool)
            say("limit of the criterion")
        result["random"] = random_check(settings, result["kappa_s"]["tight_factor"], listed)
        result["violations_file"] = "results/csv/t14b_h3_violations.csv (at most 400 rows per model, check, gamma and sigma, largest first)"
        result["violations_listed"] = len(listed)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir / "t14b_two_reservoir.npz", **{f"axis_{a}": v for a, v in axes.items()}, kappa_s=k, **curves)
        with (args.csv_dir / "t14b_h3_violations.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(listed)
        save(args.out_dir / "t14b_two_reservoir.json", result, settings, started)
        say("written")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
