"""Series 14d: the criterion Df with its domain, as written in configs/t14d_confirm.json.

The formula is not repeated here: t14c_criteria.estimates of series 14c is called with the
configuration of series 14c. The domain 0 < u_s <= 1 is added; u_lb >= f and T >= 5 are part of the
called function. check_hashes refuses to run if a function or the configuration has changed.
"""

from __future__ import annotations

import hashlib
import inspect
from importlib import import_module
from typing import Any

import numpy as np

from . import t14c_criteria as C
from ._common import CONFIGS, load


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_hashes(confirm: dict[str, Any]) -> dict[str, Any]:
    """Compare the sources of the criterion with the hashes written down before the results."""
    c = confirm["criterion"]
    found = {"source_config": text_hash((CONFIGS / c["source_config"]).read_text(encoding="utf-8"))}
    expected = {"source_config": c["source_config_sha256"]} | c["function_sha256"]
    for name in c["function_sha256"]:
        module, function = name.rsplit(".", 1)
        found[name] = text_hash(inspect.getsource(getattr(import_module(module), function)))
    different = [k for k in expected if expected[k] != found[k]]
    if different:
        raise SystemExit(f"the criterion differs from the committed one: {different}")
    return {"checked": len(expected), "identical": True}


def settings_of(confirm: dict[str, Any]) -> dict[str, Any]:
    """The configuration of series 14c, which holds the constants of Df."""
    return load(confirm["criterion"]["source_config"])


def in_domain(confirm: dict[str, Any], u_s) -> np.ndarray:
    d = confirm["criterion"]["domain"]
    return (np.asarray(u_s) > float(d["u_s_above"])) & (np.asarray(u_s) <= float(d["u_s_up_to"]) + float(d["u_s_rounding"]))


def df_estimates(confirm, source, P, T, R1, Phi1, gamma, sigma, domain: bool = True) -> dict[float, np.ndarray]:
    """Estimate of Df for every f, infinite where the criterion does not apply.

    domain=False leaves out only the condition on u_s (study beyond the domain)."""
    values = C.estimates(source, P, T, R1, Phi1, gamma, sigma)
    out = {float(f): values[f"D{f:g}"] for f in confirm["criterion"]["shares_f"]}
    if domain:
        inside = in_domain(confirm, C.excess_share(gamma, sigma))
        out = {f: np.where(inside, v, np.inf) for f, v in out.items()}
    return out


def groups(confirm: dict[str, Any]) -> list[tuple[int, int, int]]:
    """(share, model, level) indices in a fixed order."""
    return [(c, m, n) for c in range(len(confirm["criterion"]["shares_f"])) for m in range(len(confirm["models"])) for n in range(len(confirm["levels"]))]


def head(confirm: dict[str, Any], group: tuple[int, int, int]) -> dict[str, Any]:
    c, m, n = group
    return {"f": confirm["criterion"]["shares_f"][c], "model": confirm["models"][m], "level": confirm["levels"][n]}
