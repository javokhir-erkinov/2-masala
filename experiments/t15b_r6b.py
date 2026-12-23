"""T15b ratio redefined with the 6b density term (post-processing only).

r_6b = eps |c1 (h - z1) + c'_m b' + c2 (z_b - z_H)| / |h - H|  (configs/t15b_r6b.json).

No model is run. The T15c 6b runs (experiments/t15c_density_effect.py with
configs/t15c_density_6b.json) are read from their restart cache; a missing entry is an error.
The cache keeps q_L, h - H, c1 and c2 maps at the output times, not h or c'_m, so the column
term is recovered from the leakage law of the on run (viscosity off, delta = 1):

  q_L,on = K'/b' [(h - H)_on + eps S]  =>  eps S = q_L,on b'/K' - (h - H)_on.

Check: on the off run q_L,off b'/K' - (h - H)_off must be ~0 (same K'/b' as the package).
For comparison the old ratio r = eps |c1 - c2| b' / |h - H| is evaluated on the same columns.
Per case and output time: per r_6b bin the column count and the median and maximum of
|q_L,on - q_L,off| / |q_L,off|; the median of r_6b / r.
Output: results/json/t15b_r6b.json, results/csv/t15b_r6b.csv, results/log/t15b_r6b.log.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t15c_density_effect import COLUMN_KEYS, case_config


def cache_path(cache_dir: Path, name: str, *args) -> Path:
    """Same key as _common.cached_call."""
    digest = hashlib.sha256(json.dumps([name, args], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{name}_{digest}.pkl"


def read_cached(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"cache entry {path} missing: this script does not recompute")
    with path.open("rb") as stream:
        return pickle.load(stream)


def field(config: dict[str, Any], key: str, shape: tuple[int, int]) -> np.ndarray:
    return np.broadcast_to(np.asarray(config["fields"][key], dtype=float), shape).astype(float)


def main() -> None:
    parser = argparse.ArgumentParser(description="T15b ratio with the 6b density term, from the T15c 6b cache.")
    parser.add_argument("--config", default="t15b_r6b.json")
    parser.add_argument("--cache-dir", required=True, help="cache directory of the T15c 6b run")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t15b_r6b.json")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t15b_r6b.csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t15b_r6b.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t15b_r6b", args.log)
    try:
        settings = load(args.config)
        source = load(settings["source_config"])
        on_settings = dict(source["density_leakage"])
        on_settings.setdefault("aquifer_columns", False)
        if not on_settings["aquifer_columns"] or on_settings.get("viscosity", False):
            raise ValueError("the recovery needs the 6b expression with viscosity off (delta = 1)")
        off_settings = {**{k: v for k, v in on_settings.items() if k not in COLUMN_KEYS}, "enabled": False}
        eps = float(on_settings["epsilon"])
        half = float(source["central_half_width_m"])
        edges = np.asarray(settings["bin_edges"], dtype=float)
        tol = float(settings["check_tolerance_relative"])
        cache_dir = Path(args.cache_dir)
        cases: dict[str, Any] = {}
        csv_rows = []
        for case in source["cases"]:
            off_path = cache_path(cache_dir, "t15c", case, off_settings, half)
            on_path = cache_path(cache_dir, "t15c", case, on_settings, half)
            off, on = read_cached(off_path), read_cached(on_path)
            config = case_config(case)[0]
            grid = Grid.from_config(config)
            cond = field(config, "Kprime_m_per_day", grid.shape) / field(config, "bprime_m", grid.shape)
            bprime = field(config, "bprime_m", grid.shape)
            rows = []
            for a, b in zip(off["outputs"], on["outputs"]):
                assert a["time_day"] == b["time_day"]
                qa, qb = np.asarray(a["qL"]), np.asarray(b["qL"])
                dha, dhb = np.asarray(a["dh"]), np.asarray(b["dh"])
                scale = max(float(np.max(np.abs(dha))), 1e-300)
                check_off = float(np.max(np.abs(qa / cond - dha))) / scale
                eps_s = qb / cond - dhb
                dh = np.abs(dha)
                zero = dh == 0
                r6b = np.where(zero, np.inf, np.abs(eps_s) / np.where(zero, 1.0, dh))
                r_old = np.where(zero, np.inf, eps * np.abs(np.asarray(a["c1"]) - np.asarray(a["c2"])) * bprime
                                 / np.where(zero, 1.0, dh))
                relq = np.abs(qb - qa) / np.where(qa != 0, np.abs(qa), np.nan)
                ok = np.isfinite(r6b) & np.isfinite(r_old) & (r_old > 0)
                bins = []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    sel = (r6b >= lo) & (r6b < hi) & np.isfinite(relq)
                    bins.append({"r_low": float(lo), "r_high": float(hi), "columns": int(sel.sum()),
                                 "median_relative_qL_change": float(np.median(relq[sel])) if sel.any() else None,
                                 "max_relative_qL_change": float(np.max(relq[sel])) if sel.any() else None})
                    csv_rows.append([case["label"], repr(a["time_day"]), repr(float(lo)), repr(float(hi)), int(sel.sum()),
                                     repr(bins[-1]["median_relative_qL_change"]), repr(bins[-1]["max_relative_qL_change"])])
                rows.append({
                    "time_day": a["time_day"],
                    "check_off_relative": check_off,
                    "check_off_passes": check_off <= tol,
                    "eps_S_median_m": float(np.median(np.abs(eps_s))),
                    "eps_S_range_m": [float(np.min(eps_s)), float(np.max(eps_s))],
                    "r6b_median": float(np.median(r6b[np.isfinite(r6b)])) if np.isfinite(r6b).any() else None,
                    "r6b_share_above_0.1": float(np.mean(r6b > 0.1)),
                    "r6b_over_r_median": float(np.median(r6b[ok] / r_old[ok])) if ok.any() else None,
                    "r6b_over_r_range": [float(np.min(r6b[ok] / r_old[ok])), float(np.max(r6b[ok] / r_old[ok]))] if ok.any() else None,
                    "r6b_bins": bins,
                })
            cases[case["label"]] = {"cache_off": off_path.name, "cache_on": on_path.name, "rows": rows}
            last = rows[-1]
            note(logger, f"{case['label']}: t={last['time_day']} check_off {last['check_off_relative']:.3g}, "
                         f"r6b median {last['r6b_median']:.4g}, r6b/r median {last['r6b_over_r_median']:.4g}")
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case", "time_day", "r6b_low", "r6b_high", "columns", "median_relative_qL_change",
                             "max_relative_qL_change"])
            writer.writerows(csv_rows)
        save(args.json, {"description": settings["description"], "recovery": settings["recovery"],
                         "denominator": settings["denominator"], "density_settings": on_settings,
                         "all_checks_pass": all(r["check_off_passes"] for c in cases.values() for r in c["rows"]),
                         "cases": cases}, settings, started)
        note(logger, f"written {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
