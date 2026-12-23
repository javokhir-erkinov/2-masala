"""Series 19: targeted search for gamma between 0.5 and 0.95 (post hoc).

The search of t14d_excess (function search, called, not written again) with its settings and a new seed;
the random ranges of t14d_confirm.json are used with gamma replaced by the range of the config. Only
f = 0.7, models M1 and M2, levels 5% and 1%. The best point of each search is computed again with the two
inversions (saddle, talbot), as in t14d_excess.

Output: results/json/t19_gamma_high.json.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14d_excess import search


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 19: search with a high background concentration.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t19_audit_v08.json")
    q = settings["gamma_high"]
    confirm = load(settings["criterion_config"])
    source, hashes = D.settings_of(confirm), D.check_hashes(confirm)
    excess = copy.deepcopy(load("t14d_excess.json"))
    excess["search"]["seed"] = int(q["seed"])
    wide = copy.deepcopy(confirm)
    wide["random"]["gamma"] = [float(v) for v in q["gamma"]]
    logger = logger_for("t19_gamma_high", args.log_dir / f"{q['output']}.log")
    try:
        c = confirm["criterion"]["shares_f"].index(float(q["f"]))
        groups = [g for g in D.groups(confirm) if g[0] == c]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            found = list(pool.map(search, [(excess, wide, source, g) for g in groups]))
        for r in found:
            r["inversion_difference"] = max(abs(v - r["largest_error_found"]) for v in r["error_by_inversion"].values())
        audit = [{"model": r["model"], "level": r["level"], "computed_percent": 100.0 * r["largest_error_found"], "audit_percent": q["audit_M2_percent"][f"{r['level']:g}"] if r["model"] == "M2" else None}
                 for r in found]
        result = {"description": "targeted search for gamma 0.5-0.95", "status": q["status"], "hashes": hashes, "seed": q["seed"], "gamma": q["gamma"],
                  "ranges": wide["random"], "search_settings": excess["search"], "search": found, "violations": sum(int(r["violated"]) for r in found), "audit": audit}
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        for r in found:
            note(logger, str({k: v for k, v in r.items() if k != "largest_error_by_iteration"}))
        note(logger, f"{time.perf_counter() - started:.0f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
