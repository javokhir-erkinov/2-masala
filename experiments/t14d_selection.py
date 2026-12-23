"""Series 14d: the selection rule of f applied to the finished results.

The smallest f without a violation for M1 and M2 at both levels on the new product grid, at the random
and edge points and on the dense grids of t14d_bracket, all inside 0 < u_s <= 1; none if every f is
violated. The counts beyond u_s = 1 and the 2D results do not enter the rule.

Output: results/json/t14d_selection.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14d: selection of f.")
    parser.add_argument("--in-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, confirm = time.perf_counter(), load("t14d_confirm.json")
    D.check_hashes(confirm)
    logger = logger_for("t14d_selection", args.log_dir / "t14d_selection.log")
    try:
        grid = json.loads((args.in_dir / "t14d_factorial.json").read_text(encoding="utf-8"))
        dense = json.loads((args.in_dir / "t14d_bracket.json").read_text(encoding="utf-8"))
        sources = {"product grid": grid["totals"], **grid["random"], "dense grids": dense["criteria_on_dense_grids"]}
        rows, expected = [], len(confirm["models"]) * len(confirm["levels"])
        for f in confirm["criterion"]["shares_f"]:
            parts = []
            for name, table in sources.items():
                own = [r for r in table if r["f"] == f]
                if len(own) != expected:
                    raise ValueError(f"{name}: {len(own)} rows for f = {f}")
                parts += [{"source": name, "model": r["model"], "level": r["level"], "met": r["met"], "undefined": r["undefined"], "violations": r["violations"], "smallest_margin": r.get("smallest_margin")} for r in own]
            rows.append({"f": f, "violations": sum(p["violations"] for p in parts), "passes": all(p["violations"] == 0 for p in parts), "parts": parts,
                         "by_model": {m: {f"{e:g}": {"violations": sum(p["violations"] for p in parts if (p["model"], p["level"]) == (m, e)),
                                                     "smallest_margin": min(p["smallest_margin"] for p in parts if (p["model"], p["level"]) == (m, e) and p["smallest_margin"] is not None)}
                                          for e in confirm["levels"]} for m in confirm["models"]}})
        passing = [r["f"] for r in rows if r["passes"]]
        save(args.out_dir / "t14d_selection.json", {"rule": confirm["selection_rule"], "rows": rows, "selected_f": min(passing) if passing else None}, confirm, started)
        for r in rows:
            note(logger, str({k: v for k, v in r.items() if k != "parts"}))
        note(logger, f"selected f: {min(passing) if passing else None}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
