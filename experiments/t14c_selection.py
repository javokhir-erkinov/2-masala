"""Series 14c: the selection rule of f applied to the finished results.

The smallest f without a violation for M1 and M2 at both levels on the product grid, at the random
points and on the dense grids of t14c_bracket; none if every f is violated.

Output: results/json/t14c_selection.json.
"""

from __future__ import annotations

import json
import time

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def main() -> None:
    started, settings = time.perf_counter(), load("t14c_criterion.json")
    logger = logger_for("t14c_selection", LOG_DIR / "t14c_selection.log")
    try:
        grid = json.loads((JSON_DIR / "t14c_factorial.json").read_text(encoding="utf-8"))
        dense = json.loads((JSON_DIR / "t14c_bracket.json").read_text(encoding="utf-8"))
        rows = []
        for name in grid["criteria"]:
            row = {"criterion": name}
            for part, table in (("product_grid", grid["totals"]), ("random", grid["random"]), ("dense", dense["criteria_on_dense_grids"])):
                x = [r for r in table if r["criterion"] == name]
                row |= {f"met_{part}": sum(r["met"] for r in x if r["model"] == "M1"), f"violations_{part}": sum(r["violations"] for r in x)}
            row["passes"] = row["violations_product_grid"] + row["violations_random"] + row["violations_dense"] == 0
            rows.append(row)
        passing = [f for f in settings["criterion"]["shares_f"] for r in rows if r["criterion"] == f"C{f:g}" and r["passes"]]
        selected = min(passing) if passing else None
        save(JSON_DIR / "t14c_selection.json", {"rule": settings["selection_rule"], "rows": rows, "selected_f": selected}, settings, started)
        for r in rows:
            note(logger, str(r))
        note(logger, f"selected f: {selected}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
