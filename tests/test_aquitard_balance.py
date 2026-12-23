"""Series 18: the salt balance of the aquitard closes in a short run of the base scenario."""

from experiments._common import load
from experiments._scenario import build
from experiments.t18_aquitard_balance import aquitard_balance


def test_aquitard_balance_closes():
    settings = load("t18_figures_balance.json")
    q, short = settings["aquitard_balance"], settings["test"]
    config = build(load(q["source_config"]))
    config["time"]["output_days"] = short["output_days"]
    config["transport"]["t_min_report_days"] = short["t_min_report_days"]        # few sublayers, only for the test
    rows = aquitard_balance(config, q["central_half_width_m"])["rows"]
    assert [r["time_day"] for r in rows] == short["output_days"]
    for r in rows:
        assert r["relative_residual"] <= short["max_relative_residual"]
        assert r["top_in_kg"] > 0.0 and r["bottom_in_kg"] > 0.0 and r["bottom_out_kg"] > 0.0
        parts = r["bottom_in_upward_leakage_kg"] + r["bottom_in_downward_leakage_kg"]
        assert abs(parts / r["bottom_in_kg"] - 1.0) < 1e-12
