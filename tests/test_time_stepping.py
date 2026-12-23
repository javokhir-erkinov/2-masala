"""Tests for the geometric time-step plan and the reusable sparse LU solve."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

from aquisalt.flow import FlowModel, run_simulation, step_plan
from aquisalt.params import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_geometric_plan_hits_outputs_exactly_and_limits_growth() -> None:
    time_config = load_config(CONFIGS / "benchmark_theis_S1e-4_dx100.json")["time"]
    plan = step_plan(time_config)
    dt = np.array([step for step, _ in plan])
    ends = [end for _, end in plan]
    schedule = time_config["step_schedule"]
    assert dt[0] == schedule["first_step_day"]
    assert np.max(dt[1:] / dt[:-1]) <= schedule["growth_ratio"] * (1.0 + 1e-12)
    for target in time_config["output_days"]:
        assert target in ends
    assert ends[-1] == time_config["output_days"][-1]
    assert np.all(np.diff(ends) > 0)


def test_plan_depends_only_on_time_settings() -> None:
    coarse = load_config(CONFIGS / "benchmark_hantush_S1e-4_dx100.json")["time"]
    fine = load_config(CONFIGS / "benchmark_theis_S1e-4_dx12_5.json")["time"]
    assert step_plan(coarse) == step_plan(fine)


def test_plan_without_schedule_keeps_original_rule() -> None:
    time_config = {"output_days": [0.25, 1.0], "max_step_day": 0.1}
    plan = step_plan(time_config)
    assert [end for _, end in plan][-1] == 1.0
    assert 0.25 in [end for _, end in plan]
    assert max(step for step, _ in plan) <= 0.1 + 1e-15


def test_reused_lu_matches_direct_solve_and_balance() -> None:
    config = load_config(CONFIGS / "test_nonuniform_balance.json")
    scheduled = copy.deepcopy(config)
    scheduled["time"] = {
        "output_days": [0.1, 1.0],
        "max_step_day": 100.0,
        "max_picard_iterations": 100,
        "step_schedule": {"type": "geometric", "first_step_day": 0.001, "growth_ratio": 1.2},
    }
    result = run_simulation(scheduled, store_fluxes=False)
    assert all(step["relative_balance_residual"] < 1e-10 for step in result["steps"])
    assert all(step["normalized_linear_residual"] < 1e-10 for step in result["steps"])

    model = FlowModel(scheduled)
    evaporation = np.zeros(model.grid.shape)
    matrix, rhs = model._assemble(model.h0, model.H0, model.h0, 0.01, 0.0, evaporation)
    direct = np.asarray(spsolve(matrix, rhs), dtype=float)
    reused = model._linear_solve(matrix, rhs, 0.01)
    # Second call with a perturbed matrix reuses the same factor by iterative refinement.
    perturbed = matrix + 1e-9 * _diagonal(matrix.diagonal())
    reused_perturbed = model._linear_solve(perturbed.tocsr(), rhs, 0.01)
    direct_perturbed = np.asarray(spsolve(perturbed.tocsc(), rhs), dtype=float)
    scale = float(np.max(np.abs(direct)))
    assert np.max(np.abs(reused - direct)) < 1e-12 * scale
    assert np.max(np.abs(reused_perturbed - direct_perturbed)) < 1e-12 * scale
    assert model.solver_stats["factorizations"] == 1


def _diagonal(values: np.ndarray):
    from scipy.sparse import diags

    return diags(values, format="csr")
