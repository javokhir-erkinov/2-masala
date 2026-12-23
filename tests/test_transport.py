"""Salt transport, condensation (T13), balance (T14) and discrete properties."""

from __future__ import annotations

import numpy as np
import pytest

from aquisalt.coupling import run_coupled
from aquisalt.flow import FlowModel, run_simulation
from aquisalt.params import load_config
from aquisalt.salt_checks import (
    CONFIGS,
    check_balance,
    check_constant,
    check_evaporation,
    check_front,
    check_front_variant,
    check_t13,
)


def test_step_iterator_reproduces_run_and_flows_balance_each_cell() -> None:
    config = load_config(CONFIGS / "salt_constant.json")
    reference = run_simulation(config, store_fluxes=False)
    model = FlowModel(config)
    last = None
    residuals = []
    from aquisalt.coupling import water_consistency

    for step in model.iterate_steps(transport_fluxes=True):
        residuals.append(water_consistency(model, step))
        last = step
    assert np.array_equal(last["h"], np.asarray(reference["outputs"][-1]["h_m"]))
    assert np.array_equal(last["H"], np.asarray(reference["outputs"][-1]["H_m"]))
    assert max(residuals) < 1e-12


def test_t13_full_and_condensed_systems_agree() -> None:
    result = check_t13()
    # M from the automatic rule: t_min = 1 day, t_d = b'^2 / D'* = 289 352 days,
    # ceil(3.2 / sqrt(1 / t_d)) = 1722 > M_min = 8.
    assert result["sublayers"] == 1722 and result["grid_shape"] == [5, 5]
    assert result["qL_min_m_per_day"] < 0 < result["qL_max_m_per_day"]
    assert result["max_relative_difference"] < 1e-12
    assert result["J_top_max_relative_difference"] < 1e-12
    assert result["J_bottom_max_relative_difference"] < 1e-12


def test_constant_concentration_needs_consistent_lower_storage() -> None:
    result = check_constant()
    consistent = result["consistent"]
    assert consistent["steps"] == 100
    assert consistent["max_relative_deviation"] < 1e-12
    broken = result["without_S2_term_in_W2"]
    assert broken["max_relative_deviation"] > 1e3 * consistent["max_relative_deviation"]


def test_absolute_salt_balance() -> None:
    result = check_balance()
    for name in ("salt_t13.json", "salt_constant.json"):
        assert result[name]["max_relative_residual"] < 1e-10
    for record in result.values():
        assert record["max_relative_residual_to_total_mass"] < 1e-13


@pytest.fixture(scope="module")
def front():
    return check_front()


def test_sharp_front_is_nonnegative_with_m_matrix(front) -> None:
    assert front["min_concentration_g_per_l"] >= -1e-14
    assert front["min_matrix_diagonal"] > 0
    assert front["positive_off_diagonal_count"] == 0
    assert front["min_row_dominance_margin"] >= 0 or front["min_column_dominance_margin"] >= 0
    for step in front["steps"]:
        block = step["block_2x2"]
        assert block["min_dJtop_dc1"] > 0
        assert block["max_dJtop_dc2"] <= 0
        assert block["min_dJbottom_dc1"] >= 0
        assert block["min_a"] >= 0 and block["min_b"] >= 0 and block["min_g"] >= 0
        assert step["column"]["min_diagonal"] > 0 and step["column"]["max_off_diagonal"] <= 0


def test_downward_salt_flux_where_qL_positive_and_c1_above_c2(front) -> None:
    for step in front["steps"]:
        assert step["cells_qL_positive_c1_gt_c2"] > 0
        assert step["of_which_J_top_positive"] == step["cells_qL_positive_c1_gt_c2"]


def test_maximum_principle_without_evaporation(front) -> None:
    scale = front["max_concentration_g_per_l"]
    assert front["max_principle_max_violation_g_per_l"] <= 1e-12 * scale


def test_full_dispersion_tensor_breaks_m_matrix_sign_pattern() -> None:
    result = check_front_variant("salt_front_full_tensor.json")
    assert result["positive_off_diagonal_count"] > 0
    assert result["max_off_diagonal"] > 0


def test_evaporation_concentrates_salt_and_conserves_mass() -> None:
    result = check_evaporation()
    previous = result["initial_mean_c1_g_per_l"]
    for output in result["outputs"]:
        assert output["min_c1_g_per_l"] > previous - 1e-12
        assert output["mean_c1_g_per_l"] > previous
        previous = output["mean_c1_g_per_l"]
    assert result["max_abs_relative_mass_change"] < 1e-12


def test_coupled_outputs_at_exact_times() -> None:
    config = load_config(CONFIGS / "salt_front.json")
    result = run_coupled(config)
    assert [o["time_day"] for o in result["outputs"]] == config["time"]["output_days"]


def test_sublayer_refinement_during_run_keeps_balance() -> None:
    result = check_balance(("salt_front_refine.json",))["salt_front_refine.json"]
    assert result["aquitard_sublayers_minimum"] == 2
    assert result["aquitard_sublayers_final"] >= np.ceil(result["aquitard_max_peclet_prime"] / 4.0)
    assert result["aquitard_sublayers_final"] > 2
    assert result["max_relative_residual_to_total_mass"] < 1e-13


# ----------------------------------------------------------- aquitard schemes
from aquisalt.salt_checks import transport_overrides


@pytest.mark.parametrize("scheme", ["samarskii", "exponential"])
def test_new_aquitard_schemes_t13_constant_and_m_matrix(scheme: str) -> None:
    with transport_overrides(aquitard_scheme=scheme):
        t13 = check_t13()
        constant = check_constant()
        result = check_front()
    assert t13["max_relative_difference"] < 1e-12
    assert constant["consistent"]["max_relative_deviation"] < 1e-12
    assert result["min_concentration_g_per_l"] >= -1e-14
    assert result["positive_off_diagonal_count"] == 0
    assert result["min_row_dominance_margin"] >= 0
    assert result["max_principle_max_violation_g_per_l"] <= 1e-12 * result["max_concentration_g_per_l"]
    for step in result["steps"]:
        assert step["block_2x2"]["max_dJtop_dc2"] <= 0 and step["block_2x2"]["min_dJbottom_dc1"] >= 0
        assert step["column"]["max_off_diagonal"] <= 0


def test_overrides_do_not_leak() -> None:
    with transport_overrides(aquitard_scheme="exponential"):
        pass
    from aquisalt.salt_checks import _load

    assert "aquitard_scheme" not in _load("salt_t13.json")["transport"]
