"""Validation of the settings dataclasses: out-of-range values are rejected on construction.

Single-field constraints are `beartype` hints (`BeartypeCallHintViolation`); constraints between
fields are checked in `__post_init__` (`ValueError`).
"""

from typing import Any

import pytest
from beartype.roar import BeartypeCallHintViolation

from ls_bayesian.optimization.algorithms.cm_lbfgs import CMLBFGSSettings
from ls_bayesian.optimization.algorithms.newton_cg import NewtonCGSettings
from ls_bayesian.optimization.algorithms.scipy_lbfgs_b import ScipyLBFGSBSettings
from ls_bayesian.optimization.components.cautious_update import CautiousUpdateSettings
from ls_bayesian.optimization.components.globalization.line_search import (
    ArmijoBacktrackingLineSearchSettings,
    StrongWolfeLineSearchSettings,
)
from ls_bayesian.optimization.components.truncated_cg import TruncatedCGSettings


# ==================================================================================================
@pytest.mark.parametrize(
    ("settings_class", "invalid_arguments"),
    [
        (ScipyLBFGSBSettings, {"maximum_num_iterations": 0}),
        (ScipyLBFGSBSettings, {"relative_gradient_tolerance": 0.0}),
        (ScipyLBFGSBSettings, {"max_line_search_steps": 0}),
        (CMLBFGSSettings, {"memory_size": 0}),
        (CMLBFGSSettings, {"maximum_num_iterations": 0}),
        (CMLBFGSSettings, {"gradient_norm_tolerance": -1e-6}),
        (CMLBFGSSettings, {"loss_decrease_tolerance": 0.0, "loss_decrease_window": 5}),
        (CMLBFGSSettings, {"loss_decrease_tolerance": 1.0, "loss_decrease_window": 0}),
        (NewtonCGSettings, {"maximum_num_iterations": 0}),
        (NewtonCGSettings, {"gradient_norm_tolerance": 0.0}),
        (NewtonCGSettings, {"maximum_forcing_term": 1.0}),  # the forcing term lies in (0, 1)
        (NewtonCGSettings, {"minimum_forcing_term": 0.0}),
        (NewtonCGSettings, {"minimum_predicted_reduction": 0.0}),
        (TruncatedCGSettings, {"maximum_num_iterations": 0}),
        (CautiousUpdateSettings, {"epsilon": -1.0}),
        (CautiousUpdateSettings, {"alpha": 0.0}),
        (ArmijoBacktrackingLineSearchSettings, {"initial_step_size": 0.0}),
        (ArmijoBacktrackingLineSearchSettings, {"sufficient_decrease_constant": 1.0}),
        (ArmijoBacktrackingLineSearchSettings, {"backtracking_factor": 1.0}),  # must shrink
        (ArmijoBacktrackingLineSearchSettings, {"max_backtracking_steps": 0}),
        (StrongWolfeLineSearchSettings, {"curvature_constant": 1.0}),
        (StrongWolfeLineSearchSettings, {"step_growth_factor": 1.0}),
        (StrongWolfeLineSearchSettings, {"interpolation_safeguard_fraction": 0.5}),
        (StrongWolfeLineSearchSettings, {"max_bracketing_iterations": 0}),
        (StrongWolfeLineSearchSettings, {"max_zoom_iterations": 0}),
    ],
)
def test_single_field_constraints_are_enforced(
    settings_class: type, invalid_arguments: dict[str, Any]
) -> None:
    with pytest.raises(BeartypeCallHintViolation):
        settings_class(**invalid_arguments)


# --------------------------------------------------------------------------------------------------
def test_strong_wolfe_requires_curvature_constant_above_sufficient_decrease_constant() -> None:
    with pytest.raises(ValueError, match="curvature_constant"):
        StrongWolfeLineSearchSettings(sufficient_decrease_constant=0.5, curvature_constant=0.5)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("invalid_arguments", "message"),
    [
        ({"loss_decrease_tolerance": 0.5}, "set together"),
        ({"loss_decrease_window": 25}, "set together"),
        ({"gradient_norm_tolerance": None}, "At least one"),
    ],
)
def test_cm_lbfgs_stopping_criteria_are_consistent(
    invalid_arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CMLBFGSSettings(**invalid_arguments)


# --------------------------------------------------------------------------------------------------
def test_defaults_are_valid() -> None:
    for settings_class in (
        ScipyLBFGSBSettings,
        CMLBFGSSettings,
        NewtonCGSettings,
        TruncatedCGSettings,
        CautiousUpdateSettings,
        ArmijoBacktrackingLineSearchSettings,
        StrongWolfeLineSearchSettings,
    ):
        settings_class()
