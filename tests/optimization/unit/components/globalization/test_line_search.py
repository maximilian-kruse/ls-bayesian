from typing import override

import numpy as np
import pytest

from ls_bayesian.optimization.components.globalization.generic import StepOutcome, StepProposal
from ls_bayesian.optimization.components.globalization.line_search import (
    ArmijoBacktrackingLineSearch,
    ArmijoBacktrackingLineSearchSettings,
    LineSearchGlobalization,
    LineSearchProblem,
    LineSearchResult,
    LineSearchStrategy,
    StrongWolfeLineSearch,
    StrongWolfeLineSearchSettings,
)
from ls_bayesian.optimization.components.seed_scaling import BarzilaiBorweinSeedScalingSettings
from tests.optimization import helpers

pytestmark = pytest.mark.unit


def _quadratic_loss(point: np.ndarray) -> float:
    return float(0.5 * point @ point)


def _quadratic_gradient(point: np.ndarray) -> np.ndarray:
    return point


def _euclidean_inner_product(first: np.ndarray, second: np.ndarray) -> float:
    return float(first @ second)


# ==================================================================================================
# ArmijoBacktrackingLineSearch
# ==================================================================================================
def test_accepts_initial_step_when_condition_holds_immediately() -> None:
    settings = ArmijoBacktrackingLineSearchSettings()
    line_search = ArmijoBacktrackingLineSearch(settings)
    current_point = np.array([1.0, 1.0])
    gradient = current_point
    search_direction = -gradient

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=_quadratic_loss(current_point),
            current_gradient=gradient,
            loss_function=_quadratic_loss,
            gradient_function=_quadratic_gradient,
            inner_product=_euclidean_inner_product,
        )
    )

    assert result.step_size == settings.initial_step_size
    np.testing.assert_allclose(
        result.loss, _quadratic_loss(current_point + result.step_size * search_direction)
    )


# --------------------------------------------------------------------------------------------------
def test_backtracks_when_initial_step_is_too_large() -> None:
    settings = ArmijoBacktrackingLineSearchSettings(initial_step_size=100.0)
    line_search = ArmijoBacktrackingLineSearch(settings)
    current_point = np.array([1.0, 1.0])
    gradient = current_point
    search_direction = -gradient

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=_quadratic_loss(current_point),
            current_gradient=gradient,
            loss_function=_quadratic_loss,
            gradient_function=_quadratic_gradient,
            inner_product=_euclidean_inner_product,
        )
    )

    assert 0.0 < result.step_size < settings.initial_step_size
    np.testing.assert_allclose(
        result.loss, _quadratic_loss(current_point + result.step_size * search_direction)
    )


# --------------------------------------------------------------------------------------------------
def test_armijo_fails_when_direction_is_not_descent() -> None:
    settings = ArmijoBacktrackingLineSearchSettings(max_backtracking_steps=5)
    line_search = ArmijoBacktrackingLineSearch(settings)
    current_point = np.array([1.0, 1.0])
    gradient = current_point
    search_direction = gradient  # ascent direction, never satisfies Armijo for a quadratic bowl

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=_quadratic_loss(current_point),
            current_gradient=gradient,
            loss_function=_quadratic_loss,
            gradient_function=_quadratic_gradient,
            inner_product=_euclidean_inner_product,
        )
    )

    assert not result.success
    assert np.isnan(result.step_size)


# ==================================================================================================
# StrongWolfeLineSearch
# ==================================================================================================
def test_accepts_initial_step_when_both_conditions_hold_immediately() -> None:
    """A full step along steepest descent on an isotropic quadratic bowl lands exactly on the
    minimizer, where both the sufficient-decrease and curvature conditions hold trivially."""
    settings = StrongWolfeLineSearchSettings()
    line_search = StrongWolfeLineSearch(settings)
    model = helpers.QuadraticModel(np.eye(2), minimizer=np.zeros(2))
    current_point = np.array([1.0, 1.0])
    gradient = model.evaluate_gradient(current_point)
    search_direction = -gradient

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=model.evaluate_cost(current_point),
            current_gradient=gradient,
            loss_function=model.evaluate_cost,
            gradient_function=model.evaluate_gradient,
            inner_product=model.evaluate_inner_product,
        )
    )

    assert result.step_size == settings.initial_step_size
    np.testing.assert_allclose(result.loss, 0.0, atol=1e-12)


# --------------------------------------------------------------------------------------------------
def test_zoom_phase_finds_a_step_satisfying_both_strong_wolfe_conditions() -> None:
    """An ill-conditioned quadratic forces the bracketing phase's initial full step to fail
    sufficient decrease, entering the zoom phase; the returned step must still genuinely satisfy
    both strong-Wolfe conditions, checked directly against the closed-form model."""
    settings = StrongWolfeLineSearchSettings()
    line_search = StrongWolfeLineSearch(settings)
    model = helpers.QuadraticModel(np.diag([1.0, 50.0, 3.0]), minimizer=np.zeros(3))
    current_point = np.array([10.0, 1.0, 5.0])
    gradient = model.evaluate_gradient(current_point)
    search_direction = -gradient
    directional_derivative = model.evaluate_inner_product(gradient, search_direction)

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=model.evaluate_cost(current_point),
            current_gradient=gradient,
            loss_function=model.evaluate_cost,
            gradient_function=model.evaluate_gradient,
            inner_product=model.evaluate_inner_product,
        )
    )

    assert result.step_size != settings.initial_step_size, "test setup must actually force zoom"
    sufficient_decrease_holds = result.loss <= model.evaluate_cost(current_point) + (
        settings.sufficient_decrease_constant * result.step_size * directional_derivative
    )
    new_point = current_point + result.step_size * search_direction
    new_directional_derivative = model.evaluate_inner_product(
        model.evaluate_gradient(new_point), search_direction
    )
    curvature_condition_holds = abs(new_directional_derivative) <= (
        settings.curvature_constant * abs(directional_derivative)
    )
    assert sufficient_decrease_holds
    assert curvature_condition_holds


# --------------------------------------------------------------------------------------------------
def test_satisfies_strong_wolfe_conditions_under_weighted_inner_product() -> None:
    """Both conditions are checked in `model`'s own (non-Euclidean) inner product, not silently in
    the Euclidean one, confirming the search is generalized correctly."""
    settings = StrongWolfeLineSearchSettings()
    line_search = StrongWolfeLineSearch(settings)
    weight_matrix = np.array([[3.0, 0.5], [0.5, 2.0]])
    model = helpers.QuadraticModel(
        np.diag([2.0, 10.0]), minimizer=np.array([1.0, -1.0]), inner_product_matrix=weight_matrix
    )
    current_point = np.array([5.0, 5.0])
    gradient = model.evaluate_gradient(current_point)
    search_direction = -gradient
    directional_derivative = model.evaluate_inner_product(gradient, search_direction)

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=model.evaluate_cost(current_point),
            current_gradient=gradient,
            loss_function=model.evaluate_cost,
            gradient_function=model.evaluate_gradient,
            inner_product=model.evaluate_inner_product,
        )
    )

    sufficient_decrease_holds = result.loss <= model.evaluate_cost(current_point) + (
        settings.sufficient_decrease_constant * result.step_size * directional_derivative
    )
    new_point = current_point + result.step_size * search_direction
    new_directional_derivative = model.evaluate_inner_product(
        model.evaluate_gradient(new_point), search_direction
    )
    curvature_condition_holds = abs(new_directional_derivative) <= (
        settings.curvature_constant * abs(directional_derivative)
    )
    assert sufficient_decrease_holds
    assert curvature_condition_holds


# --------------------------------------------------------------------------------------------------
def test_strong_wolfe_fails_when_direction_is_not_descent() -> None:
    settings = StrongWolfeLineSearchSettings()
    line_search = StrongWolfeLineSearch(settings)
    model = helpers.QuadraticModel(np.eye(2), minimizer=np.zeros(2))
    current_point = np.array([1.0, 1.0])
    gradient = model.evaluate_gradient(current_point)
    search_direction = gradient  # ascent direction

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=model.evaluate_cost(current_point),
            current_gradient=gradient,
            loss_function=model.evaluate_cost,
            gradient_function=model.evaluate_gradient,
            inner_product=model.evaluate_inner_product,
        )
    )

    assert not result.success
    assert np.isnan(result.step_size)


# --------------------------------------------------------------------------------------------------
def test_fails_when_bracketing_budget_exhausted() -> None:
    """An unbounded linear objective: the gradient is constant everywhere, so the directional
    derivative never satisfies the curvature condition (`|phi'| <= c2|phi'(0)|` would require
    `c2 >= 1`) and never changes sign either, so bracketing only ever extrapolates -- exhausting
    its iteration budget without ever finding or needing a bracket."""
    settings = StrongWolfeLineSearchSettings(max_bracketing_iterations=3)
    line_search = StrongWolfeLineSearch(settings)
    gradient_value = np.array([1.0, 1.0])

    def loss_function(point: np.ndarray) -> float:
        return float(gradient_value @ point)

    current_point = np.zeros(2)
    search_direction = -gradient_value

    def gradient_function(point: np.ndarray) -> np.ndarray:
        return gradient_value

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=loss_function(current_point),
            current_gradient=gradient_value,
            loss_function=loss_function,
            gradient_function=gradient_function,
            inner_product=_euclidean_inner_product,
        )
    )

    assert not result.success
    assert np.isnan(result.step_size)


# --------------------------------------------------------------------------------------------------
def test_fails_when_zoom_budget_exhausted() -> None:
    """The same ill-conditioned quadratic as
    `test_zoom_phase_finds_a_step_satisfying_both_strong_wolfe_conditions` (which needs several
    zoom iterations to converge), but with `max_zoom_iterations` too small to reach one."""
    settings = StrongWolfeLineSearchSettings(max_zoom_iterations=1)
    line_search = StrongWolfeLineSearch(settings)
    model = helpers.QuadraticModel(np.diag([1.0, 50.0, 3.0]), minimizer=np.zeros(3))
    current_point = np.array([10.0, 1.0, 5.0])
    gradient = model.evaluate_gradient(current_point)
    search_direction = -gradient

    result = line_search.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=model.evaluate_cost(current_point),
            current_gradient=gradient,
            loss_function=model.evaluate_cost,
            gradient_function=model.evaluate_gradient,
            inner_product=model.evaluate_inner_product,
        )
    )

    assert not result.success
    assert np.isnan(result.step_size)


# --------------------------------------------------------------------------------------------------
def test_strong_wolfe_step_avoids_the_degenerate_gamma_armijo_accepts() -> None:
    r"""Regression test for the incident that motivated this class: on
    $\phi(\alpha) = c\alpha + \frac{\delta}{2}\alpha^2 + \frac{\mu}{4}\alpha^4$ with a tiny base
    curvature $\delta$ and a quartic term $\mu$ that only grows significant further out,
    `ArmijoBacktrackingLineSearch` accepts its very first trial step (full step, well within the
    near-flat region), producing a correction pair whose implied Barzilai-Borwein-style
    $\gamma=(s,y)/(y,y)$ is wildly outside `CustomLBFGSSettings`' default `[gamma_min, gamma_max]`
    clamp range. `StrongWolfeLineSearch`'s curvature condition forces it to keep searching past
    that point (into the higher-curvature region), landing on a step whose implied $\gamma$ is
    unremarkable."""
    base_curvature = 1e-6
    quartic_coefficient = 1.0
    linear_coefficient = np.array([-0.02])

    def gradient_function(point: np.ndarray) -> np.ndarray:
        return linear_coefficient + base_curvature * point + quartic_coefficient * point**3

    def loss_function(point: np.ndarray) -> float:
        return float(
            linear_coefficient @ point
            + 0.5 * base_curvature * (point @ point)
            + 0.25 * quartic_coefficient * np.sum(point**4)
        )

    current_point = np.zeros(1)
    gradient = gradient_function(current_point)
    search_direction = -gradient

    def implied_gamma(step_size: float) -> float:
        new_point = current_point + step_size * search_direction
        state_difference = new_point - current_point
        gradient_difference = gradient_function(new_point) - gradient
        return float(state_difference @ gradient_difference) / float(
            gradient_difference @ gradient_difference
        )

    armijo = ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings())
    armijo_result = armijo.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=loss_function(current_point),
            current_gradient=gradient,
            loss_function=loss_function,
            gradient_function=gradient_function,
            inner_product=_euclidean_inner_product,
        )
    )
    armijo_gamma = implied_gamma(armijo_result.step_size)

    wolfe = StrongWolfeLineSearch(StrongWolfeLineSearchSettings())
    wolfe_result = wolfe.find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=search_direction,
            current_loss=loss_function(current_point),
            current_gradient=gradient,
            loss_function=loss_function,
            gradient_function=gradient_function,
            inner_product=_euclidean_inner_product,
        )
    )
    wolfe_gamma = implied_gamma(wolfe_result.step_size)

    default_gamma_max = BarzilaiBorweinSeedScalingSettings().gamma_max
    assert armijo_gamma > default_gamma_max, "test setup must reproduce the original blow-up"
    assert wolfe_gamma < default_gamma_max


# ==================================================================================================
# Gradient at the accepted point
# ==================================================================================================
def test_strong_wolfe_returns_the_gradient_at_the_accepted_point() -> None:
    model = helpers.QuadraticModel(np.diag([1.0, 4.0]), minimizer=np.zeros(2))
    current_point = np.array([1.0, 1.0])
    gradient = model.evaluate_gradient(current_point)

    result = StrongWolfeLineSearch(StrongWolfeLineSearchSettings()).find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=-gradient,
            current_loss=model.evaluate_cost(current_point),
            current_gradient=gradient,
            loss_function=model.evaluate_cost,
            gradient_function=model.evaluate_gradient,
            inner_product=model.evaluate_inner_product,
        )
    )

    assert result.success
    assert result.gradient is not None
    np.testing.assert_allclose(
        result.gradient, model.evaluate_gradient(current_point - result.step_size * gradient)
    )


# --------------------------------------------------------------------------------------------------
def test_armijo_does_not_evaluate_the_gradient() -> None:
    current_point = np.array([1.0, 1.0])

    result = ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings()).find_step_size(
        LineSearchProblem(
            current_point=current_point,
            search_direction=-current_point,
            current_loss=_quadratic_loss(current_point),
            current_gradient=current_point,
            loss_function=_quadratic_loss,
            gradient_function=_quadratic_gradient,
            inner_product=_euclidean_inner_product,
        )
    )

    assert result.success
    assert result.gradient is None


# ==================================================================================================
# LineSearchGlobalization
# ==================================================================================================
DIMENSION = 4


class _FixedStepSize(LineSearchStrategy):
    """Accepts a fixed step size and reports `gradient` as the gradient it evaluated."""

    def __init__(self, step_size: float, gradient: np.ndarray | None) -> None:
        self._step_size = step_size
        self._gradient = gradient

    @override
    def find_step_size(self, problem: LineSearchProblem) -> LineSearchResult:
        point = problem.current_point + self._step_size * problem.search_direction
        return LineSearchResult(
            self._step_size, problem.loss_function(point), success=True, gradient=self._gradient
        )


def _proposal(model: helpers.GradientRecordingModel) -> StepProposal:
    point = np.zeros(DIMENSION)
    return StepProposal(
        model=model,
        current_point=point,
        current_loss=model.evaluate_cost(point),
        current_gradient=model.evaluate_gradient(point),
        search_direction=-model.evaluate_gradient(point),
        predicted_reduction=np.nan,
        reached_boundary=False,
    )


def _model() -> helpers.GradientRecordingModel:
    return helpers.GradientRecordingModel(
        helpers.random_spd_matrix(np.random.default_rng(0), DIMENSION),
        np.random.default_rng(1).random(DIMENSION),
    )


# ==================================================================================================
def test_failed_line_search_is_reported_as_failure() -> None:
    globalization = LineSearchGlobalization(
        helpers.FailingAfterLineSearch(
            ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings()),
            num_successful_calls=0,
        )
    )

    result = globalization.take_step(_proposal(_model()))

    assert result.outcome is StepOutcome.FAILED
    assert result.next_point is None


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("line_search_gradient", [None, np.full(DIMENSION, 7.0)])
def test_accepted_step_is_the_scaled_direction_from_the_current_point(
    line_search_gradient: np.ndarray | None,
) -> None:
    model = _model()
    proposal = _proposal(model)
    globalization = LineSearchGlobalization(_FixedStepSize(0.25, line_search_gradient))

    result = globalization.take_step(proposal)

    assert result.outcome is StepOutcome.ACCEPTED
    expected_point = proposal.current_point + 0.25 * proposal.search_direction
    np.testing.assert_allclose(result.next_point, expected_point)
    assert result.next_loss == model.evaluate_cost(expected_point)


# --------------------------------------------------------------------------------------------------
def test_gradient_reported_by_the_line_search_is_used_without_another_evaluation() -> None:
    model = _model()
    proposal = _proposal(model)
    num_evaluations_before = len(model.gradient_points)
    reported_gradient = np.full(DIMENSION, 7.0)

    result = LineSearchGlobalization(_FixedStepSize(0.25, reported_gradient)).take_step(proposal)

    np.testing.assert_array_equal(result.next_gradient, reported_gradient)
    assert len(model.gradient_points) == num_evaluations_before


# --------------------------------------------------------------------------------------------------
def test_gradient_is_evaluated_once_at_the_new_point_if_the_line_search_gave_none() -> None:
    model = _model()
    proposal = _proposal(model)
    num_evaluations_before = len(model.gradient_points)

    result = LineSearchGlobalization(_FixedStepSize(0.25, None)).take_step(proposal)

    assert len(model.gradient_points) == num_evaluations_before + 1
    np.testing.assert_array_equal(model.gradient_points[-1], result.next_point)
    np.testing.assert_allclose(result.next_gradient, model.evaluate_gradient(result.next_point))
