r"""Integration tests for `CustomLBFGSOptimizer.run()`: these drive the full iterative loop,
composing the optimizer with a real line search and update-acceptance strategy against concrete
objectives, rather than exercising any single component in isolation.
"""

import numpy as np
import pytest

from ls_bayesian.optimization.algorithms.custom_lbfgs import (
    CustomLBFGSOptimizer,
    CustomLBFGSSettings,
)
from ls_bayesian.optimization.components.cautious_update import (
    AlwaysAcceptStrategy,
    CautiousUpdateSettings,
    CautiousUpdateStrategy,
)
from ls_bayesian.optimization.components.globalization.line_search import (
    ArmijoBacktrackingLineSearch,
    ArmijoBacktrackingLineSearchSettings,
    LineSearchGlobalization,
    StrongWolfeLineSearch,
    StrongWolfeLineSearchSettings,
)
from ls_bayesian.optimization.components.seed_scaling import (
    BarzilaiBorweinSeedScaling,
    BarzilaiBorweinSeedScalingSettings,
)
from tests.optimization import helpers

pytestmark = pytest.mark.integration

CONVERGENCE_ABSOLUTE_TOLERANCE = 1e-3


def _default_optimizer(settings: CustomLBFGSSettings | None = None) -> CustomLBFGSOptimizer:
    return CustomLBFGSOptimizer(
        settings or CustomLBFGSSettings(),
        LineSearchGlobalization(
            ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings())
        ),
        CautiousUpdateStrategy(CautiousUpdateSettings()),
        BarzilaiBorweinSeedScaling(BarzilaiBorweinSeedScalingSettings()),
    )


def _strong_wolfe_optimizer(settings: CustomLBFGSSettings | None = None) -> CustomLBFGSOptimizer:
    return CustomLBFGSOptimizer(
        settings or CustomLBFGSSettings(),
        LineSearchGlobalization(StrongWolfeLineSearch(StrongWolfeLineSearchSettings())),
        CautiousUpdateStrategy(CautiousUpdateSettings()),
        BarzilaiBorweinSeedScaling(BarzilaiBorweinSeedScalingSettings()),
    )


# ==================================================================================================
def test_converges_to_quadratic_minimizer_under_weighted_inner_product(
    quadratic_matrix: np.ndarray, quadratic_minimizer: np.ndarray
) -> None:
    """The model's inner product is weighted by the same matrix `A` as the quadratic loss, so the
    Riesz representer of the gradient under this inner product is simply `m - m*` (see
    `helpers.QuadraticModel`'s docstring): this checks the optimizer actually uses the model's
    non-Euclidean geometry rather than silently falling back to a Euclidean one."""
    optimizer = _default_optimizer(
        CustomLBFGSSettings(maximum_num_iterations=200, gradient_norm_tolerance=1e-8)
    )
    model = helpers.QuadraticModel(
        quadratic_matrix, quadratic_minimizer, inner_product_matrix=quadratic_matrix
    )
    initial_guess = np.random.default_rng(7).normal(size=quadratic_minimizer.shape)

    result = optimizer.run(initial_guess, model)

    assert result.success
    np.testing.assert_allclose(
        result.result, quadratic_minimizer, atol=CONVERGENCE_ABSOLUTE_TOLERANCE
    )


# --------------------------------------------------------------------------------------------------
def test_converges_on_rosenbrock_with_euclidean_space() -> None:
    """Cross-check against `ScipyLBFGSBOptimizer` on the same problem: with the default (Euclidean)
    model, this backend should also converge to the known minimizer."""
    optimizer = _default_optimizer(
        CustomLBFGSSettings(maximum_num_iterations=500, gradient_norm_tolerance=1e-6)
    )
    initial_guess = np.array([-1.2, 1.0, -1.0, 1.5])
    model = helpers.RosenbrockModel()

    result = optimizer.run(initial_guess, model)

    assert result.success
    np.testing.assert_allclose(
        result.result, np.ones_like(initial_guess), atol=CONVERGENCE_ABSOLUTE_TOLERANCE
    )


# --------------------------------------------------------------------------------------------------
def test_converges_on_rosenbrock_with_strong_wolfe_line_search() -> None:
    """`StrongWolfeLineSearch` is a drop-in alternative to `ArmijoBacktrackingLineSearch`: it
    should also converge to the known minimizer on the same benchmark, not just in isolation
    (`test_line_search.py`)."""
    optimizer = _strong_wolfe_optimizer(
        CustomLBFGSSettings(maximum_num_iterations=500, gradient_norm_tolerance=1e-6)
    )
    initial_guess = np.array([-1.2, 1.0, -1.0, 1.5])
    model = helpers.RosenbrockModel()

    result = optimizer.run(initial_guess, model)

    assert result.success
    np.testing.assert_allclose(
        result.result, np.ones_like(initial_guess), atol=CONVERGENCE_ABSOLUTE_TOLERANCE
    )


# --------------------------------------------------------------------------------------------------
def test_stops_at_maximum_num_iterations_when_not_converged() -> None:
    optimizer = _default_optimizer(
        CustomLBFGSSettings(maximum_num_iterations=1, gradient_norm_tolerance=1e-12)
    )
    initial_guess = np.array([-1.2, 1.0])
    model = helpers.RosenbrockModel()

    result = optimizer.run(initial_guess, model)

    assert not result.success
    assert result.num_iterations == 1


# --------------------------------------------------------------------------------------------------
def test_zero_iterations_when_initial_guess_already_converged() -> None:
    optimizer = _default_optimizer(CustomLBFGSSettings(gradient_norm_tolerance=1e-6))
    minimizer = np.zeros(2)
    model = helpers.QuadraticModel(np.eye(2), minimizer)

    result = optimizer.run(minimizer, model)

    assert result.success
    assert result.num_iterations == 0


# --------------------------------------------------------------------------------------------------
def test_raises_on_non_positive_curvature_pair_accepted_by_a_permissive_strategy() -> None:
    """`AlwaysAcceptStrategy` does not enforce the curvature condition that keeps the
    limited-memory inverse-Hessian approximation well-defined and positive definite. On a linear
    objective, the gradient never changes between iterates, so the very first correction pair has
    exactly zero curvature $(s, y) = 0$: the optimizer must reject it explicitly rather than
    letting `1.0 / (s, y)` raise `ZeroDivisionError`."""
    optimizer = CustomLBFGSOptimizer(
        CustomLBFGSSettings(),
        LineSearchGlobalization(
            ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings())
        ),
        AlwaysAcceptStrategy(),
        BarzilaiBorweinSeedScaling(BarzilaiBorweinSeedScalingSettings()),
    )
    model = helpers.LinearModel(np.array([1.0, 1.0]))

    with pytest.raises(ValueError, match="non-positive curvature"):
        optimizer.run(np.zeros(2), model)


# --------------------------------------------------------------------------------------------------
def test_line_search_failure_returns_last_accepted_iterate_without_success() -> None:
    """A line search failing mid-run must end the run gracefully: the result is the last accepted
    iterate (consistent with the recorded history), `success` is `False`, and the failed iteration
    is neither counted nor recorded."""
    num_successful_iterations = 2
    optimizer = CustomLBFGSOptimizer(
        CustomLBFGSSettings(maximum_num_iterations=100, gradient_norm_tolerance=1e-12),
        LineSearchGlobalization(
            helpers.FailingAfterLineSearch(
                ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings()),
                num_successful_calls=num_successful_iterations,
            )
        ),
        CautiousUpdateStrategy(CautiousUpdateSettings()),
        BarzilaiBorweinSeedScaling(BarzilaiBorweinSeedScalingSettings()),
    )
    model = helpers.QuadraticModel(np.diag([1.0, 4.0, 9.0]), minimizer=np.zeros(3))
    initial_guess = np.random.default_rng(3).normal(size=3)

    result = optimizer.run(initial_guess, model)

    assert not result.success
    assert "Line search failed" in result.status_message
    assert result.num_iterations == num_successful_iterations
    assert len(result.loss_history) == num_successful_iterations
    assert len(result.gradient_norm_history) == num_successful_iterations
    assert np.all(np.isfinite(result.result))
    assert not np.allclose(result.result, initial_guess)
    np.testing.assert_allclose(model.evaluate_cost(result.result), result.loss_history[-1])
    np.testing.assert_allclose(
        model.evaluate_norm(model.evaluate_gradient(result.result)),
        result.gradient_norm_history[-1],
    )
