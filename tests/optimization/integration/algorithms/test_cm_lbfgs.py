r"""Integration tests for `CMLBFGSOptimizer.run()`: these drive the full iterative loop,
composing the optimizer with a real line search and update-acceptance strategy against concrete
objectives, rather than exercising any single component in isolation.
"""

import numpy as np
import pytest

from ls_bayesian.optimization.algorithms.cm_lbfgs import (
    CMLBFGSSettings,
)
from ls_bayesian.optimization.components.cautious_update import (
    AlwaysAcceptStrategy,
)
from ls_bayesian.optimization.components.globalization.generic import (
    StepSizeGlobalizationStrategy,
)
from ls_bayesian.optimization.components.globalization.line_search import (
    ArmijoBacktrackingLineSearch,
    ArmijoBacktrackingLineSearchSettings,
    LineSearchGlobalization,
)
from tests.optimization import helpers


# ==================================================================================================
def test_converges_to_quadratic_minimizer_under_weighted_inner_product(
    quadratic_model: helpers.QuadraticModel, step_size_globalization: StepSizeGlobalizationStrategy
) -> None:
    """The model's inner product is weighted by the same matrix `A` as the quadratic loss, so the
    Riesz representer of the gradient under this inner product is simply `m - m*` (see
    `helpers.QuadraticModel`'s docstring): this checks the optimizer actually uses the model's
    non-Euclidean geometry rather than silently falling back to a Euclidean one."""
    gradient_norm_tolerance = 1e-8
    optimizer = helpers.cm_lbfgs_optimizer(
        step_size_globalization,
        CMLBFGSSettings(
            maximum_num_iterations=200, gradient_norm_tolerance=gradient_norm_tolerance
        ),
    )
    model = helpers.QuadraticModel(
        quadratic_model.matrix,
        quadratic_model.minimizer,
        inner_product_matrix=quadratic_model.matrix,
    )
    initial_guess = np.random.default_rng(7).normal(size=model.minimizer.shape)

    result = optimizer.run(initial_guess, model)

    assert result.success
    np.testing.assert_allclose(
        result.result, model.minimizer, atol=model.distance_bound(gradient_norm_tolerance)
    )


# --------------------------------------------------------------------------------------------------
def test_converges_on_rosenbrock_with_euclidean_space(
    step_size_globalization: StepSizeGlobalizationStrategy,
) -> None:
    """Cross-check against `ScipyLBFGSBOptimizer` on the same problem: with the default (Euclidean)
    model, this backend should also converge to the known minimizer, whichever step-size
    globalization it is given."""
    gradient_norm_tolerance = 1e-6
    optimizer = helpers.cm_lbfgs_optimizer(
        step_size_globalization,
        CMLBFGSSettings(
            maximum_num_iterations=500, gradient_norm_tolerance=gradient_norm_tolerance
        ),
    )
    initial_guess = np.array([-1.2, 1.0, -1.0, 1.5])

    result = optimizer.run(initial_guess, helpers.RosenbrockModel())

    assert result.success
    np.testing.assert_allclose(
        result.result,
        np.ones_like(initial_guess),
        atol=helpers.rosenbrock_distance_bound(gradient_norm_tolerance),
    )


# --------------------------------------------------------------------------------------------------
def test_stops_at_maximum_num_iterations_when_not_converged(
    step_size_globalization: StepSizeGlobalizationStrategy,
) -> None:
    optimizer = helpers.cm_lbfgs_optimizer(
        step_size_globalization,
        CMLBFGSSettings(maximum_num_iterations=1, gradient_norm_tolerance=1e-12),
    )
    initial_guess = np.array([-1.2, 1.0])
    model = helpers.RosenbrockModel()

    result = optimizer.run(initial_guess, model)

    assert not result.success
    assert result.num_iterations == 1


# --------------------------------------------------------------------------------------------------
def test_zero_iterations_when_initial_guess_already_converged(
    step_size_globalization: StepSizeGlobalizationStrategy,
) -> None:
    optimizer = helpers.cm_lbfgs_optimizer(
        step_size_globalization, CMLBFGSSettings(gradient_norm_tolerance=1e-6)
    )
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
    optimizer = helpers.cm_lbfgs_optimizer(
        helpers.armijo_globalization(), acceptance_strategy=AlwaysAcceptStrategy()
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
    optimizer = helpers.cm_lbfgs_optimizer(
        LineSearchGlobalization(
            helpers.FailingAfterLineSearch(
                ArmijoBacktrackingLineSearch(ArmijoBacktrackingLineSearchSettings()),
                num_successful_calls=num_successful_iterations,
            )
        ),
        CMLBFGSSettings(maximum_num_iterations=100, gradient_norm_tolerance=1e-12),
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


# --------------------------------------------------------------------------------------------------
def test_gradient_is_not_evaluated_twice_at_an_accepted_point(
    step_size_globalization: StepSizeGlobalizationStrategy,
) -> None:
    rng = np.random.default_rng(5)
    model = helpers.GradientRecordingModel(helpers.random_spd_matrix(rng, 6), rng.random(6))
    optimizer = helpers.cm_lbfgs_optimizer(
        step_size_globalization, CMLBFGSSettings(gradient_norm_tolerance=1e-8)
    )

    optimizer.run(np.zeros(6), model)

    assert len(model.gradient_points) == model.num_distinct_gradient_points


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("loss_decrease_tolerance", "num_iterations", "success"), [(16.0, 3, True), (14.0, 10, False)]
)
def test_loss_decrease_is_measured_over_the_window(
    loss_decrease_tolerance: float, num_iterations: int, success: bool
) -> None:
    """The linear loss drops by $|c|^2 = 5$ in every steepest-descent step of size one, so by 15
    over a window of three iterations."""
    optimizer = helpers.cm_lbfgs_optimizer(
        helpers.armijo_globalization(),
        CMLBFGSSettings(
            maximum_num_iterations=10,
            gradient_norm_tolerance=None,
            loss_decrease_tolerance=loss_decrease_tolerance,
            loss_decrease_window=3,
        ),
    )

    result = optimizer.run(np.zeros(2), helpers.LinearModel(np.array([1.0, 2.0])))

    assert result.num_iterations == num_iterations
    assert result.success is success


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("gradient_norm_tolerance", "loss_decrease_tolerance", "criterion"),
    [(10.0, 100.0, "gradient norm"), (1e-8, 100.0, "loss decrease")],
)
def test_the_first_criterion_that_holds_stops_the_run(
    gradient_norm_tolerance: float, loss_decrease_tolerance: float, criterion: str
) -> None:
    """The gradient norm of the linear loss is $\\sqrt{5}$ at every iterate."""
    optimizer = helpers.cm_lbfgs_optimizer(
        helpers.armijo_globalization(),
        CMLBFGSSettings(
            gradient_norm_tolerance=gradient_norm_tolerance,
            loss_decrease_tolerance=loss_decrease_tolerance,
            loss_decrease_window=3,
        ),
    )

    result = optimizer.run(np.zeros(2), helpers.LinearModel(np.array([1.0, 2.0])))

    assert result.success
    assert criterion in result.status_message
