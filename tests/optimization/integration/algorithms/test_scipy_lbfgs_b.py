r"""Integration tests for `ScipyLBFGSBOptimizer.run()`: these drive `scipy.optimize.minimize`'s
L-BFGS-B implementation to convergence on concrete objectives, rather than exercising this thin
wrapper's own logic in isolation.
"""

import numpy as np
import pytest

from ls_bayesian.optimization.algorithms.scipy_lbfgs_b import (
    ScipyLBFGSBOptimizer,
    ScipyLBFGSBSettings,
)
from tests.optimization import helpers

pytestmark = pytest.mark.integration


# ==================================================================================================
def test_converges_to_quadratic_minimizer(quadratic_model: helpers.QuadraticModel) -> None:
    settings = ScipyLBFGSBSettings()
    optimizer = ScipyLBFGSBOptimizer(settings)

    for seed in range(3):
        initial_guess = np.random.default_rng(seed).normal(size=quadratic_model.minimizer.shape)

        result = optimizer.run(initial_guess, quadratic_model)

        assert result.success
        # scipy stops on the max-norm of the gradient, which bounds its 2-norm by a factor of 10
        # for this dimension
        gradient_norm_bound = settings.relative_gradient_tolerance * 10
        assert result.gradient_norm_history[-1] < gradient_norm_bound
        np.testing.assert_allclose(
            result.result,
            quadratic_model.minimizer,
            atol=quadratic_model.distance_bound(gradient_norm_bound),
        )


# --------------------------------------------------------------------------------------------------
def test_converges_on_rosenbrock() -> None:
    settings = ScipyLBFGSBSettings()
    optimizer = ScipyLBFGSBOptimizer(settings)
    initial_guess = np.array([-1.2, 1.0, -1.0, 1.5])
    model = helpers.RosenbrockModel()

    result = optimizer.run(initial_guess, model)

    assert result.success
    assert result.num_iterations > 0
    np.testing.assert_allclose(
        result.result,
        np.ones_like(initial_guess),
        # max-norm criterion: the 2-norm of the gradient is at most sqrt(dim) times larger
        atol=helpers.rosenbrock_distance_bound(
            np.sqrt(initial_guess.size) * settings.relative_gradient_tolerance
        ),
    )
    assert result.loss_history[-1] < result.loss_history[0]


# --------------------------------------------------------------------------------------------------
def test_history_lengths_match_num_iterations(quadratic_model: helpers.QuadraticModel) -> None:
    """One history entry per accepted iteration, not per internal `fun`/`jac` evaluation."""
    optimizer = ScipyLBFGSBOptimizer(ScipyLBFGSBSettings())

    result = optimizer.run(np.zeros_like(quadratic_model.minimizer), quadratic_model)

    assert result.loss_history.shape[0] == result.num_iterations
    assert result.gradient_norm_history.shape[0] == result.num_iterations


# --------------------------------------------------------------------------------------------------
def test_reports_non_convergence_at_the_iteration_limit() -> None:
    optimizer = ScipyLBFGSBOptimizer(ScipyLBFGSBSettings(maximum_num_iterations=1))

    result = optimizer.run(np.array([-1.2, 1.0, -1.0, 1.5]), helpers.RosenbrockModel())

    assert not result.success
    assert result.num_iterations == 1
    assert result.loss_history.size == 1


# --------------------------------------------------------------------------------------------------
def test_history_entry_belongs_to_the_reported_iterate() -> None:
    """The loss and gradient norm recorded for an iteration are those at the point scipy accepted
    (the gradient norm is cached from the last `jac` call, which is a trial point if scipy's line
    search evaluated further points after it)."""
    model = helpers.RosenbrockModel()
    optimizer = ScipyLBFGSBOptimizer(ScipyLBFGSBSettings(maximum_num_iterations=1))

    result = optimizer.run(np.array([-1.2, 1.0, -1.0, 1.5]), model)

    assert result.loss_history[0] == model.evaluate_cost(result.result)
    np.testing.assert_allclose(
        result.gradient_norm_history[0], model.evaluate_norm(model.evaluate_gradient(result.result))
    )
