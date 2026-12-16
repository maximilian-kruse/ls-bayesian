r"""Integration tests for `NewtonCGOptimizer.run()`: the full outer iteration with a real
globalization (line searches and trust region, via the `newton_globalization` fixture) and the
truncated CG inner solve against concrete objectives."""

from typing import override

import numpy as np
import pytest

from ls_bayesian.optimization.algorithms.newton_cg import NewtonCGSettings
from ls_bayesian.optimization.components.globalization.generic import GlobalizationStrategy
from ls_bayesian.optimization.components.globalization.trust_region import (
    TrustRegionGlobalization,
    TrustRegionSettings,
)
from tests.optimization import helpers

pytestmark = pytest.mark.integration

DIMENSION = 8


# ==================================================================================================
class _RosenbrockWithHessianModel(helpers.RosenbrockModel):
    """Rosenbrock function with its exact (indefinite in places) Hessian-vector product."""

    @override
    def evaluate_hessian_vector_product(
        self, parameter_vector: np.ndarray, direction_vector: np.ndarray
    ) -> np.ndarray:
        x = parameter_vector[:-1]
        y = parameter_vector[1:]
        dim = parameter_vector.size
        hessian = np.zeros((dim, dim))
        for i in range(dim - 1):
            hessian[i, i] += 1200.0 * x[i] ** 2 - 400.0 * y[i] + 2.0
            hessian[i, i + 1] += -400.0 * x[i]
            hessian[i + 1, i] += -400.0 * x[i]
            hessian[i + 1, i + 1] += 200.0
        return hessian @ direction_vector


# ==================================================================================================
def test_converges_on_rosenbrock(newton_globalization: GlobalizationStrategy) -> None:
    gradient_norm_tolerance = 1e-8
    optimizer = helpers.newton_cg_optimizer(
        newton_globalization,
        NewtonCGSettings(
            maximum_num_iterations=500, gradient_norm_tolerance=gradient_norm_tolerance
        ),
    )

    result = optimizer.run(np.array([-1.2, 1.0, -1.2, 1.0]), _RosenbrockWithHessianModel())

    assert result.success
    np.testing.assert_allclose(
        result.result, np.ones(4), atol=helpers.rosenbrock_distance_bound(gradient_norm_tolerance)
    )


# --------------------------------------------------------------------------------------------------
def test_ill_conditioned_quadratic_converges(newton_globalization: GlobalizationStrategy) -> None:
    """An eigenvalue spread of 1e8 makes steepest descent useless; CG resolves it within the
    dimension of the space."""
    rng = np.random.default_rng(0)
    dim = 20
    orthogonal, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    matrix = orthogonal @ np.diag(np.logspace(0.0, 8.0, dim)) @ orthogonal.T
    minimizer = rng.random(dim)
    model = helpers.QuadraticModel(matrix, minimizer)
    optimizer = helpers.newton_cg_optimizer(
        newton_globalization,
        NewtonCGSettings(
            gradient_norm_tolerance=1e-4, maximum_forcing_term=1e-6, minimum_forcing_term=1e-10
        ),
    )

    result = optimizer.run(np.zeros(dim), model)

    assert result.success
    assert result.num_iterations <= 5
    # Stricter than the guaranteed `gradient_norm_tolerance / lambda_min = 1e-4`: CG terminates
    # after a few iterations on this spectrum, with an error far below the tolerance.
    np.testing.assert_allclose(result.result, minimizer, atol=1e-6)


# --------------------------------------------------------------------------------------------------
def test_quadratic_converges_in_one_iteration_with_exact_cg(
    newton_globalization: GlobalizationStrategy,
) -> None:
    model = helpers.random_quadratic_model(seed=0, dim=DIMENSION)
    gradient_norm_tolerance = 1e-6
    optimizer = helpers.newton_cg_optimizer(
        newton_globalization,
        NewtonCGSettings(
            gradient_norm_tolerance=gradient_norm_tolerance,
            maximum_forcing_term=1e-8,
            minimum_forcing_term=1e-10,
        ),
    )

    result = optimizer.run(np.zeros(DIMENSION), model)

    assert result.success
    assert result.num_iterations == 1  # exact model, unconstrained first step, ratio 1
    np.testing.assert_allclose(
        result.result, model.minimizer, atol=model.distance_bound(gradient_norm_tolerance)
    )


# --------------------------------------------------------------------------------------------------
def test_quadratic_in_cameron_martin_like_geometry_needs_one_iteration(
    newton_globalization: GlobalizationStrategy,
) -> None:
    # inner product = Hessian: the gradient representer is m - m*, the Hessian action the identity
    model = helpers.random_quadratic_model(seed=1, dim=DIMENSION, hessian_inner_product=True)

    optimizer = helpers.newton_cg_optimizer(newton_globalization)

    result = optimizer.run(np.zeros(DIMENSION), model)

    assert result.success
    assert result.num_iterations == 1
    np.testing.assert_allclose(
        result.result,
        model.minimizer,
        atol=model.distance_bound(1e-8),  # the default tolerance
    )


# --------------------------------------------------------------------------------------------------
def test_history_has_one_entry_per_iteration(newton_globalization: GlobalizationStrategy) -> None:
    model = helpers.random_quadratic_model(seed=3, dim=5)
    optimizer = helpers.newton_cg_optimizer(
        newton_globalization, NewtonCGSettings(gradient_norm_tolerance=1e-10)
    )

    result = optimizer.run(np.zeros(5), model)

    assert result.loss_history.size == result.num_iterations
    assert result.gradient_norm_history.size == result.num_iterations
    assert np.all(np.diff(result.loss_history) <= 0.0)


# ==================================================================================================
def test_globalization_failure_returns_last_iterate(
    newton_globalization: GlobalizationStrategy,
) -> None:
    rng = np.random.default_rng(2)
    model = helpers.DeceptiveLossModel(helpers.random_spd_matrix(rng, 3), rng.random(3))

    result = helpers.newton_cg_optimizer(newton_globalization).run(np.ones(3), model)

    assert not result.success
    assert f"{newton_globalization.name} failed" in result.status_message
    assert result.num_iterations == 0
    np.testing.assert_allclose(result.result, np.ones(3))


# --------------------------------------------------------------------------------------------------
def test_early_stopping_on_small_predicted_reduction_counts_as_converged(
    newton_globalization: GlobalizationStrategy,
) -> None:
    model = helpers.random_quadratic_model(seed=0, dim=DIMENSION)
    settings = NewtonCGSettings(
        gradient_norm_tolerance=1e-12,
        minimum_predicted_reduction=1e6,  # any Newton step predicts less than this
    )

    result = helpers.newton_cg_optimizer(newton_globalization, settings).run(
        np.zeros(DIMENSION), model
    )

    assert result.success
    assert result.num_iterations == 0
    assert "Stopped early" in result.status_message
    np.testing.assert_allclose(result.result, np.zeros(DIMENSION))


# --------------------------------------------------------------------------------------------------
def test_early_stopping_leaves_runs_with_large_predicted_reduction_alone(
    newton_globalization: GlobalizationStrategy,
) -> None:
    model = helpers.random_quadratic_model(seed=1, dim=DIMENSION)
    gradient_norm_tolerance = 1e-6
    settings = NewtonCGSettings(
        gradient_norm_tolerance=gradient_norm_tolerance,
        maximum_forcing_term=1e-8,
        minimum_forcing_term=1e-10,
        minimum_predicted_reduction=1e-12,
    )

    result = helpers.newton_cg_optimizer(newton_globalization, settings).run(
        np.zeros(DIMENSION), model
    )

    assert result.success
    assert "Converged" in result.status_message
    np.testing.assert_allclose(
        result.result, model.minimizer, atol=model.distance_bound(gradient_norm_tolerance)
    )


# ==================================================================================================
def test_gradient_is_not_evaluated_twice_at_an_accepted_point(
    newton_globalization: GlobalizationStrategy,
) -> None:
    rng = np.random.default_rng(6)
    model = helpers.GradientRecordingModel(
        helpers.random_spd_matrix(rng, DIMENSION), rng.random(DIMENSION)
    )

    result = helpers.newton_cg_optimizer(newton_globalization).run(np.zeros(DIMENSION), model)

    assert result.success
    assert len(model.gradient_points) == model.num_distinct_gradient_points


# --------------------------------------------------------------------------------------------------
def test_trust_region_evaluates_the_gradient_once_per_accepted_step() -> None:
    rng = np.random.default_rng(6)
    model = helpers.GradientRecordingModel(
        helpers.random_spd_matrix(rng, DIMENSION), rng.random(DIMENSION)
    )

    result = helpers.newton_cg_optimizer(TrustRegionGlobalization()).run(np.zeros(DIMENSION), model)

    assert len(model.gradient_points) == result.num_iterations + 1  # one at the start


# ==================================================================================================
def test_trust_region_with_small_initial_radius_expands_on_a_quadratic() -> None:
    model = helpers.random_quadratic_model(seed=1, dim=10)
    gradient_norm_tolerance = 1e-6
    optimizer = helpers.newton_cg_optimizer(
        TrustRegionGlobalization(TrustRegionSettings(initial_radius=1e-3)),
        NewtonCGSettings(
            gradient_norm_tolerance=gradient_norm_tolerance,
            maximum_forcing_term=1e-6,
            minimum_forcing_term=1e-10,
        ),
    )

    result = optimizer.run(np.zeros(10), model)

    assert result.success
    np.testing.assert_allclose(
        result.result, model.minimizer, atol=model.distance_bound(gradient_norm_tolerance)
    )
    assert np.all(np.diff(result.loss_history) <= 0.0)


# --------------------------------------------------------------------------------------------------
def test_trust_region_strategy_is_reusable_across_runs() -> None:
    model = helpers.random_quadratic_model(seed=4, dim=DIMENSION)
    optimizer = helpers.newton_cg_optimizer(
        TrustRegionGlobalization(TrustRegionSettings(initial_radius=1e-2))
    )

    first = optimizer.run(np.zeros(DIMENSION), model)
    second = optimizer.run(np.zeros(DIMENSION), model)

    assert first.num_iterations == second.num_iterations
    np.testing.assert_array_equal(first.loss_history, second.loss_history)


# --------------------------------------------------------------------------------------------------
def test_reports_non_convergence_at_the_iteration_limit(
    newton_globalization: GlobalizationStrategy,
) -> None:
    optimizer = helpers.newton_cg_optimizer(
        newton_globalization,
        NewtonCGSettings(maximum_num_iterations=1, gradient_norm_tolerance=1e-12),
    )

    result = optimizer.run(np.array([-1.2, 1.0, -1.2, 1.0]), _RosenbrockWithHessianModel())

    assert not result.success
    assert result.num_iterations == 1
    assert "Did not converge within 1 iterations" in result.status_message
    assert result.loss_history.size == 1
