import numpy as np
import pytest

from tests.mcmc import helpers

pytestmark = pytest.mark.unit


# ==================================================================================================
def test_evaluate_negative_log_density_matches_quadratic_form_formula() -> None:
    """`GaussianMeasure.evaluate_negative_log_density` is the only concrete method on the ABCs
    here. pCN reads it only through differences, in which a uniform error of its formula, such as a
    missing factor of 1/2, could cancel unnoticed. Check the formula directly against an
    independently inverted covariance."""
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(200)
    covariance = helpers.random_spd_matrix(rng, dim)
    mean = rng.standard_normal(dim)
    measure_under_test = helpers.DenseGaussianMeasure(mean, covariance)
    state = rng.standard_normal(dim)

    difference = state - mean
    expected_cost = 0.5 * difference @ np.linalg.inv(covariance) @ difference

    np.testing.assert_allclose(
        measure_under_test.evaluate_negative_log_density(state), expected_cost, rtol=1e-12
    )


# --------------------------------------------------------------------------------------------------
def test_evaluate_negative_log_density_is_zero_at_the_mean() -> None:
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(202)
    covariance = helpers.random_spd_matrix(rng, dim)
    mean = rng.standard_normal(dim)
    measure_under_test = helpers.DenseGaussianMeasure(mean, covariance)

    assert measure_under_test.evaluate_negative_log_density(mean) == 0.0


# --------------------------------------------------------------------------------------------------
def test_evaluate_negative_log_density_returns_python_float() -> None:
    dim = helpers.STATE_DIM
    rng = np.random.default_rng(204)
    measure_under_test = helpers.DenseGaussianMeasure(
        np.zeros(dim), helpers.random_spd_matrix(rng, dim)
    )

    cost = measure_under_test.evaluate_negative_log_density(rng.standard_normal(dim))

    assert isinstance(cost, float)
