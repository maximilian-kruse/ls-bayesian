import numpy as np
import pytest

from ls_bayesian.mcmc.preconditioning import Preconditioning
from tests.mcmc import helpers

pytestmark = pytest.mark.unit


def _setup(seed: int) -> tuple[helpers.DenseGaussianMeasure, helpers.DenseGaussianMeasure]:
    """A reference $C$ and a distinct preconditioner $K$."""
    rng = np.random.default_rng(seed)
    reference = helpers.DenseGaussianMeasure(
        np.zeros(helpers.STATE_DIM), helpers.random_spd_matrix(rng, helpers.STATE_DIM)
    )
    return reference, helpers.dense_preconditioner(
        helpers.random_spd_matrix(rng, helpers.STATE_DIM)
    )


# ==================================================================================================
def test_perturbation_is_the_difference_of_the_precisions() -> None:
    reference, preconditioner = _setup(0)
    vector = np.random.default_rng(1).standard_normal(helpers.STATE_DIM)

    perturbed = Preconditioning(reference, preconditioner).apply_perturbation(vector)

    np.testing.assert_allclose(
        perturbed,
        (
            np.linalg.inv(preconditioner.covariance_matrix)
            - np.linalg.inv(reference.covariance_matrix)
        )
        @ vector,
        rtol=1e-9,
    )


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("use_reference_object", [False, True], ids=["none", "reference"])
def test_perturbation_vanishes_without_applying_any_operator(use_reference_object: bool) -> None:
    reference, _ = _setup(0)

    class ForbiddenPrecision(helpers.DenseGaussianMeasure):
        def apply_precision_operator(self, vector: np.ndarray) -> np.ndarray:
            raise AssertionError("no precision operator may be applied for K = C")

    forbidden = ForbiddenPrecision(reference.mean, reference.covariance_matrix)
    preconditioning = Preconditioning(forbidden, forbidden if use_reference_object else None)

    perturbed = preconditioning.apply_perturbation(np.ones(helpers.STATE_DIM))

    np.testing.assert_array_equal(perturbed, np.zeros(helpers.STATE_DIM))
    assert preconditioning.preconditioner is forbidden


# --------------------------------------------------------------------------------------------------
def test_drift_is_the_covariance_of_the_precision_drift() -> None:
    reference, preconditioner = _setup(2)
    rng = np.random.default_rng(3)
    centered_state, gradient = (
        rng.standard_normal(helpers.STATE_DIM),
        rng.standard_normal(helpers.STATE_DIM),
    )
    preconditioning = Preconditioning(reference, preconditioner)

    drift, precision_drift = preconditioning.compute_drift(centered_state, gradient)

    expected_precision_drift = (
        np.linalg.inv(preconditioner.covariance_matrix) - np.linalg.inv(reference.covariance_matrix)
    ) @ centered_state - gradient
    np.testing.assert_allclose(precision_drift, expected_precision_drift, rtol=1e-9)
    np.testing.assert_allclose(drift, preconditioner.covariance_matrix @ precision_drift, rtol=1e-9)
    # g = (u - m) - K (grad Phi + C^-1 (u - m)): the definition without the perturbation.
    np.testing.assert_allclose(
        drift,
        centered_state
        - preconditioner.covariance_matrix
        @ (gradient + np.linalg.inv(reference.covariance_matrix) @ centered_state),
        rtol=1e-8,
    )
