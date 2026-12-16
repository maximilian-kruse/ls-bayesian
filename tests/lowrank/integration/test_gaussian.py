import numpy as np
import pytest

from ls_bayesian.lowrank.gaussian import LowRankGaussian
from tests.lowrank import helpers

pytestmark = pytest.mark.integration


# ==================================================================================================
def test_sample_statistics_match_posterior(dense_setup: helpers.DenseLowRankSetup) -> None:
    """Sample mean/covariance deviate from the exact ones by at most five standard errors."""
    num_samples = 20_000
    mean = np.random.default_rng(10).standard_normal(helpers.PARAMETER_SIZE)
    gaussian = LowRankGaussian(dense_setup.reference, dense_setup.exact_eigenpairs, mean)
    rng = np.random.default_rng(11)
    covariance = dense_setup.posterior_covariance
    variance = np.diag(covariance)

    samples = np.array([gaussian.generate_sample(rng) for _ in range(num_samples)])

    mean_error = np.abs(samples.mean(axis=0) - mean)
    assert np.all(mean_error < 5 * np.sqrt(variance / num_samples))
    covariance_error = np.abs(np.cov(samples, rowvar=False) - covariance)
    standard_error = np.sqrt((np.outer(variance, variance) + covariance**2) / num_samples)
    assert np.all(covariance_error < 5 * standard_error)


# --------------------------------------------------------------------------------------------------
def test_estimated_pointwise_variance_is_within_statistical_error(
    dense_setup: helpers.DenseLowRankSetup,
) -> None:
    r"""Standard error of the Rademacher diagonal estimate is $\sqrt{\sum_{j\ne i}C_{ij}^2/N}$."""
    num_probes = 2000
    gaussian = LowRankGaussian(dense_setup.reference, dense_setup.exact_eigenpairs)
    reference_covariance = dense_setup.reference.covariance_matrix
    off_diagonal = reference_covariance - np.diag(np.diag(reference_covariance))

    variance = gaussian.compute_pointwise_variance(
        num_probes=num_probes, rng=np.random.default_rng(0)
    )

    standard_error = np.sqrt(np.sum(off_diagonal**2, axis=1) / num_probes)
    assert np.all(np.abs(variance - np.diag(dense_setup.posterior_covariance)) < 5 * standard_error)
