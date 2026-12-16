import numpy as np
import pytest

from ls_bayesian.lowrank.eigensolvers import (
    GeneralizedEigensolver,
    LanczosSolver,
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
    RandomizedSinglePassSettings,
    RandomizedSinglePassSolver,
)
from ls_bayesian.lowrank.gaussian import LowRankGaussian
from ls_bayesian.lowrank.orthonormalization import ModifiedGramSchmidtOrthonormalizer
from tests.lowrank import helpers

pytestmark = pytest.mark.integration

SOLVERS = {
    "lanczos": LanczosSolver(),
    "double_pass": RandomizedDoublePassSolver(RandomizedDoublePassSettings(oversampling=4)),
    # Sketch larger than the Hessian rank: rank-deficient sketch must be handled.
    "double_pass_rank_deficient_sketch": RandomizedDoublePassSolver(
        RandomizedDoublePassSettings(oversampling=10)
    ),
    "double_pass_modified_gram_schmidt": RandomizedDoublePassSolver(
        RandomizedDoublePassSettings(oversampling=4), ModifiedGramSchmidtOrthonormalizer()
    ),
    "double_pass_modified_gram_schmidt_rank_deficient_sketch": RandomizedDoublePassSolver(
        RandomizedDoublePassSettings(oversampling=10), ModifiedGramSchmidtOrthonormalizer()
    ),
    "single_pass": RandomizedSinglePassSolver(RandomizedSinglePassSettings(oversampling=4)),
    "single_pass_rank_deficient_sketch": RandomizedSinglePassSolver(
        RandomizedSinglePassSettings(oversampling=10)
    ),
    "single_pass_modified_gram_schmidt": RandomizedSinglePassSolver(
        RandomizedSinglePassSettings(oversampling=4), ModifiedGramSchmidtOrthonormalizer()
    ),
}


# ==================================================================================================
def _compute(
    setup: helpers.DenseLowRankSetup, solver: GeneralizedEigensolver, num_eigenvalues: int
):
    return solver.solve(
        setup.apply_hessian,
        setup.reference.apply_precision_operator,
        setup.reference.apply_covariance_operator,
        helpers.PARAMETER_SIZE,
        num_eigenvalues,
    ).retain_eigenvalues_above(1e-8)


# ==================================================================================================
@pytest.mark.parametrize("solver", SOLVERS.values(), ids=SOLVERS.keys())
@pytest.mark.parametrize("num_eigenvalues", [3, helpers.HESSIAN_RANK])
def test_eigenpairs_solve_generalized_problem(
    dense_setup: helpers.DenseLowRankSetup, solver: GeneralizedEigensolver, num_eigenvalues: int
) -> None:
    result = _compute(dense_setup, solver, num_eigenvalues)
    precision = dense_setup.reference.precision_matrix

    assert result.eigenvalues.shape == (num_eigenvalues,)
    assert np.all(np.diff(result.eigenvalues) < 0)
    np.testing.assert_allclose(
        result.eigenvalues, dense_setup.eigenvalues[:num_eigenvalues], rtol=1e-6
    )
    np.testing.assert_allclose(
        dense_setup.hessian @ result.eigenvectors,
        precision @ result.eigenvectors * result.eigenvalues,
        atol=1e-6 * dense_setup.eigenvalues[0],
    )
    np.testing.assert_allclose(
        result.eigenvectors.T @ precision @ result.eigenvectors,
        np.eye(num_eigenvalues),
        atol=1e-8,
    )


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("solver", SOLVERS.values(), ids=SOLVERS.keys())
def test_eigenpairs_yield_dense_posterior_covariance(
    dense_setup: helpers.DenseLowRankSetup, solver: GeneralizedEigensolver
) -> None:
    result = _compute(dense_setup, solver, helpers.HESSIAN_RANK)
    gaussian = LowRankGaussian(dense_setup.reference, result)
    identity = np.eye(helpers.PARAMETER_SIZE)

    covariance = np.column_stack([gaussian.apply_covariance_operator(c) for c in identity])

    np.testing.assert_allclose(covariance, dense_setup.posterior_covariance, atol=1e-8)


# --------------------------------------------------------------------------------------------------
def test_rank_deficient_hessian_is_truncated_to_its_rank(
    dense_setup: helpers.DenseLowRankSetup,
) -> None:
    result = _compute(
        dense_setup, RandomizedDoublePassSolver(RandomizedDoublePassSettings(oversampling=10)), 10
    )
    single_pass_result = _compute(
        dense_setup, RandomizedSinglePassSolver(RandomizedSinglePassSettings(oversampling=10)), 10
    )

    assert result.eigenvalues.size == helpers.HESSIAN_RANK
    assert single_pass_result.eigenvalues.size == helpers.HESSIAN_RANK


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("solver", "expected_num_hessian_products"),
    [
        (RandomizedDoublePassSolver(RandomizedDoublePassSettings(oversampling=2)), 2 * (2 + 2)),
        (RandomizedSinglePassSolver(RandomizedSinglePassSettings(oversampling=2)), 2 + 2),
    ],
    ids=["double_pass", "single_pass"],
)
def test_randomized_solvers_use_documented_number_of_hessian_products(
    dense_setup: helpers.DenseLowRankSetup,
    solver: GeneralizedEigensolver,
    expected_num_hessian_products: int,
) -> None:
    # The sketch (num_eigenvalues + oversampling = 4) does not exceed the Hessian rank, so no sketch
    # direction is dropped as numerically null.
    num_products = 0

    def counting_hessian_action(vector: np.ndarray) -> np.ndarray:
        nonlocal num_products
        num_products += 1
        return dense_setup.apply_hessian(vector)

    solver.solve(
        counting_hessian_action,
        dense_setup.reference.apply_precision_operator,
        dense_setup.reference.apply_covariance_operator,
        helpers.PARAMETER_SIZE,
        2,
    )

    assert num_products == expected_num_hessian_products


# --------------------------------------------------------------------------------------------------
def test_sample_statistics_match_posterior(dense_setup: helpers.DenseLowRankSetup) -> None:
    """Sample mean/covariance deviate from the exact ones by at most five standard errors."""
    num_samples = 20_000
    mean = np.random.default_rng(10).standard_normal(helpers.PARAMETER_SIZE)
    gaussian = LowRankGaussian(
        dense_setup.reference,
        _compute(dense_setup, LanczosSolver(), helpers.HESSIAN_RANK),
        mean,
    )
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
    """Standard error of the Rademacher diagonal estimate is $\\sqrt{\\sum_{j\\ne i}C_{ij}^2/N}$."""
    num_probes = 2000
    gaussian = LowRankGaussian(dense_setup.reference, dense_setup.exact_eigenpairs)
    reference_covariance = dense_setup.reference.covariance_matrix
    off_diagonal = reference_covariance - np.diag(np.diag(reference_covariance))

    variance = gaussian.compute_pointwise_variance(
        num_probes=num_probes, rng=np.random.default_rng(0)
    )

    standard_error = np.sqrt(np.sum(off_diagonal**2, axis=1) / num_probes)
    assert np.all(np.abs(variance - np.diag(dense_setup.posterior_covariance)) < 5 * standard_error)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("decades", [2.0, 4.0, 5.0])
def test_double_pass_resolves_eigenvalues_across_wide_spectrum(decades: float) -> None:
    num_eigenvalues = 10
    reference, hessian, eigenvalues = helpers.create_wide_spectrum_setup(
        seed=0, num_eigenvalues=num_eigenvalues, decades=decades
    )

    result = RandomizedDoublePassSolver(RandomizedDoublePassSettings(oversampling=10)).solve(
        lambda vector: hessian @ vector,
        reference.apply_precision_operator,
        reference.apply_covariance_operator,
        helpers.PARAMETER_SIZE,
        num_eigenvalues,
    )

    assert result.eigenvalues.shape == (num_eigenvalues,)
    np.testing.assert_allclose(result.eigenvalues, eigenvalues[:num_eigenvalues], rtol=1e-6)
