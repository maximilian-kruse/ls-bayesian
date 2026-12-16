import numpy as np
import pytest

from ls_bayesian.lowrank.eigensolvers import (
    GeneralizedEigensolver,
    LanczosSettings,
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

# Eigenpairs of a Hessian of lower rank than requested are rounding noise (relative to the largest
# eigenvalue of about 4e2), orders of magnitude below this threshold, and the smallest eigenvalue
# of interest (about 27) orders of magnitude above it.
MINIMUM_EIGENVALUE = 1e-8


def _solver_tolerances(
    setup: helpers.DenseLowRankSetup, num_eigenvalues: int
) -> tuple[float, float, float]:
    r"""Relative eigenvalue, residual and orthonormality tolerances of the eigensolvers.

    A symmetric eigenproblem determines each eigenvalue to an absolute error of the order of
    $\varepsilon\lambda_1$ (Weyl), so the $k$-th is accurate to
    $\varepsilon\lambda_1/\lambda_k$ relative. The residual of $Hv = \lambda Qv$ scales with
    $\lambda_1$, and the Euclidean entries of $V^TQV - I$ with $\|Q\|_2$. All are multiplied
    with `SOLVER_ROUNDING_GROWTH_FACTOR`.
    """
    scale = helpers.SOLVER_ROUNDING_GROWTH_FACTOR * helpers.UNIT_ROUNDOFF
    eigenvalue_tolerance = scale * setup.eigenvalues[0] / setup.eigenvalues[num_eigenvalues - 1]
    residual_tolerance = scale * setup.eigenvalues[0]
    orthonormality_tolerance = scale * np.linalg.norm(setup.reference.precision_matrix, 2)
    return eigenvalue_tolerance, residual_tolerance, orthonormality_tolerance


# ==================================================================================================
@pytest.mark.parametrize("num_eigenvalues", [3, helpers.HESSIAN_RANK])
def test_eigenpairs_solve_generalized_problem(
    dense_setup: helpers.DenseLowRankSetup,
    eigensolver: GeneralizedEigensolver,
    num_eigenvalues: int,
) -> None:
    result = helpers.solve_dense(dense_setup, eigensolver, num_eigenvalues, MINIMUM_EIGENVALUE)
    precision = dense_setup.reference.precision_matrix

    eigenvalue_tolerance, residual_tolerance, orthonormality_tolerance = _solver_tolerances(
        dense_setup, num_eigenvalues
    )

    assert result.eigenvalues.shape == (num_eigenvalues,)
    assert np.all(np.diff(result.eigenvalues) < 0)
    np.testing.assert_allclose(
        result.eigenvalues, dense_setup.eigenvalues[:num_eigenvalues], rtol=eigenvalue_tolerance
    )
    np.testing.assert_allclose(
        dense_setup.hessian @ result.eigenvectors,
        precision @ result.eigenvectors * result.eigenvalues,
        atol=residual_tolerance,
    )
    np.testing.assert_allclose(
        result.eigenvectors.T @ precision @ result.eigenvectors,
        np.eye(num_eigenvalues),
        atol=orthonormality_tolerance,
    )


# --------------------------------------------------------------------------------------------------
def test_eigenpairs_yield_dense_posterior_covariance(
    dense_setup: helpers.DenseLowRankSetup, eigensolver: GeneralizedEigensolver
) -> None:
    result = helpers.solve_dense(dense_setup, eigensolver, helpers.HESSIAN_RANK, MINIMUM_EIGENVALUE)
    gaussian = LowRankGaussian(dense_setup.reference, result)
    identity = np.eye(helpers.PARAMETER_SIZE)

    covariance = np.column_stack([gaussian.apply_covariance_operator(c) for c in identity])

    # Limited by the accuracy of the dense reference, kappa(Q + H) * eps * max|entry|, which is
    # 1e-12 here; the errors of the solvers are of the same size.
    np.testing.assert_allclose(covariance, dense_setup.posterior_covariance, atol=1e-12)


# --------------------------------------------------------------------------------------------------
def test_rank_deficient_hessian_is_truncated_to_its_rank(
    dense_setup: helpers.DenseLowRankSetup, eigensolver: GeneralizedEigensolver
) -> None:
    """Asking for more eigenpairs than the rank of the Hessian returns its rank, whichever way
    the solver gets there: zero eigenvalues (Lanczos) or dropped sketch directions."""
    result = helpers.solve_dense(dense_setup, eigensolver, 10, MINIMUM_EIGENVALUE)

    assert result.eigenvalues.size == helpers.HESSIAN_RANK


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "solver_type, settings_type",
    [
        (RandomizedDoublePassSolver, RandomizedDoublePassSettings),
        (RandomizedSinglePassSolver, RandomizedSinglePassSettings),
    ],
)
def test_orthonormalization_strategies_give_the_same_eigenpairs(
    dense_setup: helpers.DenseLowRankSetup, solver_type: type, settings_type: type
) -> None:
    settings = settings_type(oversampling=4)
    gram = helpers.solve_dense(dense_setup, solver_type(settings), 3)
    schmidt = helpers.solve_dense(
        dense_setup, solver_type(settings, ModifiedGramSchmidtOrthonormalizer()), 3
    )

    eigenvalue_tolerance, _, orthonormality_tolerance = _solver_tolerances(dense_setup, 3)
    np.testing.assert_allclose(gram.eigenvalues, schmidt.eigenvalues, rtol=2 * eigenvalue_tolerance)
    # The eigenvectors are determined up to their sign, the projectors are not. Their entries scale
    # with $\|V\|^2 \le 1/\lambda_{\min}(Q)$, as $V$ is $Q$-orthonormal.
    projector_scale = 1.0 / np.linalg.eigvalsh(dense_setup.reference.precision_matrix)[0]
    np.testing.assert_allclose(
        gram.eigenvectors @ gram.eigenvectors.T,
        schmidt.eigenvectors @ schmidt.eigenvectors.T,
        atol=2 * orthonormality_tolerance * projector_scale,
    )


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "solver_factory",
    [
        lambda seed: LanczosSolver(LanczosSettings(seed=seed)),
        lambda seed: RandomizedDoublePassSolver(RandomizedDoublePassSettings(seed=seed)),
        lambda seed: RandomizedSinglePassSolver(RandomizedSinglePassSettings(seed=seed)),
    ],
    ids=["lanczos", "double_pass", "single_pass"],
)
def test_results_are_reproducible_for_equal_seeds(
    dense_setup: helpers.DenseLowRankSetup, solver_factory
) -> None:
    first = helpers.solve_dense(dense_setup, solver_factory(3), 3)
    second = helpers.solve_dense(dense_setup, solver_factory(3), 3)

    np.testing.assert_array_equal(first.eigenvalues, second.eigenvalues)
    np.testing.assert_array_equal(first.eigenvectors, second.eigenvectors)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "solver_factory",
    [
        lambda seed: RandomizedDoublePassSolver(RandomizedDoublePassSettings(seed=seed)),
        lambda seed: RandomizedSinglePassSolver(RandomizedSinglePassSettings(seed=seed)),
    ],
    ids=["double_pass", "single_pass"],
)
def test_randomized_solvers_draw_a_different_sketch_for_a_different_seed(
    dense_setup: helpers.DenseLowRankSetup, solver_factory
) -> None:
    first = helpers.solve_dense(dense_setup, solver_factory(0), 3)
    second = helpers.solve_dense(dense_setup, solver_factory(1), 3)

    assert not np.array_equal(first.eigenvectors, second.eigenvectors)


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

    # The smallest eigenvalue, 10**-decades times the largest, is accurate to eps * 10**decades.
    rtol = helpers.SOLVER_ROUNDING_GROWTH_FACTOR * helpers.UNIT_ROUNDOFF * 10.0**decades
    assert result.eigenvalues.shape == (num_eigenvalues,)
    np.testing.assert_allclose(result.eigenvalues, eigenvalues[:num_eigenvalues], rtol=rtol)
