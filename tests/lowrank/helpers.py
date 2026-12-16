"""Constants, setup objects and pure helper functions for the `lowrank` tests.

This is a regular module, imported by test modules and `conftest.py` files alike. Fixtures live in
the `conftest.py` files, everything that is imported by name lives here.
"""

from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.linalg

from ls_bayesian.lowrank.eigensolvers import GeneralizedEigenpairs, GeneralizedEigensolver
from ls_bayesian.lowrank.interfaces import ReferenceCovariance

PARAMETER_SIZE = 30
HESSIAN_RANK = 6
NUM_OBSERVATIONS = HESSIAN_RANK

# Tolerances are derived from the unit roundoff, see the comments in the tests. The dense formulas
# are checked against their references within the textbook forward-error bound kappa * eps of an
# inverse with condition number kappa. The eigensolvers are iterative or randomized, so their
# rounding errors may grow beyond that bound by a factor of the order of the problem size; the
# factor 100 covers the dimensions of these tests (30 to 200, i.e. a few multiples of n * eps),
# and was checked against the errors measured when it was chosen, which are at least a factor of
# 2 below the bounds.
UNIT_ROUNDOFF = float(np.finfo(np.float64).eps)
SOLVER_ROUNDING_GROWTH_FACTOR = 100.0


# ==================================================================================================
class DenseReferenceCovariance(ReferenceCovariance):
    r"""Dense reference covariance with a non-symmetric factorization (lower Cholesky factor), as
    only $\widehat{\Gamma}_0\widehat{\Gamma}_0^T = \Gamma_0$ is guaranteed by the interface."""

    def __init__(self, covariance_matrix: np.ndarray) -> None:
        self.covariance_matrix = covariance_matrix
        self.precision_matrix = np.linalg.inv(covariance_matrix)
        self.covariance_factor = np.linalg.cholesky(covariance_matrix)

    @property
    @override
    def random_vector_size(self) -> int:
        return self.covariance_factor.shape[1]

    @override
    def apply_covariance_factorization(self, random_vector: np.ndarray) -> np.ndarray:
        return self.covariance_factor @ random_vector

    @override
    def apply_covariance_operator(self, vector: np.ndarray) -> np.ndarray:
        return self.covariance_matrix @ vector

    @override
    def apply_precision_operator(self, vector: np.ndarray) -> np.ndarray:
        return self.precision_matrix @ vector


# ==================================================================================================
def _random_precision(rng: np.random.Generator) -> np.ndarray:
    """Random symmetric positive definite precision matrix of size `PARAMETER_SIZE`."""
    factor = rng.standard_normal((PARAMETER_SIZE, PARAMETER_SIZE))
    return factor @ factor.T / PARAMETER_SIZE + 0.1 * np.eye(PARAMETER_SIZE)


# ==================================================================================================
@dataclass(frozen=True)
class DenseLowRankSetup:
    r"""Dense Gauss-Newton problem $H = J^TO^TPOJ$ of rank `HESSIAN_RANK` with SPD reference
    precision $Q$, and its exact generalized eigenpairs and posterior.

    Attributes:
        reference: Reference covariance with dense matrices.
        hessian: Gauss-Newton Hessian $H$.
        eigenvalues: The `HESSIAN_RANK` positive eigenvalues of $Hv = \lambda Qv$, descending.
        eigenvectors: Corresponding $Q$-orthonormal eigenvectors.
        posterior_covariance: $(Q + H)^{-1}$.
        posterior_precision: $Q + H$.
    """

    reference: DenseReferenceCovariance
    hessian: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    posterior_covariance: np.ndarray
    posterior_precision: np.ndarray

    @property
    def exact_eigenpairs(self) -> GeneralizedEigenpairs:
        return GeneralizedEigenpairs(self.eigenvalues, self.eigenvectors)

    @property
    def posterior_condition_number(self) -> float:
        r"""Condition number $\kappa(Q + H)$ of the posterior precision, which is that of the
        posterior covariance."""
        return float(np.linalg.cond(self.posterior_precision))

    def apply_hessian(self, vector: np.ndarray) -> np.ndarray:
        return self.hessian @ vector


# --------------------------------------------------------------------------------------------------
def create_dense_low_rank_setup(seed: int) -> DenseLowRankSetup:
    rng = np.random.default_rng(seed)
    precision = _random_precision(rng)
    jacobian = rng.standard_normal((NUM_OBSERVATIONS, PARAMETER_SIZE))
    noise_precision = np.diag(rng.uniform(1.0, 5.0, NUM_OBSERVATIONS))
    hessian = jacobian.T @ noise_precision @ jacobian

    eigenvalues, eigenvectors = scipy.linalg.eigh(hessian, precision)
    top = np.argsort(eigenvalues)[::-1][:HESSIAN_RANK]
    return DenseLowRankSetup(
        reference=DenseReferenceCovariance(np.linalg.inv(precision)),
        hessian=hessian,
        eigenvalues=eigenvalues[top],
        eigenvectors=eigenvectors[:, top],
        posterior_covariance=np.linalg.inv(precision + hessian),
        posterior_precision=precision + hessian,
    )


# --------------------------------------------------------------------------------------------------
def solve_dense(
    setup: DenseLowRankSetup,
    solver: GeneralizedEigensolver,
    num_eigenvalues: int,
    minimum_eigenvalue: float | None = None,
) -> GeneralizedEigenpairs:
    r"""Solve the generalized eigenproblem of `setup`, and discard the eigenpairs with
    $\lambda \le$ `minimum_eigenvalue` if it is given."""
    eigenpairs = solver.solve(
        setup.apply_hessian,
        setup.reference.apply_precision_operator,
        setup.reference.apply_covariance_operator,
        PARAMETER_SIZE,
        num_eigenvalues,
    )
    if minimum_eigenvalue is None:
        return eigenpairs
    return eigenpairs.retain_eigenvalues_above(minimum_eigenvalue)


# --------------------------------------------------------------------------------------------------
def create_wide_spectrum_setup(
    seed: int, num_eigenvalues: int, decades: float
) -> tuple[DenseReferenceCovariance, np.ndarray, np.ndarray]:
    r"""Full-rank problem $Hv = \lambda Qv$ with prescribed eigenvalues.

    The Hessian has rank `num_eigenvalues`, so that a sketch of at least that size spans its range
    exactly and the randomized solvers are exact up to rounding. Its nonzero eigenvalues decay
    geometrically from $1$ to $10^{-\text{decades}}$. With a random $Q$-orthonormal basis $V$,
    $H = QV\Lambda V^TQ$ satisfies $Hv_i = \lambda_i Qv_i$ exactly.

    Returns:
        The reference covariance (of $Q$), the Hessian $H$ and the eigenvalues, descending.
    """
    rng = np.random.default_rng(seed)
    precision = _random_precision(rng)
    cholesky = np.linalg.cholesky(precision)
    orthogonal, _ = np.linalg.qr(rng.standard_normal((PARAMETER_SIZE, PARAMETER_SIZE)))
    basis = np.linalg.solve(cholesky.T, orthogonal)  # V^T Q V = I
    eigenvalues = np.zeros(PARAMETER_SIZE)
    eigenvalues[:num_eigenvalues] = 10.0 ** (
        -decades * np.arange(num_eigenvalues) / (num_eigenvalues - 1)
    )
    hessian = precision @ basis @ np.diag(eigenvalues) @ basis.T @ precision
    return (
        DenseReferenceCovariance(np.linalg.inv(precision)),
        0.5 * (hessian + hessian.T),
        eigenvalues,
    )
