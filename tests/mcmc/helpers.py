"""Constants, setup objects and pure helper functions for the `mcmc` tests.

This is a regular module, imported by test modules and `conftest.py` files alike. Fixtures live in
the `conftest.py` files, everything that is imported by name lives here.
"""

from dataclasses import dataclass
from typing import override

import numpy as np

from ls_bayesian.mcmc.algorithm import MCMCAlgorithm
from ls_bayesian.mcmc.algorithms.hmc import HMCAlgorithm
from ls_bayesian.mcmc.algorithms.mala import MALAAlgorithm
from ls_bayesian.mcmc.algorithms.pcn import PCNAlgorithm
from ls_bayesian.mcmc.measures import (
    DifferentiableTargetMeasure,
    GaussianMeasure,
    MCMCModel,
    TargetMeasure,
)
from tests import notebook_helpers

STATE_DIM = 5


# ==================================================================================================
def random_spd_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    factor = rng.random((dim, dim))
    return factor @ factor.T + dim * np.eye(dim)


# --------------------------------------------------------------------------------------------------
def generate_ar1_chain(
    autoregression_coefficient: float,
    num_samples: int,
    num_components: int,
    rng: np.random.Generator,
) -> np.ndarray:
    r"""Stationary AR(1) chains $x_t = \phi x_{t-1} + \varepsilon_t$ with unit marginal variance.

    Their integrated autocorrelation time is $(1 + \phi) / (1 - \phi)$.
    """
    innovation_scale = np.sqrt(1 - autoregression_coefficient**2)
    innovations = innovation_scale * rng.normal(size=(num_samples, num_components))
    chain = np.empty((num_samples, num_components))
    chain[0] = rng.normal(size=num_components)
    for index in range(1, num_samples):
        chain[index] = autoregression_coefficient * chain[index - 1] + innovations[index]
    return chain


# --------------------------------------------------------------------------------------------------


# ==================================================================================================
class DenseGaussianMeasure(GaussianMeasure):
    r"""Dense Gaussian measure $\mathcal N(\bar u, C)$, so the same object can play the
    reference or generalized-pCN-proposal role in tests."""

    def __init__(
        self,
        mean_vector: np.ndarray,
        covariance_matrix: np.ndarray,
    ) -> None:
        self.mean_vector = mean_vector
        self.covariance_matrix = covariance_matrix
        self.precision_matrix = np.linalg.inv(covariance_matrix)
        self.covariance_factor = np.linalg.cholesky(covariance_matrix)

    @property
    @override
    def mean(self) -> np.ndarray:
        return self.mean_vector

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
class QuadraticTargetMeasure(DifferentiableTargetMeasure):
    r"""Quadratic potential $\Phi(u) = \frac{1}{2}(u-a)^T H (u-a)$, exact gradient $H(u-a)$.

    A quadratic $\Phi$ combined with a Gaussian reference measure makes the resulting target $\mu$
    itself Gaussian, with moments given in closed form by
    `QuadraticGaussianSetup.compute_posterior_moments` -- used as the independent oracle for
    detailed-balance and stationarity checks.
    """

    def __init__(self, matrix: np.ndarray, minimizer: np.ndarray) -> None:
        self.matrix = matrix
        self.minimizer = minimizer

    @override
    def evaluate_potential(self, state: np.ndarray) -> float:
        difference = state - self.minimizer
        return float(0.5 * difference @ self.matrix @ difference)

    @override
    def evaluate_gradient(self, state: np.ndarray) -> np.ndarray:
        return self.matrix @ (state - self.minimizer)


# ==================================================================================================
@dataclass
class QuadraticGaussianSetup:
    r"""A quadratic target combined with a dense Gaussian reference, shared across test files.

    With $\Phi(u) = \frac{1}{2}(u-a)^T H (u-a)$ and the reference $\mathcal N(\bar m, C)$ the target
    is Gaussian itself, with precision $H + C^{-1}$ and mean $(H + C^{-1})^{-1}(H a + C^{-1}\bar
    m)$ -- the independent oracle for stationarity checks.
    """

    target: QuadraticTargetMeasure
    reference: DenseGaussianMeasure

    def to_model(self) -> MCMCModel:
        """Build an `MCMCModel` from this setup's `target` and `reference`."""
        return MCMCModel(target=self.target, reference=self.reference)

    def compute_posterior_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Closed-form mean and covariance of the target."""
        hessian = self.target.matrix
        posterior_covariance = np.linalg.inv(hessian + self.reference.precision_matrix)
        posterior_mean = posterior_covariance @ (
            hessian @ self.target.minimizer + self.reference.precision_matrix @ self.reference.mean
        )
        return posterior_mean, posterior_covariance


# --------------------------------------------------------------------------------------------------
def create_quadratic_gaussian_setup(
    seed: int, reference_mean_scale: float = 0.0
) -> QuadraticGaussianSetup:
    """Build a `QuadraticGaussianSetup` with random SPD target Hessian and reference covariance,
    derived from `seed`. The reference mean is `reference_mean_scale` times a fixed ramp from -1
    to 1, and the target minimizer is a random offset from it."""
    rng = np.random.default_rng(seed)
    hessian = random_spd_matrix(rng, STATE_DIM)
    covariance = random_spd_matrix(rng, STATE_DIM)
    reference_mean = reference_mean_scale * np.linspace(-1.0, 1.0, STATE_DIM)
    minimizer = reference_mean + rng.standard_normal(STATE_DIM)
    return QuadraticGaussianSetup(
        target=QuadraticTargetMeasure(hessian, minimizer),
        reference=DenseGaussianMeasure(reference_mean, covariance),
    )


# ==================================================================================================
class PotentialOnlyTargetMeasure(TargetMeasure):
    """A `TargetMeasure` that is not a `DifferentiableTargetMeasure` -- for asserting that
    algorithms requiring a gradient reject it at construction."""

    @override
    def evaluate_potential(self, state: np.ndarray) -> float:
        return 0.0


# ==================================================================================================
class ZeroTargetMeasure(DifferentiableTargetMeasure):
    """Potential and gradient identically zero -- isolates the pure prior-reverting proposal from
    any drift contribution."""

    @override
    def evaluate_potential(self, state: np.ndarray) -> float:
        return 0.0

    @override
    def evaluate_gradient(self, state: np.ndarray) -> np.ndarray:
        return np.zeros_like(state)


# ==================================================================================================
class CallCountingTargetMeasure(DifferentiableTargetMeasure):
    """Wraps another `DifferentiableTargetMeasure`, counting calls to
    `evaluate_potential`/`evaluate_gradient` -- for asserting that MALA-family algorithms do not
    re-evaluate an already-cached state."""

    def __init__(self, wrapped: DifferentiableTargetMeasure) -> None:
        self._wrapped = wrapped
        self.num_evaluate_potential_calls = 0
        self.num_evaluate_gradient_calls = 0

    @override
    def evaluate_potential(self, state: np.ndarray) -> float:
        self.num_evaluate_potential_calls += 1
        return self._wrapped.evaluate_potential(state)

    @override
    def evaluate_gradient(self, state: np.ndarray) -> np.ndarray:
        self.num_evaluate_gradient_calls += 1
        return self._wrapped.evaluate_gradient(state)


# ==================================================================================================
class FakeMCMCAlgorithm(MCMCAlgorithm[float]):
    """Deterministic double: constant acceptance probability, proposal obtained by adding
    `proposal_increment` to the current state. The cache of a state is the sum of its components,
    stored as pending by `_create_proposal`. `step_width` is fixed at `1.0`, unused beyond
    satisfying the ABC constructor."""

    def __init__(self, acceptance_probability: float, proposal_increment: float = 1.0) -> None:
        super().__init__(step_width=1.0)
        self.acceptance_probability = acceptance_probability
        self.proposal_increment = proposal_increment

    @override
    def _create_proposal(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        proposal = state + self.proposal_increment
        self._pending_cache = float(proposal.sum())
        return proposal

    @override
    def _evaluate_acceptance_probability(
        self, current_state: np.ndarray, proposal: np.ndarray
    ) -> float:
        return self.acceptance_probability


# ==================================================================================================
MCMC_EXAMPLES_DIR = notebook_helpers.REPO_ROOT / "examples" / "mcmc"
PCN_NOTEBOOK = MCMC_EXAMPLES_DIR / "pcn.ipynb"
MALA_NOTEBOOK = MCMC_EXAMPLES_DIR / "mala.ipynb"
PMALA_NOTEBOOK = MCMC_EXAMPLES_DIR / "pmala.ipynb"
NOTEBOOK_EXECUTION_TIMEOUT_SECONDS = 120


# ==================================================================================================
def dense_preconditioner(covariance: np.ndarray) -> DenseGaussianMeasure:
    r"""The fixed dense preconditioner $\overline K$ = `covariance`, with zero mean."""
    return DenseGaussianMeasure(np.zeros(covariance.shape[0]), covariance)


# ==================================================================================================
def build_pcn(setup: QuadraticGaussianSetup, step_width: float) -> MCMCAlgorithm:
    """Plain pCN on `setup`."""
    return PCNAlgorithm(setup.to_model(), step_width)


# --------------------------------------------------------------------------------------------------
def build_mala(setup: QuadraticGaussianSetup, step_width: float) -> MCMCAlgorithm:
    """MALA on `setup`, preconditioned by the reference itself."""
    return MALAAlgorithm(setup.to_model(), step_width)


# --------------------------------------------------------------------------------------------------
def build_pmala(setup: QuadraticGaussianSetup, step_width: float) -> MCMCAlgorithm:
    """MALA on `setup` with a separate preconditioner object of the reference covariance."""
    return MALAAlgorithm(
        setup.to_model(), step_width, dense_preconditioner(setup.reference.covariance_matrix)
    )


# --------------------------------------------------------------------------------------------------
def build_hmc(setup: QuadraticGaussianSetup, step_width: float) -> MCMCAlgorithm:
    """Jittered HMC with 5 leapfrog steps on `setup`, preconditioned by the reference."""
    return HMCAlgorithm(
        setup.to_model(), step_width, num_steps=5, preconditioner=setup.reference, jitter=0.2
    )
